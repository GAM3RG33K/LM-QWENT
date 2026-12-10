#include <stdlib.h>
#include "mtl_ops.h"
static bool sparse_needed(const lmq_attn *a, uint32_t pos0, uint32_t n);
/* the key/value-sharing kernels: int8 cache, 8 query heads per key/value head, head size 256, a block of tokens (one threadgroup per key/value head and token: too few threadgroups for a single token) */
static bool tiled_ok(const lmq_attn *a, const lmq_attn_cache *c, uint32_t ntok) { return ntok >= 16 && c->q8 && a->dim == 256 && a->n_head == 8 * a->n_head_kv && !getenv("LMQ_NO_TILED_ATTN"); }
static uint32_t kv_mode(const lmq_attn *a, const lmq_attn_cache *c) { return c->q8 ? 2u : (a->kv_half ? 1u : 0u); }     /* kernel storage mode: float, half, int8 */


#include <math.h>

#include <stddef.h>

#define ARG(p, n) { (p), (n) * sizeof(float) }

size_t lmq_mtl_hc_scratch_floats(const lmq_hc_mix_weights *w) {
    const size_t hd = (size_t)w->hc * w->n_embd;
    return hd * 2 + (w->low_rank + w->hc) + 16;
}

bool lmq_mtl_enc_hc_mix(lmq_mtl_cmd *c, const lmq_hc_mix_weights *w, const float *streams, float *mixed, float *inject, float *scratch) {
    const uint32_t E = w->n_embd, hc = w->hc, L = w->low_rank; const size_t hd = (size_t)hc * E;
    float *xn = scratch, *gate = scratch + hd, *lo = scratch + 2 * hd, *inj = lo + L + hc;
    const lmq_weight *down = w->down_inject.data ? &w->down_inject : &w->down;
    const int has_inject = w->down_inject.data != NULL;
    if (down->rows != (uint64_t)(L + (has_inject ? hc : 0)) || down->cols != hd || w->up.rows != hd || w->up.cols != L) return false;
    { struct { uint32_t E, hc; float eps; } a = { E, hc, w->eps }; lmq_mtl_arg b[3] = { ARG(streams, hd), ARG(w->w_norm, hd), ARG(xn, hd) };
      if (!lmq_mtl_enc(c, "lmq_hc_norm", &a, sizeof a, b, 3, hc, 1, 1, 256, 1, 1)) return false; }
    if (!lmq_mtl_enc_mv(c, down->type, down->data, down->rows, down->cols, xn, lo)) return false;
    { struct { uint32_t L, hc, has; } a = { L, hc, (uint32_t)has_inject }; lmq_mtl_arg b[3] = { ARG(lo, L + hc), ARG(has_inject && inject ? inject : inj, hc), ARG(lo, L) };
      const uint32_t n = L + (has_inject ? hc : 0);
      if (!lmq_mtl_enc(c, "lmq_hc_lowrank", &a, sizeof a, b, 3, (n + 63) / 64, 1, 1, 64, 1, 1)) return false; }
    if (!lmq_mtl_enc_mv(c, w->up.type, w->up.data, w->up.rows, w->up.cols, lo, gate)) return false;
    { struct { uint32_t E, hc; } a = { E, hc }; lmq_mtl_arg b[3] = { ARG(xn, hd), ARG(gate, hd), ARG(mixed, E) };
      if (!lmq_mtl_enc(c, "lmq_hc_out", &a, sizeof a, b, 3, (E + 127) / 128, 1, 1, 128, 1, 1)) return false; }
    return true;
}

bool lmq_mtl_enc_hc_combine(lmq_mtl_cmd *c, float *streams, const float *block_out, const float *inject, uint32_t n_embd, uint32_t hc) {
    struct { uint32_t E, hc; } a = { n_embd, hc }; lmq_mtl_arg b[3] = { ARG(streams, (size_t)n_embd * hc), ARG(block_out, n_embd), ARG(inject, hc) };
    return lmq_mtl_enc(c, "lmq_hc_combine", &a, sizeof a, b, 3, ((size_t)n_embd * hc + 127) / 128, 1, 1, 128, 1, 1);
}

size_t lmq_mtl_gdn_scratch_floats(const lmq_gdn *g) {
    const size_t C = lmq_gdn_conv_channels(g), Z = (size_t)g->heads_v * g->dim;
    return C + Z + 2 * g->heads_v + C + Z + 16;
}

bool lmq_mtl_enc_gdn(lmq_mtl_cmd *c, const lmq_gdn *g, float *state, const float *x, float *out, float *scratch) {
    const uint32_t Hk = g->heads_k, Hv = g->heads_v, D = g->dim, K = g->conv_kernel;
    const uint32_t C = lmq_gdn_conv_channels(g), Z = Hv * D;
    if (D != 128 || K < 2 || Hv % Hk) return false;
    float *qkvz = scratch, *ba = qkvz + C + Z, *conv = ba + 2 * Hv, *o = conv + C;
    float *hist = state, *S = state + (size_t)(K - 1) * C;
    if (!lmq_mtl_enc_mv(c, g->qkvz.type, g->qkvz.data, g->qkvz.rows, g->qkvz.cols, x, qkvz)) return false;
    if (!lmq_mtl_enc_mv(c, g->beta_alpha.type, g->beta_alpha.data, g->beta_alpha.rows, g->beta_alpha.cols, x, ba)) return false;
    { struct { uint32_t C, K; } a = { C, K }; lmq_mtl_arg b[4] = { ARG(qkvz, C), ARG(hist, (size_t)(K - 1) * C), ARG(g->conv_w, (size_t)C * K), ARG(conv, C) };
      if (!lmq_mtl_enc(c, "lmq_gdn_conv", &a, sizeof a, b, 4, (C + 127) / 128, 1, 1, 128, 1, 1)) return false; }
    { struct { uint32_t D; float eps; uint32_t C; } a = { D, g->eps, C }; lmq_mtl_arg b[1] = { ARG(conv, (size_t)2 * Hk * D) };
      if (!lmq_mtl_enc(c, "lmq_gdn_l2", &a, sizeof a, b, 1, 2 * Hk, 1, 1, 128, 1, 1)) return false; }
    { struct { uint32_t Hk, Hv; float scale; } a = { Hk, Hv, 1.0f / sqrtf((float)D) };
      lmq_mtl_arg b[6] = { ARG(conv, C), ARG(ba, 2 * Hv), ARG(g->dt_bias, Hv), ARG(g->a, Hv), ARG(S, (size_t)Hv * D * D), ARG(o, Z) };
      if (!lmq_mtl_enc(c, "lmq_gdn_delta", &a, sizeof a, b, 6, Hv, 1, 1, 128, 1, 1)) return false; }
    { struct { uint32_t D; float eps; uint32_t zoff, Z, zstride; } a = { D, g->eps, 0, Z, 0 }; lmq_mtl_arg b[3] = { ARG(o, Z), ARG(qkvz + C, Z), ARG(g->norm, D) };
      if (!lmq_mtl_enc(c, "lmq_gdn_gnorm", &a, sizeof a, b, 3, Hv, 1, 1, 128, 1, 1)) return false; }
    return lmq_mtl_enc_mv(c, g->out.type, g->out.data, g->out.rows, g->out.cols, o, out);
}

size_t lmq_mtl_attn_scratch_floats(const lmq_attn *a) { return lmq_mtl_attn_scratch_floats_n(a, 1); }

bool lmq_mtl_enc_attn(lmq_mtl_cmd *c, const lmq_attn *a, lmq_attn_cache *cache, uint32_t pos, const uint32_t rp[3], const float *x, float *out, float *scratch) {
    const uint32_t H = a->n_head, KH = a->n_head_kv, D = a->dim;
    if (sparse_needed(a, pos, 1)) {
        uint32_t *rps3 = (uint32_t *)(void *)(scratch + lmq_mtl_attn_scratch_floats(a) - 16);     /* the batched kernels read rotary positions from GPU memory */
        rps3[0] = rp[0]; rps3[1] = rp[1]; rps3[2] = rp[2];
        return lmq_mtl_enc_attn_n(c, a, cache, pos, rps3, x, out, scratch, 1);
    }
    if (!cache->gpu_pages || pos >= 2048 || pos >= cache->capacity || D > 512 || D % 2 || a->rope_dims > D) return false;
    float *qf = scratch, *kn = qf + (size_t)H * D * 2, *vn = kn + (size_t)KH * D, *qo = vn + (size_t)KH * D, *att = qo + (size_t)H * D, *rawk = att + (size_t)H * D;
    if (!lmq_mtl_enc_mv(c, a->wq.type, a->wq.data, a->wq.rows, a->wq.cols, x, qf) || !lmq_mtl_enc_mv(c, a->wk.type, a->wk.data, a->wk.rows, a->wk.cols, x, kn) ||
        !lmq_mtl_enc_mv(c, a->wv.type, a->wv.data, a->wv.rows, a->wv.cols, x, vn)) return false;
    const size_t cache_bytes = (size_t)cache->n_pages * cache->page_bytes;
    { struct { uint32_t H, KH, D, rope_dims; float base, eps; uint32_t pos, rp_t, rp_h, rp_w, sec_h, sec_w, kv_half, PG; } p =
          { H, KH, D, a->rope_dims, a->rope_base, a->eps, pos, rp[0], rp[1], rp[2], a->mrope[1], a->mrope[2], kv_mode(a, cache), cache->page_positions };
      lmq_mtl_arg b[9] = { ARG(qf, (size_t)H * D * 2), ARG(kn, (size_t)KH * D), ARG(vn, (size_t)KH * D), ARG(a->q_norm, D), ARG(a->k_norm, D), ARG(qo, (size_t)H * D), { cache->gpu_pages, cache_bytes }, { cache->gpu_pages, cache_bytes } };
      if (!lmq_mtl_enc(c, "lmq_attn_prep", &p, sizeof p, b, 8, H + KH, 1, 1, 256, 1, 1)) return false; }
    if (a->kpool) {
        if (!lmq_mtl_enc_mv(c, a->idx_k.type, a->idx_k.data, a->idx_k.rows, a->idx_k.cols, x, rawk)) return false;
        struct { uint32_t ID, KP, pos, rope_dims; float base, eps; uint32_t kv_half, rp_t; } p = { a->idx_dim, a->kpool, pos, a->rope_dims, a->rope_base, a->eps, a->kv_half ? 1u : 0u, rp[0] };
        lmq_mtl_arg b[5] = { ARG(rawk, a->idx_dim), ARG(cache->raw_ring, (size_t)a->kpool * a->idx_dim), ARG(cache->pooled, (size_t)(cache->capacity / a->kpool + 1) * a->idx_dim), { cache->slot_t, (size_t)cache->capacity * 4 }, ARG(a->idx_k_norm, a->idx_dim) };
        if (!lmq_mtl_enc(c, "lmq_attn_idx", &p, sizeof p, b, 5, 1, 1, 1, 128, 1, 1)) return false;
    }
    { struct { uint32_t H, KH, D, n, kv_half, PG; } p = { H, KH, D, pos + 1, kv_mode(a, cache), cache->page_positions };
      lmq_mtl_arg b[5] = { ARG(qo, (size_t)H * D), { cache->gpu_pages, cache_bytes }, { cache->gpu_pages, cache_bytes }, ARG(qf, (size_t)H * D * 2), ARG(att, (size_t)H * D) };
      if (!lmq_mtl_enc(c, "lmq_attn_decode", &p, sizeof p, b, 5, H, 1, 1, 256, 1, 1)) return false; }
    return lmq_mtl_enc_mv(c, a->wo.type, a->wo.data, a->wo.rows, a->wo.cols, att, out);
}

size_t lmq_mtl_moe_scratch_floats(const lmq_moe *m) {
    const size_t ff = m->ff > m->shared_ff ? m->ff : m->shared_ff;
    return (size_t)m->n_used * ff * 3 + (size_t)m->n_used * m->n_embd + 2 * ff + m->n_embd + 16;
}

bool lmq_mtl_enc_moe_router(lmq_mtl_cmd *c, const lmq_moe *m, const float *x, float *logits) {
    return lmq_mtl_enc_mv(c, m->router.type, m->router.data, m->router.rows, m->router.cols, x, logits);
}

#define MOE_LAYOUT(m, scratch) \
    const uint32_t E = (m)->n_embd, U = (m)->n_used, ff = (m)->ff, sff = (m)->shared_ff; \
    const size_t big = ff > sff ? ff : sff; \
    float *G = (scratch), *Up = G + (size_t)U * ff, *Hh = Up + (size_t)U * ff, *Y = Hh + (size_t)U * ff, *sg = Y + (size_t)U * E, *su = sg + big, *ysh = su + big, *gate = ysh + E; \
    (void)G; (void)Up; (void)Hh; (void)Y; (void)sg; (void)su; (void)ysh; (void)gate; (void)E; (void)ff; (void)sff;

bool lmq_mtl_enc_moe_part(lmq_mtl_cmd *c, const lmq_moe *m, const lmq_mtl_moe_slab *sl, const int32_t *ids, uint32_t first, uint32_t count, const float *x, float *scratch) {
    MOE_LAYOUT(m, scratch)
    if (!count) return true;
    if (!lmq_mtl_enc_mv_id(c, sl->type_gate, sl->slab, sl->slot_bytes, ff, E, ids + first, count, x, 0, G + (size_t)first * ff) ||
        !lmq_mtl_enc_mv_id(c, sl->type_up, sl->slab, sl->slot_bytes, ff, E, ids + U + first, count, x, 0, Up + (size_t)first * ff)) return false;
    { uint32_t n = count * ff; lmq_mtl_arg b[3] = { ARG(G + (size_t)first * ff, n), ARG(Up + (size_t)first * ff, n), ARG(Hh + (size_t)first * ff, n) };
      if (!lmq_mtl_enc(c, "lmq_swiglu", &n, sizeof n, b, 3, (n + 127) / 128, 1, 1, 128, 1, 1)) return false; }
    return lmq_mtl_enc_mv_id(c, sl->type_down, sl->slab, sl->slot_bytes, E, ff, ids + 2 * U + first, count, Hh + (size_t)first * ff, ff, Y + (size_t)first * E);
}

bool lmq_mtl_enc_moe_shared(lmq_mtl_cmd *c, const lmq_moe *m, const float *x, float *scratch) {
    MOE_LAYOUT(m, scratch)
    if (!m->shared_gate_in.data) return true;
    if (!lmq_mtl_enc_mv(c, m->shared_gate.type, m->shared_gate.data, m->shared_gate.rows, m->shared_gate.cols, x, sg) ||
        !lmq_mtl_enc_mv(c, m->shared_up.type, m->shared_up.data, m->shared_up.rows, m->shared_up.cols, x, su) ||
        !lmq_mtl_enc_mv(c, m->shared_gate_in.type, m->shared_gate_in.data, m->shared_gate_in.rows, m->shared_gate_in.cols, x, gate)) return false;
    { uint32_t n = sff; lmq_mtl_arg b[3] = { ARG(sg, n), ARG(su, n), ARG(sg, n) };
      if (!lmq_mtl_enc(c, "lmq_swiglu", &n, sizeof n, b, 3, (n + 127) / 128, 1, 1, 128, 1, 1)) return false; }
    return lmq_mtl_enc_mv(c, m->shared_down.type, m->shared_down.data, m->shared_down.rows, m->shared_down.cols, sg, ysh);
}

bool lmq_mtl_enc_moe_combine(lmq_mtl_cmd *c, const lmq_moe *m, const float *wts, float *streams, const float *inject, uint32_t hc, float *scratch) {
    MOE_LAYOUT(m, scratch)
    struct { uint32_t E, hc, U, has_shared; } p = { E, hc, U, (uint32_t)(m->shared_gate_in.data != NULL) };
    lmq_mtl_arg b[6] = { ARG(Y, (size_t)U * E), ARG(wts, U), ARG(ysh, E), ARG(gate, 1), ARG(streams, (size_t)E * hc), ARG(inject, hc) };
    return lmq_mtl_enc(c, "lmq_moe_combine", &p, sizeof p, b, 6, (E + 127) / 128, 1, 1, 128, 1, 1);
}

bool lmq_mtl_enc_moe_experts(lmq_mtl_cmd *c, const lmq_moe *m, const lmq_mtl_moe_slab *sl, const int32_t *ids, const float *wts, const float *x, float *streams, const float *inject, uint32_t hc, float *scratch) {
    return lmq_mtl_enc_moe_part(c, m, sl, ids, 0, m->n_used, x, scratch) && lmq_mtl_enc_moe_shared(c, m, x, scratch) && lmq_mtl_enc_moe_combine(c, m, wts, streams, inject, hc, scratch);
}

/* ================= token-batched ================= */

size_t lmq_mtl_hc_scratch_floats_n(const lmq_hc_mix_weights *w, uint32_t n) {
    const size_t hd = (size_t)w->hc * w->n_embd;
    return (size_t)n * (hd * 2 + (size_t)(w->low_rank + w->hc) + w->low_rank + w->hc) + 16;
}

bool lmq_mtl_enc_hc_mix_n(lmq_mtl_cmd *c, const lmq_hc_mix_weights *w, const float *streams, float *mixed, float *inject, float *scratch, uint32_t n) {
    const uint32_t E = w->n_embd, hc = w->hc, L = w->low_rank; const size_t hd = (size_t)E * hc;
    float *xn = scratch, *gate = xn + (size_t)n * hd, *lo = gate + (size_t)n * hd, *act = lo + (size_t)n * (L + hc), *inj = act + (size_t)n * L;
    const lmq_weight *down = w->down_inject.data ? &w->down_inject : &w->down;
    const int has_inject = w->down_inject.data != NULL;
    if (down->rows != (uint64_t)(L + (has_inject ? hc : 0)) || down->cols != hd || w->up.rows != hd || w->up.cols != L) return false;
    { struct { uint32_t E, hc; float eps; } a = { E, hc, w->eps }; lmq_mtl_arg b[3] = { ARG(streams, (size_t)n * hd), ARG(w->w_norm, hd), ARG(xn, (size_t)n * hd) };
      if (!lmq_mtl_enc(c, "lmq_hc_norm", &a, sizeof a, b, 3, hc, n, 1, 256, 1, 1)) return false; }
    /* the down projection writes rows of L (+ hc) floats per token */
    float *dst = has_inject ? lo : act;
    if (!lmq_mtl_enc_mm(c, down->type, down->data, down->rows, down->cols, xn, n, dst, false)) return false;
    { struct { uint32_t L, hc, has; } a = { L, hc, (uint32_t)has_inject }; lmq_mtl_arg b[3] = { ARG(dst, (size_t)n * (L + (has_inject ? hc : 0))), ARG(has_inject && inject ? inject : inj, (size_t)n * hc), ARG(act, (size_t)n * L) };
      const uint32_t cols = L + (has_inject ? hc : 0);
      if (!has_inject) {                       /* no inject rows: activation in place on the compact rows */
          struct { uint32_t L, hc, has; } a2 = { L, hc, 0 }; lmq_mtl_arg b2[3] = { ARG(act, (size_t)n * L), ARG(inj, hc), ARG(act, (size_t)n * L) };
          if (!lmq_mtl_enc(c, "lmq_hc_lowrank", &a2, sizeof a2, b2, 3, (L + 63) / 64, n, 1, 64, 1, 1)) return false;
      } else if (!lmq_mtl_enc(c, "lmq_hc_lowrank", &a, sizeof a, b, 3, (cols + 63) / 64, n, 1, 64, 1, 1)) return false; }
    if (!lmq_mtl_enc_mm(c, w->up.type, w->up.data, w->up.rows, w->up.cols, act, n, gate, false)) return false;
    { struct { uint32_t E, hc; } a = { E, hc }; lmq_mtl_arg b[3] = { ARG(xn, (size_t)n * hd), ARG(gate, (size_t)n * hd), ARG(mixed, (size_t)n * E) };
      if (!lmq_mtl_enc(c, "lmq_hc_out", &a, sizeof a, b, 3, (E + 127) / 128, n, 1, 128, 1, 1)) return false; }
    return true;
}

bool lmq_mtl_enc_hc_combine_n(lmq_mtl_cmd *c, float *streams, const float *block_out, const float *inject, uint32_t n_embd, uint32_t hc, uint32_t n) {
    struct { uint32_t E, hc; } a = { n_embd, hc }; lmq_mtl_arg b[3] = { ARG(streams, (size_t)n * n_embd * hc), ARG(block_out, (size_t)n * n_embd), ARG(inject, (size_t)n * hc) };
    return lmq_mtl_enc(c, "lmq_hc_combine", &a, sizeof a, b, 3, ((size_t)n_embd * hc + 127) / 128, n, 1, 128, 1, 1);
}

size_t lmq_mtl_gdn_scratch_floats_n(const lmq_gdn *g, uint32_t n) {
    const size_t C = lmq_gdn_conv_channels(g), Z = (size_t)g->heads_v * g->dim;
    return (size_t)n * (C + Z + 2 * g->heads_v + C + Z) + 16;
}

bool lmq_mtl_enc_gdn_n(lmq_mtl_cmd *c, const lmq_gdn *g, float *state, const float *x, float *out, float *scratch, uint32_t n) {
    const uint32_t Hk = g->heads_k, Hv = g->heads_v, D = g->dim, K = g->conv_kernel;
    const uint32_t C = lmq_gdn_conv_channels(g), Z = Hv * D;
    if (D != 128 || K < 2 || K > 8 || Hv % Hk) return false;
    float *qkvz = scratch, *ba = qkvz + (size_t)n * (C + Z), *conv = ba + (size_t)n * 2 * Hv, *o = conv + (size_t)n * C;
    float *hist = state, *S = state + (size_t)(K - 1) * C;
    if (!lmq_mtl_enc_mm(c, g->qkvz.type, g->qkvz.data, g->qkvz.rows, g->qkvz.cols, x, n, qkvz, false) ||
        !lmq_mtl_enc_mm(c, g->beta_alpha.type, g->beta_alpha.data, g->beta_alpha.rows, g->beta_alpha.cols, x, n, ba, false)) return false;
    { struct { uint32_t C, K, N, qstride, cstride; } a = { C, K, n, C + Z, C }; lmq_mtl_arg b[4] = { ARG(qkvz, (size_t)n * (C + Z)), ARG(hist, (size_t)(K - 1) * C), ARG(g->conv_w, (size_t)C * K), ARG(conv, (size_t)n * C) };
      if (!lmq_mtl_enc(c, "lmq_gdn_conv_n", &a, sizeof a, b, 4, (C + 127) / 128, 1, 1, 128, 1, 1)) return false; }
    { struct { uint32_t D; float eps; uint32_t C; } a = { D, g->eps, C }; lmq_mtl_arg b[1] = { ARG(conv, (size_t)n * C) };
      if (!lmq_mtl_enc(c, "lmq_gdn_l2", &a, sizeof a, b, 1, 2 * Hk, n, 1, 128, 1, 1)) return false; }
    { struct { uint32_t Hk, Hv; float scale; uint32_t N, cstride, bastride, ostride; } a = { Hk, Hv, 1.0f / sqrtf((float)D), n, C, 2 * Hv, Z };
      lmq_mtl_arg b[6] = { ARG(conv, (size_t)n * C), ARG(ba, (size_t)n * 2 * Hv), ARG(g->dt_bias, Hv), ARG(g->a, Hv), ARG(S, (size_t)Hv * D * D), ARG(o, (size_t)n * Z) };
      if (!lmq_mtl_enc(c, "lmq_gdn_delta_n", &a, sizeof a, b, 6, Hv, 1, 1, 256, 1, 1)) return false; }
    { struct { uint32_t D; float eps; uint32_t zoff, Z, zstride; } a = { D, g->eps, 0, Z, C + Z }; lmq_mtl_arg b[3] = { ARG(o, (size_t)n * Z), ARG(qkvz + C, (size_t)n * (C + Z) - C), ARG(g->norm, D) };
      if (!lmq_mtl_enc(c, "lmq_gdn_gnorm", &a, sizeof a, b, 3, Hv, n, 1, 128, 1, 1)) return false; }
    return lmq_mtl_enc_mm(c, g->out.type, g->out.data, g->out.rows, g->out.cols, o, n, out, false);
}

/* per token: q+gate, key, value, query, attention output, raw indexer key, then the sparse path's indexer queries and selected positions; one count per token */
static size_t sel_stride(const lmq_attn *a) { return a->kpool ? (size_t)a->top_pools * a->kpool + a->kpool : 0; }
size_t lmq_mtl_attn_scratch_floats_n(const lmq_attn *a, uint32_t n) {
    return (size_t)n * ((size_t)a->n_head * a->dim * 2 + 2 * (size_t)a->n_head_kv * a->dim + (size_t)a->n_head * a->dim * 2 + a->idx_dim + (size_t)a->idx_heads * a->idx_dim + sel_stride(a) + 1) + 16;
}

/* does this block of tokens need the sparse (selected positions) attention, and can the GPU run it? */
static bool sparse_needed(const lmq_attn *a, uint32_t pos0, uint32_t n) { return a->kpool && ((pos0 + n) > 2048 || (pos0 + n) / a->kpool > a->top_pools); }
bool lmq_mtl_attn_gpu_ok(const lmq_attn *a, const lmq_attn_cache *cache, uint32_t pos0, uint32_t n) {
    const uint32_t D = a->dim;
    if (!cache->gpu_pages || pos0 + n > cache->capacity || D > 512 || D % 2 || a->rope_dims > D) return false;
    if (!sparse_needed(a, pos0, n)) return pos0 + n <= 2048;
    return cache->idx_scores && a->idx_dim <= 512 && a->idx_dim % 2 == 0 && a->rope_dims <= a->idx_dim && sel_stride(a) <= 2560;
}

bool lmq_mtl_enc_attn_n(lmq_mtl_cmd *c, const lmq_attn *a, lmq_attn_cache *cache, uint32_t pos0, const uint32_t *rps, const float *x, float *out, float *scratch, uint32_t n) {
    const uint32_t H = a->n_head, KH = a->n_head_kv, D = a->dim;
    if (!lmq_mtl_attn_gpu_ok(a, cache, pos0, n)) return false;
    const bool sparse = sparse_needed(a, pos0, n);
    float *qf = scratch, *kn = qf + (size_t)n * H * D * 2, *vn = kn + (size_t)n * KH * D, *qo = vn + (size_t)n * KH * D, *att = qo + (size_t)n * H * D, *rawk = att + (size_t)n * H * D;
    if (!lmq_mtl_enc_mm(c, a->wq.type, a->wq.data, a->wq.rows, a->wq.cols, x, n, qf, false) || !lmq_mtl_enc_mm(c, a->wk.type, a->wk.data, a->wk.rows, a->wk.cols, x, n, kn, false) ||
        !lmq_mtl_enc_mm(c, a->wv.type, a->wv.data, a->wv.rows, a->wv.cols, x, n, vn, false)) return false;
    const size_t cache_bytes = (size_t)cache->n_pages * cache->page_bytes;
    { struct { uint32_t H, KH, D, rope_dims; float base, eps; uint32_t pos0, sec_h, sec_w, kv_half, PG, qfstride, knstride, qostride; } p =
          { H, KH, D, a->rope_dims, a->rope_base, a->eps, pos0, a->mrope[1], a->mrope[2], kv_mode(a, cache), cache->page_positions, H * D * 2, KH * D, H * D };
      lmq_mtl_arg b[10] = { ARG(qf, (size_t)n * H * D * 2), ARG(kn, (size_t)n * KH * D), ARG(vn, (size_t)n * KH * D), ARG(a->q_norm, D), ARG(a->k_norm, D), ARG(qo, (size_t)n * H * D), { cache->gpu_pages, cache_bytes }, { cache->gpu_pages, cache_bytes }, { rps, (size_t)n * 12 } };
      if (!lmq_mtl_enc(c, "lmq_attn_prep_n", &p, sizeof p, b, 9, H + KH, n, 1, 256, 1, 1)) return false; }
    if (a->kpool) {
        if (!lmq_mtl_enc_mm(c, a->idx_k.type, a->idx_k.data, a->idx_k.rows, a->idx_k.cols, x, n, rawk, false)) return false;
        struct { uint32_t ID, KP, pos0, N, rope_dims; float base, eps; uint32_t kv_half, rawstride; } p = { a->idx_dim, a->kpool, pos0, n, a->rope_dims, a->rope_base, a->eps, a->kv_half ? 1u : 0u, a->idx_dim };
        lmq_mtl_arg b[6] = { ARG(rawk, (size_t)n * a->idx_dim), ARG(cache->raw_ring, (size_t)a->kpool * a->idx_dim), ARG(cache->pooled, (size_t)(cache->capacity / a->kpool + 1) * a->idx_dim), { cache->slot_t, (size_t)cache->capacity * 4 }, ARG(a->idx_k_norm, a->idx_dim), { rps, (size_t)n * 12 } };
        if (!lmq_mtl_enc(c, "lmq_attn_idx_n", &p, sizeof p, b, 6, 1, 1, 1, 128, 1, 1)) return false;
    }
    if (sparse) {
        const uint32_t IH = a->idx_heads, ID = a->idx_dim, KP = a->kpool, SS = (uint32_t)sel_stride(a), nvcap = cache->capacity / KP + 1;
        float *iq = rawk + (size_t)n * ID; uint32_t *sel = (uint32_t *)(void *)(iq + (size_t)n * IH * ID), *nsel = sel + (size_t)n * SS;
        if (!lmq_mtl_enc_mm(c, a->idx_q.type, a->idx_q.data, a->idx_q.rows, a->idx_q.cols, x, n, iq, false)) return false;
        { struct { uint32_t ID, rope_dims; float base, eps; uint32_t stride; } p = { ID, a->rope_dims, a->rope_base, a->eps, IH * ID };
          lmq_mtl_arg b[3] = { ARG(iq, (size_t)n * IH * ID), ARG(a->idx_q_norm, ID), { rps, (size_t)n * 12 } };
          if (!lmq_mtl_enc(c, "lmq_attn_idxq_n", &p, sizeof p, b, 3, IH, n, 1, 128, 1, 1)) return false; }
        for (uint32_t t0 = 0; t0 < n; t0 += LMQ_IDX_SCORE_TOKENS) {
            const uint32_t nt = n - t0 < LMQ_IDX_SCORE_TOKENS ? n - t0 : LMQ_IDX_SCORE_TOKENS, nv = (pos0 + t0 + nt) / KP;
            { struct { uint32_t ID, IH, KP, pos0, t0, nvmax; float w; uint32_t stride; } p = { ID, IH, KP, pos0, t0, nvcap, 1.0f / sqrtf((float)ID), IH * ID };
              lmq_mtl_arg b[3] = { ARG(iq, (size_t)n * IH * ID), ARG(cache->pooled, (size_t)nvcap * ID), { cache->idx_scores, (size_t)LMQ_IDX_SCORE_TOKENS * nvcap * 4 } };
              if (!lmq_mtl_enc(c, "lmq_idx_scores", &p, sizeof p, b, 3, nv ? (nv + 127) / 128 : 1, nt, 1, 128, 1, 1)) return false; }
            { struct { uint32_t KP, top, pos0, t0, nvmax, selstride; } p = { KP, a->top_pools, pos0, t0, nvcap, SS };
              lmq_mtl_arg b[3] = { { cache->idx_scores, (size_t)LMQ_IDX_SCORE_TOKENS * nvcap * 4 }, { sel, (size_t)n * SS * 4 }, { nsel, (size_t)n * 4 } };
              if (!lmq_mtl_enc(c, "lmq_idx_topk", &p, sizeof p, b, 3, nt, 1, 1, 1024, 1, 1)) return false; }
        }
        struct { uint32_t H, KH, D, kv_half, PG, qostride, qfstride, ostride, selstride; } p = { H, KH, D, kv_mode(a, cache), cache->page_positions, H * D, H * D * 2, H * D, SS };
        lmq_mtl_arg b[7] = { ARG(qo, (size_t)n * H * D), { cache->gpu_pages, cache_bytes }, { cache->gpu_pages, cache_bytes }, ARG(qf, (size_t)n * H * D * 2), ARG(att, (size_t)n * H * D), { sel, (size_t)n * SS * 4 }, { nsel, (size_t)n * 4 } };
        if (tiled_ok(a, cache, n)) { if (!lmq_mtl_enc(c, "lmq_attn_decode_sparse_q8", &p, sizeof p, b, 7, KH, n, 1, 256, 1, 1)) return false; }
        else if (!lmq_mtl_enc(c, "lmq_attn_decode_sparse", &p, sizeof p, b, 7, H, n, 1, 256, 1, 1)) return false;
    } else
    { struct { uint32_t H, KH, D, pos0, kv_half, PG, qostride, qfstride, ostride; } p = { H, KH, D, pos0, kv_mode(a, cache), cache->page_positions, H * D, H * D * 2, H * D };
      lmq_mtl_arg b[5] = { ARG(qo, (size_t)n * H * D), { cache->gpu_pages, cache_bytes }, { cache->gpu_pages, cache_bytes }, ARG(qf, (size_t)n * H * D * 2), ARG(att, (size_t)n * H * D) };
      if (tiled_ok(a, cache, n)) { if (!lmq_mtl_enc(c, "lmq_attn_decode_n_q8", &p, sizeof p, b, 5, KH, n, 1, 256, 1, 1)) return false; }
      else if (!lmq_mtl_enc(c, "lmq_attn_decode_n", &p, sizeof p, b, 5, H, n, 1, 256, 1, 1)) return false; }
    return lmq_mtl_enc_mm(c, a->wo.type, a->wo.data, a->wo.rows, a->wo.cols, att, n, out, false);
}

size_t lmq_mtl_moe_scratch_floats_n(const lmq_moe *m, uint32_t n) {
    const size_t ff = m->ff > m->shared_ff ? m->ff : m->shared_ff;
    return (size_t)n * ((size_t)m->n_embd /*xe*/ + 3 * ff /*G,U,H*/ + m->n_embd /*Ye*/ + (size_t)m->n_used * m->n_embd /*Y*/ + 2 * ff /*shared g,u*/ + m->n_embd /*ysh*/ + 1) + 16;
}

bool lmq_mtl_enc_moe_router_n(lmq_mtl_cmd *c, const lmq_moe *m, const float *x, float *logits, uint32_t n) {
    return lmq_mtl_enc_mm(c, m->router.type, m->router.data, m->router.rows, m->router.cols, x, n, logits, true);   /* routing is a near-tie sensitive top-k: float32 tiles */
}

#define MOEN_LAYOUT(m, scratch, n) \
    const uint32_t E = (m)->n_embd, U = (m)->n_used, ff = (m)->ff, sff = (m)->shared_ff; \
    const size_t big = ff > sff ? ff : sff; \
    float *XE = (scratch), *G = XE + (size_t)(n) * E, *Un = G + (size_t)(n) * big, *Hn = Un + (size_t)(n) * big, *YE = Hn + (size_t)(n) * big, *Y = YE + (size_t)(n) * E, \
          *SG = Y + (size_t)(n) * U * E, *SU = SG + (size_t)(n) * big, *YS = SU + (size_t)(n) * big, *GATE = YS + (size_t)(n) * E; \
    (void)XE; (void)G; (void)Un; (void)Hn; (void)YE; (void)Y; (void)SG; (void)SU; (void)YS; (void)GATE; (void)E; (void)U; (void)ff; (void)sff;

bool lmq_mtl_enc_moe_expert_n(lmq_mtl_cmd *c, const lmq_moe *m, const lmq_mtl_moe_slab *sl, uint32_t slot_gate, uint32_t slot_up, uint32_t slot_down,
                              const float *x, const uint32_t *tok, const uint32_t *dst, uint32_t count, float *scratch, uint32_t n) {
    MOEN_LAYOUT(m, scratch, n)
    if (!count) return true;
    const uint8_t *base = (const uint8_t *)sl->slab;
    { struct { uint32_t E, n; } a = { E, count }; lmq_mtl_arg b[3] = { ARG(x, (size_t)n * E), { tok, (size_t)count * 4 }, ARG(XE, (size_t)count * E) };
      if (!lmq_mtl_enc(c, "lmq_gather_rows", &a, sizeof a, b, 3, (E + 127) / 128, count, 1, 128, 1, 1)) return false; }
    if (!lmq_mtl_enc_mm(c, sl->type_gate, base + (size_t)slot_gate * sl->slot_bytes, ff, E, XE, count, G, false) ||
        !lmq_mtl_enc_mm(c, sl->type_up, base + (size_t)slot_up * sl->slot_bytes, ff, E, XE, count, Un, false)) return false;
    { uint32_t cnt = count * ff; lmq_mtl_arg b[3] = { ARG(G, cnt), ARG(Un, cnt), ARG(Hn, cnt) };
      if (!lmq_mtl_enc(c, "lmq_swiglu", &cnt, sizeof cnt, b, 3, (cnt + 127) / 128, 1, 1, 128, 1, 1)) return false; }
    if (!lmq_mtl_enc_mm(c, sl->type_down, base + (size_t)slot_down * sl->slot_bytes, E, ff, Hn, count, YE, false)) return false;
    { struct { uint32_t E, n; } a = { E, count }; lmq_mtl_arg b[3] = { ARG(YE, (size_t)count * E), { dst, (size_t)count * 4 }, ARG(Y, (size_t)n * U * E) };
      return lmq_mtl_enc(c, "lmq_scatter_rows", &a, sizeof a, b, 3, (E + 127) / 128, count, 1, 128, 1, 1); }
}

bool lmq_mtl_enc_moe_shared_n(lmq_mtl_cmd *c, const lmq_moe *m, const float *x, float *scratch, uint32_t n) {
    MOEN_LAYOUT(m, scratch, n)
    if (!m->shared_gate_in.data) return true;
    if (!lmq_mtl_enc_mm(c, m->shared_gate.type, m->shared_gate.data, m->shared_gate.rows, m->shared_gate.cols, x, n, SG, false) ||
        !lmq_mtl_enc_mm(c, m->shared_up.type, m->shared_up.data, m->shared_up.rows, m->shared_up.cols, x, n, SU, false) ||
        !lmq_mtl_enc_mm(c, m->shared_gate_in.type, m->shared_gate_in.data, m->shared_gate_in.rows, m->shared_gate_in.cols, x, n, GATE, true)) return false;
    { uint32_t cnt = n * sff; lmq_mtl_arg b[3] = { ARG(SG, cnt), ARG(SU, cnt), ARG(SG, cnt) };
      if (!lmq_mtl_enc(c, "lmq_swiglu", &cnt, sizeof cnt, b, 3, (cnt + 127) / 128, 1, 1, 128, 1, 1)) return false; }
    return lmq_mtl_enc_mm(c, m->shared_down.type, m->shared_down.data, m->shared_down.rows, m->shared_down.cols, SG, n, YS, false);
}

bool lmq_mtl_enc_moe_combine_n(lmq_mtl_cmd *c, const lmq_moe *m, const float *wts, float *streams, const float *inject, uint32_t hc, float *scratch, uint32_t n) {
    MOEN_LAYOUT(m, scratch, n)
    struct { uint32_t E, hc, U, has_shared; } p = { E, hc, U, (uint32_t)(m->shared_gate_in.data != NULL) };
    lmq_mtl_arg b[6] = { ARG(Y, (size_t)n * U * E), ARG(wts, (size_t)n * U), ARG(YS, (size_t)n * E), ARG(GATE, n), ARG(streams, (size_t)n * E * hc), ARG(inject, (size_t)n * hc) };
    return lmq_mtl_enc(c, "lmq_moe_combine_n", &p, sizeof p, b, 6, (E + 127) / 128, n, 1, 128, 1, 1);
}
