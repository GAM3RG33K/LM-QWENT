#include "mtl_ops.h"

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
    { struct { uint32_t L, hc, has; } a = { L, hc, (uint32_t)has_inject }; lmq_mtl_arg b[2] = { ARG(lo, L + hc), ARG(has_inject && inject ? inject : inj, hc) };
      const uint32_t n = L + (has_inject ? hc : 0);
      if (!lmq_mtl_enc(c, "lmq_hc_lowrank", &a, sizeof a, b, 2, (n + 63) / 64, 1, 1, 64, 1, 1)) return false; }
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
    { struct { uint32_t D; float eps; } a = { D, g->eps }; lmq_mtl_arg b[1] = { ARG(conv, (size_t)2 * Hk * D) };
      if (!lmq_mtl_enc(c, "lmq_gdn_l2", &a, sizeof a, b, 1, 2 * Hk, 1, 1, 128, 1, 1)) return false; }
    { struct { uint32_t Hk, Hv; float scale; } a = { Hk, Hv, 1.0f / sqrtf((float)D) };
      lmq_mtl_arg b[6] = { ARG(conv, C), ARG(ba, 2 * Hv), ARG(g->dt_bias, Hv), ARG(g->a, Hv), ARG(S, (size_t)Hv * D * D), ARG(o, Z) };
      if (!lmq_mtl_enc(c, "lmq_gdn_delta", &a, sizeof a, b, 6, Hv, 1, 1, 128, 1, 1)) return false; }
    { struct { uint32_t D; float eps; uint32_t zoff; } a = { D, g->eps, 0 }; lmq_mtl_arg b[3] = { ARG(o, Z), ARG(qkvz + C, Z), ARG(g->norm, D) };
      if (!lmq_mtl_enc(c, "lmq_gdn_gnorm", &a, sizeof a, b, 3, Hv, 1, 1, 128, 1, 1)) return false; }
    return lmq_mtl_enc_mv(c, g->out.type, g->out.data, g->out.rows, g->out.cols, o, out);
}

size_t lmq_mtl_attn_scratch_floats(const lmq_attn *a) {
    return (size_t)a->n_head * a->dim * 2 + 2 * (size_t)a->n_head_kv * a->dim + (size_t)a->n_head * a->dim * 2 + a->idx_dim + 16;
}

bool lmq_mtl_enc_attn(lmq_mtl_cmd *c, const lmq_attn *a, lmq_attn_cache *cache, uint32_t pos, const uint32_t rp[3], const float *x, float *out, float *scratch) {
    const uint32_t H = a->n_head, KH = a->n_head_kv, D = a->dim;
    if (!cache->gpu_pages || pos >= 2048 || pos >= cache->capacity || D > 512 || D % 2 || a->rope_dims > D) return false;
    float *qf = scratch, *kn = qf + (size_t)H * D * 2, *vn = kn + (size_t)KH * D, *qo = vn + (size_t)KH * D, *att = qo + (size_t)H * D, *rawk = att + (size_t)H * D;
    if (!lmq_mtl_enc_mv(c, a->wq.type, a->wq.data, a->wq.rows, a->wq.cols, x, qf) || !lmq_mtl_enc_mv(c, a->wk.type, a->wk.data, a->wk.rows, a->wk.cols, x, kn) ||
        !lmq_mtl_enc_mv(c, a->wv.type, a->wv.data, a->wv.rows, a->wv.cols, x, vn)) return false;
    const size_t cache_bytes = (size_t)cache->n_pages * cache->page_bytes;
    { struct { uint32_t H, KH, D, rope_dims; float base, eps; uint32_t pos, rp_t, rp_h, rp_w, sec_h, sec_w, kv_half, PG; } p =
          { H, KH, D, a->rope_dims, a->rope_base, a->eps, pos, rp[0], rp[1], rp[2], a->mrope[1], a->mrope[2], a->kv_half ? 1u : 0u, cache->page_positions };
      lmq_mtl_arg b[9] = { ARG(qf, (size_t)H * D * 2), ARG(kn, (size_t)KH * D), ARG(vn, (size_t)KH * D), ARG(a->q_norm, D), ARG(a->k_norm, D), ARG(qo, (size_t)H * D), { cache->gpu_pages, cache_bytes }, { cache->gpu_pages, cache_bytes } };
      if (!lmq_mtl_enc(c, "lmq_attn_prep", &p, sizeof p, b, 8, H + KH, 1, 1, 256, 1, 1)) return false; }
    if (a->kpool) {
        if (!lmq_mtl_enc_mv(c, a->idx_k.type, a->idx_k.data, a->idx_k.rows, a->idx_k.cols, x, rawk)) return false;
        struct { uint32_t ID, KP, pos, rope_dims; float base, eps; uint32_t kv_half, rp_t; } p = { a->idx_dim, a->kpool, pos, a->rope_dims, a->rope_base, a->eps, a->kv_half ? 1u : 0u, rp[0] };
        lmq_mtl_arg b[5] = { ARG(rawk, a->idx_dim), ARG(cache->raw_ring, (size_t)a->kpool * a->idx_dim), ARG(cache->pooled, (size_t)(cache->capacity / a->kpool + 1) * a->idx_dim), { cache->slot_t, (size_t)cache->capacity * 4 }, ARG(a->idx_k_norm, a->idx_dim) };
        if (!lmq_mtl_enc(c, "lmq_attn_idx", &p, sizeof p, b, 5, 1, 1, 1, 128, 1, 1)) return false;
    }
    { struct { uint32_t H, KH, D, n, kv_half, PG; } p = { H, KH, D, pos + 1, a->kv_half ? 1u : 0u, cache->page_positions };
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
