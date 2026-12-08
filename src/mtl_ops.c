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
