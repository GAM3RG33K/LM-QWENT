#include "debug.h"
#include "gdn.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static float siluf(float x) { return x / (1.0f + expf(-x)); }
static float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

size_t lmq_gdn_state_floats(const lmq_gdn *g) {
    return (size_t)(g->conv_kernel - 1) * lmq_gdn_conv_channels(g) + (size_t)g->heads_v * g->dim * g->dim;
}

bool lmq_gdn_forward(const lmq_gdn *g, float *state, const float *x, float *out) {
    const uint32_t Hk = g->heads_k, Hv = g->heads_v, D = g->dim, K = g->conv_kernel;
    const uint32_t C = lmq_gdn_conv_channels(g), Z = Hv * D;
    if (!Hk || !Hv || !D || K < 2 || Hv % Hk) return false;
    if (g->qkvz.rows != (uint64_t)C + Z || g->qkvz.cols != g->n_embd || g->beta_alpha.rows != 2ull * Hv ||
        g->out.rows != g->n_embd || g->out.cols != Z) return false;
    float *hist = state, *S = state + (size_t)(K - 1) * C;
    float *qkvz = malloc(((size_t)C + Z) * 4), *ba = malloc(2 * Hv * 4), *conv = malloc((size_t)C * 4);
    float *o = malloc((size_t)Z * 4), *delta = malloc(D * 4);
    bool ok = qkvz && ba && conv && o && delta;
    if (ok) ok = lmq_matvec(&g->qkvz, x, qkvz) && lmq_matvec(&g->beta_alpha, x, ba);
    if (ok) {
        LMQ_DBG("linear_attn_qkvz", qkvz, (size_t)C + Z);
        /* causal depthwise conv: window = K-1 history values then the new value, tap K-1 is the new one */
        for (uint32_t c = 0; c < C; c++) {
            float acc = 0;
            for (uint32_t k = 0; k < K; k++) {
                float v = k == K - 1 ? qkvz[c] : hist[(size_t)k * C + c];
                acc += v * g->conv_w[(size_t)c * K + k];
            }
            conv[c] = siluf(acc);
        }
        LMQ_DBG("conv_output_silu", conv, C);
        memmove(hist, hist + C, (size_t)(K - 2) * C * sizeof *hist);
        memcpy(hist + (size_t)(K - 2) * C, qkvz, (size_t)C * sizeof *hist);
        /* q and k are L2-normalized per head (divide by sqrt(sum of squares + eps)) */
        for (uint32_t h = 0; h < 2 * Hk; h++) {
            float *v = conv + (size_t)h * D;
            double ss = 0; for (uint32_t i = 0; i < D; i++) ss += (double)v[i] * v[i];
            float inv = 1.0f / sqrtf((float)ss + g->eps);
            for (uint32_t i = 0; i < D; i++) v[i] *= inv;
        }
        LMQ_DBG("q_conv_predelta", conv, (size_t)Hk * D); LMQ_DBG("k_conv_predelta", conv + (size_t)Hk * D, (size_t)Hk * D);
        const float *q = conv, *k = conv + (size_t)Hk * D, *v = conv + (size_t)2 * Hk * D;
        const float scale = 1.0f / sqrtf((float)D);
        for (uint32_t h = 0; h < Hv; h++) {
            float beta = sigmoidf(ba[h]);
            float gate = softplusf(ba[Hv + h] + g->dt_bias[h]) * g->a[h];
            const float *qh = q + (size_t)(h % Hk) * D, *kh = k + (size_t)(h % Hk) * D, *vh = v + (size_t)h * D;
            float *M = S + (size_t)h * D * D; /* M[j*D + i] = S[i][j] (transposed, as the reference) */
            float eg = expf(gate);
            for (size_t i = 0; i < (size_t)D * D; i++) M[i] *= eg;
            for (uint32_t j = 0; j < D; j++) {
                double sum = 0; for (uint32_t i = 0; i < D; i++) sum += (double)M[(size_t)j * D + i] * kh[i];
                delta[j] = (vh[j] - (float)sum) * beta;
            }
            for (uint32_t j = 0; j < D; j++) for (uint32_t i = 0; i < D; i++) M[(size_t)j * D + i] += delta[j] * kh[i];
            for (uint32_t j = 0; j < D; j++) {
                double sum = 0; for (uint32_t i = 0; i < D; i++) sum += (double)M[(size_t)j * D + i] * qh[i];
                o[(size_t)h * D + j] = (float)sum * scale;
            }
        }
        LMQ_DBG("attn_output", o, Z);
        /* gated RMS norm with the sigmoid of z, per head */
        const float *z = qkvz + C;
        for (uint32_t h = 0; h < Hv; h++) {
            float *oh = o + (size_t)h * D;
            double ss = 0; for (uint32_t i = 0; i < D; i++) ss += (double)oh[i] * oh[i];
            float inv = 1.0f / sqrtf((float)(ss / D) + g->eps);
            for (uint32_t i = 0; i < D; i++) oh[i] = oh[i] * inv * g->norm[i] * sigmoidf(z[(size_t)h * D + i]);
        }
        LMQ_DBG("final_output", o, Z);
        ok = lmq_matvec(&g->out, o, out);
        if (ok) LMQ_DBG("linear_attn_out", out, g->n_embd);
    }
    free(qkvz); free(ba); free(conv); free(o); free(delta);
    return ok;
}
