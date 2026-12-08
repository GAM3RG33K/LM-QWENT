#include "attn.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

static void rms_norm_inplace(float *v, uint32_t n, const float *w, float eps) {
    double ss = 0; for (uint32_t i = 0; i < n; i++) ss += (double)v[i] * v[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + eps);
    for (uint32_t i = 0; i < n; i++) v[i] = v[i] * inv * w[i];
}

/* NeoX-style rotation of the first rope_dims channels: pair i with i + rope_dims/2. */
static void rope(float *v, uint32_t rope_dims, uint32_t pos, float base) {
    const uint32_t half = rope_dims / 2;
    const float scale = powf(base, -2.0f / (float)rope_dims);
    float theta = (float)pos;
    for (uint32_t i = 0; i < half; i++) {
        float c = cosf(theta), s = sinf(theta);
        float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
        theta *= scale;
    }
}

bool lmq_attn_forward(const lmq_attn *a, float *kcache, float *vcache, uint32_t pos, const float *x, float *out) {
    const uint32_t H = a->n_head, KH = a->n_head_kv, D = a->dim, E = a->n_embd;
    if (!H || !KH || H % KH || !D || a->rope_dims > D || a->rope_dims % 2 || pos >= a->window) return false;
    if (a->wq.rows != (uint64_t)H * D * 2 || a->wk.rows != (uint64_t)KH * D || a->wv.rows != (uint64_t)KH * D || a->wo.rows != E || a->wo.cols != (uint64_t)H * D) return false;
    const size_t row = lmq_attn_row_floats(a);
    float *qf = malloc((size_t)H * D * 2 * 4), *gate = malloc((size_t)H * D * 4), *q = malloc((size_t)H * D * 4), *att = malloc((size_t)H * D * 4);
    float *kn = malloc(row * 4), *vn = malloc(row * 4), *p = malloc((size_t)(pos + 1) * 4);
    bool ok = qf && gate && q && att && kn && vn && p;
    if (ok) ok = lmq_matvec(&a->wq, x, qf) && lmq_matvec(&a->wk, x, kn) && lmq_matvec(&a->wv, x, vn);
    if (ok) {
        for (uint32_t h = 0; h < H; h++) {
            memcpy(q + (size_t)h * D, qf + (size_t)h * D * 2, D * 4);
            memcpy(gate + (size_t)h * D, qf + (size_t)h * D * 2 + D, D * 4);
            rms_norm_inplace(q + (size_t)h * D, D, a->q_norm, a->eps);
            rope(q + (size_t)h * D, a->rope_dims, pos, a->rope_base);
        }
        for (uint32_t h = 0; h < KH; h++) {
            rms_norm_inplace(kn + (size_t)h * D, D, a->k_norm, a->eps);
            rope(kn + (size_t)h * D, a->rope_dims, pos, a->rope_base);
        }
        memcpy(kcache + (size_t)pos * row, kn, row * 4);
        memcpy(vcache + (size_t)pos * row, vn, row * 4);
        const float scale = 1.0f / sqrtf((float)D);
        const uint32_t group = H / KH;
        for (uint32_t h = 0; h < H; h++) {
            const float *qh = q + (size_t)h * D;
            const size_t koff = (size_t)(h / group) * D;
            float mx = -INFINITY;
            for (uint32_t t = 0; t <= pos; t++) {
                const float *k = kcache + (size_t)t * row + koff;
                double s = 0; for (uint32_t i = 0; i < D; i++) s += (double)qh[i] * k[i];
                p[t] = (float)s * scale;
                if (p[t] > mx) mx = p[t];
            }
            double z = 0;
            for (uint32_t t = 0; t <= pos; t++) { p[t] = expf(p[t] - mx); z += p[t]; }
            float *oh = att + (size_t)h * D;
            for (uint32_t i = 0; i < D; i++) oh[i] = 0;
            for (uint32_t t = 0; t <= pos; t++) {
                float w = (float)(p[t] / z);
                const float *v = vcache + (size_t)t * row + koff;
                for (uint32_t i = 0; i < D; i++) oh[i] += w * v[i];
            }
            for (uint32_t i = 0; i < D; i++) oh[i] *= sigmoidf(gate[(size_t)h * D + i]);
        }
        ok = lmq_matvec(&a->wo, att, out);
    }
    free(qf); free(gate); free(q); free(att); free(kn); free(vn); free(p);
    return ok;
}
