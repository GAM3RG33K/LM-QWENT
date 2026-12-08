#include "debug.h"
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

size_t lmq_attn_cache_bytes(const lmq_attn *a, uint32_t capacity) {
    size_t row = (size_t)a->n_head_kv * a->dim;
    size_t n = 2 * row * capacity;
    if (a->kpool) n += (size_t)capacity * a->idx_dim + (size_t)(capacity / a->kpool + 1) * a->idx_dim;
    return n * sizeof(float);
}

bool lmq_attn_cache_init(const lmq_attn *a, lmq_attn_cache *c, uint32_t capacity) {
    memset(c, 0, sizeof *c);
    size_t row = (size_t)a->n_head_kv * a->dim;
    c->capacity = capacity;
    c->k = calloc((size_t)capacity * row, sizeof(float)); c->v = calloc((size_t)capacity * row, sizeof(float));
    if (a->kpool) {
        c->idx_raw = calloc((size_t)capacity * a->idx_dim, sizeof(float));
        c->pooled = calloc((size_t)(capacity / a->kpool + 1) * a->idx_dim, sizeof(float));
    }
    if (!c->k || !c->v || (a->kpool && (!c->idx_raw || !c->pooled))) { lmq_attn_cache_free(c); return false; }
    return true;
}

void lmq_attn_cache_free(lmq_attn_cache *c) {
    free(c->k); free(c->v); free(c->idx_raw); free(c->pooled);
    memset(c, 0, sizeof *c);
}

typedef struct { float score; uint32_t pool; } scored;
/* best first; equal scores prefer the lower block index so selection is deterministic */
static int cmp_scored(const void *x, const void *y) {
    const scored *a = x, *b = y;
    if (a->score != b->score) return a->score > b->score ? -1 : 1;
    return a->pool < b->pool ? -1 : a->pool > b->pool;
}

bool lmq_attn_forward(const lmq_attn *a, lmq_attn_cache *cache, uint32_t pos, const float *x, float *out) {
    const uint32_t H = a->n_head, KH = a->n_head_kv, D = a->dim, E = a->n_embd;
    if (!H || !KH || H % KH || !D || a->rope_dims > D || a->rope_dims % 2 || pos >= cache->capacity) return false;
    if (a->wq.rows != (uint64_t)H * D * 2 || a->wk.rows != (uint64_t)KH * D || a->wv.rows != (uint64_t)KH * D || a->wo.rows != E || a->wo.cols != (uint64_t)H * D) return false;
    const uint32_t KP = a->kpool, ID = a->idx_dim, IH = a->idx_heads;
    if (KP) {
        if (!a->top_pools || !ID || !IH || a->rope_dims > ID || a->idx_q.rows != (uint64_t)IH * ID || a->idx_k.rows != ID || !cache->idx_raw || !cache->pooled) return false;
    }
    const size_t row = (size_t)KH * D;
    float *qf = malloc((size_t)H * D * 2 * 4), *gate = malloc((size_t)H * D * 4), *q = malloc((size_t)H * D * 4), *att = malloc((size_t)H * D * 4);
    float *kn = malloc(row * 4), *vn = malloc(row * 4), *p = malloc((size_t)(pos + 1) * 4);
    uint32_t *sel = malloc((size_t)(pos + 1) * sizeof *sel);   /* positions attended to */
    bool ok = qf && gate && q && att && kn && vn && p && sel;
    uint32_t n_sel = 0;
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
        LMQ_DBG("Qcur", q, (size_t)H * D); LMQ_DBG("Kcur", kn, row); LMQ_DBG("Vcur", vn, row);
        if (a->kv_half) for (size_t i = 0; i < row; i++) { kn[i] = (float)(_Float16)kn[i]; vn[i] = (float)(_Float16)vn[i]; }
        memcpy(cache->k + (size_t)pos * row, kn, row * 4);
        memcpy(cache->v + (size_t)pos * row, vn, row * 4);
    }
    /* ---- which positions does this token attend to ---- */
    if (ok && !KP) { for (uint32_t t = 0; t <= pos; t++) sel[n_sel++] = t; }
    if (ok && KP) {
        float *rawk = cache->idx_raw + (size_t)pos * ID;
        ok = lmq_matvec(&a->idx_k, x, rawk);
        if (ok && a->kv_half) for (uint32_t i = 0; i < ID; i++) rawk[i] = (float)(_Float16)rawk[i];
        if (ok && (pos + 1) % KP == 0) {              /* block complete: pool, norm, rotate at its first position */
            uint32_t j = pos / KP;
            float *pk = cache->pooled + (size_t)j * ID;
            for (uint32_t i = 0; i < ID; i++) { double s = 0; for (uint32_t m = 0; m < KP; m++) s += cache->idx_raw[((size_t)j * KP + m) * ID + i]; pk[i] = (float)(s / KP); }
            rms_norm_inplace(pk, ID, a->idx_k_norm, a->eps);
            rope(pk, a->rope_dims, j * KP, a->rope_base);
            if (a->kv_half) for (uint32_t i = 0; i < ID; i++) pk[i] = (float)(_Float16)pk[i];
        }
        const uint32_t nv = (pos + 1) / KP;           /* visible blocks: those ending at or before pos */
        if (ok && nv <= a->top_pools) {
            for (uint32_t t = 0; t <= pos; t++) sel[n_sel++] = t;
        } else if (ok) {
            float *iq = malloc((size_t)IH * ID * 4); scored *sc = malloc((size_t)nv * sizeof *sc);
            ok = iq && sc && lmq_matvec(&a->idx_q, x, iq);
            if (ok) {
                for (uint32_t h = 0; h < IH; h++) { rms_norm_inplace(iq + (size_t)h * ID, ID, a->idx_q_norm, a->eps); rope(iq + (size_t)h * ID, a->rope_dims, pos, a->rope_base); }
                const float w = 1.0f / sqrtf((float)ID);
                for (uint32_t j = 0; j < nv; j++) {
                    const float *pk = cache->pooled + (size_t)j * ID; float s = 0;
                    for (uint32_t h = 0; h < IH; h++) { const float *qh = iq + (size_t)h * ID; double d = 0; for (uint32_t i = 0; i < ID; i++) d += (double)qh[i] * pk[i]; if (d > 0) s += (float)d * w; }
                    sc[j] = (scored){ s, j };
                }
                qsort(sc, nv, sizeof *sc, cmp_scored);
                for (uint32_t r = 0; r < a->top_pools; r++) for (uint32_t m = 0; m < KP; m++) sel[n_sel++] = sc[r].pool * KP + m;
                const uint32_t n_tail = (pos + 1) % KP;
                for (uint32_t k = 0; k < n_tail; k++) sel[n_sel++] = pos - k;
            }
            free(iq); free(sc);
        }
    }
    /* ---- attention over the selected positions ---- */
    if (ok) {
        const float scale = 1.0f / sqrtf((float)D);
        const uint32_t group = H / KH;
        for (uint32_t h = 0; h < H; h++) {
            const float *qh = q + (size_t)h * D;
            const size_t koff = (size_t)(h / group) * D;
            float mx = -INFINITY;
            for (uint32_t i = 0; i < n_sel; i++) {
                const float *k = cache->k + (size_t)sel[i] * row + koff;
                double s = 0; for (uint32_t d = 0; d < D; d++) s += (double)qh[d] * k[d];
                p[i] = (float)s * scale;
                if (p[i] > mx) mx = p[i];
            }
            double z = 0;
            for (uint32_t i = 0; i < n_sel; i++) { p[i] = expf(p[i] - mx); z += p[i]; }
            float *oh = att + (size_t)h * D;
            for (uint32_t d = 0; d < D; d++) oh[d] = 0;
            for (uint32_t i = 0; i < n_sel; i++) {
                float wgt = (float)(p[i] / z);
                const float *v = cache->v + (size_t)sel[i] * row + koff;
                for (uint32_t d = 0; d < D; d++) oh[d] += wgt * v[d];
            }
            if (h == H - 1) LMQ_DBG("attn_pregate", att, (size_t)H * D);
            for (uint32_t d = 0; d < D; d++) oh[d] *= sigmoidf(gate[(size_t)h * D + d]);
        }
        LMQ_DBG("attn_gated", att, (size_t)H * D);
        ok = lmq_matvec(&a->wo, att, out);
        if (ok) LMQ_DBG("attn_output", out, E);
    }
    free(qf); free(gate); free(q); free(att); free(kn); free(vn); free(p); free(sel);
    return ok;
}
