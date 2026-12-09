#include "debug.h"
#include "qwen4_ops.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float silu(float x) { return x / (1.0f + expf(-x)); }
static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

void lmq_hc_init(const float *embedding, uint32_t n_embd, uint32_t hc, float *streams) {
    for (uint32_t s = 0; s < hc; s++) memcpy(streams + (size_t)s * n_embd, embedding, n_embd * sizeof *streams);
}

/* RMS norm over each stream's n_embd channels, then times gamma. */
static void grouped_norm(const float *x, const float *gamma, uint32_t n_embd, uint32_t hc, float eps, float *out) {
    for (uint32_t s = 0; s < hc; s++) {
        const float *xs = x + (size_t)s * n_embd;
        double ss = 0;
        for (uint32_t e = 0; e < n_embd; e++) ss += (double)xs[e] * xs[e];
        float scale = 1.0f / sqrtf((float)(ss / n_embd) + eps);
        for (uint32_t e = 0; e < n_embd; e++) out[(size_t)s * n_embd + e] = xs[e] * scale * gamma[(size_t)s * n_embd + e];
    }
}

void lmq_grouped_norm(const float *x, const float *gamma, uint32_t n_embd, uint32_t hc, float eps, float *out) { grouped_norm(x, gamma, n_embd, hc, eps, out); }

bool lmq_hc_mix(const lmq_hc_mix_weights *w, const float *streams, float *mixed, float *inject) {
    const uint32_t E = w->n_embd, hc = w->hc, L = w->low_rank;
    const size_t hd = (size_t)hc * E;
    float *xn = malloc(hd * sizeof *xn), *gate = malloc(hd * sizeof *gate), *lo = malloc((L + hc) * sizeof *lo);
    bool ok = xn && gate && lo;
    if (ok) {
        grouped_norm(streams, w->w_norm, E, hc, w->eps, xn);
        LMQ_DBG("hc_norm", xn, hd);
        if (w->down_inject.data) {
            ok = w->down_inject.rows == L + hc && w->down_inject.cols == hd && lmq_matvec(&w->down_inject, xn, lo);
            if (ok) {
                for (uint32_t i = 0; i < L + hc; i++) lo[i] /= (float)hc;
                if (inject) memcpy(inject, lo + L, hc * sizeof *inject);
                LMQ_DBG("hc_inject", lo + L, hc);
            }
        } else {
            ok = w->down.rows == L && w->down.cols == hd && lmq_matvec(&w->down, xn, lo);
            if (ok) for (uint32_t i = 0; i < L; i++) lo[i] /= (float)hc;
        }
    }
    if (ok) {
        for (uint32_t i = 0; i < L; i++) lo[i] = silu(lo[i]);
        ok = w->up.rows == hd && w->up.cols == L && lmq_matvec(&w->up, lo, gate);
        if (ok) LMQ_DBG("hc_gate", gate, hd);
    }
    if (ok) {
        for (uint32_t e = 0; e < E; e++) {
            float acc = 0;
            for (uint32_t s = 0; s < hc; s++) acc += xn[(size_t)s * E + e] * sigmoid(gate[(size_t)s * E + e]);
            mixed[e] = acc / (float)hc;
        }
        LMQ_DBG("hc_mixed", mixed, E);
    }
    free(xn); free(gate); free(lo);
    return ok;
}

void lmq_hc_combine(float *streams, const float *block_out, const float *inject, uint32_t n_embd, uint32_t hc) {
    for (uint32_t s = 0; s < hc; s++) {
        float w = 2.0f * sigmoid(inject[s]);
        for (uint32_t e = 0; e < n_embd; e++) streams[(size_t)s * n_embd + e] += block_out[e] * w;
    }
}

size_t lmq_ple_history_floats(const lmq_ple_weights *w) {
    return (size_t)(w->kernel - 1) * w->dilation * w->hc * w->n_embd;
}

bool lmq_ple_apply(const lmq_ple_weights *w, const float *emb, float *history, float *streams) {
    const uint32_t E = w->n_embd, hc = w->hc, K = w->kernel, D = w->dilation;
    const size_t hd = (size_t)hc * E;
    const size_t hist = (size_t)(K - 1) * D;
    float *key = malloc(hd * 4), *value = malloc(E * 4), *keyn = malloc(hd * 4), *query = malloc(hd * 4);
    float *gated = malloc(hd * 4), *normalized = malloc(hd * 4), *out = malloc(hd * 4);
    bool ok = key && value && keyn && query && gated && normalized && out;
    if (ok) ok = w->key.rows == hd && w->value.rows == E && lmq_matvec(&w->key, emb, key) && lmq_matvec(&w->value, emb, value);
    if (ok) {
        grouped_norm(key, w->norm_key, E, hc, w->eps, keyn);
        grouped_norm(streams, w->norm_query, E, hc, w->eps, query);
        for (uint32_t s = 0; s < hc; s++) {
            double dot = 0;
            for (uint32_t e = 0; e < E; e++) dot += (double)keyn[(size_t)s * E + e] * query[(size_t)s * E + e];
            float sc = (float)dot / sqrtf((float)E);
            float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            float sgn = (sc > 0) - (sc < 0);
            float gate = sigmoid(sgn * mag);
            for (uint32_t e = 0; e < E; e++) gated[(size_t)s * E + e] = value[e] * gate;
        }
        LMQ_DBG("ple_gated_value", gated, hd);
        grouped_norm(gated, w->norm_conv, E, hc, w->eps, normalized);
        /* depthwise causal conv with dilation: tap k looks (K-1-k)*D rows back */
        for (size_t c = 0; c < hd; c++) {
            float acc = 0;
            for (uint32_t k = 0; k < K; k++) {
                size_t back = (size_t)(K - 1 - k) * D;
                float xv = back == 0 ? normalized[c] : history[(hist - back) * hd + c];
                acc += w->conv_w[c * K + k] * xv;
            }
            out[c] = silu(acc);
        }
        /* push the current normalized row into the history, oldest first */
        if (hist) {
            memmove(history, history + hd, (hist - 1) * hd * sizeof *history);
            memcpy(history + (hist - 1) * hd, normalized, hd * sizeof *history);
        }
        LMQ_DBG("ple_conv_out", out, hd);
        for (size_t c = 0; c < hd; c++) streams[c] = streams[c] + gated[c] + out[c];
    }
    free(key); free(value); free(keyn); free(query); free(gated); free(normalized); free(out);
    return ok;
}
