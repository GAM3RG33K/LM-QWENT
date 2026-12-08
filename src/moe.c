#include "debug.h"
#include "moe.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "routing.h"

static float silu(float v) { return v / (1.0f + expf(-v)); }

bool lmq_moe_forward(const lmq_moe *m, const float *x, float *out, uint32_t *selected_out, float *weights_out) {
    if (m->n_used == 0 || m->n_used > m->n_expert || m->n_expert > 4096 || m->n_used > 64) return false;
    if (m->router.rows != m->n_expert || m->router.cols != m->n_embd) return false;
    size_t ff = m->ff > m->shared_ff ? m->ff : m->shared_ff;
    float *logits = malloc(m->n_expert * sizeof *logits), *g = malloc(ff * 4), *u = malloc(ff * 4), *y = malloc(m->n_embd * 4);
    bool ok = logits && g && u && y;
    size_t ids[64]; float wts[64];
    if (ok) ok = lmq_matvec(&m->router, x, logits);
    if (ok) LMQ_DBG("ffn_moe_logits", logits, m->n_expert);
    if (ok) ok = lmq_qwen4_route(logits, m->n_expert, m->n_used, 1.0f, ids, wts);
    if (ok) {
        memset(out, 0, m->n_embd * sizeof *out);
        for (uint32_t i = 0; i < m->n_used && ok; i++) {
            /* each fetched weight is used before the next fetch: the cache may reuse its buffer */
            lmq_weight w;
            ok = m->fetch(m->fetch_ctx, LMQ_EXPERT_GATE, (uint32_t)ids[i], &w) && w.rows == m->ff && w.cols == m->n_embd && lmq_matvec(&w, x, g) &&
                 m->fetch(m->fetch_ctx, LMQ_EXPERT_UP, (uint32_t)ids[i], &w) && w.rows == m->ff && w.cols == m->n_embd && lmq_matvec(&w, x, u);
            if (!ok) break;
            for (uint32_t k = 0; k < m->ff; k++) g[k] = silu(g[k]) * u[k];
            ok = m->fetch(m->fetch_ctx, LMQ_EXPERT_DOWN, (uint32_t)ids[i], &w) && w.rows == m->n_embd && w.cols == m->ff && lmq_matvec(&w, g, y);
            if (!ok) break;
            for (uint32_t e = 0; e < m->n_embd; e++) out[e] += wts[i] * y[e];
            if (selected_out) selected_out[i] = (uint32_t)ids[i];
            if (weights_out) weights_out[i] = wts[i];
        }
    }
    if (ok) LMQ_DBG("ffn_moe_out", out, m->n_embd);
    if (ok && m->shared_gate_in.data) {
        float gate;
        ok = m->shared_gate_in.rows == 1 && m->shared_gate_in.cols == m->n_embd && m->shared_gate.rows == m->shared_ff && m->shared_up.rows == m->shared_ff &&
             m->shared_down.rows == m->n_embd && m->shared_down.cols == m->shared_ff &&
             lmq_matvec(&m->shared_gate_in, x, &gate) && lmq_matvec(&m->shared_gate, x, g) && lmq_matvec(&m->shared_up, x, u);
        if (ok) {
            for (uint32_t k = 0; k < m->shared_ff; k++) g[k] = silu(g[k]) * u[k];
            ok = lmq_matvec(&m->shared_down, g, y);
        }
        if (ok) {
            float sg = 1.0f / (1.0f + expf(-gate));
            LMQ_DBG("ffn_shexp", y, m->n_embd);
            for (uint32_t e = 0; e < m->n_embd; e++) out[e] += y[e] * sg;
        }
    }
    free(logits); free(g); free(u); free(y);
    return ok;
}
