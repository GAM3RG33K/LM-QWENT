#include "debug.h"
#include "moe.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <dispatch/dispatch.h>

#include "routing.h"

static float silu(float v) { return v / (1.0f + expf(-v)); }

/* One task per expert (routed ones and the shared one): fetch pointers are all valid together because the
 * prefetch made them hits, and each task runs its three matvecs single-threaded. Per-expert results are
 * identical to the sequential path; they are summed in routing order afterwards. */
typedef struct {
    const lmq_moe *m; const float *x; const lmq_weight *w[3 * 64 + 3]; float *ys; float gate; volatile int failed; uint32_t n_tasks;
    void *pf; const int *jobs; const uint32_t *order;   /* async prefetch handle, 3 jobs per routed expert, task order */
} ptask;

static void run_expert(void *ctx, size_t slot) {
    ptask *t = ctx; const lmq_moe *m = t->m;
    const size_t i = t->order ? t->order[slot] : slot;
    if (t->pf && i < m->n_used) for (int k = 0; k < 3; k++) if (!m->prefetch_wait(t->pf, t->jobs[3 * i + k])) { t->failed = 1; return; }
    const bool shared = i == m->n_used;
    const uint32_t ff = shared ? m->shared_ff : m->ff, E = m->n_embd;
    const lmq_weight *wg = t->w[3 * i], *wu = t->w[3 * i + 1], *wd = t->w[3 * i + 2];
    float *g = malloc((size_t)ff * 2 * sizeof(float)); float *u = g + ff;
    if (!g) { t->failed = 1; return; }
    bool ok = wg->rows == ff && wg->cols == E && wu->rows == ff && wd->rows == E && wd->cols == ff &&
              lmq_matvec_st(wg, t->x, g) && lmq_matvec_st(wu, t->x, u);
    if (ok) { for (uint32_t k = 0; k < ff; k++) g[k] = silu(g[k]) * u[k]; ok = lmq_matvec_st(wd, g, t->ys + i * E); }
    if (ok && shared) ok = lmq_matvec_st(&m->shared_gate_in, t->x, &t->gate);
    if (!ok) t->failed = 1;
    free(g);
}

static bool moe_parallel(const lmq_moe *m, const float *x, float *out, const size_t *ids, const float *wts) {
    const uint32_t E = m->n_embd, U = m->n_used, T = U + (m->shared_gate_in.data ? 1 : 0);
    void *pf = NULL; int jobs[3 * 64]; uint32_t order[65];
    ptask *t = calloc(1, sizeof *t); float *ys = malloc((size_t)T * E * sizeof(float));
    lmq_weight *ws = malloc((size_t)T * 3 * sizeof(lmq_weight));
    bool ok = t && ys && ws;
    if (ok && m->prefetch_begin) {
        uint32_t pe[64]; for (uint32_t i = 0; i < U; i++) pe[i] = (uint32_t)ids[i];
        pf = m->prefetch_begin(m->fetch_ctx, pe, U, jobs);
        if (!pf) ok = false;
        else {                                            /* tasks without pending reads first, the shared expert among them */
            uint32_t n = 0;
            if (T > U) order[n++] = U;
            for (int pass = 0; pass < 2; pass++) for (uint32_t i = 0; i < U; i++) { bool pend = jobs[3 * i] >= 0 || jobs[3 * i + 1] >= 0 || jobs[3 * i + 2] >= 0; if (pend == (pass == 1)) order[n++] = i; }
        }
    }
    for (uint32_t i = 0; ok && i < U; i++)
        for (int k = 0; k < 3 && ok; k++) { ok = m->fetch(m->fetch_ctx, k, (uint32_t)ids[i], &ws[3 * i + k]); t->w[3 * i + k] = &ws[3 * i + k]; }
    if (ok && T > U) { ws[3 * U] = m->shared_gate; ws[3 * U + 1] = m->shared_up; ws[3 * U + 2] = m->shared_down; for (int k = 0; k < 3; k++) t->w[3 * U + k] = &ws[3 * U + k];
        ok = m->shared_gate_in.rows == 1 && m->shared_gate_in.cols == E; }
    if (ok) {
        t->m = m; t->x = x; t->ys = ys; t->n_tasks = T;
        t->pf = pf; t->jobs = jobs; t->order = pf ? order : NULL;
        dispatch_apply_f(T, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), t, run_expert);
        ok = !t->failed;
    }
    if (pf && !m->prefetch_end(pf)) ok = false;
    if (ok) {
        memset(out, 0, E * sizeof *out);
        for (uint32_t i = 0; i < U; i++) for (uint32_t e = 0; e < E; e++) out[e] += wts[i] * ys[(size_t)i * E + e];
        LMQ_DBG("ffn_moe_out", out, E);
        if (T > U) { const float sg = 1.0f / (1.0f + expf(-t->gate)); LMQ_DBG("ffn_shexp", ys + (size_t)U * E, E); for (uint32_t e = 0; e < E; e++) out[e] += ys[(size_t)U * E + e] * sg; }
    }
    if (pf && !t) m->prefetch_end(pf);
    free(t); free(ys); free(ws);
    return ok;
}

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
    if (ok && m->prefetch && !lmq_matvec_hook_active() && m->n_used <= 64 && m->shared_ff && m->ff) {
        if (!m->prefetch_begin) { uint32_t pe[64]; for (uint32_t i = 0; i < m->n_used; i++) pe[i] = (uint32_t)ids[i]; m->prefetch(m->fetch_ctx, pe, m->n_used); }
        ok = moe_parallel(m, x, out, ids, wts);
        if (ok) for (uint32_t i = 0; i < m->n_used; i++) { if (selected_out) selected_out[i] = (uint32_t)ids[i]; if (weights_out) weights_out[i] = wts[i]; }
        free(logits); free(g); free(u); free(y);
        return ok;
    }
    if (ok) {
        memset(out, 0, m->n_embd * sizeof *out);
        if (m->prefetch) { uint32_t pe[64]; for (uint32_t i = 0; i < m->n_used; i++) pe[i] = (uint32_t)ids[i]; m->prefetch(m->fetch_ctx, pe, m->n_used); }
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

bool lmq_moe_forward_batch(const lmq_moe *m, const float *X, size_t n, float *OUT) {
    if (!n || n > 4096 || m->n_used == 0 || m->n_used > m->n_expert || m->n_expert > 4096 || m->n_used > 64) return false;
    if (m->router.rows != m->n_expert || m->router.cols != m->n_embd) return false;
    const size_t E = m->n_embd, U = m->n_used, ff = m->ff > m->shared_ff ? m->ff : m->shared_ff;
    float *logits = malloc(n * m->n_expert * sizeof(float)), *wts = malloc(n * U * sizeof(float)), *ys = malloc(n * U * E * sizeof(float));
    uint32_t *ids = malloc(n * U * sizeof(uint32_t)), *cnt = calloc(m->n_expert, sizeof(uint32_t)), *start = malloc((m->n_expert + 1) * sizeof(uint32_t));
    uint32_t *list = malloc(n * U * sizeof(uint32_t));          /* token * U + slot, grouped by expert */
    float *xg = malloc(n * E * sizeof(float)), *g = malloc(n * ff * sizeof(float)), *u = malloc(n * ff * sizeof(float)), *y = malloc(n * E * sizeof(float));
    bool ok = logits && wts && ys && ids && cnt && start && list && xg && g && u && y;
    if (ok) ok = lmq_matmat(&m->router, X, n, logits) ;
    /* router matvec is [n_expert x n]; matmat lays Y[t*rows + r] so logits for token t are contiguous */
    for (size_t t = 0; ok && t < n; t++) {
        size_t ti[64]; float tw[64];
        ok = lmq_qwen4_route(logits + t * m->n_expert, m->n_expert, m->n_used, 1.0f, ti, tw);
        for (size_t k = 0; ok && k < U; k++) { ids[t * U + k] = (uint32_t)ti[k]; wts[t * U + k] = tw[k]; cnt[ti[k]]++; }
    }
    if (ok) {
        start[0] = 0; for (uint32_t e = 0; e < m->n_expert; e++) start[e + 1] = start[e] + cnt[e];
        uint32_t *fill = calloc(m->n_expert, sizeof(uint32_t)); ok = fill != NULL;
        for (size_t t = 0; ok && t < n; t++) for (size_t k = 0; k < U; k++) { uint32_t e = ids[t * U + k]; list[start[e] + fill[e]++] = (uint32_t)(t * U + k); }
        free(fill);
    }
    uint32_t next_pf = 0;
    for (uint32_t e = 0; ok && e < m->n_expert; e++) {
        const size_t c = cnt[e];
        if (!c) continue;
        if (m->prefetch && e >= next_pf) {                   /* load the next group of chosen experts concurrently */
            uint32_t grp[12]; size_t ng = 0; uint32_t e2 = e;
            for (; e2 < m->n_expert && ng < 12; e2++) if (cnt[e2]) grp[ng++] = e2;
            next_pf = e2;
            m->prefetch(m->fetch_ctx, grp, ng);
        }
        for (size_t i = 0; i < c; i++) memcpy(xg + i * E, X + (size_t)(list[start[e] + i] / U) * E, E * sizeof(float));
        lmq_weight w;
        ok = m->fetch(m->fetch_ctx, LMQ_EXPERT_GATE, e, &w) && w.rows == m->ff && w.cols == m->n_embd && lmq_matmat(&w, xg, c, g) &&
             m->fetch(m->fetch_ctx, LMQ_EXPERT_UP, e, &w) && w.rows == m->ff && w.cols == m->n_embd && lmq_matmat(&w, xg, c, u);
        if (!ok) break;
        for (size_t i = 0; i < c * m->ff; i++) g[i] = silu(g[i]) * u[i];
        ok = m->fetch(m->fetch_ctx, LMQ_EXPERT_DOWN, e, &w) && w.rows == m->n_embd && w.cols == m->ff && lmq_matmat(&w, g, c, y);
        if (!ok) break;
        for (size_t i = 0; i < c; i++) memcpy(ys + (size_t)list[start[e] + i] * E, y + i * E, E * sizeof(float));
    }
    if (ok) {
        for (size_t t = 0; t < n; t++) {
            float *o = OUT + t * E; memset(o, 0, E * sizeof(float));
            for (size_t k = 0; k < U; k++) { const float *yk = ys + (t * U + k) * E, wk = wts[t * U + k]; for (size_t e = 0; e < E; e++) o[e] += wk * yk[e]; }
        }
    }
    if (ok && m->shared_gate_in.data) {
        float *gate = malloc(n * sizeof(float));
        ok = gate && m->shared_gate_in.rows == 1 && m->shared_gate_in.cols == m->n_embd && m->shared_gate.rows == m->shared_ff && m->shared_up.rows == m->shared_ff &&
             m->shared_down.rows == m->n_embd && m->shared_down.cols == m->shared_ff &&
             lmq_matmat(&m->shared_gate_in, X, n, gate) && lmq_matmat(&m->shared_gate, X, n, g) && lmq_matmat(&m->shared_up, X, n, u);
        if (ok) {
            for (size_t i = 0; i < n * m->shared_ff; i++) g[i] = silu(g[i]) * u[i];
            ok = lmq_matmat(&m->shared_down, g, n, y);
        }
        if (ok) for (size_t t = 0; t < n; t++) { float sg = 1.0f / (1.0f + expf(-gate[t])); for (size_t e = 0; e < E; e++) OUT[t * E + e] += y[t * E + e] * sg; }
        free(gate);
    }
    free(logits); free(wts); free(ys); free(ids); free(cnt); free(start); free(list); free(xg); free(g); free(u); free(y);
    return ok;
}
