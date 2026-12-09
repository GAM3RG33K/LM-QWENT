/* Gated GQA attention layer: whole-sequence double reference (explicit cos/sin
 * rotation, full causal score matrix) against the token-at-a-time engine.
 * Synthetic sizes, then real blk.3 tensors.  Usage: test-attn [shard1.gguf] */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "attn.h"
#include "gguf.h"
#include "iquant.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
static uint64_t rng = 0x5DEECE66Dull;
static double urand(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0; }
static void fill(float *p, size_t n, double s) { for (size_t i = 0; i < n; i++) p[i] = (float)(urand() * s); }
static double dsig(double x) { return 1 / (1 + exp(-x)); }
static void dmat(const float *w, size_t rows, size_t cols, const double *x, double *y) {
    for (size_t r = 0; r < rows; r++) { double a = 0; for (size_t c = 0; c < cols; c++) a += (double)w[r * cols + c] * x[c]; y[r] = a; }
}
static void dnorm(double *v, size_t n, const float *w, double eps) {
    double ss = 0; for (size_t i = 0; i < n; i++) ss += v[i] * v[i];
    double inv = 1 / sqrt(ss / (double)n + eps); for (size_t i = 0; i < n; i++) v[i] = v[i] * inv * w[i];
}
/* rotation as complex multiplication of (x[i] + i*x[i+half]) by e^{i theta_i} */
static void drope(double *v, size_t rd, size_t pos, double base) {
    size_t half = rd / 2;
    for (size_t i = 0; i < half; i++) {
        double th = (double)pos * pow(base, -2.0 * (double)i / (double)rd);
        double a = v[i], b = v[i + half];
        v[i] = a * cos(th) - b * sin(th); v[i + half] = a * sin(th) + b * cos(th);
    }
}

/* whole-sequence reference. Indexer: pooled keys of complete blocks (mean of the raw keys,
 * RMS norm, rotation at the block's first position); token p sees blocks ending at or before
 * p; keep the top_pools by relu-sum score (ties to the lower block), attend to those blocks'
 * positions plus the incomplete current block. dense_only ignores the indexer. */
static void reference(const lmq_attn *a, const float *Wq, const float *Wk, const float *Wv, const float *Wo,
                      const float *Iq, const float *Ik, const double *xs, size_t T, int dense_only, double *outs, int *sparse_tokens) {
    const size_t H = a->n_head, KH = a->n_head_kv, D = a->dim, E = a->n_embd;
    const size_t KP = a->kpool, ID = a->idx_dim, IH = a->idx_heads;
    double *K = malloc(T * KH * D * 8), *V = malloc(T * KH * D * 8), *Q = malloc(T * H * D * 8), *G = malloc(T * H * D * 8);
    double *raw = malloc(T * (ID ? ID : 1) * 8), *pooled = calloc((T / (KP ? KP : 1) + 1) * (ID ? ID : 1), 8);
    for (size_t t = 0; t < T; t++) {
        double *qf = malloc(H * D * 2 * 8);
        dmat(Wq, H * D * 2, E, xs + t * E, qf);
        for (size_t h = 0; h < H; h++) {
            for (size_t i = 0; i < D; i++) { Q[(t * H + h) * D + i] = qf[h * D * 2 + i]; G[(t * H + h) * D + i] = qf[h * D * 2 + D + i]; }
            dnorm(Q + (t * H + h) * D, D, a->q_norm, a->eps); drope(Q + (t * H + h) * D, a->rope_dims, t, a->rope_base);
        }
        free(qf);
        dmat(Wk, KH * D, E, xs + t * E, K + t * KH * D); dmat(Wv, KH * D, E, xs + t * E, V + t * KH * D);
        for (size_t h = 0; h < KH; h++) { dnorm(K + (t * KH + h) * D, D, a->k_norm, a->eps); drope(K + (t * KH + h) * D, a->rope_dims, t, a->rope_base); }
        if (KP) dmat(Ik, ID, E, xs + t * E, raw + t * ID);
    }
    if (KP) for (size_t j = 0; j < T / KP; j++) {
        double *pk = pooled + j * ID;
        for (size_t i = 0; i < ID; i++) { double sm = 0; for (size_t m = 0; m < KP; m++) sm += raw[(j * KP + m) * ID + i]; pk[i] = sm / (double)KP; }
        dnorm(pk, ID, a->idx_k_norm, a->eps); drope(pk, a->rope_dims, j * KP, a->rope_base);
    }
    if (sparse_tokens) *sparse_tokens = 0;
    for (size_t t = 0; t < T; t++) {
        char *keep = calloc(t + 1, 1);
        size_t nv = KP ? (t + 1) / KP : 0;
        if (dense_only || !KP || nv <= a->top_pools) memset(keep, 1, t + 1);
        else {
            if (sparse_tokens) (*sparse_tokens)++;
            double *iq = malloc(IH * ID * 8), *sc = malloc(nv * 8); int *used = calloc(nv, sizeof *used);
            dmat(Iq, IH * ID, E, xs + t * E, iq);
            for (size_t h = 0; h < IH; h++) { dnorm(iq + h * ID, ID, a->idx_q_norm, a->eps); drope(iq + h * ID, a->rope_dims, t, a->rope_base); }
            for (size_t j = 0; j < nv; j++) { double s = 0; for (size_t h = 0; h < IH; h++) { double d = 0; for (size_t i = 0; i < ID; i++) d += iq[h * ID + i] * pooled[j * ID + i]; if (d > 0) s += d / sqrt((double)ID); } sc[j] = s; }
            for (size_t r = 0; r < a->top_pools; r++) { size_t b = nv; for (size_t j = 0; j < nv; j++) if (!used[j] && (b == nv || sc[j] > sc[b])) b = j; used[b] = 1; for (size_t m = 0; m < KP; m++) keep[b * KP + m] = 1; }
            for (size_t k = 0; k < (t + 1) % KP; k++) keep[t - k] = 1;
            free(iq); free(sc); free(used);
        }
        double *att = malloc(H * D * 8), *sc = malloc((t + 1) * 8);
        for (size_t h = 0; h < H; h++) {
            size_t kh = h / (H / KH); double mx = -1e300;
            for (size_t s = 0; s <= t; s++) { if (!keep[s]) continue; double d = 0; for (size_t i = 0; i < D; i++) d += Q[(t * H + h) * D + i] * K[(s * KH + kh) * D + i]; sc[s] = d / sqrt((double)D); if (sc[s] > mx) mx = sc[s]; }
            double z = 0; for (size_t s = 0; s <= t; s++) if (keep[s]) { sc[s] = exp(sc[s] - mx); z += sc[s]; }
            for (size_t i = 0; i < D; i++) { double o = 0; for (size_t s = 0; s <= t; s++) if (keep[s]) o += sc[s] / z * V[(s * KH + kh) * D + i]; att[h * D + i] = o * dsig(G[(t * H + h) * D + i]); }
        }
        dmat(Wo, E, H * D, att, outs + t * E);
        free(att); free(sc); free(keep);
    }
    free(K); free(V); free(Q); free(G); free(raw); free(pooled);
}

static double normwise(const float *a, const double *b, size_t n) {
    double mx = 1e-12, w = 0; for (size_t i = 0; i < n; i++) if (fabs(b[i]) > mx) mx = fabs(b[i]);
    for (size_t i = 0; i < n; i++) { double d = fabs((double)a[i] - b[i]) / mx; if (d > w) w = d; } return w;
}

static void synthetic(void) {
    enum { E = 24, H = 4, KH = 2, D = 16, RD = 8, KP = 4, TOP = 3, IH = 2, ID = 8, T = 60, CAP = 64 };
    float *Wq = malloc((size_t)H * D * 2 * E * 4), *Wk = malloc((size_t)KH * D * E * 4), *Wv = malloc((size_t)KH * D * E * 4), *Wo = malloc((size_t)E * H * D * 4), *qn = malloc(D * 4), *kn = malloc(D * 4);
    float *Iq = malloc((size_t)IH * ID * E * 4), *Ik = malloc((size_t)ID * E * 4), *iqn = malloc(ID * 4), *ikn = malloc(ID * 4);
    fill(Wq, (size_t)H * D * 2 * E, 0.5); fill(Wk, (size_t)KH * D * E, 0.5); fill(Wv, (size_t)KH * D * E, 0.5); fill(Wo, (size_t)E * H * D, 0.5); fill(qn, D, 0.5); fill(kn, D, 0.5);
    fill(Iq, (size_t)IH * ID * E, 1.0); fill(Ik, (size_t)ID * E, 1.0); fill(iqn, ID, 0.5); fill(ikn, ID, 0.5);
    for (int i = 0; i < D; i++) { qn[i] += 1.0f; kn[i] += 1.0f; } for (int i = 0; i < ID; i++) { iqn[i] += 1.0f; ikn[i] += 1.0f; }
    lmq_attn a = { E, H, KH, D, RD, 10000.0f, 1e-6f, { LMQ_TYPE_F32, (uint64_t)H * D * 2, E, (const uint8_t *)Wq }, { LMQ_TYPE_F32, (uint64_t)KH * D, E, (const uint8_t *)Wk },
                   { LMQ_TYPE_F32, (uint64_t)KH * D, E, (const uint8_t *)Wv }, { LMQ_TYPE_F32, E, (uint64_t)H * D, (const uint8_t *)Wo }, qn, kn,
                   KP, TOP, IH, ID, { LMQ_TYPE_F32, (uint64_t)IH * ID, E, (const uint8_t *)Iq }, { LMQ_TYPE_F32, ID, E, (const uint8_t *)Ik }, iqn, ikn, false, {0} };
    lmq_attn_cache cache; CHECK(lmq_attn_cache_init(&a, &cache, CAP), "cache init failed");
    float (*x)[E] = malloc(sizeof(float[T][E])), (*out)[E] = malloc(sizeof(float[T][E])); double *xs = malloc(T * E * 8), *ref = malloc(T * E * 8), *dense = malloc(T * E * 8);
    for (int t = 0; t < T; t++) { fill(x[t], E, 1.0); for (int i = 0; i < E; i++) xs[t * E + i] = x[t][i]; }
    for (int t = 0; t < T; t++) CHECK(lmq_attn_forward(&a, &cache, (uint32_t)t, x[t], out[t]), "forward failed at %d", t);
    int sparse = 0;
    reference(&a, Wq, Wk, Wv, Wo, Iq, Ik, xs, T, 0, ref, &sparse);
    reference(&a, Wq, Wk, Wv, Wo, Iq, Ik, xs, T, 1, dense, NULL);
    double worst = 0, vs_dense = 0;
    for (int t = 0; t < T; t++) { double w = normwise(out[t], ref + t * E, E); if (w > worst) worst = w; double dd = normwise(out[t], dense + t * E, E); if (dd > vs_dense) vs_dense = dd; }
    CHECK(worst < 1e-5, "attention differs from the sparse reference (%g)", worst);
    CHECK(sparse > 30, "selection did not engage (%d sparse tokens)", sparse);
    CHECK(vs_dense > 1e-3, "sparse output equals dense output (%g): the test cannot tell selection from no selection", vs_dense);
    /* before the selection engages (visible blocks <= TOP) the output equals dense attention */
    { double early = 0; for (int t = 0; t < (TOP + 1) * KP - 1; t++) { double dd = normwise(out[t], dense + t * E, E); if (dd > early) early = dd; } CHECK(early < 1e-5, "early positions differ from dense (%g)", early); }
    /* limits and refusals */
    CHECK(!lmq_attn_forward(&a, &cache, CAP, x[0], out[0]), "position past the cache accepted");
    { lmq_attn bad = a; bad.n_head_kv = 3; CHECK(!lmq_attn_forward(&bad, &cache, 0, x[0], out[0]), "head count not divisible accepted"); }
    { lmq_attn bad = a; bad.wo.cols = 1; CHECK(!lmq_attn_forward(&bad, &cache, 0, x[0], out[0]), "bad wo shape accepted"); }
    { lmq_attn bad = a; bad.idx_k.rows = ID + 1; CHECK(!lmq_attn_forward(&bad, &cache, 0, x[0], out[0]), "bad indexer shape accepted"); }
    { lmq_attn dense_cfg = a; dense_cfg.kpool = 0; lmq_attn_cache c2; CHECK(lmq_attn_cache_init(&dense_cfg, &c2, 8), "dense cache"); CHECK(lmq_attn_forward(&dense_cfg, &c2, 0, x[0], out[0]), "indexer-free layer failed"); lmq_attn_cache_free(&c2); }
    /* interleaved M-RoPE: equal axes are plain rotation, a common shift changes nothing, distinct axes do */
    {
        lmq_attn d = a; d.kpool = 0; d.mrope[0] = 2; d.mrope[1] = 1; d.mrope[2] = 1;
        enum { N = 6 }; float o_plain[N][E], o_eq[N][E], o_shift[N][E], o_grid[N][E], o_grid_shift[N][E];
        const uint32_t grid[N][3] = { {5, 5, 5}, {6, 6, 6}, {7, 7, 7}, {7, 7, 8}, {7, 8, 7}, {7, 8, 8} };   /* a 2x2 image after 3 text tokens */
        lmq_attn_cache c; double eq_diff = 0, shift_diff = 0, grid_vs_text = 0;
        CHECK(lmq_attn_cache_init(&d, &c, 16), "mrope cache"); for (int t = 0; t < N; t++) CHECK(lmq_attn_forward(&d, &c, (uint32_t)t, x[t], o_plain[t]), "plain"); lmq_attn_cache_free(&c);
        CHECK(lmq_attn_cache_init(&d, &c, 16), "mrope cache"); for (int t = 0; t < N; t++) { const uint32_t rp[3] = { (uint32_t)t, (uint32_t)t, (uint32_t)t }; CHECK(lmq_attn_forward_pos(&d, &c, (uint32_t)t, rp, x[t], o_eq[t]), "eq"); } lmq_attn_cache_free(&c);
        for (int t = 0; t < N; t++) for (int i = 0; i < E; i++) if (o_plain[t][i] != o_eq[t][i]) eq_diff = 1;
        CHECK(eq_diff == 0, "equal-axis positions differ from the plain path");
        CHECK(lmq_attn_cache_init(&d, &c, 16), "mrope cache"); for (int t = 0; t < N; t++) CHECK(lmq_attn_forward_pos(&d, &c, (uint32_t)t, grid[t], x[t], o_grid[t]), "grid"); lmq_attn_cache_free(&c);
        CHECK(lmq_attn_cache_init(&d, &c, 16), "mrope cache"); for (int t = 0; t < N; t++) { const uint32_t rp[3] = { grid[t][0] + 37, grid[t][1] + 37, grid[t][2] + 37 }; CHECK(lmq_attn_forward_pos(&d, &c, (uint32_t)t, rp, x[t], o_grid_shift[t]), "shift"); } lmq_attn_cache_free(&c);
        (void)o_shift;
        for (int t = 0; t < N; t++) { double mx = 1e-9; for (int i = 0; i < E; i++) if (fabs(o_grid[t][i]) > mx) mx = fabs(o_grid[t][i]);
            for (int i = 0; i < E; i++) { double dd = fabs((double)o_grid[t][i] - o_grid_shift[t][i]) / mx; if (dd > shift_diff) shift_diff = dd; dd = fabs((double)o_grid[t][i] - o_plain[t][i]) / mx; if (dd > grid_vs_text) grid_vs_text = dd; } }
        CHECK(shift_diff < 2e-4, "a common position shift changed the output (%g)", shift_diff);
        CHECK(grid_vs_text > 1e-3, "image-grid positions behave like text positions (%g)", grid_vs_text);
        printf("mrope: equal axes bit-identical to plain rotation, common shift of all axes changes output by %.2g, a 2x2 image grid by %.2g\n", shift_diff, grid_vs_text);
    }
    printf("synthetic: %d tokens, selection engaged on %d of them (top %d blocks of %d), engine vs sparse double reference worst %.2g; differs from dense by %.2g; early positions equal dense\n", T, sparse, TOP, KP, worst, vs_dense);
    lmq_attn_cache_free(&cache); free(x); free(out); free(xs); free(ref); free(dense);
}

static void *load(int fd, const lmq_gguf_tensor *t) {
    void *p = malloc(t->nbytes); uint64_t got = 0;
    while (p && got < t->nbytes) { ssize_t n = pread(fd, (char *)p + got, t->nbytes - got, (off_t)(t->abs_offset + got)); if (n <= 0) return NULL; got += (uint64_t)n; }
    return p;
}
static float *dq(const lmq_gguf_tensor *t, const void *d) {
    size_t rb = lmq_gguf_row_bytes(t->type, t->dims[0]); uint64_t rows = t->nbytes / rb; float *f = malloc(rows * t->dims[0] * 4);
    for (uint64_t r = 0; r < rows; r++) if (!lmq_dequant_row(t->type, (const char *)d + r * rb, rb, f + r * t->dims[0], t->dims[0])) return NULL;
    return f;
}

static void real(const char *path) {
    int fd = open(path, O_RDONLY); const char *err; lmq_gguf *gf = lmq_gguf_open_fd(fd, &err);
    if (!gf) { printf("open failed\n"); fails++; return; }
    const lmq_gguf_tensor *tq = lmq_gguf_find(gf, "blk.3.attn_q.weight"), *tk = lmq_gguf_find(gf, "blk.3.attn_k.weight"), *tv = lmq_gguf_find(gf, "blk.3.attn_v.weight"),
        *to = lmq_gguf_find(gf, "blk.3.attn_output.weight"), *tqn = lmq_gguf_find(gf, "blk.3.attn_q_norm.weight"), *tkn = lmq_gguf_find(gf, "blk.3.attn_k_norm.weight"),
        *tiq = lmq_gguf_find(gf, "blk.3.indexer.q_proj.weight"), *tik = lmq_gguf_find(gf, "blk.3.indexer.k_proj.weight"), *tiqn = lmq_gguf_find(gf, "blk.3.indexer.q_norm.weight"), *tikn = lmq_gguf_find(gf, "blk.3.indexer.k_norm.weight");
    void *dq_ = load(fd, tq), *dk = load(fd, tk), *dv = load(fd, tv), *do_ = load(fd, to), *dqn = load(fd, tqn), *dkn = load(fd, tkn), *diq = load(fd, tiq), *dik = load(fd, tik), *diqn = load(fd, tiqn), *dikn = load(fd, tikn);
    float *qn = dq(tqn, dqn), *kn = dq(tkn, dkn), *iqn = dq(tiqn, diqn), *ikn = dq(tikn, dikn);
    lmq_attn a = { 2048, 16, 2, 256, 64, 1e7f, 1e-6f, { tq->type, tq->dims[1], tq->dims[0], dq_ }, { tk->type, tk->dims[1], tk->dims[0], dk },
                   { tv->type, tv->dims[1], tv->dims[0], dv }, { to->type, to->dims[1], to->dims[0], do_ }, qn, kn,
                   4, 512, 4, 128, { tiq->type, tiq->dims[1], tiq->dims[0], diq }, { tik->type, tik->dims[1], tik->dims[0], dik }, iqn, ikn, false, {0} };
    enum { T = 9, E = 2048 };
    lmq_attn_cache cache; CHECK(lmq_attn_cache_init(&a, &cache, 16), "cache init");
    float *x = malloc((size_t)T * E * 4), *out = malloc((size_t)T * E * 4);
    double *xs = malloc((size_t)T * E * 8), *ref = malloc((size_t)T * E * 8);
    fill(x, (size_t)T * E, 1.0); for (size_t i = 0; i < (size_t)T * E; i++) xs[i] = x[i];
    for (int t = 0; t < T; t++) CHECK(lmq_attn_forward(&a, &cache, (uint32_t)t, x + (size_t)t * E, out + (size_t)t * E), "real forward failed at %d", t);
    float *Wq = dq(tq, dq_), *Wk = dq(tk, dk), *Wv = dq(tv, dv), *Wo = dq(to, do_), *Iq = dq(tiq, diq), *Ik = dq(tik, dik);
    reference(&a, Wq, Wk, Wv, Wo, Iq, Ik, xs, T, 0, ref, NULL);
    double worst = 0; int fin = 1;
    for (int t = 0; t < T; t++) { double w = normwise(out + (size_t)t * E, ref + (size_t)t * E, E); if (w > worst) worst = w; for (int i = 0; i < E; i++) if (!isfinite(out[(size_t)t * E + i])) fin = 0; }
    CHECK(fin, "non-finite output"); CHECK(worst < 1e-4, "real attention differs (%g)", worst);
    printf("real blk.3 attention layer (Q5_K projections, BF16 indexer, 16 heads / 2 kv heads of 256, 4 indexer heads of 128), %d tokens through the pooled-key path, matches the double reference, worst %.2g\n", T, worst);
    lmq_attn_cache_free(&cache);
}

int main(int argc, char **argv) {
    synthetic();
    if (argc == 2) real(argv[1]);
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
