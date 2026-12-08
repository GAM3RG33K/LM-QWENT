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

static void reference(const lmq_attn *a, const float *Wq, const float *Wk, const float *Wv, const float *Wo, const double *xs, size_t T, double *outs) {
    const size_t H = a->n_head, KH = a->n_head_kv, D = a->dim, E = a->n_embd;
    double *K = malloc(T * KH * D * 8), *V = malloc(T * KH * D * 8), *Q = malloc(T * H * D * 8), *G = malloc(T * H * D * 8);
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
    }
    for (size_t t = 0; t < T; t++) {
        double *att = malloc(H * D * 8), *sc = malloc(T * 8);
        for (size_t h = 0; h < H; h++) {
            size_t kh = h / (H / KH); double mx = -1e300;
            for (size_t s = 0; s <= t; s++) { double d = 0; for (size_t i = 0; i < D; i++) d += Q[(t * H + h) * D + i] * K[(s * KH + kh) * D + i]; sc[s] = d / sqrt((double)D); if (sc[s] > mx) mx = sc[s]; }
            double z = 0; for (size_t s = 0; s <= t; s++) { sc[s] = exp(sc[s] - mx); z += sc[s]; }
            for (size_t i = 0; i < D; i++) { double o = 0; for (size_t s = 0; s <= t; s++) o += sc[s] / z * V[(s * KH + kh) * D + i]; att[h * D + i] = o * dsig(G[(t * H + h) * D + i]); }
        }
        dmat(Wo, E, H * D, att, outs + t * E);
        free(att); free(sc);
    }
    free(K); free(V); free(Q); free(G);
}

static double normwise(const float *a, const double *b, size_t n) {
    double mx = 1e-12, w = 0; for (size_t i = 0; i < n; i++) if (fabs(b[i]) > mx) mx = fabs(b[i]);
    for (size_t i = 0; i < n; i++) { double d = fabs((double)a[i] - b[i]) / mx; if (d > w) w = d; } return w;
}

static void synthetic(void) {
    enum { E = 24, H = 4, KH = 2, D = 16, RD = 8, T = 12 };
    float *Wq = malloc((size_t)H * D * 2 * E * 4), *Wk = malloc((size_t)KH * D * E * 4), *Wv = malloc((size_t)KH * D * E * 4), *Wo = malloc((size_t)E * H * D * 4), *qn = malloc(D * 4), *kn = malloc(D * 4);
    fill(Wq, (size_t)H * D * 2 * E, 0.5); fill(Wk, (size_t)KH * D * E, 0.5); fill(Wv, (size_t)KH * D * E, 0.5); fill(Wo, (size_t)E * H * D, 0.5); fill(qn, D, 0.5); fill(kn, D, 0.5);
    for (int i = 0; i < D; i++) { qn[i] += 1.0f; kn[i] += 1.0f; }
    lmq_attn a = { E, H, KH, D, RD, 64, 10000.0f, 1e-6f, { LMQ_TYPE_F32, (uint64_t)H * D * 2, E, (const uint8_t *)Wq }, { LMQ_TYPE_F32, (uint64_t)KH * D, E, (const uint8_t *)Wk },
                   { LMQ_TYPE_F32, (uint64_t)KH * D, E, (const uint8_t *)Wv }, { LMQ_TYPE_F32, E, (uint64_t)H * D, (const uint8_t *)Wo }, qn, kn };
    float *kc = calloc(64 * KH * D, 4), *vc = calloc(64 * KH * D, 4), x[T][E], out[T][E]; double xs[T * E], ref[T * E];
    for (int t = 0; t < T; t++) { fill(x[t], E, 1.0); for (int i = 0; i < E; i++) xs[t * E + i] = x[t][i]; }
    for (int t = 0; t < T; t++) CHECK(lmq_attn_forward(&a, kc, vc, (uint32_t)t, x[t], out[t]), "forward failed at %d", t);
    reference(&a, Wq, Wk, Wv, Wo, xs, T, ref);
    double worst = 0; for (int t = 0; t < T; t++) { double w = normwise(out[t], ref + t * E, E); if (w > worst) worst = w; }
    CHECK(worst < 1e-5, "attention differs (%g)", worst);
    /* context beyond the dense window is refused, not approximated */
    { lmq_attn lim = a; lim.window = 5; CHECK(!lmq_attn_forward(&lim, kc, vc, 5, x[0], out[0]), "position past the window accepted"); CHECK(lmq_attn_forward(&lim, kc, vc, 4, x[0], out[0]), "last in-window position refused"); }
    { lmq_attn bad = a; bad.n_head_kv = 3; CHECK(!lmq_attn_forward(&bad, kc, vc, 0, x[0], out[0]), "head count not divisible accepted"); }
    { lmq_attn bad = a; bad.wo.cols = 1; CHECK(!lmq_attn_forward(&bad, kc, vc, 0, x[0], out[0]), "bad wo shape accepted"); }
    printf("synthetic: %d tokens, %d heads over %d kv heads, partial rotary %d of %d dims, engine vs whole-sequence double reference, worst %.2g\n", T, H, KH, RD, D, worst);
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
        *to = lmq_gguf_find(gf, "blk.3.attn_output.weight"), *tqn = lmq_gguf_find(gf, "blk.3.attn_q_norm.weight"), *tkn = lmq_gguf_find(gf, "blk.3.attn_k_norm.weight");
    void *dq_ = load(fd, tq), *dk = load(fd, tk), *dv = load(fd, tv), *do_ = load(fd, to), *dqn = load(fd, tqn), *dkn = load(fd, tkn);
    float *qn = dq(tqn, dqn), *kn = dq(tkn, dkn);
    lmq_attn a = { 2048, 16, 2, 256, 64, 2048, 1e7f, 1e-6f, { tq->type, tq->dims[1], tq->dims[0], dq_ }, { tk->type, tk->dims[1], tk->dims[0], dk },
                   { tv->type, tv->dims[1], tv->dims[0], dv }, { to->type, to->dims[1], to->dims[0], do_ }, qn, kn };
    enum { T = 5, E = 2048 };
    float *kc = calloc(8 * 512, 4), *vc = calloc(8 * 512, 4), *x = malloc((size_t)T * E * 4), *out = malloc((size_t)T * E * 4);
    double *xs = malloc((size_t)T * E * 8), *ref = malloc((size_t)T * E * 8);
    fill(x, (size_t)T * E, 1.0); for (size_t i = 0; i < (size_t)T * E; i++) xs[i] = x[i];
    for (int t = 0; t < T; t++) CHECK(lmq_attn_forward(&a, kc, vc, (uint32_t)t, x + (size_t)t * E, out + (size_t)t * E), "real forward failed at %d", t);
    float *Wq = dq(tq, dq_), *Wk = dq(tk, dk), *Wv = dq(tv, dv), *Wo = dq(to, do_);
    reference(&a, Wq, Wk, Wv, Wo, xs, T, ref);
    double worst = 0; int fin = 1;
    for (int t = 0; t < T; t++) { double w = normwise(out + (size_t)t * E, ref + (size_t)t * E, E); if (w > worst) worst = w; for (int i = 0; i < E; i++) if (!isfinite(out[(size_t)t * E + i])) fin = 0; }
    CHECK(fin, "non-finite output"); CHECK(worst < 1e-4, "real attention differs (%g)", worst);
    printf("real blk.3 attention layer (Q5_K projections, 16 heads / 2 kv heads of 256, rope 64 dims at base 1e7), %d tokens, matches the double reference, worst %.2g\n", T, worst);
}

int main(int argc, char **argv) {
    synthetic();
    if (argc == 2) real(argv[1]);
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
