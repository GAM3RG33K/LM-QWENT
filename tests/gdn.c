/* Gated DeltaNet layer. A double-precision reference written from the textbook
 * orientation (state S[i][j], not the transposed storage the engine uses) and as a
 * whole-sequence batch, against the engine's token-at-a-time streaming code.
 * Synthetic sizes first, then real blk.0 tensors.  Usage: test-gdn [shard1.gguf] */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gdn.h"
#include "gguf.h"
#include "iquant.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
static uint64_t rng = 0xABCDEF0123456789ull;
static double urand(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0; }
static void fill(float *p, size_t n, double s) { for (size_t i = 0; i < n; i++) p[i] = (float)(urand() * s); }
static double dsig(double x) { return 1 / (1 + exp(-x)); }
static double dsilu(double x) { return x / (1 + exp(-x)); }
static void dmat(const float *w, size_t rows, size_t cols, const double *x, double *y) {
    for (size_t r = 0; r < rows; r++) { double a = 0; for (size_t c = 0; c < cols; c++) a += (double)w[r * cols + c] * x[c]; y[r] = a; }
}

/* batch reference over T tokens; weights as plain float matrices */
static void reference(const lmq_gdn *g, const float *Wqkvz, const float *Wba, const float *Wout, const double *xs, size_t T, double *outs) {
    const size_t Hk = g->heads_k, Hv = g->heads_v, D = g->dim, K = g->conv_kernel, C = lmq_gdn_conv_channels(g), Z = Hv * D, E = g->n_embd;
    double *qkv = malloc(T * (C + Z) * 8), *ba = malloc(T * 2 * Hv * 8);
    for (size_t t = 0; t < T; t++) { dmat(Wqkvz, C + Z, E, xs + t * E, qkv + t * (C + Z)); dmat(Wba, 2 * Hv, E, xs + t * E, ba + t * 2 * Hv); }
    /* S[h][i][j]: i indexes k, j indexes v (textbook orientation) */
    double *S = calloc(Hv * D * D, 8), *conv = malloc(C * 8), *o = malloc(Z * 8);
    for (size_t t = 0; t < T; t++) {
        for (size_t c = 0; c < C; c++) {
            double acc = 0;
            for (size_t k = 0; k < K; k++) { long src = (long)t - (long)(K - 1 - k); if (src >= 0) acc += qkv[src * (C + Z) + c] * g->conv_w[c * K + k]; }
            conv[c] = dsilu(acc);
        }
        for (size_t h = 0; h < 2 * Hk; h++) { double ss = 0; for (size_t i = 0; i < D; i++) ss += conv[h * D + i] * conv[h * D + i]; double inv = 1 / sqrt(ss + g->eps); for (size_t i = 0; i < D; i++) conv[h * D + i] *= inv; }
        for (size_t h = 0; h < Hv; h++) {
            double beta = dsig(ba[t * 2 * Hv + h]);
            double sp = ba[t * 2 * Hv + Hv + h] + g->dt_bias[h]; sp = log1p(exp(sp));
            double decay = exp(sp * g->a[h]);
            const double *q = conv + (h % Hk) * D, *k = conv + Hk * D + (h % Hk) * D, *v = conv + 2 * Hk * D + h * D;
            double *Sh = S + h * D * D;
            for (size_t i = 0; i < D * D; i++) Sh[i] *= decay;
            double d[256];
            for (size_t j = 0; j < D; j++) { double kv = 0; for (size_t i = 0; i < D; i++) kv += Sh[i * D + j] * k[i]; d[j] = (v[j] - kv) * beta; }
            for (size_t i = 0; i < D; i++) for (size_t j = 0; j < D; j++) Sh[i * D + j] += k[i] * d[j];
            for (size_t j = 0; j < D; j++) { double a = 0; for (size_t i = 0; i < D; i++) a += Sh[i * D + j] * q[i]; o[h * D + j] = a / sqrt((double)D); }
        }
        for (size_t h = 0; h < Hv; h++) {
            double ss = 0; for (size_t i = 0; i < D; i++) ss += o[h * D + i] * o[h * D + i];
            double inv = 1 / sqrt(ss / D + g->eps);
            for (size_t i = 0; i < D; i++) o[h * D + i] = o[h * D + i] * inv * g->norm[i] * dsig(qkv[t * (C + Z) + C + h * D + i]);
        }
        dmat(Wout, E, Z, o, outs + t * E);
    }
    free(qkv); free(ba); free(S); free(conv); free(o);
}

static double normwise(const float *a, const double *b, size_t n) {
    double mx = 1e-12, w = 0; for (size_t i = 0; i < n; i++) if (fabs(b[i]) > mx) mx = fabs(b[i]);
    for (size_t i = 0; i < n; i++) { double d = fabs((double)a[i] - b[i]) / mx; if (d > w) w = d; } return w;
}

static void synthetic(void) {
    enum { E = 20, HK = 2, HV = 4, D = 8, K = 4, T = 14 };
    lmq_gdn g = { E, HK, HV, D, K, 1e-6f, {0}, {0}, NULL, NULL, NULL, NULL, {0} };
    const size_t C = lmq_gdn_conv_channels(&g), Z = HV * D;
    float *Wqkvz = malloc((C + Z) * E * 4), *Wba = malloc(2 * HV * E * 4), *Wout = malloc((size_t)E * Z * 4), *cw = malloc(C * K * 4), *dt = malloc(HV * 4), *a = malloc(HV * 4), *nm = malloc(D * 4);
    fill(Wqkvz, (C + Z) * E, 0.6); fill(Wba, 2 * HV * E, 0.6); fill(Wout, (size_t)E * Z, 0.6); fill(cw, C * K, 0.8); fill(dt, HV, 1.0);
    for (int i = 0; i < HV; i++) a[i] = -(float)(0.2 + fabs(urand())); fill(nm, D, 0.5); for (int i = 0; i < D; i++) nm[i] += 1.0f;
    g.qkvz = (lmq_weight){ LMQ_TYPE_F32, C + Z, E, (const uint8_t *)Wqkvz }; g.beta_alpha = (lmq_weight){ LMQ_TYPE_F32, 2 * HV, E, (const uint8_t *)Wba };
    g.out = (lmq_weight){ LMQ_TYPE_F32, E, Z, (const uint8_t *)Wout }; g.conv_w = cw; g.dt_bias = dt; g.a = a; g.norm = nm;
    float *state = calloc(lmq_gdn_state_floats(&g), 4), x[T][E]; double xs[T * E], ref[T * E]; float out[T][E];
    for (int t = 0; t < T; t++) { fill(x[t], E, 1.0); for (int i = 0; i < E; i++) xs[t * E + i] = x[t][i]; }
    for (int t = 0; t < T; t++) CHECK(lmq_gdn_forward(&g, state, x[t], out[t]), "forward failed at %d", t);
    reference(&g, Wqkvz, Wba, Wout, xs, T, ref);
    double worst = 0; for (int t = 0; t < T; t++) { double w = normwise(out[t], ref + t * E, E); if (w > worst) worst = w; }
    CHECK(worst < 1e-5, "gdn differs (%g)", worst);
    { lmq_gdn bad = g; bad.out.cols = Z - 1; float o2[E]; CHECK(!lmq_gdn_forward(&bad, state, x[0], o2), "bad shape accepted"); }
    { lmq_gdn bad = g; bad.heads_v = 3; float o2[E]; CHECK(!lmq_gdn_forward(&bad, state, x[0], o2), "heads_v not a multiple of heads_k accepted"); }
    printf("synthetic: %d-token sequence (conv kernel %d, %d k heads shared by %d v heads) streaming engine vs textbook batch reference, worst %.2g relative to max magnitude\n", T, K, HK, HV, worst);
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
    const lmq_gguf_tensor *tq = lmq_gguf_find(gf, "blk.0.attn_qkv_gate.weight"), *tb = lmq_gguf_find(gf, "blk.0.ssm_beta_alpha.weight"), *tc = lmq_gguf_find(gf, "blk.0.ssm_conv1d.weight"),
        *tdt = lmq_gguf_find(gf, "blk.0.ssm_dt.bias"), *ta = lmq_gguf_find(gf, "blk.0.ssm_a"), *tn = lmq_gguf_find(gf, "blk.0.ssm_norm.weight"), *to = lmq_gguf_find(gf, "blk.0.ssm_out.weight");
    void *dqk = load(fd, tq), *dba = load(fd, tb), *dcw = load(fd, tc), *ddt = load(fd, tdt), *da = load(fd, ta), *dn = load(fd, tn), *dout = load(fd, to);
    float *cw = dq(tc, dcw), *dt = dq(tdt, ddt), *a = dq(ta, da), *nm = dq(tn, dn);
    lmq_gdn g = { 2048, 16, 32, 128, 4, 1e-6f, { tq->type, tq->dims[1], tq->dims[0], dqk }, { tb->type, tb->dims[1], tb->dims[0], dba }, cw, dt, a, nm, { to->type, to->dims[1], to->dims[0], dout } };
    const size_t E = 2048; enum { T = 6 };
    float *state = calloc(lmq_gdn_state_floats(&g), 4), *x = malloc((size_t)T * E * 4), *out = malloc((size_t)T * E * 4);
    double *xs = malloc((size_t)T * E * 8), *ref = malloc((size_t)T * E * 8);
    fill(x, (size_t)T * E, 1.0); for (size_t i = 0; i < (size_t)T * E; i++) xs[i] = x[i];
    for (int t = 0; t < T; t++) CHECK(lmq_gdn_forward(&g, state, x + (size_t)t * E, out + (size_t)t * E), "real forward failed at %d", t);
    float *Wqkvz = dq(tq, dqk), *Wba = dq(tb, dba), *Wout = dq(to, dout);
    reference(&g, Wqkvz, Wba, Wout, xs, T, ref);
    double worst = 0; int fin = 1;
    for (int t = 0; t < T; t++) { double w = normwise(out + (size_t)t * E, ref + (size_t)t * E, E); if (w > worst) worst = w; for (size_t i = 0; i < E; i++) if (!isfinite(out[(size_t)t * E + i])) fin = 0; }
    CHECK(fin, "non-finite output");
    CHECK(worst < 1e-4, "real gdn differs (%g)", worst);
    printf("real blk.0 gated delta-net layer (Q4_K qkv+z and out, Q8_0 beta/alpha, F16 conv, 32 heads of 128), %d tokens, matches the double reference, worst %.2g; state %.1f MB\n", T, worst, (double)lmq_gdn_state_floats(&g) * 4 / 1e6);
}

int main(int argc, char **argv) {
    synthetic();
    if (argc == 2) real(argv[1]);
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
