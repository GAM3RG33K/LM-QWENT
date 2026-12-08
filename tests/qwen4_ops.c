/* Residual-stream and per-layer-embedding ops. Part 1: random F32 weights against
 * an independent double-precision reference written in batch form (the engine
 * works one token at a time, so this also proves streaming equals batch).
 * Part 2 (optional shard path): real checkpoint tensors through the real codecs.
 * Usage: test-qwen4-ops [shard1.gguf shard2.gguf] */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf.h"
#include "iquant.h"
#include "qwen4_ops.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static double urand(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0; }
static void fill(float *p, size_t n, double scale) { for (size_t i = 0; i < n; i++) p[i] = (float)(urand() * scale); }

static double dsilu(double x) { return x / (1.0 + exp(-x)); }
static double dsig(double x) { return 1.0 / (1.0 + exp(-x)); }

/* double reference helpers on float weights stored as F32 matrices */
static void ref_matvec(const float *w, size_t rows, size_t cols, const double *x, double *y) {
    for (size_t r = 0; r < rows; r++) { double a = 0; for (size_t c = 0; c < cols; c++) a += (double)w[r * cols + c] * x[c]; y[r] = a; }
}
static void ref_gnorm(const double *x, const float *g, size_t E, size_t hc, double eps, double *o) {
    for (size_t s = 0; s < hc; s++) {
        double ss = 0; for (size_t e = 0; e < E; e++) ss += x[s * E + e] * x[s * E + e];
        double sc = 1.0 / sqrt(ss / (double)E + eps);
        for (size_t e = 0; e < E; e++) o[s * E + e] = x[s * E + e] * sc * g[s * E + e];
    }
}

/* Largest error relative to the vector's largest magnitude (norm-wise), so
 * near-zero elements do not turn float rounding into a large ratio. */
static double worst_rel(const float *a, const double *b, size_t n) {
    double mx = 1e-12, w = 0;
    for (size_t i = 0; i < n; i++) if (fabs(b[i]) > mx) mx = fabs(b[i]);
    for (size_t i = 0; i < n; i++) { double d = fabs((double)a[i] - b[i]) / mx; if (d > w) w = d; }
    return w;
}

static void synthetic(void) {
    enum { E = 24, HC = 4, L = 6, K = 4, D = 3, T = 20, EMB = 32 };
    const size_t hd = (size_t)E * HC;
    const double eps = 1e-6;
    float *wn = malloc(hd * 4), *wdi = malloc((L + HC) * hd * 4), *wup = malloc(hd * L * 4);
    fill(wn, hd, 1.0); for (size_t i = 0; i < hd; i++) wn[i] += 1.5f; fill(wdi, (L + HC) * hd, 0.2); fill(wup, hd * L, 0.5);
    lmq_hc_mix_weights hw = { E, HC, L, (float)eps, wn, { LMQ_TYPE_F32, L + HC, hd, (const uint8_t *)wdi }, { 0, 0, 0, NULL }, { LMQ_TYPE_F32, hd, L, (const uint8_t *)wup } };

    /* hc_mix + hc_combine over T tokens */
    for (int t = 0; t < T; t++) {
        float st[HC * E], mixed[E], inj[HC]; double x[HC * E], xn[HC * E], lo[L + HC], gate[HC * E];
        fill(st, hd, 2.0); for (size_t i = 0; i < hd; i++) x[i] = st[i];
        CHECK(lmq_hc_mix(&hw, st, mixed, inj), "hc_mix failed");
        ref_gnorm(x, wn, E, HC, eps, xn);
        ref_matvec(wdi, L + HC, hd, xn, lo);
        for (int i = 0; i < L + HC; i++) lo[i] /= HC;
        double inj_ref[HC]; for (int i = 0; i < HC; i++) inj_ref[i] = lo[L + i];
        double lo2[L]; for (int i = 0; i < L; i++) lo2[i] = dsilu(lo[i]);
        ref_matvec(wup, hd, L, lo2, gate);
        double mref[E];
        for (int e = 0; e < E; e++) { double a = 0; for (int s = 0; s < HC; s++) a += xn[s * E + e] * dsig(gate[s * E + e]); mref[e] = a / HC; }
        CHECK(worst_rel(mixed, mref, E) < 2e-5, "hc_mix mixed differs (%g)", worst_rel(mixed, mref, E));
        CHECK(worst_rel(inj, inj_ref, HC) < 2e-5, "hc_mix inject differs");
        float blk[E]; fill(blk, E, 1.0);
        float st2[HC * E]; memcpy(st2, st, sizeof st2);
        lmq_hc_combine(st2, blk, inj, E, HC);
        double cref[HC * E];
        for (int s = 0; s < HC; s++) for (int e = 0; e < E; e++) cref[s * E + e] = x[s * E + e] + (double)blk[e] * 2.0 * dsig(inj[s]);
        CHECK(worst_rel(st2, cref, hd) < 2e-5, "hc_combine differs");
    }

    /* head variant: separate down, no inject */
    float *wd = malloc(L * hd * 4); fill(wd, L * hd, 0.2);
    lmq_hc_mix_weights hh = hw; hh.down_inject.data = NULL; hh.down = (lmq_weight){ LMQ_TYPE_F32, L, hd, (const uint8_t *)wd };
    { float st[HC * E], mixed[E]; double x[HC * E], xn[HC * E], lo[L], gate[HC * E], mref[E];
      fill(st, hd, 2.0); for (size_t i = 0; i < hd; i++) x[i] = st[i];
      CHECK(lmq_hc_mix(&hh, st, mixed, NULL), "head hc_mix failed");
      ref_gnorm(x, wn, E, HC, eps, xn); ref_matvec(wd, L, hd, xn, lo);
      for (int i = 0; i < L; i++) lo[i] = dsilu(lo[i] / HC);
      ref_matvec(wup, hd, L, lo, gate);
      for (int e = 0; e < E; e++) { double a = 0; for (int s = 0; s < HC; s++) a += xn[s * E + e] * dsig(gate[s * E + e]); mref[e] = a / HC; }
      CHECK(worst_rel(mixed, mref, E) < 2e-5, "head hc_mix differs"); }

    /* wrong shapes are refused */
    { lmq_hc_mix_weights bad = hw; bad.down_inject.rows = L; float st[HC * E] = {0}, m[E], i[HC];
      CHECK(!lmq_hc_mix(&bad, st, m, i), "bad shape accepted"); }

    /* PLE over a T-token sequence: streaming vs batch reference */
    float *wk = malloc(hd * EMB * 4), *wv = malloc((size_t)E * EMB * 4), *nk = malloc(hd * 4), *nq = malloc(hd * 4), *nc = malloc(hd * 4), *cw = malloc(hd * K * 4);
    fill(wk, hd * EMB, 0.3); fill(wv, (size_t)E * EMB, 0.3);
    fill(nk, hd, 1.0); fill(nq, hd, 1.0); fill(nc, hd, 1.0); fill(cw, hd * K, 0.6);
    for (size_t i = 0; i < hd; i++) { nk[i] += 1.5f; nq[i] += 1.5f; nc[i] += 1.5f; }
    lmq_ple_weights pw = { E, HC, K, D, (float)eps, { LMQ_TYPE_F32, hd, EMB, (const uint8_t *)wk }, { LMQ_TYPE_F32, E, EMB, (const uint8_t *)wv }, nk, nq, nc, cw };
    float *hist = calloc(lmq_ple_history_floats(&pw), 4);
    float (*emb)[EMB] = malloc(sizeof(float[T][EMB])), (*hid)[HC * E] = malloc(sizeof(float[T][HC * E])), (*stream)[HC * E] = malloc(sizeof(float[T][HC * E]));
    for (int t = 0; t < T; t++) { fill(emb[t], EMB, 1.0); fill(hid[t], hd, 1.5); memcpy(stream[t], hid[t], hd * 4); }
    for (int t = 0; t < T; t++) CHECK(lmq_ple_apply(&pw, emb[t], hist, stream[t]), "ple_apply failed at %d", t);

    double (*normd)[HC * E] = malloc(sizeof(double[T][HC * E])), (*gatedd)[HC * E] = malloc(sizeof(double[T][HC * E]));
    for (int t = 0; t < T; t++) {
        double ed[EMB], key[HC * E], val[E], kn[HC * E], hd_[HC * E], qn[HC * E];
        for (int i = 0; i < EMB; i++) ed[i] = emb[t][i];
        ref_matvec(wk, hd, EMB, ed, key); ref_matvec(wv, E, EMB, ed, val);
        ref_gnorm(key, nk, E, HC, eps, kn);
        for (size_t i = 0; i < hd; i++) hd_[i] = hid[t][i];
        ref_gnorm(hd_, nq, E, HC, eps, qn);
        for (int s = 0; s < HC; s++) {
            double dot = 0; for (int e = 0; e < E; e++) dot += kn[s * E + e] * qn[s * E + e];
            dot /= sqrt((double)E);
            double mag = sqrt(fmax(fabs(dot), 1e-6)), g = dsig((dot > 0 ? 1.0 : dot < 0 ? -1.0 : 0.0) * mag);
            for (int e = 0; e < E; e++) gatedd[t][s * E + e] = val[e] * g;
        }
        ref_gnorm(gatedd[t], nc, E, HC, eps, normd[t]);
    }
    double worst = 0;
    for (int t = 0; t < T; t++) {
        double want[HC * E];
        for (size_t c = 0; c < hd; c++) {
            double acc = 0;
            for (int k = 0; k < K; k++) { int src = t - (K - 1 - k) * D; if (src >= 0) acc += (double)cw[c * K + k] * normd[src][c]; }
            want[c] = hid[t][c] + gatedd[t][c] + dsilu(acc);
        }
        double w = worst_rel(stream[t], want, hd); if (w > worst) worst = w;
    }
    CHECK(worst < 5e-5, "ple differs from batch reference (worst rel %g)", worst);
    printf("synthetic: hc_mix, hc_combine, head mix and %d-token PLE (K=%d, dilation=%d) match the double reference, worst PLE error relative to max magnitude %.2g\n", T, K, D, worst);
    free(wn); free(wdi); free(wup); free(wd); free(wk); free(wv); free(nk); free(nq); free(nc); free(cw); free(hist);
    free(emb); free(hid); free(stream); free(normd); free(gatedd);
}

static void *load_tensor(int fd, const lmq_gguf_tensor *t) {
    void *p = malloc(t->nbytes);
    uint64_t got = 0;
    while (p && got < t->nbytes) { ssize_t n = pread(fd, (char *)p + got, t->nbytes - got > (1u << 30) ? (1u << 30) : t->nbytes - got, (off_t)(t->abs_offset + got)); if (n <= 0) { free(p); return NULL; } got += (uint64_t)n; }
    return p;
}

static float *dequant_all(const lmq_gguf_tensor *t, const void *data) {
    size_t rb = lmq_gguf_row_bytes(t->type, t->dims[0]);
    uint64_t rows = t->nbytes / rb;
    float *f = malloc(rows * t->dims[0] * 4);
    for (uint64_t r = 0; r < rows; r++) if (!lmq_dequant_row(t->type, (const char *)data + r * rb, rb, f + r * t->dims[0], t->dims[0])) return NULL;
    return f;
}

static void real(const char *p1, const char *p2) {
    int fd1 = open(p1, O_RDONLY), fd2 = open(p2, O_RDONLY);
    const char *err;
    lmq_gguf *g1 = lmq_gguf_open_fd(fd1, &err), *g2 = lmq_gguf_open_fd(fd2, &err);
    if (!g1 || !g2) { printf("open failed\n"); fails++; return; }
    const uint32_t E = 2048, HC = 4, L = 256;
    const size_t hd = (size_t)E * HC;
    const lmq_gguf_tensor *tn = lmq_gguf_find(g1, "blk.0.hc_attn_norm.weight"), *td = lmq_gguf_find(g1, "blk.0.hc_attn_down_inject.weight"), *tu = lmq_gguf_find(g1, "blk.0.hc_attn_up.weight");
    void *dn = load_tensor(fd1, tn), *dd = load_tensor(fd1, td), *du = load_tensor(fd1, tu);
    float *gamma = dequant_all(tn, dn);
    lmq_hc_mix_weights hw = { E, HC, L, 1e-6f, gamma, { td->type, td->dims[1], td->dims[0], dd }, { 0, 0, 0, NULL }, { tu->type, tu->dims[1], tu->dims[0], du } };
    float *st = malloc(hd * 4), *mixed = malloc(E * 4), inj[4];
    fill(st, hd, 1.0);
    CHECK(lmq_hc_mix(&hw, st, mixed, inj), "real hc_mix failed");
    double xs[8192], xn[8192], lo[260], gate[8192];
    for (size_t i = 0; i < hd; i++) xs[i] = st[i];
    ref_gnorm(xs, gamma, E, HC, 1e-6, xn);
    float *fd = dequant_all(td, dd), *fu = dequant_all(tu, du);
    ref_matvec(fd, 260, hd, xn, lo); for (int i = 0; i < 260; i++) lo[i] /= HC;
    double lo2[L]; for (int i = 0; i < (int)L; i++) lo2[i] = dsilu(lo[i]);
    ref_matvec(fu, hd, L, lo2, gate);
    double mref[2048], iref[4];
    for (uint32_t e = 0; e < E; e++) { double a = 0; for (int s = 0; s < 4; s++) a += xn[s * E + e] * dsig(gate[s * E + e]); mref[e] = a / 4; }
    for (int i = 0; i < 4; i++) iref[i] = lo[L + i];
    double wm = worst_rel(mixed, mref, E);
    CHECK(wm < 1e-4, "real hc_mix differs (%g)", wm);
    CHECK(worst_rel(inj, iref, 4) < 1e-4, "real hc_mix inject differs");
    int finite = 1; for (uint32_t e = 0; e < E; e++) if (!isfinite(mixed[e])) finite = 0;
    CHECK(finite, "non-finite output from real weights");
    printf("real blk.0 attention hc_mix (Q8_0 down/inject, Q4_K up, real gamma) matches reference, worst error relative to max magnitude %.2g\n", wm);

    /* PLE on real layer-1 tensors, 8 tokens, vs dequantized double reference */
    const lmq_gguf_tensor *tk = lmq_gguf_find(g1, "blk.1.ple_key.weight"), *tv = lmq_gguf_find(g1, "blk.1.ple_value.weight"), *tc = lmq_gguf_find(g1, "blk.1.ple_conv1d.weight"),
        *nk = lmq_gguf_find(g1, "blk.1.ple_norm_key.weight"), *nq = lmq_gguf_find(g1, "blk.1.ple_norm_query.weight"), *nc = lmq_gguf_find(g1, "blk.1.ple_norm_conv.weight");
    void *dk = load_tensor(fd1, tk), *dv = load_tensor(fd1, tv), *dc = load_tensor(fd1, tc), *dnk = load_tensor(fd1, nk), *dnq = load_tensor(fd1, nq), *dnc = load_tensor(fd1, nc);
    float *cwf = dequant_all(tc, dc), *gk = dequant_all(nk, dnk), *gq = dequant_all(nq, dnq), *gc = dequant_all(nc, dnc);
    lmq_ple_weights pw = { E, HC, 4, 3, 1e-6f, { tk->type, tk->dims[1], tk->dims[0], dk }, { tv->type, tv->dims[1], tv->dims[0], dv }, gk, gq, gc, cwf };
    enum { T = 8, EMB = 2048 };
    float *hist = calloc(lmq_ple_history_floats(&pw), 4);
    float *emb = malloc((size_t)T * EMB * 4), *hid = malloc((size_t)T * hd * 4), *out = malloc((size_t)T * hd * 4);
    fill(emb, (size_t)T * EMB, 0.5); fill(hid, (size_t)T * hd, 1.0); memcpy(out, hid, (size_t)T * hd * 4);
    for (int t = 0; t < T; t++) CHECK(lmq_ple_apply(&pw, emb + (size_t)t * EMB, hist, out + (size_t)t * hd), "real ple failed");
    float *fk = dequant_all(tk, dk), *fv = dequant_all(tv, dv);
    double *nd = malloc((size_t)T * hd * 8), *gd = malloc((size_t)T * hd * 8);
    for (int t = 0; t < T; t++) {
        double ed[EMB], key[8192], val[2048], kn[8192], hh[8192], qn[8192];
        for (int i = 0; i < EMB; i++) ed[i] = emb[(size_t)t * EMB + i];
        ref_matvec(fk, hd, EMB, ed, key); ref_matvec(fv, E, EMB, ed, val);
        ref_gnorm(key, gk, E, HC, 1e-6, kn);
        for (size_t i = 0; i < hd; i++) hh[i] = hid[(size_t)t * hd + i];
        ref_gnorm(hh, gq, E, HC, 1e-6, qn);
        for (int s = 0; s < 4; s++) {
            double dot = 0; for (uint32_t e = 0; e < E; e++) dot += kn[s * E + e] * qn[s * E + e];
            dot /= sqrt((double)E);
            double g = dsig((dot > 0 ? 1.0 : dot < 0 ? -1.0 : 0.0) * sqrt(fmax(fabs(dot), 1e-6)));
            for (uint32_t e = 0; e < E; e++) gd[(size_t)t * hd + s * E + e] = val[e] * g;
        }
        ref_gnorm(gd + (size_t)t * hd, gc, E, HC, 1e-6, nd + (size_t)t * hd);
    }
    double worst = 0;
    for (int t = 0; t < T; t++) {
        double want[8192];
        for (size_t c = 0; c < hd; c++) {
            double acc = 0;
            for (int k = 0; k < 4; k++) { int src = t - (3 - k) * 3; if (src >= 0) acc += (double)cwf[c * 4 + k] * nd[(size_t)src * hd + c]; }
            want[c] = hid[(size_t)t * hd + c] + gd[(size_t)t * hd + c] + dsilu(acc);
        }
        double w = worst_rel(out + (size_t)t * hd, want, hd); if (w > worst) worst = w;
    }
    CHECK(worst < 1e-3, "real PLE differs (worst rel %g)", worst);
    {   /* PLE embedding gather: 16 head rows of 128 floats from the 160M-row IQ4_NL table, never loading it */
        const lmq_gguf_tensor *pt = lmq_gguf_find(g2, "per_layer_token_embd.weight");
        uint32_t rows[16] = { 0, 1, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 160003583 };
        float *g = malloc(16 * 128 * 4), *one = malloc(128 * 4);
        CHECK(pt && lmq_gather_rows(fd2, pt, rows, 16, g), "gather failed");
        int fin = 1; for (int i = 0; i < 16 * 128; i++) if (!isfinite(g[i])) fin = 0;
        CHECK(fin, "non-finite gathered values");
        for (int i = 0; i < 16; i++) { CHECK(lmq_gather_rows(fd2, pt, &rows[i], 1, one) && memcmp(one, g + i * 128, 128 * 4) == 0, "row %d differs when gathered alone", i); }
        uint32_t bad = 160003584;
        CHECK(!lmq_gather_rows(fd2, pt, &bad, 1, one), "row past end accepted");
        CHECK(!lmq_gather_rows(fd2, lmq_gguf_find(g1, "blk.0.ffn_gate_exps.weight"), rows, 1, one), "3D tensor accepted");
        printf("PLE row gather: 16 rows (first, last, head offsets) read by byte range without loading the table; row past the end and 3D tensors refused\n");
        free(g); free(one);
    }
    printf("real layer-1 PLE (BF16 key/value, F16 conv, real norms), 8 tokens, matches double reference, worst error relative to max magnitude %.2g\n", worst);
}

int main(int argc, char **argv) {
    synthetic();
    if (argc == 3) real(argv[1], argv[2]);
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
