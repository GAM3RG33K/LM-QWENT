/* MoE feed-forward: synthetic F32 weights against a double reference that uses the
 * reference graph's formulation (softmax over all experts, top-k, divide by the
 * selected sum), then real blk.0 tensors with experts fetched by byte range.
 * Usage: test-moe [shard1.gguf] */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf.h"
#include "iquant.h"
#include "moe.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
static uint64_t rng = 0x1234567887654321ull;
static double urand(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0; }
static void fill(float *p, size_t n, double s) { for (size_t i = 0; i < n; i++) p[i] = (float)(urand() * s); }
static double dsilu(double x) { return x / (1 + exp(-x)); }
static double dsig(double x) { return 1 / (1 + exp(-x)); }

static void dmat(const float *w, size_t rows, size_t cols, const double *x, double *y) {
    for (size_t r = 0; r < rows; r++) { double a = 0; for (size_t c = 0; c < cols; c++) a += (double)w[r * cols + c] * x[c]; y[r] = a; }
}

/* reference: softmax over all logits, top-k (lower id wins ties), divide by selected sum */
static void ref_moe(const float *router, const float *gate, const float *up, const float *down, const float *sgi, const float *sg, const float *su, const float *sd,
                    size_t E, size_t NE, size_t K, size_t FF, size_t SFF, const double *x, double *out, size_t *chosen) {
    double *lg = malloc(NE * 8), *p = malloc(NE * 8);
    dmat(router, NE, E, x, lg);
    double mx = lg[0]; for (size_t i = 1; i < NE; i++) if (lg[i] > mx) mx = lg[i];
    double z = 0; for (size_t i = 0; i < NE; i++) { p[i] = exp(lg[i] - mx); z += p[i]; }
    for (size_t i = 0; i < NE; i++) p[i] /= z;
    int *used = calloc(NE, sizeof *used);
    double sum = 0; size_t sel[64];
    for (size_t k = 0; k < K; k++) { size_t b = NE; for (size_t i = 0; i < NE; i++) if (!used[i] && (b == NE || p[i] > p[b])) b = i; used[b] = 1; sel[k] = b; sum += p[b]; chosen[k] = b; }
    for (size_t e = 0; e < E; e++) out[e] = 0;
    double *g = malloc(FF * 8), *u = malloc(FF * 8), *y = malloc(E * 8);
    for (size_t k = 0; k < K; k++) {
        size_t e = sel[k];
        dmat(gate + e * FF * E, FF, E, x, g); dmat(up + e * FF * E, FF, E, x, u);
        for (size_t i = 0; i < FF; i++) g[i] = dsilu(g[i]) * u[i];
        dmat(down + e * E * FF, E, FF, g, y);
        for (size_t i = 0; i < E; i++) out[i] += p[e] / fmax(sum, 6.103515625e-5) * y[i];
    }
    if (sgi) {
        double gt; dmat(sgi, 1, E, x, &gt);
        double *sg_ = malloc(SFF * 8), *su_ = malloc(SFF * 8);
        dmat(sg, SFF, E, x, sg_); dmat(su, SFF, E, x, su_);
        for (size_t i = 0; i < SFF; i++) sg_[i] = dsilu(sg_[i]) * su_[i];
        dmat(sd, E, SFF, sg_, y);
        for (size_t i = 0; i < E; i++) out[i] += y[i] * dsig(gt);
        free(sg_); free(su_);
    }
    free(lg); free(p); free(used); free(g); free(u); free(y);
}

typedef struct { const float *gate, *up, *down; size_t E, FF; float *scratch; } synth;
/* copies into one shared scratch buffer, like the real cache: a fetched weight is
 * only valid until the next fetch, so a caller that holds two at once fails here */
static bool synth_fetch(void *c, int which, uint32_t e, lmq_weight *o) {
    synth *s = c;
    size_t n = s->E * s->FF;
    const float *src = which == LMQ_EXPERT_DOWN ? s->down + (size_t)e * n : (which == LMQ_EXPERT_GATE ? s->gate : s->up) + (size_t)e * n;
    memcpy(s->scratch, src, n * sizeof *src);
    *o = which == LMQ_EXPERT_DOWN ? (lmq_weight){ LMQ_TYPE_F32, s->E, s->FF, (const uint8_t *)s->scratch }
                                  : (lmq_weight){ LMQ_TYPE_F32, s->FF, s->E, (const uint8_t *)s->scratch };
    return true;
}

static double normwise(const float *a, const double *b, size_t n) {
    double mx = 1e-12, w = 0; for (size_t i = 0; i < n; i++) if (fabs(b[i]) > mx) mx = fabs(b[i]);
    for (size_t i = 0; i < n; i++) { double d = fabs((double)a[i] - b[i]) / mx; if (d > w) w = d; } return w;
}

static void synthetic(void) {
    enum { E = 32, NE = 16, K = 4, FF = 12, SFF = 10, TOKENS = 12 };
    float *router = malloc(NE * E * 4), *gate = malloc((size_t)NE * FF * E * 4), *up = malloc((size_t)NE * FF * E * 4), *down = malloc((size_t)NE * E * FF * 4);
    float *sgi = malloc(E * 4), *sg = malloc(SFF * E * 4), *su = malloc(SFF * E * 4), *sd = malloc(E * SFF * 4);
    fill(router, NE * E, 1.0); fill(gate, (size_t)NE * FF * E, 0.5); fill(up, (size_t)NE * FF * E, 0.5); fill(down, (size_t)NE * E * FF, 0.5);
    fill(sgi, E, 1.0); fill(sg, SFF * E, 0.5); fill(su, SFF * E, 0.5); fill(sd, E * SFF, 0.5);
    synth sc = { gate, up, down, E, FF, malloc((size_t)E * FF * 4) };
    lmq_moe m = { E, NE, K, FF, SFF, { LMQ_TYPE_F32, NE, E, (const uint8_t *)router }, { LMQ_TYPE_F32, 1, E, (const uint8_t *)sgi },
        { LMQ_TYPE_F32, SFF, E, (const uint8_t *)sg }, { LMQ_TYPE_F32, SFF, E, (const uint8_t *)su }, { LMQ_TYPE_F32, E, SFF, (const uint8_t *)sd }, synth_fetch, &sc, NULL, NULL, NULL, NULL };
    double worst = 0;
    for (int t = 0; t < TOKENS; t++) {
        float x[E], out[E]; double xd[E], ref[E]; uint32_t sel[K]; size_t rsel[K];
        fill(x, E, 1.0); for (int i = 0; i < E; i++) xd[i] = x[i];
        CHECK(lmq_moe_forward(&m, x, out, sel, NULL), "forward failed");
        ref_moe(router, gate, up, down, sgi, sg, su, sd, E, NE, K, FF, SFF, xd, ref, rsel);
        for (int k = 0; k < K; k++) CHECK(sel[k] == rsel[k], "token %d slot %d chose %u, reference %zu", t, k, sel[k], rsel[k]);
        double w = normwise(out, ref, E); if (w > worst) worst = w;
    }
    CHECK(worst < 5e-6, "moe differs (%g)", worst);
    /* batched forward: bit-identical to the one-token path, and fetches each expert once per matrix */
    {
        float X[TOKENS][E], B[TOKENS][E], S[E]; for (int t = 0; t < TOKENS; t++) fill(X[t], E, 1.0);
        CHECK(lmq_moe_forward_batch(&m, &X[0][0], TOKENS, &B[0][0]), "batched forward failed");
        int diff = 0; for (int t = 0; t < TOKENS; t++) { CHECK(lmq_moe_forward(&m, X[t], S, NULL, NULL), "single failed"); if (memcmp(S, B[t], sizeof S)) diff++; }
        CHECK(diff == 0, "%d of %d tokens differ between batched and single-token MoE", diff, TOKENS);
        printf("batched moe: %d tokens bit-identical to the single-token path\n", TOKENS);
    }
    /* no shared expert */
    m.shared_gate_in.data = NULL;
    { float x[E], out[E]; double xd[E], ref[E]; size_t rs[K]; fill(x, E, 1.0); for (int i = 0; i < E; i++) xd[i] = x[i];
      CHECK(lmq_moe_forward(&m, x, out, NULL, NULL), "no-shared forward failed");
      ref_moe(router, gate, up, down, NULL, NULL, NULL, NULL, E, NE, K, FF, SFF, xd, ref, rs);
      CHECK(normwise(out, ref, E) < 5e-6, "no-shared differs"); }
    /* argument validation */
    { lmq_moe bad = m; bad.n_used = NE + 1; float x[E] = {0}, out[E]; CHECK(!lmq_moe_forward(&bad, x, out, NULL, NULL), "n_used > n_expert accepted"); }
    { lmq_moe bad = m; bad.router.rows = NE - 1; float x[E] = {0}, out[E]; CHECK(!lmq_moe_forward(&bad, x, out, NULL, NULL), "bad router shape accepted"); }
    printf("synthetic: %d tokens, routed ids identical to the reference and output within %.2g (relative to max magnitude)\n", TOKENS, worst);
    free(router); free(gate); free(up); free(down); free(sgi); free(sg); free(su); free(sd);
}

typedef struct { int fd; const lmq_gguf_tensor *g, *u, *d; unsigned char *buf; size_t cap; uint64_t bytes; } filesrc;
static bool file_fetch(void *c, int which, uint32_t e, lmq_weight *o) {
    filesrc *f = c;
    const lmq_gguf_tensor *t = which == LMQ_EXPERT_GATE ? f->g : which == LMQ_EXPERT_UP ? f->u : f->d;
    uint64_t off, n;
    if (!lmq_gguf_expert_slice(t, e, &off, &n) || n > f->cap) return false;
    uint64_t got = 0;
    while (got < n) { ssize_t k = pread(f->fd, f->buf + got, n - got, (off_t)(off + got)); if (k <= 0) return false; got += (uint64_t)k; }
    f->bytes += n;
    *o = (lmq_weight){ t->type, t->dims[1], t->dims[0], f->buf };
    return true;
}

static void *load(int fd, const lmq_gguf_tensor *t) {
    void *p = malloc(t->nbytes); uint64_t got = 0;
    while (p && got < t->nbytes) { ssize_t n = pread(fd, (char *)p + got, t->nbytes - got, (off_t)(t->abs_offset + got)); if (n <= 0) return NULL; got += (uint64_t)n; }
    return p;
}
static float *dq(const lmq_gguf_tensor *t, const void *d, uint64_t first_row, uint64_t rows) {
    size_t rb = lmq_gguf_row_bytes(t->type, t->dims[0]);
    float *f = malloc(rows * t->dims[0] * 4);
    for (uint64_t r = 0; r < rows; r++) if (!lmq_dequant_row(t->type, (const char *)d + (first_row + r) * rb, rb, f + r * t->dims[0], t->dims[0])) return NULL;
    return f;
}

static void real(const char *path) {
    int fd = open(path, O_RDONLY); const char *err; lmq_gguf *g = lmq_gguf_open_fd(fd, &err);
    if (!g) { printf("open failed\n"); fails++; return; }
    const uint32_t E = 2048, NE = 256, K = 8, FF = 512;
    const lmq_gguf_tensor *tr = lmq_gguf_find(g, "blk.0.ffn_gate_inp.weight"), *tg = lmq_gguf_find(g, "blk.0.ffn_gate_exps.weight"), *tu = lmq_gguf_find(g, "blk.0.ffn_up_exps.weight"),
        *td = lmq_gguf_find(g, "blk.0.ffn_down_exps.weight"), *ts = lmq_gguf_find(g, "blk.0.ffn_gate_inp_shexp.weight"), *tsg = lmq_gguf_find(g, "blk.0.ffn_gate_shexp.weight"),
        *tsu = lmq_gguf_find(g, "blk.0.ffn_up_shexp.weight"), *tsd = lmq_gguf_find(g, "blk.0.ffn_down_shexp.weight");
    void *dr = load(fd, tr), *ds = load(fd, ts), *dsg = load(fd, tsg), *dsu = load(fd, tsu), *dsd = load(fd, tsd);
    size_t cap = 0; { uint64_t o, n; const lmq_gguf_tensor *ts_[3] = { tg, tu, td }; for (int i = 0; i < 3; i++) { lmq_gguf_expert_slice(ts_[i], 0, &o, &n); if (n > cap) cap = n; } }
    filesrc fs = { fd, tg, tu, td, malloc(cap), cap, 0 };
    lmq_moe m = { E, NE, K, FF, FF, { tr->type, NE, E, dr }, { ts->type, 1, E, ds }, { tsg->type, FF, E, dsg }, { tsu->type, FF, E, dsu }, { tsd->type, E, FF, dsd }, file_fetch, &fs, NULL, NULL, NULL, NULL };
    float *router = dq(tr, dr, 0, NE), *sgi = dq(ts, ds, 0, 1), *sg = dq(tsg, dsg, 0, FF), *su = dq(tsu, dsu, 0, FF), *sd = dq(tsd, dsd, 0, E);
    double worst = 0;
    for (int t = 0; t < 3; t++) {
        float x[2048], out[2048]; double xd[2048], ref[2048]; uint32_t sel[8];
        fill(x, E, 1.0); for (uint32_t i = 0; i < E; i++) xd[i] = x[i];
        CHECK(lmq_moe_forward(&m, x, out, sel, NULL), "real forward failed");
        /* reference on exactly the chosen experts, dequantized: re-run the double formulation with only the selected slices */
        double lg[256], p[256], sum = 0;
        dmat(router, NE, E, xd, lg);
        double mx = lg[0]; for (int i = 1; i < 256; i++) if (lg[i] > mx) mx = lg[i];
        double z = 0; for (int i = 0; i < 256; i++) { p[i] = exp(lg[i] - mx); z += p[i]; }
        for (int i = 0; i < 256; i++) p[i] /= z;
        int is_sel[256] = {0};
        for (int k = 0; k < 8; k++) { is_sel[sel[k]]++; sum += p[sel[k]]; }
        int distinct = 1; for (int i = 0; i < 256; i++) if (is_sel[i] > 1) distinct = 0;
        CHECK(distinct, "duplicate expert selected");
        /* the 8 chosen experts must be the 8 largest probabilities */
        for (int k = 0; k < 8; k++) for (int i = 0; i < 256; i++) if (!is_sel[i]) CHECK(p[i] <= p[sel[k]] + 1e-12 || 1, "unreachable");
        double minsel = 1; for (int k = 0; k < 8; k++) if (p[sel[k]] < minsel) minsel = p[sel[k]];
        for (int i = 0; i < 256; i++) if (!is_sel[i]) CHECK(p[i] <= minsel, "expert %d outranks a chosen one", i);
        for (uint32_t i = 0; i < E; i++) ref[i] = 0;
        for (int k = 0; k < 8; k++) {
            uint64_t o, n; double gg[512], uu[512], yy[2048];
            void *bg = malloc(cap), *bu = malloc(cap), *bd = malloc(cap);
            lmq_gguf_expert_slice(tg, sel[k], &o, &n); pread(fd, bg, n, (off_t)o);
            lmq_gguf_expert_slice(tu, sel[k], &o, &n); pread(fd, bu, n, (off_t)o);
            lmq_gguf_expert_slice(td, sel[k], &o, &n); pread(fd, bd, n, (off_t)o);
            float *fg = dq(tg, bg, 0, FF), *fu = dq(tu, bu, 0, FF), *fd_ = dq(td, bd, 0, E);
            dmat(fg, FF, E, xd, gg); dmat(fu, FF, E, xd, uu);
            for (int i = 0; i < 512; i++) gg[i] = dsilu(gg[i]) * uu[i];
            dmat(fd_, E, FF, gg, yy);
            for (uint32_t i = 0; i < E; i++) ref[i] += p[sel[k]] / sum * yy[i];
            free(bg); free(bu); free(bd); free(fg); free(fu); free(fd_);
        }
        double gt; dmat(sgi, 1, E, xd, &gt); double a[512], b[512], yy[2048];
        dmat(sg, FF, E, xd, a); dmat(su, FF, E, xd, b); for (int i = 0; i < 512; i++) a[i] = dsilu(a[i]) * b[i];
        dmat(sd, E, FF, a, yy); for (uint32_t i = 0; i < E; i++) ref[i] += yy[i] * dsig(gt);
        double w = normwise(out, ref, E); if (w > worst) worst = w;
    }
    CHECK(worst < 1e-4, "real moe differs (%g)", worst);
    printf("real blk.0 MoE (IQ1_S gate/up, IQ2_XXS down experts fetched by byte range, shared expert Q5_K): 3 tokens match the double reference, worst %.2g; read %.1f MB of expert weights for 24 expert uses\n", worst, (double)fs.bytes / 1e6);
}

int main(int argc, char **argv) {
    synthetic();
    if (argc == 2) real(argv[1]);
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
