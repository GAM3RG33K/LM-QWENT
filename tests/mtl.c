/* Metal matrix-vector kernels against the CPU float path, per codec, on real tensors; plus a bandwidth gate.
 * Usage: test-mtl shard.gguf [shard2.gguf]. Pass when every codec agrees within 2e-3 (relative to the largest
 * output) and the large-matrix kernels reach the bandwidth gate (LMQ_MTL_MIN_GBS, default 100). */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "gguf.h"
#include "linear.h"
#include "mtl.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static double urand(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0; }

/* expert-indexed matvec on a stacked expert tensor: 8 experts copied into shuffled slab slots */
static int test_id(int fd, const lmq_gguf_tensor *t, int per_expert_x) {
    const uint64_t cols = t->dims[0], rows = t->dims[1]; const size_t rb = lmq_gguf_row_bytes(t->type, cols), eb = rb * rows;
    const uint32_t N = 8, SLOTS = 12; const uint32_t experts[8] = { 3, 77, 5, 200, 41, 128, 9, 255 }, slot_of[8] = { 11, 2, 7, 0, 9, 4, 6, 1 };
    uint8_t *slab = lmq_mtl_alloc((size_t)SLOTS * eb); int32_t *ids = lmq_mtl_alloc(64);
    float *x = lmq_mtl_alloc((size_t)cols * N * 4), *y = lmq_mtl_alloc((size_t)rows * N * 4);
    if (!slab || !ids || !x || !y) return 1;
    for (uint32_t i = 0; i < N; i++) {
        if (pread(fd, slab + (size_t)slot_of[i] * eb, eb, (off_t)(t->abs_offset + (uint64_t)experts[i] * eb)) != (ssize_t)eb) { printf("read failed\n"); return 1; }
        ids[i] = (int32_t)slot_of[i];
    }
    for (uint64_t k = 0; k < cols * N; k++) x[k] = (float)(urand() * (k % 53 == 0 ? 3.0 : 1.0));
    lmq_mtl_cmd *c = lmq_mtl_begin();
    if (!lmq_mtl_enc_mv_id(c, t->type, slab, eb, rows, cols, ids, N, x, per_expert_x ? cols : 0, y)) { printf("encode_id failed\n"); return 1; }
    if (!lmq_mtl_commit(c, true)) { printf("GPU id run failed\n"); return 1; }
    double worst = 0; float *yc = malloc(rows * 4);
    for (uint32_t i = 0; i < N; i++) {
        lmq_weight lw = { t->type, rows, cols, slab + (size_t)slot_of[i] * eb };
        if (!lmq_matvec(&lw, x + (per_expert_x ? (size_t)i * cols : 0), yc)) return 1;
        double mx = 1e-12; for (uint64_t r = 0; r < rows; r++) if (fabs(yc[r]) > mx) mx = fabs(yc[r]);
        for (uint64_t r = 0; r < rows; r++) { double d = fabs((double)y[(size_t)i * rows + r] - yc[r]) / mx; if (d > worst) worst = d; }
    }
    printf("mv_id type %2u %-30s %4llux%-5llu 8 experts in shuffled slots, %s input: max err %.1e\n", t->type, t->name, (unsigned long long)rows, (unsigned long long)cols, per_expert_x ? "per-expert" : "shared", worst);
    free(yc); lmq_mtl_free(slab); lmq_mtl_free(ids); lmq_mtl_free(x); lmq_mtl_free(y);
    return worst > 2e-3;
}

/* matrix-matrix kernel: n vectors at once against the exact CPU result, and its throughput */
static int test_mm(const lmq_gguf_tensor *t, int fd) {
    const uint64_t cols = t->dims[0]; uint64_t rows = t->dims[1]; if (rows > 20000) rows = 20000;
    const size_t rb = lmq_gguf_row_bytes(t->type, cols); const uint32_t N = 70;
    uint8_t *w = lmq_mtl_alloc(rows * rb); float *X = lmq_mtl_alloc(N * cols * 4), *Y = lmq_mtl_alloc(N * rows * 4);
    if (!w || !X || !Y || pread(fd, w, rows * rb, (off_t)t->abs_offset) != (ssize_t)(rows * rb)) return 1;
    for (uint64_t k = 0; k < (uint64_t)N * cols; k++) X[k] = (float)(urand() * (k % 61 == 0 ? 4.0 : 1.0));
    lmq_weight lw = { t->type, rows, cols, w }; float *yc = malloc(N * rows * 4);
    if (!lmq_matmat(&lw, X, N, yc)) return 1;
    int rc = 0;
    for (int exact = 0; exact < 2; exact++) {
        lmq_mtl_cmd *c = lmq_mtl_begin(); if (!lmq_mtl_enc_mm(c, t->type, w, rows, cols, X, N, Y, exact)) { printf("mm encode failed (type %u)\n", t->type); return 1; }
        if (!lmq_mtl_commit(c, true)) { printf("mm run failed\n"); return 1; }
        double mx = 1e-12, worst = 0; for (size_t k = 0; k < (size_t)N * rows; k++) if (fabs(yc[k]) > mx) mx = fabs(yc[k]);
        for (size_t k = 0; k < (size_t)N * rows; k++) { double d = fabs((double)Y[k] - yc[k]) / mx; if (d > worst) worst = d; }
        double best = 1e9; for (int rep = 0; rep < 3; rep++) { lmq_mtl_cmd *cc = lmq_mtl_begin(); for (int k = 0; k < 20; k++) lmq_mtl_enc_mm(cc, t->type, w, rows, cols, X, N, Y, exact); double t0 = now(); lmq_mtl_commit(cc, true); double dt = (now() - t0) / 20; if (dt < best) best = dt; }
        printf("mm type %2u %-26s %5llux%-5llu x %u tokens, %s tiles: max err %.1e, %.3f ms = %.2f TFLOP/s\n", t->type, t->name, (unsigned long long)rows, (unsigned long long)cols, N, exact ? "float32" : "half   ", worst, best * 1e3, 2.0 * N * rows * cols / best / 1e12);
        if (worst > (exact ? 3e-3 : 8e-3)) { printf("  FAIL mm accuracy\n"); rc = 1; }
    }
    free(yc); lmq_mtl_free(w); lmq_mtl_free(X); lmq_mtl_free(Y);
    return rc;
}

int main(int argc, char **argv) {
    if (!lmq_mtl_available()) { printf("no Metal device or kernels did not compile\n"); return 1; }
    const double min_gbs = getenv("LMQ_MTL_MIN_GBS") ? atof(getenv("LMQ_MTL_MIN_GBS")) : 100.0;
    int fails = 0, seen[64] = {0};
    lmq_set_qdot(false); lmq_set_exact_dot(true);
    for (int a = 1; a < argc; a++) {
        int fd = open(argv[a], O_RDONLY); const char *err; lmq_gguf *g = lmq_gguf_open_fd(fd, &err);
        if (!g) { printf("cannot open %s: %s\n", argv[a], err); return 1; }
        for (uint64_t i = 0; i < g->tensor_count; i++) {
            const lmq_gguf_tensor *t = &g->tensors[i];
            if (t->n_dims < 2 || t->type > 63 || !lmq_mtl_supports_mv(t->type)) continue;
            const int big = t->nbytes > (8u << 20);
            if (seen[t->type] >= 1 + 0 && !(big && seen[t->type] < 2)) continue;
            if (t->dims[0] < 32 || (t->dims[0] < 256 && t->type != 0 && t->type != 1 && t->type != 30)) continue;
            seen[t->type]++;
            const uint64_t cols = t->dims[0]; uint64_t rows = t->dims[1]; for (uint32_t d = 2; d < t->n_dims; d++) rows *= t->dims[d];
            if (rows > 300000) continue;
            const size_t rb = lmq_gguf_row_bytes(t->type, cols);
            uint8_t *w = lmq_mtl_alloc(rows * rb); float *x = lmq_mtl_alloc(cols * 4), *y = lmq_mtl_alloc(rows * 4);
            if (!w || !x || !y || pread(fd, w, rows * rb, (off_t)t->abs_offset) != (ssize_t)(rows * rb)) { printf("alloc/read failed for %s\n", t->name); return 1; }
            for (uint64_t k = 0; k < cols; k++) x[k] = (float)(urand() * (k % 61 == 0 ? 4.0 : 1.0));
            lmq_weight lw = { t->type, rows, cols, w };
            float *yc = malloc(rows * 4); if (!lmq_matvec(&lw, x, yc)) { printf("cpu matvec failed\n"); return 1; }
            lmq_mtl_cmd *c = lmq_mtl_begin(); if (!lmq_mtl_enc_mv(c, t->type, w, rows, cols, x, y)) { printf("encode failed for type %u\n", t->type); return 1; }
            if (!lmq_mtl_commit(c, true)) { printf("GPU run failed for type %u\n", t->type); return 1; }
            double mx = 1e-12, worst = 0; for (uint64_t r = 0; r < rows; r++) if (fabs(yc[r]) > mx) mx = fabs(yc[r]);
            for (uint64_t r = 0; r < rows; r++) { double d = fabs((double)y[r] - yc[r]) / mx; if (d > worst) worst = d; }
            /* bandwidth: many dispatches in one command buffer over distinct copies so the cache cannot help */
            size_t copies = (256u << 20) / (rows * rb) + 1; if (copies > 48) copies = 48;
            uint8_t **ws = malloc(copies * sizeof *ws); for (size_t k = 0; k < copies; k++) { ws[k] = k ? lmq_mtl_alloc(rows * rb) : w; if (k) memcpy(ws[k], w, rows * rb); }
            double best = 1e9; const int iters = 120;
            for (int rep = 0; rep < 3; rep++) { lmq_mtl_cmd *cc = lmq_mtl_begin(); for (int k = 0; k < iters; k++) lmq_mtl_enc_mv(cc, t->type, ws[k % copies], rows, cols, x, y); double t0 = now(); lmq_mtl_commit(cc, true); double dt = (now() - t0) / iters; if (dt < best) best = dt; }
            const double gbs = (double)(rows * rb) / best / 1e9;
            const int gate = rows * rb > (8u << 20);
            printf("type %2u %-34s %6llux%-5llu %6.1f MB  max err %.1e  %.3f ms  %6.1f GB/s%s\n", t->type, t->name, (unsigned long long)rows, (unsigned long long)cols, (double)(rows * rb) / 1e6, worst, best * 1e3, gbs, gate ? "  [gate]" : "");
            if (worst > 2e-3) { printf("  FAIL accuracy\n"); fails++; }
            const int iq = t->type == 16 || t->type == 17 || t->type == 19 || t->type == 29;   /* grid-lookup codecs are ALU-bound: lower gate */
            const double need = iq ? 40.0 : min_gbs;
            if (gate && gbs < need) { printf("  FAIL bandwidth gate (%.0f GB/s)\n", need); fails++; }
            if (lmq_mtl_supports_mm(t->type) && cols % 32 == 0) fails += test_mm(t, fd);
            for (size_t k = 1; k < copies; k++) lmq_mtl_free(ws[k]);
            free(ws); free(yc); lmq_mtl_free(w); lmq_mtl_free(x); lmq_mtl_free(y);
        }
        /* expert-indexed kernels: one gate/up and one down stack of each codec found */
        { int idseen[64] = {0};
          for (uint64_t i = 0; i < g->tensor_count; i++) {
            const lmq_gguf_tensor *t = &g->tensors[i];
            if (!strstr(t->name, "_exps.weight") || t->n_dims != 3 || !lmq_mtl_supports_mv(t->type)) continue;
            const int down = strstr(t->name, "down") != NULL; const int key = t->type * 2 + down;
            if (idseen[key % 64]) continue; idseen[key % 64] = 1;
            fails += test_id(fd, t, down);
          } }
        lmq_gguf_free(g); close(fd);
    }
    printf(fails ? "FAILED\n" : "passed\n");
    return fails != 0;
}
