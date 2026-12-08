/* Metal matvec vs the CPU path for every codec the GPU supports, on sanitized random
 * blocks and on real checkpoint tensors; region registration of a real mapping.
 * Usage: test-gpu [shard1.gguf shard2.gguf] */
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
#include "gpu.h"
#include "linear.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static uint64_t rng = 0xC0FFEE1234567ull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }

static void put_half(unsigned char *p, float f) { _Float16 h = (_Float16)f; memcpy(p, &h, 2); }

/* random bytes with every f16 scale field set to a small finite value */
static void sanitize(uint32_t type, unsigned char *blk) {
    float s = 0.01f + (float)(rnd() % 100) / 5000.0f;
    switch (type) {
    case 2: case 6: case 8: case 20: case 17: case 16: case 23: put_half(blk, s); break;
    case 3: case 7: put_half(blk, s); put_half(blk + 2, s * 0.5f); break;
    case 10: put_half(blk + 80, s); put_half(blk + 82, s * 0.5f); break;
    case 11: put_half(blk + 108, s); break;
    case 12: case 13: put_half(blk, s); put_half(blk + 2, s * 0.5f); break;
    case 14: put_half(blk + 208, s); break;
    case 19: put_half(blk, s); break;
    case 29: { /* IQ1_M keeps its f16 scale spread over the top nibbles of four u16 */
        uint16_t sb; _Float16 h = (_Float16)s; memcpy(&sb, &h, 2);
        for (int i = 0; i < 4; i++) { uint16_t v = (uint16_t)(blk[48 + 2 * i] | (blk[49 + 2 * i] << 8)); v = (uint16_t)((v & 0x0fff) | (((sb >> (4 * i)) & 0xf) << 12)); blk[48 + 2 * i] = (unsigned char)v; blk[49 + 2 * i] = (unsigned char)(v >> 8); }
        break; }
    case 39: blk[0] = (unsigned char)(118 + rnd() % 8); break;
    case 0: { float f = (float)((int)(rnd() % 2001) - 1000) / 1000.0f; memcpy(blk, &f, 4); break; }
    case 1: put_half(blk, (float)((int)(rnd() % 2001) - 1000) / 1000.0f); break;
    case 30: { uint32_t w = 0; float f = (float)((int)(rnd() % 2001) - 1000) / 1000.0f; memcpy(&w, &f, 4); uint16_t b = (uint16_t)(w >> 16); memcpy(blk, &b, 2); break; }
    default: break;
    }
}

static double normwise(const float *a, const float *b, size_t n) {
    double mx = 1e-12, w = 0; for (size_t i = 0; i < n; i++) if (fabs(b[i]) > mx) mx = fabs(b[i]);
    for (size_t i = 0; i < n; i++) { double d = fabs((double)a[i] - b[i]) / mx; if (d > w) w = d; } return w;
}

static int compare(uint32_t type, uint64_t rows, uint64_t cols, const unsigned char *data, const char *label, double *worst_out) {
    float *x = malloc(cols * 4), *yc = malloc(rows * 4), *yg = malloc(rows * 4);
    for (uint64_t c = 0; c < cols; c++) x[c] = (float)((int)(rnd() % 2001) - 1000) / 1000.0f;
    lmq_weight w = { type, rows, cols, data };
    lmq_set_threads(0);
    int ok = lmq_matvec(&w, x, yc) && lmq_gpu_matvec(type, rows, cols, data, x, yg);
    double e = ok ? normwise(yg, yc, rows) : 1;
    CHECK(ok && e < 2e-5, "%s type %u: GPU differs from CPU (%g)", label, type, e);
    if (worst_out && e > *worst_out) *worst_out = e;
    free(x); free(yc); free(yg);
    return ok;
}

int main(int argc, char **argv) {
    if (!lmq_gpu_available()) { printf("no Metal device: skipped\n"); return 0; }
    const uint32_t types[] = { 0, 1, 30, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 19, 20, 23, 29, 39 };
    double worst = 0;
    for (size_t k = 0; k < sizeof types / sizeof *types; k++) {
        uint32_t t = types[k]; uint32_t be = lmq_gguf_block_elems(t);
        uint64_t cols = be == 1 ? 1024 : 2048 > be * 8 ? 2048 : be * 8, rows = 137;
        size_t rb = lmq_gguf_row_bytes(t, cols), bb = rb / (cols / be);
        unsigned char *d = malloc(rb * rows);
        for (size_t i = 0; i < rb * rows; i++) d[i] = (unsigned char)rnd();
        for (uint64_t r = 0; r < rows; r++) for (uint64_t b = 0; b < cols / be; b++) sanitize(t, d + r * rb + b * bb);
        compare(t, rows, cols, d, "random", &worst);
        free(d);
    }
    CHECK(!lmq_gpu_supports(21) && !lmq_gpu_supports(22) && !lmq_gpu_supports(18), "codecs without a kernel report support");
    unsigned char dummy[8] = {0}; float xx[8] = {0}, yy[8];
    CHECK(!lmq_gpu_matvec(21, 1, 256, dummy, xx, yy), "unsupported codec accepted");
    printf("random sanitized blocks: %zu codecs match the CPU path, worst %.2g (norm-wise)\n", sizeof types / sizeof *types, worst);

    if (argc == 3) {
        int seen[64] = {0}; double rw = 0; int compared = 0;
        for (int a = 1; a < argc; a++) {
            int fd = open(argv[a], O_RDONLY); const char *err; lmq_gguf *g = lmq_gguf_open_fd(fd, &err);
            struct stat st; fstat(fd, &st);
            size_t pg = (size_t)getpagesize(), maplen = ((size_t)st.st_size + pg - 1) / pg * pg;
            unsigned char *map = mmap(NULL, maplen, PROT_READ, MAP_PRIVATE, fd, 0);
            /* register one tensor-sized page-aligned span in place instead of the 11 GB file */
            for (uint64_t i = 0; i < g->tensor_count; i++) {
                const lmq_gguf_tensor *t = &g->tensors[i];
                if (!t->nbytes || t->n_dims < 2 || !lmq_gpu_supports(t->type) || seen[t->type & 63] >= 2) continue;
                uint64_t rows = t->n_dims == 3 ? t->dims[1] : t->dims[1], cols = t->dims[0];
                if (rows > 600) rows = 600;
                if (t->n_dims == 2 && cols * rows > (1u << 24)) continue;
                seen[t->type & 63]++;
                compare(t->type, rows, cols, map + t->abs_offset, t->name, &rw); compared++;
                if (seen[t->type & 63] == 1) {   /* second pass through a registered, page-aligned region: no copy */
                    uintptr_t lo = (uintptr_t)(map + t->abs_offset) & ~(uintptr_t)(pg - 1);
                    size_t span = (size_t)((uintptr_t)(map + t->abs_offset) + rows * lmq_gguf_row_bytes(t->type, cols) - lo);
                    span = (span + pg - 1) / pg * pg;
                    if (lo + span <= (uintptr_t)map + maplen && lmq_gpu_register_region((void *)lo, span)) { compare(t->type, rows, cols, map + t->abs_offset, "registered", &rw); compared++; }
                }
            }
        }
        printf("real checkpoint tensors: %d comparisons across %d codecs match the CPU path, worst %.2g\n", compared, (int)(sizeof seen / sizeof *seen) - 0 > 0 ? ({ int c = 0; for (int i = 0; i < 64; i++) c += seen[i] > 0; c; }) : 0, rw);
        /* throughput on the real output projection shape (Q4_K, 248,320 rows) */
        int fd = open(argv[1], O_RDONLY); const char *err; lmq_gguf *g = lmq_gguf_open_fd(fd, &err); const lmq_gguf_tensor *t = lmq_gguf_find(g, "output.weight");
        size_t sz = (size_t)t->nbytes; size_t pgsz = (size_t)getpagesize(), szr = (sz + pgsz - 1) / pgsz * pgsz; unsigned char *buf; if (posix_memalign((void **)&buf, pgsz, szr)) return 2; size_t got = 0;
        while (got < sz) { ssize_t n = pread(fd, buf + got, sz - got, (off_t)(t->abs_offset + got)); if (n <= 0) return 2; got += (size_t)n; }
        float *x = malloc(t->dims[0] * 4), *yg = malloc(t->dims[1] * 4), *yc = malloc(t->dims[1] * 4);
        for (uint64_t c = 0; c < t->dims[0]; c++) x[c] = (float)((int)(rnd() % 2001) - 1000) / 1000.0f;
        lmq_weight w = { t->type, t->dims[1], t->dims[0], buf };
        double t0 = now(); lmq_matvec(&w, x, yc); double tc = now() - t0;
        lmq_gpu_matvec(t->type, t->dims[1], t->dims[0], buf, x, yg);             /* warm-up, includes the copy of the weights */
        t0 = now(); lmq_gpu_matvec(t->type, t->dims[1], t->dims[0], buf, x, yg); double tg = now() - t0;
        CHECK(lmq_gpu_register_region(buf, szr), "region registration failed");
        lmq_gpu_matvec(t->type, t->dims[1], t->dims[0], buf, x, yg);
        t0 = now(); lmq_gpu_matvec(t->type, t->dims[1], t->dims[0], buf, x, yg); double tr = now() - t0;
        CHECK(normwise(yg, yc, t->dims[1]) < 2e-5, "output projection differs");
        printf("output projection 248,320 x 2,048 (Q4_K): CPU %.3f s (10 threads); GPU %.3f s with a %.0f MB weight copy per call, %.3f s with the weights registered in place (%.1fx over CPU)\n", tc, tg, (double)sz / 1e6, tr, tc / tr);
    }
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
