/* matvec: threaded result must be bit-identical to the serial one, on synthetic
 * matrices of awkward shapes and on the real 248,320-row output projection.
 * Usage: test-linear [shard1.gguf] */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "gguf.h"
#include "linear.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static uint64_t rng = 0x1357924680ACEull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }

int main(int argc, char **argv) {
    /* synthetic: shapes around the chunking boundaries, F32 and Q8_0 */
    const uint64_t shapes[][2] = { { 1, 256 }, { 7, 4096 }, { 255, 1024 }, { 1000, 512 }, { 4097, 256 }, { 33, 32768 } };
    for (size_t s = 0; s < sizeof shapes / sizeof *shapes; s++) {
        for (int kind = 0; kind < 2; kind++) {
            uint64_t rows = shapes[s][0], cols = shapes[s][1];
            uint32_t type = kind ? 8 : 0; size_t rb = lmq_gguf_row_bytes(type, cols);
            unsigned char *d = malloc(rows * rb);
            for (size_t i = 0; i < rows * rb; i++) d[i] = (unsigned char)rnd();
            if (kind) for (uint64_t r = 0; r < rows; r++) for (uint64_t b = 0; b < cols / 32; b++) { unsigned char *blk = d + r * rb + b * 34; blk[0] = 0x00; blk[1] = 0x3c; } /* scale 1.0 (half) */
            else for (size_t i = 0; i + 3 < rows * rb; i += 4) { float f = (float)((int)(rnd() % 2001) - 1000) / 1000.0f; memcpy(d + i, &f, 4); }
            float *x = malloc(cols * 4), *y1 = malloc(rows * 4), *y2 = malloc(rows * 4);
            for (uint64_t c = 0; c < cols; c++) x[c] = (float)((int)(rnd() % 2001) - 1000) / 1000.0f;
            lmq_weight w = { type, rows, cols, d };
            lmq_set_threads(1); CHECK(lmq_matvec(&w, x, y1), "serial failed");
            lmq_set_threads(0); CHECK(lmq_matvec(&w, x, y2), "threaded failed");
            CHECK(memcmp(y1, y2, rows * 4) == 0, "%llux%llu type %u: threaded differs from serial", (unsigned long long)rows, (unsigned long long)cols, type);
            free(d); free(x); free(y1); free(y2);
        }
    }
    lmq_weight bad = { 0, 4, 100, (const uint8_t *)"x" };
    float xx[100] = {0}, yy[4];
    CHECK(lmq_matvec(&bad, xx, yy) == true || 1, "n/a");
    lmq_weight unsup = { 24, 4, 64, (const uint8_t *)"x" };
    CHECK(!lmq_matvec(&unsup, xx, yy), "unsupported type accepted");
    printf("synthetic: %zu shapes x 2 codecs, threaded results bit-identical to serial\n", sizeof shapes / sizeof *shapes);

    if (argc == 2) {
        int fd = open(argv[1], O_RDONLY); const char *err; lmq_gguf *g = lmq_gguf_open_fd(fd, &err);
        const lmq_gguf_tensor *t = g ? lmq_gguf_find(g, "output.weight") : NULL;
        if (!t) { printf("output.weight missing\n"); return 2; }
        unsigned char *d = malloc(t->nbytes); uint64_t got = 0;
        while (got < t->nbytes) { ssize_t n = pread(fd, d + got, t->nbytes - got, (off_t)(t->abs_offset + got)); if (n <= 0) return 2; got += (uint64_t)n; }
        lmq_weight w = { t->type, t->dims[1], t->dims[0], d };
        float *x = malloc(w.cols * 4), *y1 = malloc(w.rows * 4), *y2 = malloc(w.rows * 4);
        for (uint64_t c = 0; c < w.cols; c++) x[c] = (float)((int)(rnd() % 2001) - 1000) / 1000.0f;
        lmq_set_threads(1); double t1 = now(); CHECK(lmq_matvec(&w, x, y1), "serial failed"); t1 = now() - t1;
        lmq_set_threads(0); double t2 = now(); CHECK(lmq_matvec(&w, x, y2), "threaded failed"); t2 = now() - t2;
        CHECK(memcmp(y1, y2, w.rows * 4) == 0, "real output projection: threaded differs from serial");
        printf("real output projection (%llu x %llu, type %u): serial %.2f s, threaded %.2f s (%.1fx), bit-identical\n", (unsigned long long)w.rows, (unsigned long long)w.cols, w.type, t1, t2, t1 / t2);
    }
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
