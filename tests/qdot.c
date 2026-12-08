/* Integer-dot path against the dequantize-then-dot path with ggml-style rounded activations, on real tensors
 * (first rows of one tensor per supported codec) and random activations. Usage: test-qdot shard.gguf [shard2.gguf] */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf.h"
#include "linear.h"
#include "qdot.h"

static uint64_t rng = 88172645463325252ull;
static double urand(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0; }

int main(int argc, char **argv) {
    int fails = 0, seen[64] = {0};
    for (int a = 1; a < argc; a++) {
        int fd = open(argv[a], O_RDONLY); const char *err;
        lmq_gguf *g = lmq_gguf_open_fd(fd, &err);
        if (!g) { printf("cannot open %s: %s\n", argv[a], err); return 1; }
        for (uint64_t i = 0; i < g->tensor_count; i++) {
            const lmq_gguf_tensor *t = &g->tensors[i];
            if (t->n_dims < 2 || t->type > 63 || seen[t->type] || !lmq_qdot_supports(t->type)) continue;
            const size_t blk = t->type == 8 ? 32 : 256;
            if (t->dims[0] % blk) continue;
            seen[t->type] = 1;
            const uint64_t rows = t->dims[1] < 48 ? t->dims[1] : 48, cols = t->dims[0];
            const size_t rb = lmq_gguf_row_bytes(t->type, cols);
            uint8_t *data = malloc(rows * rb);
            if (pread(fd, data, rows * rb, (off_t)t->abs_offset) != (ssize_t)(rows * rb)) { printf("short read\n"); return 1; }
            lmq_weight w = { t->type, rows, cols, data };
            enum { N = 5 };
            float *X = malloc(N * cols * 4), *Yq = malloc(N * rows * 4), *Yc = malloc(N * rows * 4), *Y1 = malloc(rows * 4);
            for (size_t k = 0; k < N * cols; k++) X[k] = (float)(urand() * (k % 97 == 0 ? 6.0 : 1.0));
            lmq_set_qdot(false); lmq_set_ggml_compat(true);
            for (int t2 = 0; t2 < N; t2++) if (!lmq_matvec(&w, X + t2 * cols, Yc + t2 * rows)) { printf("compat matvec failed\n"); return 1; }
            lmq_set_ggml_compat(false); lmq_set_qdot(true);
            if (!lmq_matmat(&w, X, N, Yq)) { printf("qdot matmat failed\n"); return 1; }
            int diff = 0;
            for (int t2 = 0; t2 < N; t2++) { if (!lmq_matvec(&w, X + t2 * cols, Y1)) return 1; if (memcmp(Y1, Yq + t2 * rows, rows * 4)) diff++; }
            double mx = 1e-12, worst = 0;
            for (size_t k = 0; k < N * rows; k++) if (fabs(Yc[k]) > mx) mx = fabs(Yc[k]);
            for (size_t k = 0; k < N * rows; k++) { double d = fabs((double)Yq[k] - Yc[k]) / mx; if (d > worst) worst = d; }
            printf("type %2u (%s): %llu rows x %llu cols, qdot vs rounded-activation dequant path worst %.2e of max; matvec vs matmat identical: %s\n", t->type, t->name, (unsigned long long)rows, (unsigned long long)cols, worst, diff ? "NO" : "yes");
            if (worst > 2e-4 || diff) fails++;
            free(data); free(X); free(Yq); free(Yc); free(Y1);
        }
        lmq_gguf_free(g); close(fd);
    }
    int n = 0; for (int i = 0; i < 64; i++) n += seen[i];
    if (n < 3) { printf("FAIL only %d codecs found\n", n); return 1; }
    printf(fails ? "FAILED\n" : "passed (%d codecs)\n", n);
    return fails != 0;
}
