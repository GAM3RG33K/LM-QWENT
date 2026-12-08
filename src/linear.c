#include "linear.h"

#include <dispatch/dispatch.h>
#include <stdlib.h>
#include <unistd.h>

#include "gguf.h"
#include "iquant.h"

/* Rows are independent: each is dequantized and dotted on its own, so splitting
 * them across threads gives bit-identical results to the serial loop. */
typedef struct {
    const lmq_weight *w; const float *x; float *y;
    size_t rb; uint64_t chunk;
    volatile int failed;
} job;

static void run_chunk(void *ctx, size_t i) {
    job *j = ctx;
    const lmq_weight *w = j->w;
    uint64_t r0 = (uint64_t)i * j->chunk, r1 = r0 + j->chunk < w->rows ? r0 + j->chunk : w->rows;
    float *row = malloc(w->cols * sizeof *row);
    if (!row) { j->failed = 1; return; }
    for (uint64_t r = r0; r < r1; r++) {
        if (!lmq_dequant_row(w->type, w->data + r * j->rb, j->rb, row, w->cols)) { j->failed = 1; break; }
        double acc = 0;
        for (uint64_t c = 0; c < w->cols; c++) acc += (double)row[c] * (double)j->x[c];
        j->y[r] = (float)acc;
    }
    free(row);
}

static lmq_matvec_hook g_hook;
void lmq_set_matvec_hook(lmq_matvec_hook fn) { g_hook = fn; }

static unsigned g_threads;
void lmq_set_threads(unsigned n) { g_threads = n; }

static unsigned threads(void) {
    if (g_threads) return g_threads;
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 1 ? (unsigned)n : 1;
}

bool lmq_matvec(const lmq_weight *w, const float *x, float *y) {
    size_t rb = lmq_gguf_row_bytes(w->type, w->cols);
    if (!rb || !w->data) return false;
    if (g_hook && w->rows * w->cols >= (1u << 16) && g_hook(w, x, y)) return true;
    unsigned nt = threads();
    /* small matrices are not worth the dispatch cost */
    if (nt <= 1 || w->rows * w->cols < (1u << 18)) {
        job j = { w, x, y, rb, w->rows ? w->rows : 1, 0 };
        run_chunk(&j, 0);
        return !j.failed;
    }
    uint64_t chunk = (w->rows + 4ull * nt - 1) / (4ull * nt);
    if (chunk < 1) chunk = 1;
    job j = { w, x, y, rb, chunk, 0 };
    size_t n = (size_t)((w->rows + chunk - 1) / chunk);
    dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, run_chunk);
    return !j.failed;
}

bool lmq_gather_rows(int fd, const lmq_gguf_tensor *t, const uint32_t *rows, size_t n, float *out) {
    if (!t || t->n_dims != 2 || !t->nbytes) return false;
    size_t rb = lmq_gguf_row_bytes(t->type, t->dims[0]);
    if (!rb || rb > (1u << 20)) return false;
    unsigned char *buf = malloc(rb);
    if (!buf) return false;
    bool ok = true;
    for (size_t i = 0; i < n && ok; i++) {
        if (rows[i] >= t->dims[1]) { ok = false; break; }
        size_t got = 0;
        while (got < rb) {
            ssize_t k = pread(fd, buf + got, rb - got, (off_t)(t->abs_offset + (uint64_t)rows[i] * rb + got));
            if (k <= 0) { ok = false; break; }
            got += (size_t)k;
        }
        ok = ok && lmq_dequant_row(t->type, buf, rb, out + i * t->dims[0], t->dims[0]);
    }
    free(buf);
    return ok;
}
