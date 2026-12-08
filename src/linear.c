#include "linear.h"

#include <stdlib.h>
#include <unistd.h>

#include "gguf.h"
#include "iquant.h"

bool lmq_matvec(const lmq_weight *w, const float *x, float *y) {
    size_t rb = lmq_gguf_row_bytes(w->type, w->cols);
    if (!rb || !w->data) return false;
    float *row = malloc(w->cols * sizeof *row);
    if (!row) return false;
    for (uint64_t r = 0; r < w->rows; r++) {
        if (!lmq_dequant_row(w->type, w->data + r * rb, rb, row, w->cols)) { free(row); return false; }
        double acc = 0;
        for (uint64_t c = 0; c < w->cols; c++) acc += (double)row[c] * (double)x[c];
        y[r] = (float)acc;
    }
    free(row);
    return true;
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
