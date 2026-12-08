#include "linear.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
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

static bool g_compat;
void lmq_set_ggml_compat(bool on) { g_compat = on; }
bool lmq_ggml_compat(void) { return g_compat; }

static uint16_t f32_to_f16_bits(float f) { _Float16 h = (_Float16)f; uint16_t b; memcpy(&b, &h, 2); return b; }
static float f16_bits_to_f32(uint16_t b) { _Float16 h; memcpy(&h, &b, 2); return (float)h; }

/* Rounds x the way ggml does before a dot product with the given weight type. Returns
 * a newly allocated vector, or NULL when no rounding applies (caller uses x). */
static float *ggml_round_activations(uint32_t type, const float *x, size_t n, bool *ok) {
    *ok = true;
    switch (type) {
    case 0: return NULL;                                                /* F32 */
    case 1: { float *y = malloc(n * 4); if (!y) { *ok = false; return NULL; } for (size_t i = 0; i < n; i++) y[i] = (float)(_Float16)x[i]; return y; }
    case 30: { float *y = malloc(n * 4); if (!y) { *ok = false; return NULL; } for (size_t i = 0; i < n; i++) { uint32_t u; memcpy(&u, &x[i], 4); u += 0x7fff + ((u >> 16) & 1); u &= 0xffff0000u; memcpy(&y[i], &u, 4); } return y; } /* bfloat16, round to nearest even */
    case 2: case 3: case 6: case 7: case 8: case 20: case 39: {        /* Q8_0 / Q8_1 blocks of 32 */
        if (n % 32) { *ok = false; return NULL; }
        float *y = malloc(n * 4); if (!y) { *ok = false; return NULL; }
        for (size_t b = 0; b < n / 32; b++) {
            const float *xb = x + b * 32; float amax = 0; for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
            float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f, dh = f16_bits_to_f32(f32_to_f16_bits(d));
            for (int i = 0; i < 32; i++) y[b * 32 + i] = (float)(int)roundf(xb[i] * id) * dh;
        }
        return y; }
    default: {                                                          /* Q8_K blocks of 256 */
        if (n % 256) { *ok = false; return NULL; }
        float *y = malloc(n * 4); if (!y) { *ok = false; return NULL; }
        for (size_t b = 0; b < n / 256; b++) {
            const float *xb = x + b * 256; float amax = 0, mx = 0;
            for (int i = 0; i < 256; i++) { float a = fabsf(xb[i]); if (a > amax) { amax = a; mx = xb[i]; } }
            if (!amax) { for (int i = 0; i < 256; i++) y[b * 256 + i] = 0; continue; }
            float iscale = -127.0f / mx, d = 1.0f / iscale;
            for (int i = 0; i < 256; i++) { int q = (int)nearbyintf(iscale * xb[i]); if (q > 127) q = 127; y[b * 256 + i] = d * (float)q; }
        }
        return y; }
    }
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

static bool matvec_exact(const lmq_weight *w, const float *x, float *y) {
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

bool lmq_matvec(const lmq_weight *w, const float *x, float *y) {
    if (!g_compat) return matvec_exact(w, x, y);
    bool ok; float *r = ggml_round_activations(w->type, x, (size_t)w->cols, &ok);
    if (!ok) return false;
    bool res = matvec_exact(w, r ? r : x, y);
    free(r);
    return res;
}
