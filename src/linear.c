#include "linear.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf.h"
#include "iquant.h"
#include "qdot.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static bool g_exact_dot, g_qdot;
void lmq_set_qdot(bool on) { g_qdot = on; }
bool lmq_qdot_enabled(void) { return g_qdot; }
void lmq_set_exact_dot(bool on) { g_exact_dot = on; }

/* dot(row, x): by default float32 NEON accumulation in blocks of 256 (4 vector accumulators), each block
 * folded into a double; with lmq_set_exact_dot every product is accumulated in double, as in the verified
 * reference runs. The block form differs from the exact one by float rounding (~1e-7 relative). */
static inline double dot_row(const float *a, const float *b, uint64_t n) {
    if (!g_exact_dot) {
#if defined(__ARM_NEON)
        double total = 0; uint64_t i = 0;
        while (i + 16 <= n) {
            float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
            uint64_t end = i + 256 < n ? i + 256 : n; end = i + ((end - i) & ~15ull);
            for (; i < end; i += 16) {
                s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
                s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
                s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
                s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
            }
            total += (double)vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        }
        for (; i < n; i++) total += (double)a[i] * (double)b[i];
        return total;
#endif
    }
    double acc = 0;
    for (uint64_t c = 0; c < n; c++) acc += (double)a[c] * (double)b[c];
    return acc;
}

/* Direct dots for float-format rows (no dequantization buffer). Same block-of-256 float32 accumulation as dot_row. */
static inline double dot_direct(uint32_t type, const uint8_t *row, const float *x, uint64_t n) {
#if defined(__ARM_NEON)
    double total = 0; uint64_t i = 0;
    while (i + 8 <= n) {
        float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
        uint64_t end = i + 256 < n ? i + 256 : n; end = i + ((end - i) & ~7ull);
        for (; i < end; i += 8) {
            float32x4_t a0, a1;
            if (type == 0) { a0 = vld1q_f32((const float *)row + i); a1 = vld1q_f32((const float *)row + i + 4); }
            else if (type == 1) { float16x8_t h = vld1q_f16((const __fp16 *)row + i); a0 = vcvt_f32_f16(vget_low_f16(h)); a1 = vcvt_high_f32_f16(h); }
            else { uint16x8_t b = vld1q_u16((const uint16_t *)row + i); a0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)); a1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16)); }
            s0 = vfmaq_f32(s0, a0, vld1q_f32(x + i));
            s1 = vfmaq_f32(s1, a1, vld1q_f32(x + i + 4));
        }
        total += (double)vaddvq_f32(vaddq_f32(s0, s1));
    }
    for (; i < n; i++) {
        float a;
        if (type == 0) memcpy(&a, row + 4 * i, 4);
        else if (type == 1) { _Float16 h; memcpy(&h, row + 2 * i, 2); a = (float)h; }
        else { uint32_t u = (uint32_t)((const uint16_t *)row)[i] << 16; memcpy(&a, &u, 4); }
        total += (double)a * (double)x[i];
    }
    return total;
#else
    (void)type; (void)row; (void)x; (void)n; return 0;
#endif
}
static inline bool direct_ok(uint32_t type) {
#if defined(__ARM_NEON)
    return !g_exact_dot && (type == 0 || type == 1 || type == 30);
#else
    (void)type; return false;
#endif
}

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
    const bool direct = direct_ok(w->type);
    for (uint64_t r = r0; r < r1; r++) {
        if (direct) { j->y[r] = (float)dot_direct(w->type, w->data + r * j->rb, j->x, w->cols); continue; }
        if (!lmq_dequant_row(w->type, w->data + r * j->rb, j->rb, row, w->cols)) { j->failed = 1; break; }
        j->y[r] = (float)dot_row(row, j->x, w->cols);
    }
    free(row);
}

typedef struct { const lmq_weight *w; const float *x; float *y; size_t n, rb; uint64_t chunk; volatile int failed; } mjob;
static void run_mchunk(void *ctx, size_t i) {
    mjob *j = ctx; const lmq_weight *w = j->w;
    uint64_t r0 = (uint64_t)i * j->chunk, r1 = r0 + j->chunk < w->rows ? r0 + j->chunk : w->rows;
    float *row = malloc(w->cols * sizeof *row);
    if (!row) { j->failed = 1; return; }
    const bool direct = direct_ok(w->type);
    for (uint64_t r = r0; r < r1; r++) {
        if (direct) { for (size_t t = 0; t < j->n; t++) j->y[t * w->rows + r] = (float)dot_direct(w->type, w->data + r * j->rb, j->x + t * w->cols, w->cols); continue; }
        if (!lmq_dequant_row(w->type, w->data + r * j->rb, j->rb, row, w->cols)) { j->failed = 1; break; }
        for (size_t t = 0; t < j->n; t++) {
            j->y[t * w->rows + r] = (float)dot_row(row, j->x + t * w->cols, w->cols);
        }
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
    if (g_qdot && lmq_qdot_supports(w->type) && lmq_qdot_matmat(w, x, 1, y, threads())) return true;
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

bool lmq_matmat(const lmq_weight *w, const float *X, size_t n, float *Y) {
    if (g_qdot && lmq_qdot_supports(w->type) && lmq_qdot_matmat(w, X, n, Y, threads())) return true;
    size_t rb = lmq_gguf_row_bytes(w->type, w->cols);
    if (!rb || !w->data || !n) return false;
    float *R = NULL;
    if (g_compat) {                                   /* round every input vector as lmq_matvec would */
        R = malloc(n * w->cols * sizeof *R); if (!R) return false;
        for (size_t t = 0; t < n; t++) {
            bool ok; float *r = ggml_round_activations(w->type, X + t * w->cols, (size_t)w->cols, &ok);
            if (!ok) { free(R); return false; }
            memcpy(R + t * w->cols, r ? r : X + t * w->cols, w->cols * sizeof *R); free(r);
        }
        X = R;
    }
    unsigned nt = threads();
    uint64_t chunk = nt <= 1 || w->rows * w->cols * n < (1u << 18) ? (w->rows ? w->rows : 1) : (w->rows + 4ull * nt - 1) / (4ull * nt);
    if (chunk < 1) chunk = 1;
    mjob j = { w, X, Y, n, rb, chunk, 0 };
    size_t jobs = (size_t)((w->rows + chunk - 1) / chunk);
    if (jobs <= 1) run_mchunk(&j, 0); else dispatch_apply_f(jobs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &j, run_mchunk);
    free(R);
    return !j.failed;
}

bool lmq_matvec(const lmq_weight *w, const float *x, float *y) {
    if (g_qdot && lmq_qdot_supports(w->type) && !g_hook && lmq_qdot_matmat(w, x, 1, y, threads())) return true;   /* quantizes the activation itself */
    if (!g_compat) return matvec_exact(w, x, y);
    bool ok; float *r = ggml_round_activations(w->type, x, (size_t)w->cols, &ok);
    if (!ok) return false;
    bool res = matvec_exact(w, r ? r : x, y);
    free(r);
    return res;
}

bool lmq_matvec_hook_active(void) { return g_hook != NULL; }

bool lmq_matvec_st(const lmq_weight *w, const float *x, float *y) {
    if (g_qdot && lmq_qdot_supports(w->type) && lmq_qdot_matmat(w, x, 1, y, 1)) return true;
    size_t rb = lmq_gguf_row_bytes(w->type, w->cols);
    if (!rb || !w->data) return false;
    float *R = NULL;
    if (g_compat) { bool ok; R = ggml_round_activations(w->type, x, (size_t)w->cols, &ok); if (!ok) return false; if (R) x = R; }
    job j = { w, x, y, rb, w->rows ? w->rows : 1, 0 };
    run_chunk(&j, 0);
    free(R);
    return !j.failed;
}

double lmq_dot_f32(const float *a, const float *b, size_t n) { return dot_row(a, b, n); }
unsigned lmq_thread_count(void) { return threads(); }
