#ifndef LMQ_LINEAR_H
#define LMQ_LINEAR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

/* A row-major packed weight matrix: rows of `cols` inputs each, so that
 * y[r] = dot(row r, x). `data` points at the packed bytes (not owned). */
typedef struct {
    uint32_t type;      /* GGUF type id */
    uint64_t rows, cols;
    const uint8_t *data;
} lmq_weight;

/* y = W x, dequantizing one row at a time (no full-matrix copy).
 * Fails on unsupported type or cols not a block multiple. */
bool lmq_matvec(const lmq_weight *w, const float *x, float *y);

/* dot(a, b) over n floats with the same accumulation as the matvec paths (NEON float blocks folded into double,
 * or all-double under lmq_set_exact_dot). */
double lmq_dot_f32(const float *a, const float *b, size_t n);
/* Number of worker threads the library uses (>= 1). */
unsigned lmq_thread_count(void);

/* Single-threaded matvec for callers that already run in parallel (never dispatches). */
bool lmq_matvec_st(const lmq_weight *w, const float *x, float *y);
bool lmq_matvec_hook_active(void);

/* Y[t*rows + r] = dot(row r, X[t*cols ..]) for n input vectors: every row is dequantized once and
 * dotted with all n vectors, so the result for each vector is bit-identical to lmq_matvec on it
 * (CPU path; the accelerator hook is not used). Used by batched prefill. */
bool lmq_matmat(const lmq_weight *w, const float *X, size_t n, float *Y);

/* Optional accelerator: when set, matvec offers every large product to it first and
 * falls back to the CPU path if it returns false. The engine installs the Metal
 * path here; tests that only link the CPU code leave it unset. */
typedef bool (*lmq_matvec_hook)(const lmq_weight *w, const float *x, float *y);
void lmq_set_matvec_hook(lmq_matvec_hook fn);

/* llama.cpp-compatible numerics: before each product the input vector is rounded the
 * way ggml rounds it for the weight's codec (Q8_0 blocks of 32 for Q8_0 and the 4/5-bit
 * legacy types, Q8_K blocks of 256 for K-quants and IQ types, half or bfloat16 for F16
 * and BF16 weights, untouched for F32). Off by default: full-float activations are
 * closer to the unquantized model; this exists so results can be compared with
 * llama.cpp without that rounding noise. */
void lmq_set_ggml_compat(bool on);
bool lmq_ggml_compat(void);

/* Integer-dot path for Q8_0/Q4_K/Q5_K/IQ2_XXS/IQ2_XS/IQ1_S/IQ1_M weights (activation quantized to int8 once per vector, as llama.cpp does). Faster and matches llama.cpp's numerics; other codecs and F32/F16/BF16 are unaffected. Off by default in the library. */
void lmq_set_qdot(bool on);
bool lmq_qdot_enabled(void);

/* true: accumulate every product in double (the order used by the verified reference runs); false (default): NEON float32 blocks folded into double, much faster, differing by float rounding. */
void lmq_set_exact_dot(bool on);

/* Worker threads for matvec; 0 (default) uses every online core, 1 forces the serial path. */
void lmq_set_threads(unsigned n);

/* Dequantizes n selected rows of a 2D tensor straight from the file with one
 * bounded read per row (no resident copy). out receives n * dims[0] floats.
 * Fails for a bad row index, unsupported codec or short read. */
bool lmq_gather_rows(int fd, const lmq_gguf_tensor *t, const uint32_t *rows, size_t n, float *out);

#endif
