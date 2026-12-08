#ifndef LMQ_QDOT_H
#define LMQ_QDOT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "linear.h"

/* Integer-dot products on packed weights (Q8_0, Q4_K, Q5_K, IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M), as llama.cpp does:
 * the activation vector is quantized once and rows are dotted without dequantizing. Results are the
 * ggml results for those codecs (not the float-activation results of the plain path). */
bool lmq_qdot_supports(uint32_t type);

/* Y[t*rows + r] for n input vectors X[t*cols ..]; each vector is quantized once. cols must be a multiple
 * of the codec's activation block (256 for K/IQ types, 32 for Q8_0). Splits rows across threads. */
bool lmq_qdot_matmat(const lmq_weight *w, const float *X, size_t n, float *Y, unsigned threads);

#endif
