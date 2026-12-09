#ifndef LMQ_IQUANT_H
#define LMQ_IQUANT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ggml type ids (stable GGUF values). */
enum {
    LMQ_TYPE_F32 = 0, LMQ_TYPE_F16 = 1, LMQ_TYPE_Q4_0 = 2, LMQ_TYPE_Q4_1 = 3,
    LMQ_TYPE_Q5_0 = 6, LMQ_TYPE_Q5_1 = 7, LMQ_TYPE_Q8_0 = 8,
    LMQ_TYPE_Q2_K = 10, LMQ_TYPE_Q3_K = 11, LMQ_TYPE_Q4_K = 12, LMQ_TYPE_Q5_K = 13, LMQ_TYPE_Q6_K = 14,
    LMQ_TYPE_IQ2_XXS = 16, LMQ_TYPE_IQ2_XS = 17, LMQ_TYPE_IQ3_XXS = 18, LMQ_TYPE_IQ1_S = 19,
    LMQ_TYPE_IQ4_NL = 20, LMQ_TYPE_IQ3_S = 21, LMQ_TYPE_IQ2_S = 22, LMQ_TYPE_IQ4_XS = 23,
    LMQ_TYPE_IQ1_M = 29, LMQ_TYPE_BF16 = 30, LMQ_TYPE_MXFP4 = 39
};

/* Dequantize one row of n elements from packed GGML blocks. src_bytes must equal
 * lmq_gguf_row_bytes(type, n). Returns false for unsupported type, bad length or
 * n not a multiple of the block size, leaving dst untouched. */
bool lmq_dequant_row(uint32_t type, const void *src, size_t src_bytes, float *dst, size_t n);

#endif
