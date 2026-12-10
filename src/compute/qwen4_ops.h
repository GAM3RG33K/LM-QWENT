#ifndef LMQ_QWEN4_OPS_H
#define LMQ_QWEN4_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "linear.h"

/* Residual state is hc parallel streams of n_embd floats, stream-major inside a
 * token: element (stream s, channel e) is at s * n_embd + e. */

/* RMS norm per stream (over n_embd) then times gamma (hc*n_embd). */
void lmq_grouped_norm(const float *x, const float *gamma, uint32_t n_embd, uint32_t hc, float eps, float *out);

/* Start of a forward pass: every stream holds the token embedding. */
void lmq_hc_init(const float *embedding, uint32_t n_embd, uint32_t hc, float *streams);

typedef struct {
    uint32_t n_embd, hc, low_rank; /* low_rank 256 */
    float eps;
    const float *w_norm;           /* hc * n_embd, gamma already folded to 1 + w */
    lmq_weight down_inject;        /* (low_rank + hc) rows x hc*n_embd cols; NULL data when separate */
    lmq_weight down;               /* used by the output head (no inject): low_rank rows */
    lmq_weight up;                 /* hc*n_embd rows x low_rank cols */
} lmq_hc_mix_weights;

/* Grouped RMS norm per stream, low-rank gate, sigmoid-weighted mean of streams.
 * mixed receives n_embd floats. inject (hc floats) may be NULL when the block
 * has no inject rows (output head). Returns false on weight/shape errors. */
bool lmq_hc_mix(const lmq_hc_mix_weights *w, const float *streams, float *mixed, float *inject);

/* streams[s] += block_out * 2 * sigmoid(inject[s]). */
void lmq_hc_combine(float *streams, const float *block_out, const float *inject, uint32_t n_embd, uint32_t hc);

typedef struct {
    uint32_t n_embd, hc, kernel, dilation; /* kernel 4, dilation = n-gram size 3 */
    float eps;
    lmq_weight key, value;                 /* (hc*n_embd rows | n_embd rows) x emb cols */
    const float *norm_key, *norm_query, *norm_conv; /* hc * n_embd each */
    const float *conv_w;                   /* [kernel][hc*n_embd]: tap k of channel c at c*kernel + k */
} lmq_ple_weights;

/* Floats of per-sequence conv history: (kernel-1)*dilation rows of hc*n_embd. */
size_t lmq_ple_history_floats(const lmq_ple_weights *w);

/* One token of the per-layer embedding block. emb is the gathered n-gram
 * embedding row set (flattened). history holds the previous normalized rows,
 * oldest first, and is updated (zero-initialize it at sequence start). On
 * success streams is replaced by hidden + gated + conv_out. */
bool lmq_ple_apply(const lmq_ple_weights *w, const float *emb, float *history, float *streams);
/* The same for n consecutive tokens: emb rows are emb_stride floats apart, stream rows streams_stride apart; the key and value projections of all tokens are computed as matrix products. */
bool lmq_ple_apply_block(const lmq_ple_weights *w, const float *emb, size_t emb_stride, uint32_t n, float *history, float *streams, size_t streams_stride);

#endif
