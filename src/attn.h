#ifndef LMQ_ATTN_H
#define LMQ_ATTN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "linear.h"

/* Gated grouped-query attention layer of qwen4exp for text positions, one token
 * at a time. Dense causal attention over the cached positions, which equals the
 * reference's sparse (QSA) selection while every position fits in the indexer's
 * top-k window (idx_top_k tokens). Longer contexts return false until the indexer
 * is ported. Rotary embedding is the interleaved multi-axis kind of the reference;
 * for text all axes carry the same position, so it reduces to NeoX-style rotation
 * of the first rope_dims channels. */
typedef struct {
    uint32_t n_embd, n_head, n_head_kv, dim, rope_dims;
    uint32_t window;            /* largest context handled densely (indexer top_k) */
    float rope_base, eps;
    lmq_weight wq;              /* n_head*dim*2 rows (per head: q then gate) x n_embd cols */
    lmq_weight wk, wv;          /* n_head_kv*dim rows x n_embd cols */
    lmq_weight wo;              /* n_embd rows x n_head*dim cols */
    const float *q_norm, *k_norm; /* dim each */
} lmq_attn;

/* Floats of one cache (keys or values) per position. */
static inline size_t lmq_attn_row_floats(const lmq_attn *a) { return (size_t)a->n_head_kv * a->dim; }

/* Processes the token at position pos (0-based). kcache/vcache hold rows for
 * positions 0..pos-1 already; the new row is written at index pos. Positions are
 * consecutive: callers replay a sequence in order. */
bool lmq_attn_forward(const lmq_attn *a, float *kcache, float *vcache, uint32_t pos, const float *x, float *out);

#endif
