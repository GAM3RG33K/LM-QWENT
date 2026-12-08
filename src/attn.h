#ifndef LMQ_ATTN_H
#define LMQ_ATTN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "linear.h"

/* Gated grouped-query attention layer of qwen4exp for text positions, one token at
 * a time, with the reference's sparse selection ("QSA", a lightning indexer).
 *
 * Keys are grouped into blocks of `kpool` consecutive positions. When a block
 * completes, its raw indexer keys are averaged, RMS-normalized and rotated at the
 * block's first position. For the token at position p the visible blocks are those
 * ending at or before p; the indexer scores them as sum over indexer heads of
 * relu(q_h . pooled_key) / sqrt(dim), keeps the best `top_pools`, and the token
 * attends to every position of those blocks plus the incomplete current block
 * (positions p-n_tail+1..p with n_tail = (p+1) % kpool). While at most top_pools
 * blocks are visible everything is selected and this is dense causal attention.
 * Rotary embedding is NeoX-style on the first rope_dims channels (for text the
 * reference's multi-axis rotary reduces to this). kpool 0 disables the indexer. */
typedef struct {
    uint32_t n_embd, n_head, n_head_kv, dim, rope_dims;
    float rope_base, eps;
    lmq_weight wq;              /* n_head*dim*2 rows (per head: q then gate) x n_embd cols */
    lmq_weight wk, wv;          /* n_head_kv*dim rows x n_embd cols */
    lmq_weight wo;              /* n_embd rows x n_head*dim cols */
    const float *q_norm, *k_norm; /* dim each */
    /* indexer */
    uint32_t kpool, top_pools, idx_heads, idx_dim;
    lmq_weight idx_q, idx_k;    /* idx_heads*idx_dim rows | idx_dim rows, x n_embd cols */
    const float *idx_q_norm, *idx_k_norm; /* idx_dim each */
    bool kv_half;               /* round stored keys and values (and indexer keys) to half precision, as llama.cpp's default KV cache does */
} lmq_attn;

/* Per-sequence caches for one attention layer, sized for `capacity` positions. */
typedef struct {
    uint32_t capacity;
    float *k, *v;      /* capacity x n_head_kv*dim, rotated keys and values */
    float *idx_raw;    /* capacity x idx_dim, raw indexer keys (kpool > 0) */
    float *pooled;     /* capacity/kpool x idx_dim */
} lmq_attn_cache;

size_t lmq_attn_cache_bytes(const lmq_attn *a, uint32_t capacity);
bool lmq_attn_cache_init(const lmq_attn *a, lmq_attn_cache *c, uint32_t capacity);  /* zeroed allocation */
void lmq_attn_cache_free(lmq_attn_cache *c);

/* Processes the token at position pos (0-based, consecutive from 0). Fails when pos
 * is past the cache capacity or a shape check fails. */
bool lmq_attn_forward(const lmq_attn *a, lmq_attn_cache *cache, uint32_t pos, const float *x, float *out);

#endif
