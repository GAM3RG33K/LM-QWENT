#ifndef LMQ_ATTN_H
#define LMQ_ATTN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "kv.h"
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
    uint32_t mrope[3];          /* interleaved M-RoPE sections (t, h, w); zeros: plain rotation by the t position */
} lmq_attn;

/* Where a layer's keys and values live. Rows are grouped in pages of page_positions positions
 * (keys then values). All pages stay in RAM by default. With ssd_dir set, a page that is full is
 * also written to an unlinked temporary file there (F_NOCACHE, so nothing outlives the process or
 * lands in the page cache) and at most resident_pages pages are kept in RAM; others are read back
 * when attention needs them. The newest page is never evicted until it is full and written. */
typedef struct {
    uint32_t page_positions;   /* 0 selects 128 */
    uint32_t resident_pages;   /* 0 keeps every page resident (only meaningful with ssd_dir) */
    const char *ssd_dir;       /* NULL: RAM only */
    bool gpu;                  /* allocate everything with the hook of lmq_attn_set_gpu_alloc, pages in one contiguous block (no SSD paging) */
} lmq_attn_cache_opts;

/* Allocator for GPU-visible (shared) memory, used when lmq_attn_cache_opts.gpu is set. Returned memory is zeroed. */
void lmq_attn_set_gpu_alloc(void *(*alloc)(size_t), void (*release)(void *));
/* 8-bit key/value storage for caches created afterwards (needs dim and kv-heads * dim to be multiples of 32; not with a spill file): int8 values with one half scale per
 * 32 values, page layout [K int8 | V int8 | K scales | V scales]. About half the memory of half precision. */
void lmq_attn_set_kv_q8(bool on);
bool lmq_attn_kv_q8(void);

#define LMQ_IDX_SCORE_TOKENS 8

typedef struct lmq_attn_cache {
    uint32_t capacity, page_positions, n_pages, max_resident, resident;
    bool half, paged;                   /* half: keys and values stored as 16-bit floats */
    bool q8;                            /* keys and values stored as int8 with a half scale per 32 values (see lmq_attn_set_kv_q8) */
    size_t esize, row, page_bytes;
    uint8_t **pages; uint64_t *last_use; uint8_t *flushed; uint64_t tick;
    lmq_kv kv;                          /* spill file (paged only) */
    float *raw_ring;                    /* the last kpool raw indexer keys */
    float *pooled;                      /* one pooled key per completed block */
    uint32_t *slot_t;                   /* t position of every stored slot (indexer layers: pooled keys rotate at their first member's) */
    void *gpu_pages;                    /* one block holding every page when gpu allocated (pages[i] point into it) */
    float *idx_scores;                  /* GPU: indexer block scores of LMQ_IDX_SCORE_TOKENS tokens (capacity / kpool + 1 floats each) */
    uint64_t reads, writes;             /* pages read from and written to the spill file */
} lmq_attn_cache;

/* Bytes held in RAM at most (pages resident plus pooled keys), for the memory ledger. */
size_t lmq_attn_cache_bytes(const lmq_attn *a, uint32_t capacity);
size_t lmq_attn_cache_bytes_ex(const lmq_attn *a, uint32_t capacity, const lmq_attn_cache_opts *o);
bool lmq_attn_cache_init(const lmq_attn *a, lmq_attn_cache *c, uint32_t capacity);  /* RAM only */
bool lmq_attn_cache_init_ex(const lmq_attn *a, lmq_attn_cache *c, uint32_t capacity, const lmq_attn_cache_opts *o);
void lmq_attn_cache_free(lmq_attn_cache *c);

/* Processes the token at position pos (0-based, consecutive from 0). Fails when pos
 * is past the cache capacity or a shape check fails. */
bool lmq_attn_forward(const lmq_attn *a, lmq_attn_cache *cache, uint32_t pos, const float *x, float *out);

/* Same for a token whose rotary position differs from its slot (image tokens): `pos` is the
 * slot (consecutive from 0), rp = {t, h, w} the position on each M-RoPE axis. With
 * rp = {pos, pos, pos} this is lmq_attn_forward. */
bool lmq_attn_forward_pos(const lmq_attn *a, lmq_attn_cache *cache, uint32_t pos, const uint32_t rp[3], const float *x, float *out);

#endif
