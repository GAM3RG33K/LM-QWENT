#ifndef LMQ_MTL_OPS_H
#define LMQ_MTL_OPS_H

#include "attn.h"
#include "moe.h"
#include "gdn.h"
#include "mtl.h"
#include "qwen4_ops.h"

/* Host side of the engine's Metal kernels: each function records the dispatches of one operation of the
 * CPU reference (same arguments, same results to float rounding). All pointers must lie in lmq_mtl_alloc
 * memory, including the weights and vectors inside the structs. */

/* Hyper-connection mix: mixed (n_embd) and inject (hc, may be NULL for the output head) from the streams. */
size_t lmq_mtl_hc_scratch_floats(const lmq_hc_mix_weights *w);   /* scratch the mix needs */
bool lmq_mtl_enc_hc_mix(lmq_mtl_cmd *c, const lmq_hc_mix_weights *w, const float *streams, float *mixed, float *inject, float *scratch);
bool lmq_mtl_enc_hc_combine(lmq_mtl_cmd *c, float *streams, const float *block_out, const float *inject, uint32_t n_embd, uint32_t hc);

/* One token of a gated delta-net layer; state as lmq_gdn_state_floats. Dimension 128 per head. */
size_t lmq_mtl_gdn_scratch_floats(const lmq_gdn *g);
bool lmq_mtl_enc_gdn(lmq_mtl_cmd *c, const lmq_gdn *g, float *state, const float *x, float *out, float *scratch);

/* One token of a gated GQA attention layer at slot pos with rotary positions rp (t, h, w), dense over the cached
 * positions (pos < 2048 and, for indexer layers, no more visible blocks than top_pools: the caller checks).
 * The cache must have been created with lmq_attn_cache_opts.gpu. Indexer keys are kept up to date. */
size_t lmq_mtl_attn_scratch_floats(const lmq_attn *a);
bool lmq_mtl_enc_attn(lmq_mtl_cmd *c, const lmq_attn *a, lmq_attn_cache *cache, uint32_t pos, const uint32_t rp[3], const float *x, float *out, float *scratch);

/* MoE in two steps. The router runs with the dense half of the layer; the host reads the logits, selects the experts
 * (lmq_qwen4_route) and makes their slices resident. The expert step then runs gate/up/down of the selected experts
 * from the cache slab (one expert slice per slot) plus the shared expert, and adds the combined output into the
 * streams with the hyper-connection weights. */
typedef struct {
    uint32_t type_gate, type_up, type_down;   /* codecs of the three expert stacks of this layer */
    const void *slab;                         /* GPU memory holding the slots */
    uint64_t slot_bytes;
} lmq_mtl_moe_slab;
size_t lmq_mtl_moe_scratch_floats(const lmq_moe *m);
bool lmq_mtl_enc_moe_router(lmq_mtl_cmd *c, const lmq_moe *m, const float *x, float *logits);
/* The expert step in pieces, so resident experts can run while missing slices are still being read. Experts are
 * numbered 0..n_used-1 in the order of ids/wts; a part covers [first, first + count). Scratch rows follow the
 * expert number, so parts can run in any order before the combine. */
bool lmq_mtl_enc_moe_part(lmq_mtl_cmd *c, const lmq_moe *m, const lmq_mtl_moe_slab *slab, const int32_t *ids, uint32_t first, uint32_t count, const float *x, float *scratch);
bool lmq_mtl_enc_moe_shared(lmq_mtl_cmd *c, const lmq_moe *m, const float *x, float *scratch);
bool lmq_mtl_enc_moe_combine(lmq_mtl_cmd *c, const lmq_moe *m, const float *wts, float *streams, const float *inject, uint32_t hc, float *scratch);
/* ids: int32 [3][n_used] slot indices (gate, up, down), wts: n_used routing weights (both GPU memory). */
bool lmq_mtl_enc_moe_experts(lmq_mtl_cmd *c, const lmq_moe *m, const lmq_mtl_moe_slab *slab, const int32_t *ids, const float *wts, const float *x, float *streams, const float *inject, uint32_t hc, float *scratch);

/* ---- token-batched versions (prefill): n tokens in, n tokens out; per-token rows are contiguous ---- */
size_t lmq_mtl_hc_scratch_floats_n(const lmq_hc_mix_weights *w, uint32_t n);
bool lmq_mtl_enc_hc_mix_n(lmq_mtl_cmd *c, const lmq_hc_mix_weights *w, const float *streams, float *mixed, float *inject, float *scratch, uint32_t n);
bool lmq_mtl_enc_hc_combine_n(lmq_mtl_cmd *c, float *streams, const float *block_out, const float *inject, uint32_t n_embd, uint32_t hc, uint32_t n);

size_t lmq_mtl_gdn_scratch_floats_n(const lmq_gdn *g, uint32_t n);
bool lmq_mtl_enc_gdn_n(lmq_mtl_cmd *c, const lmq_gdn *g, float *state, const float *x, float *out, float *scratch, uint32_t n);

/* Tokens occupy slots pos0 .. pos0+n-1; rps is uint32 [n][3] (t, h, w) in GPU memory. */
size_t lmq_mtl_attn_scratch_floats_n(const lmq_attn *a, uint32_t n);
bool lmq_mtl_enc_attn_n(lmq_mtl_cmd *c, const lmq_attn *a, lmq_attn_cache *cache, uint32_t pos0, const uint32_t *rps, const float *x, float *out, float *scratch, uint32_t n);

/* MoE for n tokens. router: logits [n][n_expert]. After routing on the host, experts_n_part runs the experts of one
 * routed expert id for the tokens listed (tok: token indices, dst: token*U + k rows of the Y buffer), using the
 * slice slots of the three matrices. */
size_t lmq_mtl_moe_scratch_floats_n(const lmq_moe *m, uint32_t n);
bool lmq_mtl_enc_moe_router_n(lmq_mtl_cmd *c, const lmq_moe *m, const float *x, float *logits, uint32_t n);
bool lmq_mtl_enc_moe_expert_n(lmq_mtl_cmd *c, const lmq_moe *m, const lmq_mtl_moe_slab *sl, uint32_t slot_gate, uint32_t slot_up, uint32_t slot_down,
                              const float *x, const uint32_t *tok, const uint32_t *dst, uint32_t count, float *scratch, uint32_t n);
bool lmq_mtl_enc_moe_shared_n(lmq_mtl_cmd *c, const lmq_moe *m, const float *x, float *scratch, uint32_t n);
bool lmq_mtl_enc_moe_combine_n(lmq_mtl_cmd *c, const lmq_moe *m, const float *wts, float *streams, const float *inject, uint32_t hc, float *scratch, uint32_t n);

/* True when the GPU can run this attention layer for tokens pos0 .. pos0+n-1: dense below 2048 positions, sparse (indexer top-k selection) beyond. */
bool lmq_mtl_attn_gpu_ok(const lmq_attn *a, const lmq_attn_cache *cache, uint32_t pos0, uint32_t n);

#endif
