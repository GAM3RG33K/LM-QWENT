#ifndef LMQ_MTL_OPS_H
#define LMQ_MTL_OPS_H

#include "attn.h"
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

#endif
