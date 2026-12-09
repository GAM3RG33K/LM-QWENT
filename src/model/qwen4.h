#ifndef LMQ_QWEN4_H
#define LMQ_QWEN4_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

#define LMQ_QWEN4_MAX_LAYERS 64
#define LMQ_QWEN4_PLE_HEADS 16

/* Hyperparameters of the `qwen4exp` architecture, read from GGUF metadata. */
typedef struct {
    uint32_t n_layers;          /* includes the multi-token-prediction layer */
    uint32_t mtp_layers;        /* trailing layers used only for MTP (nextn) */
    uint32_t n_embd, n_head, n_head_kv, key_len, val_len, rope_dims;
    uint32_t n_expert, n_expert_used, expert_ff, shared_ff;
    uint32_t ssm_conv, ssm_state, ssm_groups, ssm_rank, ssm_inner;
    uint32_t hc_count, hc_low_rank;
    uint32_t idx_heads, idx_key_len, idx_top_k;
    uint32_t ple_ngram, ple_heads_per_ngram, ple_conv, ple_layer_dim, ple_eos, ple_image;
    uint32_t context_length, vocab;
    uint64_t ple_rows;          /* rows of the stacked PLE embedding (last head end rounded up to 512, as observed in the checkpoint) */
    float rope_base, rms_eps;
    uint32_t rope_sections[4];                /* interleaved M-RoPE sections (t, h, w, extra); all zero when the key is absent */
    bool recurrent[LMQ_QWEN4_MAX_LAYERS];     /* true: SSM layer, false: attention */
    uint32_t compress_ratio[LMQ_QWEN4_MAX_LAYERS];
    uint32_t ple_layer;                       /* the single layer that carries PLE tensors */
    uint32_t ple_head_count;
    int64_t ple_multipliers[3];
    int64_t ple_head_offsets[LMQ_QWEN4_PLE_HEADS];
    int64_t ple_head_vocab[LMQ_QWEN4_PLE_HEADS];
} lmq_qwen4_config;

/* Fails (msg names the key) when the architecture is not qwen4exp or any
 * required key is missing, zero or inconsistent (for example arrays whose
 * length differs from the layer count). */
bool lmq_qwen4_config_load(const lmq_gguf *g, int fd, lmq_qwen4_config *c, char *msg, size_t msg_size);

/* Checks that the shards together hold exactly the tensors the architecture
 * needs: every expected name present once with the expected dims, and no
 * unknown tensor. Does not check codecs (see lmq_gguf_check_codecs). */
bool lmq_qwen4_check_tensors(const lmq_qwen4_config *c, const lmq_gguf *const *files, size_t nfiles,
                             char *msg, size_t msg_size);

#endif
