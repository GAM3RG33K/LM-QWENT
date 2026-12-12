#ifndef LMQ_MODEL_H
#define LMQ_MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tokenizer.h"

typedef struct lmq_model lmq_model;
typedef struct lmq_session lmq_session;

/* Expert reads through the OS page cache (default on): reclaimable memory outside the engine ledger that acts as a second cache level. Call before opening a model. */
void lmq_model_set_os_cache(bool on);
/* Progress of lmq_model_open_ex: stage text and done/total counts (total 0 when unknown). Set before opening; NULL turns it off. */
void lmq_model_set_progress(void (*cb)(void *ctx, const char *stage, uint64_t done, uint64_t total), void *ctx);

/* Cache-aware routing for decode (see LMQ_CACHE_ROUTE in model.c): a chosen expert that is not in the cache and weighs
 * less than skip is swapped for a resident expert whose router logit is within margin, or dropped. skip 0 turns it off. */
void lmq_set_cache_route(float skip, float margin);
/* Prefill block size for models opened afterwards (GPU engine): 1024 (default) or 2048 tokens (4096 measured faster still, but its peak footprint passed the 8 GB limit). Larger blocks read each
 * expert once per block, so long prompts read fewer bytes; their buffers borrow slots at the end of the expert cache only while a
 * prompt longer than 1,024 tokens is processed, then hand them back empty. If the buffers would need more than a third of the
 * cache, the model stays at 1,024. lmq_model_prefill_block reports the size in effect (feed lmq_prefill chunks of that size). */
void lmq_set_prefill_block(uint32_t n);
uint32_t lmq_model_prefill_block(const lmq_model *m);
uint32_t lmq_model_prefill_block_slots(const lmq_model *m);

typedef struct {
    uint64_t headroom_bytes;      /* kept free inside the 8 GB engine cap; 0 selects 250 MB */
    uint64_t expert_cache_bytes;  /* 0 fills whatever the ledger has left, up to all experts */
    bool use_gpu;                 /* run large matrix-vector products on Metal when available (results match the CPU to float rounding) */
    bool ggml_compat;             /* llama.cpp-compatible rounding of activations and half-precision KV (see lmq_set_ggml_compat); off = full float */
    uint32_t max_context;         /* positions per session; 0 selects 8192. Attention caches grow with it (about 47 KB per position) */
    bool use_mtp;                 /* bind the multi-token-prediction block (blk.40) and charge it to the ledger; enables lmq_mtp_step */
    const char *kv_ssd_dir;       /* spill full attention pages to an unlinked temporary file in this directory (NULL: keep all in RAM) */
    uint32_t kv_resident_pages;   /* with kv_ssd_dir: pages of 128 positions kept in RAM per attention layer (0: 8) */
    uint32_t experts_used;        /* routed experts per token; 0 keeps the checkpoint's count, a smaller value trades accuracy for speed */
} lmq_model_options;

typedef struct {
    uint64_t ledger_reserved, ledger_high_water, ledger_usable;
    uint64_t hot_weight_bytes;    /* memory-mapped weights read every token, charged to the ledger */
    uint64_t cache_hits, cache_misses, cache_evictions, cache_bytes_read;
    uint32_t cache_slots, cache_used;
} lmq_model_stats;

/* Opens the shards read-only (memory-mapped, nothing is read up front), reads
 * the hyperparameters, binds and shape-checks every tensor, refuses unsupported
 * codecs, and loads the tokenizer. On failure returns NULL and fills msg. */
lmq_model *lmq_model_open(const char *const *shard_paths, size_t n_shards, char *msg, size_t msg_size);
/* Same with explicit limits. Refuses with a capacity message when the hot weights,
 * tokenizer and one session do not fit under the cap minus headroom. Per-token
 * working weights are memory-mapped and charged by size; expert slices, the PLE
 * table and embedding rows are read with F_NOCACHE preads, experts through a
 * bounded LRU cache whose whole size is reserved up front. */
lmq_model *lmq_model_open_ex(const char *const *shard_paths, size_t n_shards, const lmq_model_options *opts, char *msg, size_t msg_size);
lmq_model_stats lmq_model_get_stats(const lmq_model *m);
void lmq_model_close(lmq_model *m);

const lmq_tokenizer *lmq_model_tokenizer(const lmq_model *m);
uint32_t lmq_model_vocab(const lmq_model *m);
uint32_t lmq_model_embd(const lmq_model *m);      /* hidden size */
uint32_t lmq_model_layers(const lmq_model *m);    /* layers run per token (MTP layer excluded) */
uint32_t lmq_model_window(const lmq_model *m);
const char *lmq_model_name(const lmq_model *m);      /* the checkpoint's general.name, e.g. Qwen4-35B-A3B */    /* positions a session can hold (the max_context option) */

/* One sequence: recurrent state, attention caches, PLE history, position. */
lmq_session *lmq_session_new(const lmq_model *m);
void lmq_session_free(lmq_session *s);
/* Disk snapshot of a session (GPU engine, KV in memory): the state after the tokens read so far. lmq_session_load needs a fresh session of the same model and
 * window; a snapshot made for another model file or geometry is refused. Both return false on any failure. */
bool lmq_session_save(const lmq_session *s, const char *path);
bool lmq_session_load(lmq_session *s, const char *path);
uint64_t lmq_model_snapshot_id(const lmq_model *m);
uint32_t lmq_session_position(const lmq_session *s);
size_t lmq_session_bytes(const lmq_session *s);

/* Rotary position of the next text token. It equals lmq_session_position until an image is fed,
 * because an image of nx x ny tokens occupies nx*ny cache slots but only max(nx, ny) positions. */
uint32_t lmq_session_next_position(const lmq_session *s);
void lmq_session_skip_positions(lmq_session *s, uint32_t n);

/* Feeds one image token: embd (n_embd floats from the vision encoder) replaces the token
 * embedding; PLE hashes the checkpoint's image token id. The token at grid cell (row, col)
 * rotates at t = base, h = base + row, w = base + col, where base is
 * lmq_session_next_position before the first image token. After the last token of the
 * image the caller advances with lmq_session_skip_positions(s, max(nx, ny)). Needs the same
 * slot and window checks as lmq_forward. logits may be NULL (prefill). */
bool lmq_forward_embd(const lmq_model *m, lmq_session *s, const float *embd, uint32_t row, uint32_t col, uint32_t base, float *logits);

/* Runs one token through the first n_layers layers (pass lmq_model_layers(m) for
 * the full model). At full depth logits receives vocab floats; at partial depth
 * (debugging) it receives the hc*n_embd residual streams instead, if non-NULL.
 * Returns false for a token id outside the vocabulary, a position past the
 * window, or a failed weight read or shape check. */
bool lmq_forward(const lmq_model *m, lmq_session *s, uint32_t token, uint32_t n_layers, float *logits);

/* One prompt token for batched prefill: a text token, or an image embedding (embd non-NULL; has_rp with
 * its {t,h,w} positions as in lmq_forward_embd). Text tokens take the session's next position. */
typedef struct { uint32_t token; const float *embd; bool has_rp; uint32_t rp[3]; } lmq_prefill_item;

/* Feeds n tokens without computing logits, in blocks that share expert reads. Bit-identical to calling
 * lmq_forward / lmq_forward_embd on each (CPU path; with layer/route/debug observers installed it does
 * exactly that). The caller feeds the last prompt token with lmq_forward when it needs logits. The caller
 * advances positions after an image (lmq_session_skip_positions) between items as usual: a block may not
 * contain an image's trailing skip, so call lmq_prefill separately around images. */
/* Tokens handled per block by lmq_prefill; longer inputs are split internally. */
#ifndef LMQ_PREFILL_BLOCK
#define LMQ_PREFILL_BLOCK 1024
#endif
/* Largest block lmq_set_prefill_block accepts; callers that chunk prompts size their item arrays with it. */
#define LMQ_PREFILL_BLOCK_MAX 2048
bool lmq_prefill(const lmq_model *m, lmq_session *s, const lmq_prefill_item *items, size_t n);

/* Debug hook: called after each layer of every lmq_forward with the layer index
 * and the hc*n_embd residual streams; at full depth it is called once more with
 * layer == lmq_model_layers(m) and the n_embd-wide final hidden state (the output norm). Used by the reference comparison to find the
 * first layer that diverges. Pass NULL to remove. Not thread-safe. */
typedef void (*lmq_layer_hook)(void *ctx, uint32_t layer, const float *streams, size_t count);
void lmq_set_layer_hook(lmq_layer_hook fn, void *ctx);

/* Debug hook: the experts chosen for one token at one layer and their routing
 * weights, called before the experts run. Used to record real routes. Pass NULL to
 * remove. */
typedef void (*lmq_route_hook)(void *ctx, uint32_t layer, uint32_t pos, const uint32_t *experts, const float *weights, uint32_t n);
void lmq_set_route_hook(lmq_route_hook fn, void *ctx);

/* Layer-by-layer access for verification: run one layer on streams that did not come
 * from the layer below (for example the reference's recorded streams), so each layer's
 * own error shows without the error of the layers before it. Use a fresh session per
 * layer: begin (token embedding and PLE rows, fills streams_out with the initial
 * streams), run (layer `layer` on streams, updating its state at the session's
 * position), end (advances the position). */
bool lmq_layerwise_begin(const lmq_model *m, lmq_session *s, uint32_t token, float *streams_out);
bool lmq_layerwise_run(const lmq_model *m, lmq_session *s, uint32_t layer, float *streams);
void lmq_layerwise_end(lmq_session *s);

/* Hidden state of the last full-depth forward: hc*n_embd residual streams after the final
 * layer, before the output head. This is the "h" the MTP block consumes. */
const float *lmq_session_last_h(const lmq_session *s);

/* One step of the multi-token-prediction block. `token` is the token at position `pos`
 * (not yet processed by the main model or already processed), h_in the main model's hidden
 * state for position pos-1 (or the previous draft step's h_out when chaining). Writes draft
 * logits for the token at pos+1 and, if non-NULL, the hidden state to chain with. Uses its
 * own attention cache inside the session, so draft steps never touch the main model's
 * state; a step at an already-used position overwrites it. Requires use_mtp. */
bool lmq_mtp_step(const lmq_model *m, lmq_session *s, uint32_t token, const float *h_in, uint32_t pos, float *logits, float *h_out);

/* Prints accumulated per-phase timings of layer_body to stderr (single-token path only). */
void lmq_prof_report(void);

#endif
