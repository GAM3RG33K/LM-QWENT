#ifndef LMQ_MODEL_H
#define LMQ_MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tokenizer.h"

typedef struct lmq_model lmq_model;
typedef struct lmq_session lmq_session;

/* Opens the shards read-only (memory-mapped, nothing is read up front), reads
 * the hyperparameters, binds and shape-checks every tensor, refuses unsupported
 * codecs, and loads the tokenizer. On failure returns NULL and fills msg. */
lmq_model *lmq_model_open(const char *const *shard_paths, size_t n_shards, char *msg, size_t msg_size);
void lmq_model_close(lmq_model *m);

const lmq_tokenizer *lmq_model_tokenizer(const lmq_model *m);
uint32_t lmq_model_vocab(const lmq_model *m);
uint32_t lmq_model_layers(const lmq_model *m);    /* layers run per token (MTP layer excluded) */
uint32_t lmq_model_window(const lmq_model *m);    /* longest context supported (dense attention window) */

/* One sequence: recurrent state, attention caches, PLE history, position. */
lmq_session *lmq_session_new(const lmq_model *m);
void lmq_session_free(lmq_session *s);
uint32_t lmq_session_position(const lmq_session *s);
size_t lmq_session_bytes(const lmq_session *s);

/* Runs one token through the first n_layers layers (pass lmq_model_layers(m) for
 * the full model). At full depth logits receives vocab floats; at partial depth
 * (debugging) it receives the hc*n_embd residual streams instead, if non-NULL.
 * Returns false for a token id outside the vocabulary, a position past the
 * window, or a failed weight read or shape check. */
bool lmq_forward(const lmq_model *m, lmq_session *s, uint32_t token, uint32_t n_layers, float *logits);

/* Debug hook: called after each layer of every lmq_forward with the layer index
 * and the hc*n_embd residual streams. Used by the reference comparison to find the
 * first layer that diverges. Pass NULL to remove. Not thread-safe. */
typedef void (*lmq_layer_hook)(void *ctx, uint32_t layer, const float *streams, size_t count);
void lmq_set_layer_hook(lmq_layer_hook fn, void *ctx);

#endif
