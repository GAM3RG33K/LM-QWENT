#ifndef LMQ_MOE_H
#define LMQ_MOE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "linear.h"

enum { LMQ_EXPERT_GATE = 0, LMQ_EXPERT_UP = 1, LMQ_EXPERT_DOWN = 2 };

/* Supplies one expert's weight matrix: gate/up are ff rows x n_embd cols, down
 * is n_embd rows x ff cols. The engine backs this with the SSD expert cache;
 * the returned bytes only need to stay valid until the next call. */
typedef bool (*lmq_expert_fetch_fn)(void *ctx, int which, uint32_t expert, lmq_weight *out);

/* Optional: told which experts are about to be fetched (all three matrices of each) so the backing store can load them concurrently. */
typedef void (*lmq_expert_prefetch_fn)(void *ctx, const uint32_t *experts, size_t n);

/* Asynchronous variant: begin returns a handle and, for the 3 slices of each expert (gate, up, down), a job index
 * or -1 when already resident; wait blocks until one slice's bytes are valid (false if its read failed); end
 * finishes the batch. fetch() may be called between begin and the waits to obtain the slice pointers. */
typedef void *(*lmq_expert_prefetch_begin_fn)(void *ctx, const uint32_t *experts, size_t n, int *job_of_slice);
typedef bool (*lmq_expert_prefetch_wait_fn)(void *handle, int job);
typedef bool (*lmq_expert_prefetch_end_fn)(void *handle);

typedef struct {
    uint32_t n_embd, n_expert, n_used, ff, shared_ff;
    lmq_weight router;                 /* n_expert rows x n_embd cols */
    lmq_weight shared_gate_in;         /* 1 row x n_embd cols; data NULL disables the shared expert */
    lmq_weight shared_gate, shared_up; /* shared_ff rows x n_embd cols */
    lmq_weight shared_down;            /* n_embd rows x shared_ff cols */
    lmq_expert_fetch_fn fetch;
    void *fetch_ctx;
    lmq_expert_prefetch_fn prefetch;   /* may be NULL */
    lmq_expert_prefetch_begin_fn prefetch_begin;   /* may be NULL (then prefetch is used synchronously) */
    lmq_expert_prefetch_wait_fn prefetch_wait;
    lmq_expert_prefetch_end_fn prefetch_end;
} lmq_moe;

/* Routed experts (softmax over the selected logits, weights sum to 1) plus the
 * sigmoid-gated shared expert. out receives n_embd floats. When selected_out is
 * non-NULL it receives the n_used chosen expert ids and weights_out the matching
 * normalized routing weights (for route capture). */
bool lmq_moe_forward(const lmq_moe *m, const float *x, float *out, uint32_t *selected_out, float *weights_out);

/* The same for n tokens at once (X, OUT: n rows of n_embd floats). Every expert chosen by any token is
 * fetched once and applied to all the tokens that chose it, so expert reads per token fall as n grows.
 * Each token's result is bit-identical to lmq_moe_forward on it (contributions are summed in the
 * token's own routing order). n <= 4096. */
bool lmq_moe_forward_batch(const lmq_moe *m, const float *X, size_t n, float *OUT);

#endif
