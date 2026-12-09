#ifndef LMQ_GDN_H
#define LMQ_GDN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "linear.h"

/* Gated DeltaNet linear-attention layer of qwen4exp (one token at a time). */
typedef struct {
    uint32_t n_embd;
    uint32_t heads_k, heads_v, dim;   /* 16, 32, 128; v heads reuse k head h % heads_k */
    uint32_t conv_kernel;             /* 4 */
    float eps;
    lmq_weight qkvz;                  /* (conv_channels + heads_v*dim) rows x n_embd cols */
    lmq_weight beta_alpha;            /* 2*heads_v rows: beta rows first, then alpha */
    const float *conv_w;              /* [conv_channels][conv_kernel]: tap k of channel c at c*K + k */
    const float *dt_bias, *a;         /* heads_v each; a is used as stored (already -exp(A_log)) */
    const float *norm;                /* dim */
    lmq_weight out;                   /* n_embd rows x heads_v*dim cols */
} lmq_gdn;

static inline uint32_t lmq_gdn_conv_channels(const lmq_gdn *g) { return (2 * g->heads_k + g->heads_v) * g->dim; }
/* Per-sequence state floats: conv history then the delta-rule matrices. Zero it at sequence start. */
size_t lmq_gdn_state_floats(const lmq_gdn *g);

/* One token: reads x (n_embd), updates state, writes out (n_embd). */
bool lmq_gdn_forward(const lmq_gdn *g, float *state, const float *x, float *out);

#endif
