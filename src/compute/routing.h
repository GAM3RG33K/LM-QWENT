#ifndef LMQ_ROUTING_H
#define LMQ_ROUTING_H

#include <stdbool.h>
#include <stddef.h>

#define LMQ_QWEN4_EXPERT_COUNT 256
#define LMQ_QWEN4_SELECTED_EXPERTS 8

/* Select the largest logits, then softmax only those logits and multiply by
 * expert_scale. Equal logits prefer the lower expert index. Returns false for
 * invalid arguments or any non-finite logit/scale, without changing outputs. */
bool lmq_qwen4_route(const float *logits, size_t expert_count,
                     size_t selected_count, float expert_scale,
                     size_t *expert_ids, float *weights);

#endif
