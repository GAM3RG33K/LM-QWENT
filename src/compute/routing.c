#include "routing.h"

#include <math.h>

bool lmq_qwen4_route(const float *logits, size_t expert_count,
                     size_t selected_count, float expert_scale,
                     size_t *expert_ids, float *weights)
{
    size_t ids[LMQ_QWEN4_EXPERT_COUNT];
    float selected_logits[LMQ_QWEN4_SELECTED_EXPERTS];
    float max_logit;
    double sum = 0.0;

    if (logits == NULL || expert_ids == NULL || weights == NULL ||
        expert_count == 0 || expert_count > LMQ_QWEN4_EXPERT_COUNT ||
        selected_count == 0 || selected_count > expert_count ||
        selected_count > LMQ_QWEN4_SELECTED_EXPERTS ||
        !isfinite(expert_scale)) {
        return false;
    }

    for (size_t i = 0; i < expert_count; ++i) {
        if (!isfinite(logits[i])) {
            return false;
        }
        ids[i] = i;
    }

    /* Insertion sort is bounded by 256 experts and makes ties reproducible. */
    for (size_t i = 1; i < expert_count; ++i) {
        size_t id = ids[i];
        size_t j = i;
        while (j > 0 && (logits[id] > logits[ids[j - 1]] ||
                         (logits[id] == logits[ids[j - 1]] && id < ids[j - 1]))) {
            ids[j] = ids[j - 1];
            --j;
        }
        ids[j] = id;
    }

    max_logit = logits[ids[0]];
    for (size_t i = 0; i < selected_count; ++i) {
        float shifted = logits[ids[i]] - max_logit;
        selected_logits[i] = expf(shifted);
        sum += (double) selected_logits[i];
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        return false;
    }

    for (size_t i = 0; i < selected_count; ++i) {
        expert_ids[i] = ids[i];
        weights[i] = (float) ((double) selected_logits[i] / sum) * expert_scale;
    }
    return true;
}
