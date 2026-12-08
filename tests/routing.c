#include "routing.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>

int main(void)
{
    float logits[LMQ_QWEN4_EXPERT_COUNT];
    size_t ids[LMQ_QWEN4_SELECTED_EXPERTS];
    float weights[LMQ_QWEN4_SELECTED_EXPERTS];
    double sum = 0.0;

    for (size_t i = 0; i < LMQ_QWEN4_EXPERT_COUNT; ++i) {
        logits[i] = (float) i;
    }
    assert(lmq_qwen4_route(logits, 256, 8, 1.25f, ids, weights));
    for (size_t i = 0; i < 8; ++i) {
        assert(ids[i] == 255 - i);
        assert(weights[i] > 0.0f && isfinite(weights[i]));
        sum += weights[i];
    }
    assert(fabs(sum - 1.25) < 1e-6);

    /* Equal scores select smaller IDs first and normalize uniformly. */
    for (size_t i = 0; i < 256; ++i) logits[i] = 3.0f;
    assert(lmq_qwen4_route(logits, 256, 8, 1.0f, ids, weights));
    for (size_t i = 0; i < 8; ++i) {
        assert(ids[i] == i);
        assert(fabsf(weights[i] - 0.125f) < 1e-7f);
    }

    /* Non-finite inputs and invalid dimensions fail without output mutation. */
    ids[0] = 999;
    weights[0] = 17.0f;
    logits[42] = INFINITY;
    assert(!lmq_qwen4_route(logits, 256, 8, 1.0f, ids, weights));
    assert(ids[0] == 999 && weights[0] == 17.0f);
    logits[42] = NAN;
    assert(!lmq_qwen4_route(logits, 256, 8, 1.0f, ids, weights));
    logits[42] = 3.0f;
    assert(!lmq_qwen4_route(logits, 256, 8, NAN, ids, weights));
    assert(!lmq_qwen4_route(logits, 257, 8, 1.0f, ids, weights));
    assert(!lmq_qwen4_route(logits, 256, 0, 1.0f, ids, weights));
    assert(!lmq_qwen4_route(0, 256, 8, 1.0f, ids, weights));
    return 0;
}
