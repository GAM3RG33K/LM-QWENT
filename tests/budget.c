#include "budget.h"

#include <assert.h>
#include <stdint.h>

int main(void)
{
    lmq_budget budget;

    assert(lmq_budget_init(&budget, 1024));
    assert(budget.capacity_bytes == UINT64_C(8000000000));
    assert(budget.reserved_bytes == 0);
    assert(budget.high_water_bytes == 0);

    /* The exact usable limit is admitted, and one additional byte is refused. */
    assert(lmq_budget_reserve(&budget, LMQ_ENGINE_BYTE_CAP - 1024));
    assert(budget.reserved_bytes == LMQ_ENGINE_BYTE_CAP - 1024);
    assert(budget.high_water_bytes == LMQ_ENGINE_BYTE_CAP - 1024);
    assert(!lmq_budget_reserve(&budget, 1));
    assert(budget.reserved_bytes == LMQ_ENGINE_BYTE_CAP - 1024);

    /* Release permits reuse but does not lower the high-water mark. */
    assert(lmq_budget_release(&budget, LMQ_ENGINE_BYTE_CAP - 1024));
    assert(budget.reserved_bytes == 0);
    assert(budget.high_water_bytes == LMQ_ENGINE_BYTE_CAP - 1024);

    /* Large unsigned requests and over-release fail without mutating state. */
    assert(!lmq_budget_reserve(&budget, UINT64_MAX));
    assert(budget.reserved_bytes == 0);
    assert(!lmq_budget_release(&budget, 1));
    assert(budget.reserved_bytes == 0);

    /* Zero-sized operations are valid; invalid headroom and null are rejected. */
    assert(lmq_budget_reserve(&budget, 0));
    assert(lmq_budget_release(&budget, 0));
    assert(!lmq_budget_init(&budget, LMQ_ENGINE_BYTE_CAP + UINT64_C(1)));
    assert(!lmq_budget_init(0, 0));
    assert(!lmq_budget_reserve(0, 0));
    assert(!lmq_budget_release(0, 0));

    return 0;
}
