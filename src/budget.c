#include "budget.h"

bool lmq_budget_init(lmq_budget *budget, uint64_t headroom_bytes)
{
    if (budget == 0 || headroom_bytes > LMQ_ENGINE_BYTE_CAP) {
        return false;
    }

    budget->capacity_bytes = LMQ_ENGINE_BYTE_CAP;
    budget->headroom_bytes = headroom_bytes;
    budget->reserved_bytes = 0;
    budget->high_water_bytes = 0;
    return true;
}

bool lmq_budget_reserve(lmq_budget *budget, uint64_t bytes)
{
    uint64_t usable_bytes;

    if (budget == 0 || budget->headroom_bytes > budget->capacity_bytes ||
        budget->reserved_bytes > budget->capacity_bytes - budget->headroom_bytes) {
        return false;
    }

    usable_bytes = budget->capacity_bytes - budget->headroom_bytes;
    if (bytes > usable_bytes - budget->reserved_bytes) {
        return false;
    }

    budget->reserved_bytes += bytes;
    if (budget->reserved_bytes > budget->high_water_bytes) {
        budget->high_water_bytes = budget->reserved_bytes;
    }
    return true;
}

bool lmq_budget_release(lmq_budget *budget, uint64_t bytes)
{
    if (budget == 0 || bytes > budget->reserved_bytes) {
        return false;
    }

    budget->reserved_bytes -= bytes;
    return true;
}
