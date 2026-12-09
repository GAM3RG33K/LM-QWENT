#include "budget.h"
#include <sys/sysctl.h>

static uint64_t g_cap = LMQ_ENGINE_BYTE_CAP;
void lmq_budget_set_cap(uint64_t bytes) { g_cap = bytes ? bytes : LMQ_ENGINE_BYTE_CAP; }
uint64_t lmq_budget_cap(void) { return g_cap; }
uint64_t lmq_budget_cap_from_fraction(double f) {
    uint64_t mem = 0; size_t n = sizeof mem;
    if (f < 0.25 || f > 0.5 || sysctlbyname("hw.memsize", &mem, &n, NULL, 0) || !mem) return 0;
    return (uint64_t)((double)mem * f);
}

bool lmq_budget_init(lmq_budget *budget, uint64_t headroom_bytes)
{
    if (budget == 0 || headroom_bytes > g_cap) {
        return false;
    }

    budget->capacity_bytes = g_cap;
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
