#ifndef LMQ_BUDGET_H
#define LMQ_BUDGET_H

#include <stdbool.h>
#include <stdint.h>

#define LMQ_ENGINE_BYTE_CAP UINT64_C(8000000000)

/* Serial allocation ledger for engine-owned CPU and GPU bytes. */
typedef struct {
    uint64_t capacity_bytes;
    uint64_t headroom_bytes;
    uint64_t reserved_bytes;
    uint64_t high_water_bytes;
} lmq_budget;

/* Capacity used by later lmq_budget_init calls (default LMQ_ENGINE_BYTE_CAP). Fraction of physical memory form: see lmq_budget_cap_from_fraction. */
void lmq_budget_set_cap(uint64_t bytes);
uint64_t lmq_budget_cap(void);
/* fraction (0.25..0.5) of the machine's physical memory in bytes, or 0 when out of range or memory unknown */
uint64_t lmq_budget_cap_from_fraction(double fraction);

/* Initializes a ledger; headroom must not exceed the fixed engine cap. */
bool lmq_budget_init(lmq_budget *budget, uint64_t headroom_bytes);

/* Reserve/release bytes. Failure leaves the ledger unchanged. */
bool lmq_budget_reserve(lmq_budget *budget, uint64_t bytes);
bool lmq_budget_release(lmq_budget *budget, uint64_t bytes);

#endif
