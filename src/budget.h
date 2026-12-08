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

/* Initializes a ledger; headroom must not exceed the fixed engine cap. */
bool lmq_budget_init(lmq_budget *budget, uint64_t headroom_bytes);

/* Reserve/release bytes. Failure leaves the ledger unchanged. */
bool lmq_budget_reserve(lmq_budget *budget, uint64_t bytes);
bool lmq_budget_release(lmq_budget *budget, uint64_t bytes);

#endif
