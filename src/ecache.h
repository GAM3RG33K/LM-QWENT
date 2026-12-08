#ifndef LMQ_ECACHE_H
#define LMQ_ECACHE_H

#include <stdbool.h>
#include <stdint.h>

#include "budget.h"

/* Bounded LRU cache of expert weight slices read from the checkpoint with
 * explicit preads (the caller opens the file with F_NOCACHE so the OS page cache
 * does not hold a second copy). Its whole capacity is reserved from the engine
 * ledger when it is created, so the 8 GB accounting never grows afterwards. */
typedef struct lmq_ecache lmq_ecache;

typedef struct { uint64_t hits, misses, evictions, bytes_read; uint32_t slots, used; } lmq_ecache_stats;

/* Slots hold up to slot_bytes each; at least one slot is created. Returns NULL
 * when the ledger cannot reserve the bytes or on allocation failure. */
lmq_ecache *lmq_ecache_new(lmq_budget *ledger, uint64_t capacity_bytes, uint32_t slot_bytes, uint32_t n_keys);
void lmq_ecache_free(lmq_ecache *c);

/* Returns the bytes of the key's slice, reading offset..offset+nbytes from fd on a
 * miss. The pointer stays valid until the next call. NULL on a bad key, a slice
 * larger than a slot, or a failed or short read (the cache is left consistent). */
const uint8_t *lmq_ecache_get(lmq_ecache *c, uint32_t key, int fd, uint64_t offset, uint32_t nbytes);

lmq_ecache_stats lmq_ecache_stats_get(const lmq_ecache *c);

#endif
