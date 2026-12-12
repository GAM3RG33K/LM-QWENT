#ifndef LMQ_ECACHE_H
#define LMQ_ECACHE_H

#include <stdbool.h>
#include <stddef.h>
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
/* Same, with the slot memory obtained from alloc (GPU-visible shared memory) and released with release. */
lmq_ecache *lmq_ecache_new_with(lmq_budget *ledger, uint64_t capacity_bytes, uint32_t slot_bytes, uint32_t n_keys, void *(*alloc)(size_t), void (*release)(void *));
void lmq_ecache_free(lmq_ecache *c);
/* Slot memory and slot size, for kernels that index slots directly; slot_of is the slot holding key, or -1. */
const uint8_t *lmq_ecache_slab(const lmq_ecache *c, uint32_t *slot_bytes);

/* Returns the bytes of the key's slice, reading offset..offset+nbytes from fd on a
 * miss. The pointer stays valid until the next call. NULL on a bad key, a slice
 * larger than a slot, or a failed or short read (the cache is left consistent). */
const uint8_t *lmq_ecache_get(lmq_ecache *c, uint32_t key, int fd, uint64_t offset, uint32_t nbytes);

/* Loads n slices at once: hits are refreshed, misses are read in parallel (several outstanding SSD reads)
 * into distinct least-recently-used slots, which are then the most recent. A later lmq_ecache_get for the
 * same key is a hit. n must not exceed the slot count (extra requests are ignored). Returns false when
 * any read failed; the failed keys are left unmapped and the cache stays consistent. */
bool lmq_ecache_prefetch(lmq_ecache *c, size_t n, const uint32_t *keys, const int *fds, const uint64_t *offsets, const uint32_t *nbytes);

/* Asynchronous form: slots are assigned and the misses start reading on background threads right away.
 * job_of_req[i] receives the job index of request i, or -1 when its slice was already resident. A later
 * lmq_ecache_get on the same key returns the slot pointer at once (a hit) but the bytes are valid only after
 * lmq_prefetch_wait(h, job) returned true for that request's job. lmq_prefetch_end waits for every job,
 * unmaps the keys whose read failed (false when any did) and releases the handle; the cache must not be
 * used for other lookups between begin and end except lmq_ecache_get on keys of this batch. */
typedef struct lmq_prefetch lmq_prefetch;
lmq_prefetch *lmq_ecache_prefetch_begin(lmq_ecache *c, size_t n, const uint32_t *keys, const int *fds, const uint64_t *offsets, const uint32_t *nbytes, int *job_of_req);
bool lmq_prefetch_wait(lmq_prefetch *h, int job);
bool lmq_prefetch_end(lmq_prefetch *h);

lmq_ecache_stats lmq_ecache_stats_get(const lmq_ecache *c);
/* Scan mode (prompt reading): newly read slices go to a cold list of at most cold_cap slots that recycles itself, so a
 * long scan cannot push out the slices decoding uses most; hits during the scan are not promoted. Off: normal LRU, and
 * cold leftovers are evicted first. cold_cap must be smaller than the slot count, or the call turns scan mode off. */
/* Lends the last n slots of the slab out as scratch memory (n at most half the slots): their slices are dropped and they are
 * never refilled until lmq_ecache_unlend returns them, empty. Stats report the remaining slots meanwhile. NULL if already lent. */
uint8_t *lmq_ecache_lend(lmq_ecache *c, uint32_t n);
void lmq_ecache_unlend(lmq_ecache *c);
void lmq_ecache_set_scan(lmq_ecache *c, bool on, uint32_t cold_cap);
/* True when key has a slot (resident, or being read by a prefetch that has not ended). Changes nothing. */
bool lmq_ecache_has(const lmq_ecache *c, uint32_t key);

#endif
