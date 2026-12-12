#include "ecache.h"

#include <dispatch/dispatch.h>
#include <sched.h>
#include <stdlib.h>
#include <unistd.h>

struct lmq_ecache {
    lmq_budget *ledger;
    uint64_t reserved;
    uint32_t slot_bytes, n_slots, n_keys;
    uint8_t *mem;
    void (*release)(void *);  /* NULL: free() */
    int32_t *slot_of_key;     /* key -> slot or -1 */
    int32_t *key_of_slot;     /* slot -> key or -1 */
    uint8_t *fresh;           /* slot was filled by a prefetch and not yet looked up (that lookup is not a hit) */
    int32_t *prev, *next;     /* two LRU lists over the slots (hot and cold): head = most recent */
    int32_t head[2], tail[2];
    uint8_t *cold;            /* slot is on the cold list: filled while scan mode was on and not used since */
    uint32_t ncold, cold_cap; /* cold slots, and how many a scan may hold before it evicts its own */
    bool scan;
    uint32_t lent;            /* slots at the end of the slab lent out as scratch (lmq_ecache_lend): on no list, never refilled */
    uint32_t used;
    lmq_ecache_stats st;
};

static void unlink_slot(lmq_ecache *c, int32_t s) {
    const int l = c->cold[s];
    if (c->prev[s] >= 0) c->next[c->prev[s]] = c->next[s]; else c->head[l] = c->next[s];
    if (c->next[s] >= 0) c->prev[c->next[s]] = c->prev[s]; else c->tail[l] = c->prev[s];
    if (l) c->ncold--;
}
static void push_list(lmq_ecache *c, int32_t s, int l) {
    c->cold[s] = (uint8_t)l; if (l) c->ncold++;
    c->prev[s] = -1; c->next[s] = c->head[l];
    if (c->head[l] >= 0) c->prev[c->head[l]] = s; else c->tail[l] = s;
    c->head[l] = s;
}
static void push_front(lmq_ecache *c, int32_t s) { push_list(c, s, 0); }
/* A slot that was just used: in scan mode it stays on its list (a scan must not promote), otherwise it becomes hot. */
static void touch(lmq_ecache *c, int32_t s) {
    const int l = c->scan ? c->cold[s] : 0;
    if (c->head[l] == s && c->cold[s] == l) return;
    unlink_slot(c, s); push_list(c, s, l);
}
/* The slot to refill. Scan mode takes the hot list's least recent slot until it holds cold_cap slots, then recycles its
 * own oldest; otherwise leftovers of a scan go first. */
static int32_t victim(const lmq_ecache *c) {
    if (c->scan) return (c->ncold >= c->cold_cap || c->tail[0] < 0) ? c->tail[1] : c->tail[0];
    return c->tail[1] >= 0 ? c->tail[1] : c->tail[0];
}
/* Where a newly filled slot goes. */
static void insert_new(lmq_ecache *c, int32_t s) { unlink_slot(c, s); push_list(c, s, c->scan ? 1 : 0); }

void lmq_ecache_set_scan(lmq_ecache *c, bool on, uint32_t cold_cap) {
    if (!c) return;
    c->scan = on && cold_cap > 0 && cold_cap < c->n_slots - c->lent; c->cold_cap = cold_cap;
}

uint8_t *lmq_ecache_lend(lmq_ecache *c, uint32_t n) {
    if (!c || c->lent || !n || n > c->n_slots / 2) return NULL;
    for (uint32_t s = c->n_slots - n; s < c->n_slots; s++) {
        const int32_t k = c->key_of_slot[s];
        if (k >= 0) { c->slot_of_key[k] = -1; c->key_of_slot[s] = -1; c->used--; }
        c->fresh[s] = 0; unlink_slot(c, (int32_t)s); c->cold[s] = 0;
    }
    c->lent = n; c->st.slots = c->n_slots - n;
    return c->mem + (size_t)(c->n_slots - n) * c->slot_bytes;
}

void lmq_ecache_unlend(lmq_ecache *c) {
    if (!c || !c->lent) return;
    for (uint32_t s = c->n_slots - c->lent; s < c->n_slots; s++) {      /* empty: at the least recent end of the hot list, so they are refilled first */
        c->cold[s] = 0; c->next[s] = -1; c->prev[s] = c->tail[0];
        if (c->tail[0] >= 0) c->next[c->tail[0]] = (int32_t)s; else c->head[0] = (int32_t)s;
        c->tail[0] = (int32_t)s;
    }
    c->lent = 0; c->st.slots = c->n_slots;
}

lmq_ecache *lmq_ecache_new(lmq_budget *ledger, uint64_t capacity_bytes, uint32_t slot_bytes, uint32_t n_keys) { return lmq_ecache_new_with(ledger, capacity_bytes, slot_bytes, n_keys, NULL, NULL); }

lmq_ecache *lmq_ecache_new_with(lmq_budget *ledger, uint64_t capacity_bytes, uint32_t slot_bytes, uint32_t n_keys, void *(*alloc)(size_t), void (*release)(void *)) {
    if (!ledger || !slot_bytes || !n_keys) return NULL;
    uint64_t n = capacity_bytes / slot_bytes;
    if (n < 1) n = 1;
    if (n > INT32_MAX) return NULL;
    uint64_t total = n * slot_bytes;
    if (!lmq_budget_reserve(ledger, total)) return NULL;
    lmq_ecache *c = calloc(1, sizeof *c);
    if (!c) { lmq_budget_release(ledger, total); return NULL; }
    c->ledger = ledger; c->reserved = total; c->slot_bytes = slot_bytes; c->n_slots = (uint32_t)n; c->n_keys = n_keys;
    c->release = alloc ? release : NULL;
    c->mem = alloc ? alloc((size_t)total) : malloc((size_t)total);
    c->slot_of_key = malloc(sizeof(int32_t) * n_keys);
    c->key_of_slot = malloc(sizeof(int32_t) * (size_t)n);
    c->prev = malloc(sizeof(int32_t) * (size_t)n); c->next = malloc(sizeof(int32_t) * (size_t)n); c->fresh = calloc((size_t)n, 1); c->cold = calloc((size_t)n, 1);
    if (!c->cold || !c->fresh || !c->mem || !c->slot_of_key || !c->key_of_slot || !c->prev || !c->next) { lmq_ecache_free(c); return NULL; }
    for (uint32_t i = 0; i < n_keys; i++) c->slot_of_key[i] = -1;
    c->head[0] = c->head[1] = c->tail[0] = c->tail[1] = -1;
    for (uint32_t s = 0; s < c->n_slots; s++) { c->key_of_slot[s] = -1; push_front(c, (int32_t)s); }
    c->st.slots = c->n_slots;
    return c;
}

void lmq_ecache_free(lmq_ecache *c) {
    if (!c) return;
    if (c->ledger) lmq_budget_release(c->ledger, c->reserved);
    if (c->release) c->release(c->mem); else free(c->mem);
    free(c->slot_of_key); free(c->key_of_slot); free(c->prev); free(c->next); free(c->fresh); free(c->cold);
    free(c);
}

const uint8_t *lmq_ecache_get(lmq_ecache *c, uint32_t key, int fd, uint64_t offset, uint32_t nbytes) {
    if (key >= c->n_keys || nbytes > c->slot_bytes || nbytes == 0) return NULL;
    int32_t s = c->slot_of_key[key];
    if (s >= 0) {
        if (c->fresh[s]) c->fresh[s] = 0; else c->st.hits++;
        touch(c, s);
        return c->mem + (size_t)s * c->slot_bytes;
    }
    s = victim(c);
    c->fresh[s] = 0;
    uint8_t *dst = c->mem + (size_t)s * c->slot_bytes;
    uint32_t got = 0;
    /* read first: a failed read must not leave the old key mapped to half-written bytes */
    int32_t old = c->key_of_slot[s];
    if (old >= 0) { c->slot_of_key[old] = -1; c->key_of_slot[s] = -1; c->used--; c->st.evictions++; }
    while (got < nbytes) {
        ssize_t k = pread(fd, dst + got, nbytes - got, (off_t)(offset + got));
        if (k <= 0) return NULL;
        got += (uint32_t)k;
    }
    c->st.misses++; c->st.bytes_read += nbytes;
    c->slot_of_key[key] = s; c->key_of_slot[s] = (int32_t)key; c->used++;
    insert_new(c, s);
    return dst;
}

bool lmq_ecache_has(const lmq_ecache *c, uint32_t key) { return c && key < c->n_keys && c->slot_of_key[key] >= 0; }

lmq_ecache_stats lmq_ecache_stats_get(const lmq_ecache *c) {
    lmq_ecache_stats s = c->st; s.used = c->used; return s;
}

typedef struct { uint8_t *dst; int fd; uint64_t off; uint32_t n; uint32_t key; volatile int state; /* 0 pending, 1 done, 2 failed */ } pjob;
struct lmq_prefetch { lmq_ecache *c; pjob *jobs; size_t nj; dispatch_group_t group; };

static void run_p(void *ctx) {
    pjob *j = ctx;
    uint32_t got = 0; int st = 1;
    while (got < j->n) {
        ssize_t k = pread(j->fd, j->dst + got, j->n - got, (off_t)(j->off + got));
        if (k <= 0) { st = 2; break; }
        got += (uint32_t)k;
    }
    __atomic_store_n(&j->state, st, __ATOMIC_RELEASE);
}

lmq_prefetch *lmq_ecache_prefetch_begin(lmq_ecache *c, size_t n, const uint32_t *keys, const int *fds, const uint64_t *offsets, const uint32_t *nbytes, int *job_of_req) {
    if (n > c->n_slots - c->lent) n = c->n_slots - c->lent;
    lmq_prefetch *h = calloc(1, sizeof *h);
    if (!h) return NULL;
    h->c = c; h->jobs = calloc(n ? n : 1, sizeof(pjob));
    if (!h->jobs) { free(h); return NULL; }
    for (size_t i = 0; i < n; i++) {
        if (job_of_req) job_of_req[i] = -1;
        const uint32_t key = keys[i];
        if (key >= c->n_keys || nbytes[i] > c->slot_bytes || nbytes[i] == 0) continue;
        int32_t s = c->slot_of_key[key];
        if (s >= 0) { c->st.hits++; c->fresh[s] = 1; /* the get that follows must not count this hit again */ touch(c, s); continue; }
        s = victim(c);
        int32_t old = c->key_of_slot[s];
        if (old >= 0) { c->slot_of_key[old] = -1; c->key_of_slot[s] = -1; c->used--; c->st.evictions++; }
        c->slot_of_key[key] = s; c->key_of_slot[s] = (int32_t)key; c->used++; c->fresh[s] = 1;
        insert_new(c, s);
        c->st.misses++; c->st.bytes_read += nbytes[i];
        h->jobs[h->nj] = (pjob){ c->mem + (size_t)s * c->slot_bytes, fds[i], offsets[i], nbytes[i], key, 0 };
        if (job_of_req) job_of_req[i] = (int)h->nj;
        h->nj++;
    }
    if (h->nj) {
        h->group = dispatch_group_create();
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        for (size_t j = 0; j < h->nj; j++) dispatch_group_async_f(h->group, q, &h->jobs[j], run_p);
    }
    return h;
}

bool lmq_prefetch_wait(lmq_prefetch *h, int job) {
    if (!h || job < 0 || (size_t)job >= h->nj) return true;
    int st;
    while ((st = __atomic_load_n(&h->jobs[job].state, __ATOMIC_ACQUIRE)) == 0) sched_yield();
    return st == 1;
}

bool lmq_prefetch_end(lmq_prefetch *h) {
    if (!h) return true;
    bool ok = true;
    if (h->group) { dispatch_group_wait(h->group, DISPATCH_TIME_FOREVER); }
    for (size_t j = 0; j < h->nj; j++) if (h->jobs[j].state != 1) {
        int32_t s = h->c->slot_of_key[h->jobs[j].key];
        if (s >= 0) { h->c->slot_of_key[h->jobs[j].key] = -1; h->c->key_of_slot[s] = -1; h->c->used--; }
        ok = false;
    }
    free(h->jobs); free(h);
    return ok;
}

bool lmq_ecache_prefetch(lmq_ecache *c, size_t n, const uint32_t *keys, const int *fds, const uint64_t *offsets, const uint32_t *nbytes) {
    lmq_prefetch *h = lmq_ecache_prefetch_begin(c, n, keys, fds, offsets, nbytes, NULL);
    return h ? lmq_prefetch_end(h) : false;
}

const uint8_t *lmq_ecache_slab(const lmq_ecache *c, uint32_t *slot_bytes) { if (slot_bytes) *slot_bytes = c->slot_bytes; return c->mem; }
