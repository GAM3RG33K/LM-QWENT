#include "ecache.h"

#include <dispatch/dispatch.h>
#include <stdlib.h>
#include <unistd.h>

struct lmq_ecache {
    lmq_budget *ledger;
    uint64_t reserved;
    uint32_t slot_bytes, n_slots, n_keys;
    uint8_t *mem;
    int32_t *slot_of_key;     /* key -> slot or -1 */
    int32_t *key_of_slot;     /* slot -> key or -1 */
    int32_t *prev, *next;     /* LRU list over slots: head = most recent */
    int32_t head, tail;
    uint32_t used;
    lmq_ecache_stats st;
};

static void unlink_slot(lmq_ecache *c, int32_t s) {
    if (c->prev[s] >= 0) c->next[c->prev[s]] = c->next[s]; else c->head = c->next[s];
    if (c->next[s] >= 0) c->prev[c->next[s]] = c->prev[s]; else c->tail = c->prev[s];
}
static void push_front(lmq_ecache *c, int32_t s) {
    c->prev[s] = -1; c->next[s] = c->head;
    if (c->head >= 0) c->prev[c->head] = s; else c->tail = s;
    c->head = s;
}

lmq_ecache *lmq_ecache_new(lmq_budget *ledger, uint64_t capacity_bytes, uint32_t slot_bytes, uint32_t n_keys) {
    if (!ledger || !slot_bytes || !n_keys) return NULL;
    uint64_t n = capacity_bytes / slot_bytes;
    if (n < 1) n = 1;
    if (n > INT32_MAX) return NULL;
    uint64_t total = n * slot_bytes;
    if (!lmq_budget_reserve(ledger, total)) return NULL;
    lmq_ecache *c = calloc(1, sizeof *c);
    if (!c) { lmq_budget_release(ledger, total); return NULL; }
    c->ledger = ledger; c->reserved = total; c->slot_bytes = slot_bytes; c->n_slots = (uint32_t)n; c->n_keys = n_keys;
    c->mem = malloc((size_t)total);
    c->slot_of_key = malloc(sizeof(int32_t) * n_keys);
    c->key_of_slot = malloc(sizeof(int32_t) * (size_t)n);
    c->prev = malloc(sizeof(int32_t) * (size_t)n); c->next = malloc(sizeof(int32_t) * (size_t)n);
    if (!c->mem || !c->slot_of_key || !c->key_of_slot || !c->prev || !c->next) { lmq_ecache_free(c); return NULL; }
    for (uint32_t i = 0; i < n_keys; i++) c->slot_of_key[i] = -1;
    c->head = c->tail = -1;
    for (uint32_t s = 0; s < c->n_slots; s++) { c->key_of_slot[s] = -1; push_front(c, (int32_t)s); }
    c->st.slots = c->n_slots;
    return c;
}

void lmq_ecache_free(lmq_ecache *c) {
    if (!c) return;
    if (c->ledger) lmq_budget_release(c->ledger, c->reserved);
    free(c->mem); free(c->slot_of_key); free(c->key_of_slot); free(c->prev); free(c->next);
    free(c);
}

const uint8_t *lmq_ecache_get(lmq_ecache *c, uint32_t key, int fd, uint64_t offset, uint32_t nbytes) {
    if (key >= c->n_keys || nbytes > c->slot_bytes || nbytes == 0) return NULL;
    int32_t s = c->slot_of_key[key];
    if (s >= 0) {
        c->st.hits++;
        if (c->head != s) { unlink_slot(c, s); push_front(c, s); }
        return c->mem + (size_t)s * c->slot_bytes;
    }
    s = c->tail; /* least recently used slot */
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
    unlink_slot(c, s); push_front(c, s);
    return dst;
}

lmq_ecache_stats lmq_ecache_stats_get(const lmq_ecache *c) {
    lmq_ecache_stats s = c->st; s.used = c->used; return s;
}

typedef struct { uint8_t *dst; int fd; uint64_t off; uint32_t n; volatile int failed; } pjob;
static void run_p(void *ctx, size_t i) {
    pjob *j = (pjob *)ctx + i;
    uint32_t got = 0;
    while (got < j->n) {
        ssize_t k = pread(j->fd, j->dst + got, j->n - got, (off_t)(j->off + got));
        if (k <= 0) { j->failed = 1; return; }
        got += (uint32_t)k;
    }
}

bool lmq_ecache_prefetch(lmq_ecache *c, size_t n, const uint32_t *keys, const int *fds, const uint64_t *offsets, const uint32_t *nbytes) {
    if (n > c->n_slots) n = c->n_slots;
    pjob *jobs = malloc((n ? n : 1) * sizeof *jobs); uint32_t *jkey = malloc((n ? n : 1) * sizeof *jkey);
    if (!jobs || !jkey) { free(jobs); free(jkey); return false; }
    size_t nj = 0;
    for (size_t i = 0; i < n; i++) {
        const uint32_t key = keys[i];
        if (key >= c->n_keys || nbytes[i] > c->slot_bytes || nbytes[i] == 0) continue;
        int32_t s = c->slot_of_key[key];
        if (s >= 0) { if (c->head != s) { unlink_slot(c, s); push_front(c, s); } continue; }
        s = c->tail;
        int32_t old = c->key_of_slot[s];
        if (old >= 0) { c->slot_of_key[old] = -1; c->key_of_slot[s] = -1; c->used--; c->st.evictions++; }
        c->slot_of_key[key] = s; c->key_of_slot[s] = (int32_t)key; c->used++;
        unlink_slot(c, s); push_front(c, s);
        c->st.misses++; c->st.bytes_read += nbytes[i];
        jobs[nj] = (pjob){ c->mem + (size_t)s * c->slot_bytes, fds[i], offsets[i], nbytes[i], 0 };
        jkey[nj++] = key;
    }
    bool ok = true;
    if (nj == 1) run_p(jobs, 0);
    else if (nj > 1) dispatch_apply_f(nj, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), jobs, run_p);
    for (size_t j = 0; j < nj; j++) if (jobs[j].failed) {
        int32_t s = c->slot_of_key[jkey[j]];
        if (s >= 0) { c->slot_of_key[jkey[j]] = -1; c->key_of_slot[s] = -1; c->used--; }
        ok = false;
    }
    free(jobs); free(jkey);
    return ok;
}
