/* Expert cache: LRU order, eviction, ledger accounting and failure paths. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ecache.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
    char path[] = "/tmp/lmq-ecache-XXXXXX";
    int fd = mkstemp(path); unlink(path);
    unsigned char data[4096];
    for (int i = 0; i < 4096; i++) data[i] = (unsigned char)(i * 7 + (i >> 8));
    if (write(fd, data, sizeof data) != (ssize_t)sizeof data) return 2;

    lmq_budget ledger; lmq_budget_init(&ledger, 0);
    const uint32_t SLOT = 256;
    lmq_ecache *c = lmq_ecache_new(&ledger, 3 * SLOT + 10, SLOT, 100); /* 3 slots */
    CHECK(c && lmq_ecache_stats_get(c).slots == 3 && ledger.reserved_bytes == 3 * SLOT, "ledger not charged for 3 slots");

    /* contents come from the right offsets */
    for (uint32_t k = 0; k < 3; k++) { const uint8_t *p = lmq_ecache_get(c, k, fd, k * 256, 200); CHECK(p && memcmp(p, data + k * 256, 200) == 0, "miss %u returned wrong bytes", k); }
    lmq_ecache_stats s = lmq_ecache_stats_get(c);
    CHECK(s.misses == 3 && s.hits == 0 && s.used == 3, "after 3 cold gets: %llu misses %llu hits", (unsigned long long)s.misses, (unsigned long long)s.hits);
    /* hit moves to front: touch 0, then a new key evicts 1 (least recent), not 0 */
    CHECK(lmq_ecache_get(c, 0, fd, 0, 200) != NULL, "hit failed");
    CHECK(lmq_ecache_get(c, 3, fd, 3 * 256, 100) != NULL, "fourth key failed");
    s = lmq_ecache_stats_get(c);
    CHECK(s.hits == 1 && s.evictions == 1, "expected 1 hit and 1 eviction, got %llu / %llu", (unsigned long long)s.hits, (unsigned long long)s.evictions);
    uint64_t before = s.misses;
    CHECK(lmq_ecache_get(c, 0, fd, 0, 200) != NULL && lmq_ecache_stats_get(c).misses == before, "key 0 was evicted although recently used");
    CHECK(lmq_ecache_get(c, 1, fd, 256, 200) != NULL && lmq_ecache_stats_get(c).misses == before + 1, "key 1 should have been evicted and re-read");
    { const uint8_t *p = lmq_ecache_get(c, 1, fd, 256, 200); CHECK(p && memcmp(p, data + 256, 200) == 0, "re-read bytes wrong"); }

    /* refusals leave the cache usable */
    CHECK(!lmq_ecache_get(c, 100, fd, 0, 10), "key out of range accepted");
    CHECK(!lmq_ecache_get(c, 5, fd, 0, SLOT + 1), "slice larger than a slot accepted");
    CHECK(!lmq_ecache_get(c, 5, fd, 0, 0), "empty slice accepted");
    CHECK(!lmq_ecache_get(c, 6, fd, 4000, 200), "short read accepted");
    s = lmq_ecache_stats_get(c);
    CHECK(s.used <= s.slots, "used slots exceed capacity after a failed read");
    CHECK(lmq_ecache_get(c, 7, fd, 512, 100) != NULL, "cache unusable after a failed read");
    { const uint8_t *p = lmq_ecache_get(c, 6, fd, 4000, 96); CHECK(p && memcmp(p, data + 4000, 96) == 0, "tail read wrong"); }

    /* parallel prefetch: contents right, hits afterwards, failures leave the key unmapped */
    {
        lmq_budget pl; lmq_budget_init(&pl, 0); lmq_ecache *pc = lmq_ecache_new(&pl, 8 * SLOT, SLOT, 100);
        uint32_t keys[5] = { 10, 11, 12, 13, 14 }; int fds[5]; uint64_t offs[5]; uint32_t nb[5];
        for (int i = 0; i < 5; i++) { fds[i] = fd; offs[i] = (uint64_t)i * 256 + 17; nb[i] = 200; }
        CHECK(lmq_ecache_prefetch(pc, 5, keys, fds, offs, nb), "prefetch failed");
        lmq_ecache_stats ps = lmq_ecache_stats_get(pc);
        CHECK(ps.misses == 5 && ps.used == 5 && ps.hits == 0, "prefetch stats: %llu misses %u used", (unsigned long long)ps.misses, ps.used);
        for (int i = 0; i < 5; i++) { const uint8_t *p = lmq_ecache_get(pc, keys[i], fd, offs[i], 200); CHECK(p && memcmp(p, data + offs[i], 200) == 0, "prefetched bytes wrong for %d", i); }
        ps = lmq_ecache_stats_get(pc);
        CHECK(ps.hits == 0 && ps.misses == 5, "first lookups of prefetched slices must not count as hits or misses (%llu hits, %llu misses)", (unsigned long long)ps.hits, (unsigned long long)ps.misses);
        for (int i = 0; i < 5; i++) lmq_ecache_get(pc, keys[i], fd, offs[i], 200);
        ps = lmq_ecache_stats_get(pc);
        CHECK(ps.hits == 5 && ps.misses == 5, "second lookups should be hits (%llu hits)", (unsigned long long)ps.hits);
        offs[2] = 4090;                                   /* short read: this key must end up unmapped, the others stay */
        uint32_t k2[3] = { 20, 21, 22 }; int f2[3] = { fd, fd, fd }; uint64_t o2[3] = { 0, 4090, 256 }; uint32_t n2[3] = { 100, 200, 100 };
        CHECK(!lmq_ecache_prefetch(pc, 3, k2, f2, o2, n2), "short read accepted by prefetch");
        ps = lmq_ecache_stats_get(pc);
        CHECK(ps.used <= ps.slots, "used exceeds slots after failed prefetch");
        { uint64_t m0 = ps.misses; const uint8_t *p = lmq_ecache_get(pc, 20, fd, 0, 100); CHECK(p && memcmp(p, data, 100) == 0 && lmq_ecache_stats_get(pc).misses == m0, "good key from a failed batch not cached"); }
        { uint64_t m0 = lmq_ecache_stats_get(pc).misses; lmq_ecache_get(pc, 21, fd, 4090, 6); CHECK(lmq_ecache_stats_get(pc).misses == m0 + 1, "failed key was left mapped"); }
        lmq_ecache_free(pc);
    }

    /* scan mode: a long read of other keys must not push out the keys used before it */
    {
        lmq_budget sl; lmq_budget_init(&sl, 0); lmq_ecache *sc = lmq_ecache_new(&sl, 10 * SLOT, SLOT, 100);   /* 10 slots */
        for (uint32_t k = 0; k < 6; k++) lmq_ecache_get(sc, k, fd, (k % 8) * 256, 200);          /* the hot set */
        lmq_ecache_set_scan(sc, true, 3);
        for (uint32_t k = 30; k < 60; k++) { const uint8_t *p = lmq_ecache_get(sc, k, fd, (k % 8) * 256, 200); CHECK(p && memcmp(p, data + (k % 8) * 256, 200) == 0, "scan read %u wrong", k); }
        for (uint32_t k = 0; k < 6; k++) CHECK(lmq_ecache_has(sc, k), "hot key %u evicted by the scan", k);
        CHECK(lmq_ecache_has(sc, 59) && lmq_ecache_has(sc, 58) && lmq_ecache_has(sc, 57), "the scan's latest keys not kept");
        { lmq_prefetch *h; uint32_t keys[2] = { 70, 71 }; int fds2[2] = { fd, fd }; uint64_t offs2[2] = { 0, 256 }; uint32_t nb2[2] = { 200, 200 };
          h = lmq_ecache_prefetch_begin(sc, 2, keys, fds2, offs2, nb2, NULL); CHECK(lmq_prefetch_end(h), "prefetch in scan mode failed");
          for (uint32_t k = 0; k < 6; k++) CHECK(lmq_ecache_has(sc, k), "hot key %u evicted by a scan prefetch", k); }
        lmq_ecache_set_scan(sc, false, 0);
        lmq_ecache_get(sc, 80, fd, 0, 200); lmq_ecache_get(sc, 81, fd, 256, 200);   /* normal misses take the scan's leftovers first */
        for (uint32_t k = 0; k < 6; k++) CHECK(lmq_ecache_has(sc, k), "hot key %u evicted before the scan leftovers", k);
        lmq_ecache_set_scan(sc, true, 10); CHECK(lmq_ecache_get(sc, 90, fd, 0, 200) != NULL, "cold_cap >= slots must fall back to plain LRU");
        lmq_ecache_set_scan(sc, false, 0);
        lmq_ecache_free(sc);
    }

    /* lending the end of the slab as scratch: those slots lose their keys, are never refilled while lent, and come back empty */
    {
        lmq_budget ll; lmq_budget_init(&ll, 0); lmq_ecache *lc = lmq_ecache_new(&ll, 10 * SLOT, SLOT, 100);   /* 10 slots */
        for (uint32_t k = 0; k < 10; k++) lmq_ecache_get(lc, k, fd, (k % 8) * 256, 200);
        uint32_t sb; const uint8_t *slab = lmq_ecache_slab(lc, &sb);
        CHECK(lmq_ecache_lend(lc, 6) == NULL, "lent more than half the slots");
        uint8_t *lent = lmq_ecache_lend(lc, 4);
        CHECK(lent == slab + (size_t)6 * sb, "lent region is not the last 4 slots");
        CHECK(lmq_ecache_lend(lc, 1) == NULL, "lent twice");
        CHECK(lmq_ecache_stats_get(lc).slots == 6 && lmq_ecache_stats_get(lc).used == 6, "stats while lent: slots %u used %u", lmq_ecache_stats_get(lc).slots, lmq_ecache_stats_get(lc).used);
        memset(lent, 0xAB, (size_t)4 * sb);
        for (uint32_t k = 20; k < 40; k++) { const uint8_t *p = lmq_ecache_get(lc, k, fd, (k % 8) * 256, 200); CHECK(p && p < lent, "key %u placed in a lent slot", k); }
        { lmq_prefetch *h; uint32_t keys[8]; int fds2[8]; uint64_t offs2[8]; uint32_t nb2[8];
          for (int i = 0; i < 8; i++) { keys[i] = 50 + (uint32_t)i; fds2[i] = fd; offs2[i] = (uint64_t)(i % 8) * 256; nb2[i] = 200; }
          h = lmq_ecache_prefetch_begin(lc, 8, keys, fds2, offs2, nb2, NULL); CHECK(lmq_prefetch_end(h), "prefetch while lent failed"); }
        for (size_t i = 0; i < (size_t)4 * sb; i++) if (lent[i] != 0xAB) { CHECK(0, "lent memory overwritten at byte %zu", i); break; }
        lmq_ecache_unlend(lc);
        CHECK(lmq_ecache_stats_get(lc).slots == 10, "slots not restored");
        const uint8_t *p = lmq_ecache_get(lc, 90, fd, 0, 200);
        CHECK(p >= slab + (size_t)6 * sb, "returned slots are not refilled first");
        CHECK(p && memcmp(p, data, 200) == 0, "read into a returned slot wrong");
        lmq_ecache_free(lc);
    }

    /* ledger limits */
    lmq_budget small; lmq_budget_init(&small, 7999999000ull);  /* only 1000 usable bytes */
    CHECK(lmq_ecache_new(&small, 5 * SLOT, SLOT, 10) == NULL && small.reserved_bytes == 0, "cache created beyond the ledger");
    lmq_ecache *one = lmq_ecache_new(&small, 10, SLOT, 10);
    CHECK(one && lmq_ecache_stats_get(one).slots == 1, "minimum one slot not honoured");
    lmq_ecache_free(one); CHECK(small.reserved_bytes == 0, "ledger not released on free");
    lmq_ecache_free(c); CHECK(ledger.reserved_bytes == 0, "ledger not released");
    CHECK(ledger.high_water_bytes == 3 * SLOT, "high water %llu", (unsigned long long)ledger.high_water_bytes);
    printf("expert cache: LRU order, eviction, re-read, refusals and ledger charge/release behave\n%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
