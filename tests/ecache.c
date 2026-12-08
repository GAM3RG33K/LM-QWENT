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
