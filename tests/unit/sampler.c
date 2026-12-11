/* Repetition penalties and loop detection of the sampler. */
#include <stdio.h>
#include <string.h>

#include "sampler.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
    float l[8] = { 2, -2, 4, 1, 1, 1, 1, 1 };
    const int32_t h[4] = { 0, 1, 0, 3 };
    const int32_t keep[1] = { 3 };
    lmq_penalize(l, 8, h, 4, 2.0f, 0.5f, 0.25f, keep, 1);
    CHECK(l[0] == 2 / 2.0f - 2 * 0.25f - 0.5f, "token seen twice: %f", l[0]);        /* repeat once, frequency twice, presence once */
    CHECK(l[1] == -2 * 2.0f - 0.25f - 0.5f, "negative logit is multiplied: %f", l[1]);
    CHECK(l[2] == 4 && l[4] == 1, "unseen tokens are untouched");
    CHECK(l[3] == 1, "kept token is untouched");
    float m[2] = { 3, 3 }; lmq_penalize(m, 2, h, 0, 2.0f, 1, 1, NULL, 0); CHECK(m[0] == 3, "empty history changes nothing");

    int32_t a[40]; for (int i = 0; i < 40; i++) a[i] = 100 + (i % 7);
    CHECK(lmq_is_looping(a, 40, 4) == 7, "period 7 repeated 5 times is a loop");
    a[39] = 5; CHECK(!lmq_is_looping(a, 40, 4), "a break in the last block is not a loop");
    int32_t b[40]; for (int i = 0; i < 40; i++) b[i] = i; CHECK(!lmq_is_looping(b, 40, 4), "distinct tokens are not a loop");
    int32_t c[30]; for (int i = 0; i < 30; i++) c[i] = 9; CHECK(lmq_is_looping(c, 30, 4), "one token repeated is a loop");
    CHECK(!lmq_is_looping(c, 10, 4), "too short to decide");
    static int32_t big[3000]; for (int i = 0; i < 3000; i++) big[i] = 500 + (i % 600) * (i % 7 + 1);
    CHECK(lmq_is_looping(big, 3000, 4) == 0 || lmq_is_looping(big, 3000, 4) > 256, "long-period input is not misreported");
    int32_t lp[2500]; for (int i = 0; i < 2500; i++) lp[i] = 1000 + ((i % 600) * 37) % 5003;
    CHECK(lmq_is_looping(lp, 2500, 4) == 600, "a 600-token block repeated four times is a loop (got %zu)", lmq_is_looping(lp, 2500, 4));
    { size_t bl = 0, tm = 0; int32_t z[1200]; for (int i = 0; i < 1200; i++) z[i] = 7000 + (i * 7919) % 6007;
      CHECK(lmq_find_loop(z, 1200, 1, &bl, &tm) == 0, "distinct text is no loop");
      /* a loop with small changes: a 100-token paragraph repeated, one token changed in each round */
      for (int i = 0; i < 1200; i++) z[i] = 7000 + (i % 100) * 13 + ((i % 100) == 50 ? i / 100 : 0);
      CHECK(lmq_find_loop(z, 1200, 1, &bl, &tm) == 2, "a loop with a changing token is found by the fuzzy test");
      CHECK(lmq_find_loop(z, 1200, 0, &bl, &tm) == 0, "fuzzy test off: only exact loops count");
      for (int i = 0; i < 1200; i++) z[i] = 100 + (i % 90);
      CHECK(lmq_find_loop(z, 1200, 0, &bl, &tm) == 1 && bl == 90 && tm == 4, "exact loop: block %zu x%zu", bl, tm); }
    printf(fails ? "sampler: %d failure(s)\n" : "sampler: ok\n", fails);
    return fails != 0;
}
