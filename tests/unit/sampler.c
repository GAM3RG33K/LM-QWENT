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
    CHECK(lmq_is_looping(a, 40, 4), "period 7 repeated 5 times is a loop");
    a[39] = 5; CHECK(!lmq_is_looping(a, 40, 4), "a break in the last block is not a loop");
    int32_t b[40]; for (int i = 0; i < 40; i++) b[i] = i; CHECK(!lmq_is_looping(b, 40, 4), "distinct tokens are not a loop");
    int32_t c[30]; for (int i = 0; i < 30; i++) c[i] = 9; CHECK(lmq_is_looping(c, 30, 4), "one token repeated is a loop");
    CHECK(!lmq_is_looping(c, 10, 4), "too short to decide");
    printf(fails ? "sampler: %d failure(s)\n" : "sampler: ok\n", fails);
    return fails != 0;
}
