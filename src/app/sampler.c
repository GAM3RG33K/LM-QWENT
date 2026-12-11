#include "sampler.h"
#include <stdbool.h>

#include <time.h>
#include <unistd.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 88172645463325252ull;
static double urand(void) { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (double)(rng_state >> 11) / 9007199254740992.0; }

/* a seed names the whole stream: the same seed always gives the same samples */
void lmq_rng_seed(uint64_t seed) { rng_state = (seed * 0x9E3779B97F4A7C15ull) ^ 88172645463325252ull; if (!rng_state) rng_state = 88172645463325252ull; }
/* from the clock (nanoseconds) and the process id: every run differs unless a seed is given afterwards */
void lmq_rng_randomize(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); lmq_rng_seed((uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec + ((uint64_t)getpid() << 40)); }

uint32_t lmq_sample(const lmq_sampler *s, const float *logits, uint32_t vocab, float *scratch, uint32_t *idx) {
    if (s->temp <= 0) { uint32_t b = 0; for (uint32_t i = 1; i < vocab; i++) if (logits[i] > logits[b]) b = i; return b; }
    uint32_t k = s->top_k > 0 && (uint32_t)s->top_k < vocab ? (uint32_t)s->top_k : 64;
    if (k > 4096) k = 4096;
    /* partial selection of the k largest */
    for (uint32_t i = 0; i < k; i++) { idx[i] = i; }
    uint32_t worst = 0;
    for (uint32_t i = 0; i < k; i++) if (logits[idx[i]] < logits[idx[worst]]) worst = i;
    for (uint32_t i = k; i < vocab; i++) {
        if (logits[i] > logits[idx[worst]]) {
            idx[worst] = i; worst = 0;
            for (uint32_t j = 1; j < k; j++) if (logits[idx[j]] < logits[idx[worst]]) worst = j;
        }
    }
    for (uint32_t i = 0; i + 1 < k; i++) for (uint32_t j = i + 1; j < k; j++) if (logits[idx[j]] > logits[idx[i]]) { uint32_t t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    double z = 0, mx = logits[idx[0]];
    for (uint32_t i = 0; i < k; i++) { scratch[i] = expf((logits[idx[i]] - (float)mx) / s->temp); z += scratch[i]; }
    double cum = 0, r = urand(), limit = s->top_p > 0 && s->top_p < 1 ? s->top_p : 1.0;
    uint32_t keep = k;
    for (uint32_t i = 0; i < k; i++) { cum += scratch[i] / z; if (cum >= limit) { keep = i + 1; break; } }
    double zz = 0; for (uint32_t i = 0; i < keep; i++) zz += scratch[i];
    r *= zz; cum = 0;
    for (uint32_t i = 0; i < keep; i++) { cum += scratch[i]; if (r <= cum) return idx[i]; }
    return idx[keep - 1];
}

void lmq_penalize(float *logits, uint32_t vocab, const int32_t *hist, size_t n, float repeat, float presence, float freq, const int32_t *keep, int n_keep) {
    if (n == 0 || (repeat == 1.0f && presence == 0 && freq == 0)) return;
    static uint16_t *cnt = NULL; static uint32_t cap = 0;
    if (cap < vocab) { free(cnt); cnt = calloc(vocab, sizeof *cnt); cap = cnt ? vocab : 0; if (!cnt) return; }
    for (size_t i = 0; i < n; i++) { const int32_t t = hist[i]; if (t >= 0 && (uint32_t)t < vocab && cnt[t] < 65535) cnt[t]++; }
    for (size_t i = 0; i < n; i++) {
        const int32_t t = hist[i]; if (t < 0 || (uint32_t)t >= vocab || !cnt[t]) continue;
        bool skip = false; for (int k = 0; k < n_keep; k++) if (keep[k] == t) skip = true;
        if (!skip) {
            float l = logits[t];
            if (repeat != 1.0f) l = l > 0 ? l / repeat : l * repeat;
            logits[t] = l - (float)cnt[t] * freq - presence;
        }
        cnt[t] = 0;                      /* each distinct token once; the loop below clears the rest */
    }
}

size_t lmq_is_looping(const int32_t *hist, size_t n, int times) {
    for (size_t len = 4; len <= 1024 && len * (size_t)times <= n; len++) {
        size_t ok = 1; const int32_t *e = hist + n - len;
        for (int r = 1; r < times && ok; r++) for (size_t i = 0; i < len; i++) if (e[i] != (e - (size_t)r * len)[i]) { ok = 0; break; }
        if (ok) return len;
    }
    return 0;
}

int lmq_find_loop(const int32_t *hist, size_t n, int fuzzy, size_t *block, size_t *times) {
    size_t b = lmq_is_looping(hist, n, 4), t = 4;
    if (b && b < 16) { b = lmq_is_looping(hist, n, 8); t = 8; }
    if (b && b < 8) { b = lmq_is_looping(hist, n, 24); t = 24; }
    if (b) { if (block) *block = b; if (times) *times = t; return 1; }
    enum { G = 12, W = 1024, TAIL = 384, SLOTS = 8192 };
    if (!fuzzy || n < W) return 0;
    static uint64_t seen[SLOTS]; memset(seen, 0, sizeof seen);                 /* hash of every 10-token run in the window; 0 = empty */
    const int32_t *w = hist + n - W; size_t dup = 0, tested = 0;
    for (size_t i = 0; i + G <= W; i++) {
        uint64_t h = 1469598103934665603ull; for (size_t k = 0; k < G; k++) { h ^= (uint32_t)w[i + k]; h *= 1099511628211ull; }
        if (!h) h = 1;
        size_t slot = (size_t)(h % SLOTS), probes = 0; int found = 0;
        while (seen[slot] && probes < SLOTS) { if (seen[slot] == h) { found = 1; break; } slot = (slot + 1) % SLOTS; probes++; }
        if (!found && !seen[slot]) seen[slot] = h;
        if (i >= W - TAIL - G + 1) { tested++; if (found) dup++; }
    }
    if (block) *block = 0; if (times) *times = 0;
    return tested && dup * 100 >= tested * 80 ? 2 : 0;
}
