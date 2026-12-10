#include "sampler.h"

#include <time.h>
#include <unistd.h>

#include <math.h>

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
