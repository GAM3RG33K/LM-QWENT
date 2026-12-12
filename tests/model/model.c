/* Engine glue on the real checkpoint, restricted to the first layer so only a
 * few hundred MB of weights are touched (the full-depth run is a separate,
 * scheduled session). Checks binding, determinism, state replay and refusals.
 * Usage: test-model shard1.gguf shard2.gguf */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>

#include "model.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s shard1 shard2\n", argv[0]); return 2; }
    char msg[256];
    const char *paths[2] = { argv[1], argv[2] };
    lmq_model *m = lmq_model_open(paths, 2, msg, sizeof msg);
    if (!m) { printf("open failed: %s\n", msg); return 2; }
    printf("model opened: %u layers per token, vocab %u, window %u\n", lmq_model_layers(m), lmq_model_vocab(m), lmq_model_window(m));
    CHECK(lmq_model_layers(m) == 40 && lmq_model_vocab(m) == 248320 && lmq_model_window(m) == 2048, "unexpected model shape");

    /* a missing shard is refused with the missing tensor named */
    { char m2[256]; lmq_model *bad = lmq_model_open(paths, 1, m2, sizeof m2); CHECK(!bad && strstr(m2, "per_layer_token_embd"), "single shard accepted: %s", m2); lmq_model_close(bad); }

    const lmq_tokenizer *tok = lmq_model_tokenizer(m);
    int32_t ids[16];
    int64_t n = lmq_tokenizer_encode(tok, "Hello", 5, false, ids, 16);
    CHECK(n >= 1, "tokenizer unusable through the model");

    const size_t HD = 4 * 2048;
    float *a = malloc(HD * 4 * 4), *b = malloc(HD * 4 * 4);
    lmq_session *s1 = lmq_session_new(m), *s2 = lmq_session_new(m);
    CHECK(s1 && s2, "session allocation failed");
    printf("session state: %.1f MB\n", (double)lmq_session_bytes(s1) / 1e6);
    uint32_t seq[4] = { (uint32_t)ids[0], 1000, 2000, 3000 };
    for (int t = 0; t < 4; t++) {
        CHECK(lmq_forward(m, s1, seq[t], 1, a + t * HD), "layer-0 forward failed at token %d", t);
        CHECK(lmq_forward(m, s2, seq[t], 1, b + t * HD), "second session failed at token %d", t);
    }
    int finite = 1, same = memcmp(a, b, 4 * HD * 4) == 0;
    for (size_t i = 0; i < 4 * HD; i++) if (!isfinite(a[i])) finite = 0;
    CHECK(finite, "non-finite residual streams");
    CHECK(same, "two sessions on the same tokens differ");
    CHECK(lmq_session_position(s1) == 4, "position not advanced");
    /* different tokens give different streams (the embedding and PLE rows are really used) */
    CHECK(memcmp(a, a + HD, HD * 4) != 0, "different tokens gave identical streams");
    /* refusals leave the position alone */
    float tmp[8192];
    CHECK(!lmq_forward(m, s1, lmq_model_vocab(m), 1, tmp), "token past the vocabulary accepted");
    CHECK(lmq_session_position(s1) == 4, "position changed by a refused token");
    CHECK(!lmq_forward(m, s1, 5, 99, tmp), "layer count past the model accepted");
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    printf("4 tokens through layer 0 on two sessions: finite=%d identical=%d; peak RSS %.0f MB\n", finite, same, (double)ru.ru_maxrss / 1e6);
    {   /* ledger and bounded expert cache */
        lmq_model_stats st = lmq_model_get_stats(m);
        printf("ledger: %.2f GB reserved of %.2f GB usable (hot weights %.2f GB); expert cache %u slots, %llu hits, %llu misses, %.1f MB read\n",
               (double)st.ledger_reserved / 1e9, (double)st.ledger_usable / 1e9, (double)st.hot_weight_bytes / 1e9, st.cache_slots,
               (unsigned long long)st.cache_hits, (unsigned long long)st.cache_misses, (double)st.cache_bytes_read / 1e6);
        CHECK(st.ledger_reserved <= st.ledger_usable, "ledger reserved more than usable");
        CHECK(st.cache_misses > 0 && st.cache_bytes_read > 0, "no expert reads recorded");
        CHECK(st.cache_hits > 0, "second session and repeated experts should have hit the cache");

        lmq_model_options tiny = { 0, 4u << 20, false, false, 0, false, NULL, 0, 0 };            /* a few slots: forces constant eviction */
        lmq_model *m2 = lmq_model_open_ex(paths, 2, &tiny, msg, sizeof msg);
        CHECK(m2 != NULL, "small-cache open failed: %s", m2 ? "" : msg);
        if (m2) {
            lmq_session *s3 = lmq_session_new(m2); float *c3 = malloc(HD * 4 * 4);
            for (int t = 0; t < 4; t++) CHECK(lmq_forward(m2, s3, seq[t], 1, c3 + t * HD), "small-cache forward failed at %d", t);
            CHECK(memcmp(a, c3, 4 * HD * 4) == 0, "tiny expert cache changed the result");
            lmq_model_stats s2 = lmq_model_get_stats(m2);
            CHECK(s2.cache_evictions > 0, "tiny cache never evicted");
            CHECK(s2.ledger_reserved < st.ledger_reserved, "smaller cache did not reserve less");
            printf("tiny cache (%u slots): identical streams, %llu evictions, ledger %.2f GB\n", s2.cache_slots, (unsigned long long)s2.cache_evictions, (double)s2.ledger_reserved / 1e9);
            free(c3); lmq_session_free(s3); lmq_model_close(m2);
        }
        lmq_model_options longer = { 0, 4u << 20, false, false, 8192, false, NULL, 0, 0 };     /* larger context: window and session state grow */
        lmq_model *m4 = lmq_model_open_ex(paths, 2, &longer, msg, sizeof msg);
        CHECK(m4 && lmq_model_window(m4) == 8192, "max_context option not honoured");
        if (m4) { lmq_session *s4 = lmq_session_new(m4); printf("max_context 8192: session state %.0f MB (vs %.0f MB at 2048)\n", (double)lmq_session_bytes(s4) / 1e6, (double)lmq_session_bytes(s1) / 1e6);
                  CHECK(lmq_session_bytes(s4) > lmq_session_bytes(s1), "longer context did not grow the session"); lmq_session_free(s4); lmq_model_close(m4); }
        {   /* Metal path: same tokens, streams agree with the CPU path to float rounding */
            lmq_model_options go = { 0, 64u << 20, true, false, 0, false, NULL, 0, 0 };
            char mg[300]; lmq_model *mgpu = lmq_model_open_ex(paths, 2, &go, mg, sizeof mg);
            if (!mgpu) printf("GPU model unavailable (%s): skipped\n", mg);
            else {
                lmq_session *sg = lmq_session_new(mgpu); float *cg = malloc(HD * 4 * 4);
                for (int t = 0; t < 4; t++) CHECK(lmq_forward(mgpu, sg, seq[t], 1, cg + t * HD), "GPU forward failed at %d", t);
                double mx = 1e-12, worst = 0; for (size_t i = 0; i < 4 * HD; i++) if (fabs(a[i]) > mx) mx = fabs(a[i]);
                for (size_t i = 0; i < 4 * HD; i++) { double d = fabs((double)a[i] - cg[i]) / mx; if (d > worst) worst = d; }
                CHECK(worst < 1e-4, "GPU streams differ from CPU (%g)", worst);
                printf("Metal path: layer-0 streams over 4 tokens agree with the CPU path, worst %.2g relative to max magnitude\n", worst);
                free(cg); lmq_session_free(sg); lmq_model_close(mgpu);
            }
        }
        lmq_model_options huge = { 7900000000ull, 0, false, false, 0, false, NULL, 0, 0 };       /* headroom leaves nothing for working weights */
        char m3[400]; lmq_model *none = lmq_model_open_ex(paths, 2, &huge, m3, sizeof m3);
        CHECK(!none && strstr(m3, "capacity error"), "impossible budget accepted or unnamed: %s", m3);
        lmq_model_close(none);
        printf("impossible budget refused: %s\n", m3);
    }
    lmq_session_free(s1); lmq_session_free(s2); free(a); free(b); lmq_model_close(m);
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
