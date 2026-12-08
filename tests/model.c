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
    lmq_session_free(s1); lmq_session_free(s2); free(a); free(b); lmq_model_close(m);
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
