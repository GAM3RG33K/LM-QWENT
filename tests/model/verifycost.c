/* Cost of checking several tokens at once (the verify step of speculative decoding) against one normal decode step.
 * Feeds real text: a warm-up prompt, some single-token decode steps, then rounds that alternate one decode step
 * (lmq_forward) with a batch of K tokens through the batched prompt path (lmq_prefill), for K = 1, 2, 4, 8, 16.
 * Reports wall time and SSD bytes per call. The batched path does not compute logits; the output head for K
 * positions is reported separately as an estimate from the decode profile.
 * Usage: lmq-verifycost MODEL_DIR TEXT_FILE [CONTEXT] [ROUNDS]   (CONTEXT default 16384, ROUNDS default 6) */
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "model.h"
#include "tokenizer.h"

static size_t find_shards(const char *dir, char **out, size_t max) {
    const char *subs[] = { "UD-IQ1_S", "UD-IQ4_XS", "" };
    for (size_t si = 0; si < sizeof subs / sizeof *subs; si++) {
        char sub[1024]; snprintf(sub, sizeof sub, *subs[si] ? "%s/%s" : "%s%s", dir, subs[si]);
        DIR *d = opendir(sub); if (!d) continue;
        size_t n = 0; struct dirent *e;
        while ((e = readdir(d)) && n < max) {
            const size_t l = strlen(e->d_name);
            if (l > 5 && !strcmp(e->d_name + l - 5, ".gguf") && strncmp(e->d_name, "mmproj", 6)) { char p[2048]; snprintf(p, sizeof p, "%s/%s", sub, e->d_name); out[n++] = strdup(p); }
        }
        closedir(d);
        if (!n) continue;
        for (size_t i = 0; i < n; i++) for (size_t j = i + 1; j < n; j++) if (strcmp(out[i], out[j]) > 0) { char *t = out[i]; out[i] = out[j]; out[j] = t; }
        return n;
    }
    return 0;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: lmq-verifycost MODEL_DIR TEXT_FILE [CONTEXT] [ROUNDS]\n"); return 2; }
    const uint32_t ctx = argc > 3 ? (uint32_t)atoi(argv[3]) : 16384; const int rounds = argc > 4 ? atoi(argv[4]) : 6;
    char *paths[8]; const size_t np = find_shards(argv[1], paths, 8); if (!np) { fprintf(stderr, "no shards in %s\n", argv[1]); return 2; }
    FILE *f = fopen(argv[2], "rb"); if (!f) { perror(argv[2]); return 2; }
    char *text = malloc(1 << 20); const size_t tl = fread(text, 1, (1 << 20) - 1, f); fclose(f); text[tl] = 0;

    char msg[512]; lmq_model_options mo = { 0, 0, true, false, ctx, false, NULL, 0, 0 };
    lmq_model *m = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg);
    if (!m) { fprintf(stderr, "open: %s\n", msg); return 1; }
    int32_t *seq = malloc(sizeof(int32_t) * 65536);
    const int64_t nt = lmq_tokenizer_encode_plain(lmq_model_tokenizer(m), text, tl, seq, 65536);
    enum { NK = 5, WARM = 256, DEC = 32 }; const int K[NK] = { 1, 2, 4, 8, 16 };
    const int64_t need = WARM + DEC + (int64_t)rounds * NK * (1 + 16);
    if (nt < need) { fprintf(stderr, "text too short: %lld tokens, need %lld\n", (long long)nt, (long long)need); return 2; }

    const uint32_t V = lmq_model_vocab(m), L = lmq_model_layers(m);
    lmq_session *s = lmq_session_new(m); float *lg = malloc((size_t)V * 4);
    lmq_prefill_item *items = calloc(LMQ_PREFILL_BLOCK, sizeof *items);
    int64_t p = 0;
    for (int i = 0; i < WARM; i++) items[i].token = (uint32_t)seq[p++];
    if (!lmq_prefill(m, s, items, WARM)) { fprintf(stderr, "warm-up prefill failed\n"); return 1; }
    for (int i = 0; i < DEC; i++) if (!lmq_forward(m, s, (uint32_t)seq[p++], L, lg)) { fprintf(stderr, "decode failed\n"); return 1; }

    double dt[NK] = { 0 }, bt[NK] = { 0 }; double dgb[NK] = { 0 }, bgb[NK] = { 0 };
    for (int r = 0; r < rounds; r++) for (int k = 0; k < NK; k++) {
        lmq_model_stats a = lmq_model_get_stats(m); double t0 = now();
        if (!lmq_forward(m, s, (uint32_t)seq[p++], L, lg)) { fprintf(stderr, "decode failed\n"); return 1; }
        lmq_model_stats b = lmq_model_get_stats(m); double t1 = now();
        for (int i = 0; i < K[k]; i++) items[i].token = (uint32_t)seq[p++];
        if (!lmq_prefill(m, s, items, (size_t)K[k])) { fprintf(stderr, "batch failed\n"); return 1; }
        lmq_model_stats c = lmq_model_get_stats(m); double t2 = now();
        dt[k] += t1 - t0; bt[k] += t2 - t1;
        dgb[k] += (double)(b.cache_bytes_read - a.cache_bytes_read) / 1e9; bgb[k] += (double)(c.cache_bytes_read - b.cache_bytes_read) / 1e9;
    }
    lmq_model_stats st = lmq_model_get_stats(m);
    printf("context %u, %d rounds, %u expert cache slots, positions %u..%u\n", ctx, rounds, (unsigned)st.cache_slots, WARM + DEC, (unsigned)p);
    printf("%4s %12s %10s %14s %10s %12s %16s\n", "K", "decode ms", "decode GB", "batch K ms", "batch GB", "batch/decode", "batch ms/token");
    for (int k = 0; k < NK; k++) {
        const double d = 1e3 * dt[k] / rounds, b = 1e3 * bt[k] / rounds;
        printf("%4d %12.1f %10.3f %14.1f %10.3f %12.2f %16.1f\n", K[k], d, dgb[k] / rounds, b, bgb[k] / rounds, b / d, b / K[k]);
    }
    lmq_prof_report();
    return 0;
}
