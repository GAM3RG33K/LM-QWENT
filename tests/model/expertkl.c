/* Accuracy cost of routing fewer experts per token: the same text is teacher forced through the model with the
 * checkpoint's expert count and with K experts (Metal engine), and every position's next-token distribution is
 * compared (KL divergence, top-1 agreement) together with the perplexity of the text under each.
 * Usage: lmq-expertkl MODEL_DIR TEXT_FILE K [N_TOKENS]   (N_TOKENS default 256, the text is cut to it)
 *        K may be car:SKIP,MARGIN: the test run keeps the expert count and uses cache-aware routing instead. */
#include <dirent.h>
#include <math.h>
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

/* log-softmax of one row into out (double precision), returns nothing */
static void log_softmax(const float *l, size_t V, double *out) {
    float mx = l[0]; for (size_t k = 1; k < V; k++) if (l[k] > mx) mx = l[k];
    double z = 0; for (size_t k = 0; k < V; k++) z += exp((double)l[k] - mx);
    const double lz = log(z) + mx; for (size_t k = 0; k < V; k++) out[k] = (double)l[k] - lz;
}

/* Runs the text with `experts` routed experts (0: the checkpoint's count). Stores every position's logits as
 * half floats in rows (n x V) and returns the summed negative log-likelihood of the actual next tokens. */
static double run(char **paths, size_t np, uint32_t experts, const int32_t *seq, int n, _Float16 *rows, uint32_t *V_out, double *secs) {
    char msg[512]; lmq_model_options mo = { 0, 0, true, false, 4096, false, NULL, 0, experts };
    lmq_model *m = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg);
    if (!m) { fprintf(stderr, "open (experts %u): %s\n", experts, msg); exit(1); }
    const uint32_t V = lmq_model_vocab(m), full = lmq_model_layers(m); *V_out = V;
    lmq_session *s = lmq_session_new(m);
    float *lg = malloc((size_t)V * 4); double *ls = malloc((size_t)V * 8); double nll = 0;
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < n; i++) {
        if (!lmq_forward(m, s, (uint32_t)seq[i], full, lg)) { fprintf(stderr, "forward failed at %d\n", i); exit(1); }
        for (size_t k = 0; k < V; k++) rows[(size_t)i * V + k] = (_Float16)lg[k];
        if (i + 1 < n) { log_softmax(lg, V, ls); nll -= ls[seq[i + 1]]; }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1); *secs = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
    free(lg); free(ls); lmq_session_free(s); lmq_model_close(m);
    return nll;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: lmq-expertkl MODEL_DIR TEXT_FILE K [N_TOKENS]\n"); return 2; }
    float car_skip = 0, car_margin = 0.5f; const bool car = !strncmp(argv[3], "car:", 4);
    if (car) sscanf(argv[3] + 4, "%f,%f", &car_skip, &car_margin);
    const uint32_t K = car ? 0 : (uint32_t)atoi(argv[3]); const int want = argc > 4 ? atoi(argv[4]) : 256;
    char *paths[8]; const size_t np = find_shards(argv[1], paths, 8); if (!np) { fprintf(stderr, "no shards in %s\n", argv[1]); return 2; }
    FILE *f = fopen(argv[2], "rb"); if (!f) { perror(argv[2]); return 2; }
    char *text = malloc(1 << 20); const size_t tl = fread(text, 1, (1 << 20) - 1, f); fclose(f); text[tl] = 0;

    /* tokenize with the checkpoint's own tokenizer (a short-lived model handle) */
    char msg[512]; lmq_model_options mo = { 0, 0, false, false, 1024, false, NULL, 0, 0 };
    lmq_model *m0 = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg);
    if (!m0) { fprintf(stderr, "open: %s\n", msg); return 1; }
    int32_t *seq = malloc(sizeof(int32_t) * 65536);
    const int64_t nt = lmq_tokenizer_encode_plain(lmq_model_tokenizer(m0), text, tl, seq, 65536);
    lmq_model_close(m0);
    if (nt < 2) { fprintf(stderr, "text too short\n"); return 2; }
    const int n = nt < want ? (int)nt : want;

    const size_t V0 = 248320; uint32_t V = 0;
    _Float16 *ref = malloc((size_t)n * V0 * 2), *alt = malloc((size_t)n * V0 * 2);
    if (!ref || !alt) { fprintf(stderr, "out of memory\n"); return 1; }
    double s_ref, s_alt;
    const double nll_ref = run(paths, np, 0, seq, n, ref, &V, &s_ref);
    if (car) lmq_set_cache_route(car_skip, car_margin);
    const double nll_alt = run(paths, np, K, seq, n, alt, &V, &s_alt);

    double *a = malloc((size_t)V * 8), *b = malloc((size_t)V * 8); float *row = malloc((size_t)V * 4);
    double kl_sum = 0, kl_worst = 0; int agree = 0;
    for (int i = 0; i < n; i++) {
        for (size_t k = 0; k < V; k++) row[k] = (float)ref[(size_t)i * V + k];
        log_softmax(row, V, a);
        for (size_t k = 0; k < V; k++) row[k] = (float)alt[(size_t)i * V + k];
        log_softmax(row, V, b);
        double kl = 0; size_t ta = 0, tb = 0;
        for (size_t k = 0; k < V; k++) { const double pa = exp(a[k]); if (pa > 1e-12) kl += pa * (a[k] - b[k]); if (a[k] > a[ta]) ta = k; if (b[k] > b[tb]) tb = k; }
        kl_sum += kl; if (kl > kl_worst) kl_worst = kl; agree += ta == tb;
    }
    if (car) printf("%d tokens of %s, reference = normal routing, test = cache-aware routing (skip %.3f, margin %.2f)\n", n, argv[2], car_skip, car_margin);
    else printf("%d tokens of %s, reference = the checkpoint's expert count, test = %u experts\n", n, argv[2], K);
    printf("top-1 agreement %d/%d (%.1f%%), mean KL %.4f, worst KL %.4f\n", agree, n, 100.0 * agree / n, kl_sum / n, kl_worst);
    printf("perplexity: reference %.3f, %u experts %.3f\n", exp(nll_ref / (n - 1)), K, exp(nll_alt / (n - 1)));
    printf("time: reference %.1f s (%.2f tok/s), %u experts %.1f s (%.2f tok/s)\n", s_ref, n / s_ref, K, s_alt, n / s_alt);
    lmq_prof_report();
    return 0;
}
