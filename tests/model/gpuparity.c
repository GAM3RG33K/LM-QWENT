/* GPU token path against the CPU path on the real model: the same token sequence through both, logits compared at
 * every position, plus the greedy continuation. Usage: lmq-gpuparity MODEL_DIR [N_PROMPT_TOKENS] [N_GENERATE] */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "linear.h"
#include "model.h"

static size_t find_shards(const char *dir, char **out, size_t max) {
    char sub[1024]; snprintf(sub, sizeof sub, "%s/UD-IQ1_S", dir);
    DIR *d = opendir(sub); if (!d) { d = opendir(dir); snprintf(sub, sizeof sub, "%s", dir); } if (!d) return 0;
    size_t n = 0; struct dirent *e;
    while ((e = readdir(d)) && n < max) { size_t l = strlen(e->d_name); if (l > 5 && !strcmp(e->d_name + l - 5, ".gguf")) { char p[2048]; snprintf(p, sizeof p, "%s/%s", sub, e->d_name); out[n++] = strdup(p); } }
    closedir(d);
    for (size_t i = 0; i < n; i++) for (size_t j = i + 1; j < n; j++) if (strcmp(out[i], out[j]) > 0) { char *t = out[i]; out[i] = out[j]; out[j] = t; }
    return n;
}

/* Feeds seq[0..total); when generate is set the positions after the prompt are filled with the greedy token of the previous logits. */
static float *run(char **paths, size_t np, bool gpu, int32_t *seq, int n, int total, bool generate, bool batch_prefill, double *secs) {
    char msg[512]; lmq_model_options mo = { 0, 0, gpu, false, 1024, false, NULL, 0, 0 };
    lmq_model *m = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg);
    if (!m) { fprintf(stderr, "open (%s): %s\n", gpu ? "gpu" : "cpu", msg); exit(1); }
    const uint32_t V = lmq_model_vocab(m), full = lmq_model_layers(m);
    lmq_session *s = lmq_session_new(m);
    float *lg = malloc((size_t)total * V * 4);
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    int start = 0;
    if (batch_prefill) {          /* the prompt (all but its last token) through lmq_prefill; the logits rows of those positions stay zero */
        lmq_prefill_item *it = malloc((size_t)(n - 1) * sizeof *it); for (int i = 0; i < n - 1; i++) it[i] = (lmq_prefill_item){ (uint32_t)seq[i], NULL, false, { 0, 0, 0 } };
        if (!lmq_prefill(m, s, it, (size_t)(n - 1))) { fprintf(stderr, "prefill failed\n"); exit(1); }
        memset(lg, 0, (size_t)(n - 1) * V * 4); start = n - 1; free(it);
    }
    for (int i = start; i < total; i++) {
        if (!lmq_forward(m, s, (uint32_t)seq[i], full, lg + (size_t)i * V)) { fprintf(stderr, "forward failed at %d\n", i); exit(1); }
        if (generate && i >= n - 1 && i + 1 < total) { const float *l = lg + (size_t)i * V; size_t b = 0; for (size_t k = 1; k < V; k++) if (l[k] > l[b]) b = k; seq[i + 1] = (int32_t)b; }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1); *secs = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    lmq_session_free(s); lmq_model_close(m);
    return lg;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const int n = argc > 2 ? atoi(argv[2]) : 24, gen = argc > 3 ? atoi(argv[3]) : 16;
    char *paths[8]; size_t np = find_shards(argv[1], paths, 8); if (!np) return 1;
    int32_t seq[512]; for (int i = 0; i < n; i++) seq[i] = (int32_t)(1000 + (i * 7919) % 50000);
    const int tot = n + gen; double sg, sc;
    lmq_set_ggml_compat(false); lmq_set_exact_dot(true); lmq_set_qdot(false);
    const bool pre = argc > 4 && !strcmp(argv[4], "prefill");
    float *cpu = run(paths, np, false, seq, n, tot, true, false, &sc);       /* the CPU run chooses the continuation, the GPU run follows it */
    float *gpu = run(paths, np, true, seq, n, tot, false, pre, &sg);
    const uint32_t V = 248320; int agree = 0; double worst_kl = 0;
    for (int i = pre ? n - 1 : 0; i < tot; i++) {
        const float *a = cpu + (size_t)i * V, *b = gpu + (size_t)i * V;
        size_t ta = 0, tb = 0; for (size_t k = 1; k < V; k++) { if (a[k] > a[ta]) ta = k; if (b[k] > b[tb]) tb = k; }
        double za = 0, zb = 0; for (size_t k = 0; k < V; k++) { za += exp(a[k] - a[ta]); zb += exp(b[k] - b[tb]); }
        double kl = 0; for (size_t k = 0; k < V; k++) { double pa = exp(a[k] - a[ta]) / za; if (pa > 1e-12) kl += pa * ((a[k] - a[ta] - log(za)) - (b[k] - b[tb] - log(zb))); }
        if (kl > worst_kl) worst_kl = kl; agree += ta == tb;
    }
    printf("%d positions (%d prompt + %d CPU-greedy continuation, GPU teacher forced): top-1 agreement %d/%d, worst KL %.4f\n", tot, n, gen, agree, pre ? tot - (n - 1) : tot, worst_kl);
    printf("cpu %.1f s, gpu %.1f s\n", sc, sg);
    return worst_kl < 0.05 ? 0 : 1;
}
