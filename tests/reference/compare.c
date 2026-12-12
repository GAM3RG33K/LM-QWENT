/* Reference comparison for the scheduled full-model session. Runs the same token
 * ids through this engine and through the llama.cpp reference library (CPU,
 * default KV settings), then reports where they first diverge:
 *   - residual streams after every layer, at every prompt position
 *   - logits at every position: top-1 agreement, top-5 overlap, KL, max |diff|
 * Usage: lmq-compare MODEL_DIR "prompt text" [--no-think] [--gpu]
 * Loads the whole model twice in sequence (about 22 GB of paged reads each): run it
 * only in the dedicated session. Exit 0 when top-1 matches at every position. */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "chat.h"
#include "ggml-backend.h"
#include "llama.h"
#include "model.h"

#define MAXT 64
#define LAYERS 40
#define HD 8192

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
static size_t find_shards(const char *dir, char **paths, size_t max) {
    char sub[1024]; snprintf(sub, sizeof sub, "%s/UD-IQ1_S", dir);
    DIR *d = opendir(sub); const char *base = sub;
    if (!d) { d = opendir(dir); base = dir; }
    if (!d) return 0;
    size_t n = 0; struct dirent *e;
    while ((e = readdir(d)) && n < max) {
        size_t l = strlen(e->d_name);
        if (l > 5 && !strcmp(e->d_name + l - 5, ".gguf") && strncmp(e->d_name, "mmproj", 6)) { paths[n] = malloc(strlen(base) + l + 2); sprintf(paths[n], "%s/%s", base, e->d_name); n++; }
    }
    closedir(d); qsort(paths, n, sizeof *paths, cmp_str);
    return n;
}

static float *g_ours, *g_ref;      /* [layer][token][HD] */
static int g_tok;                  /* current token index while running ours */
static void ours_hook(void *ctx, uint32_t layer, const float *streams, size_t count) {
    (void)ctx; if (layer < LAYERS && g_tok < MAXT && count == HD) memcpy(g_ours + ((size_t)layer * MAXT + (size_t)g_tok) * HD, streams, HD * sizeof(float));
}

static int g_ref_tokens;
static bool ref_cb(struct ggml_tensor *t, bool ask, void *ud) {
    (void)ud;
    int il;
    if (sscanf(t->name, "l_last-%d", &il) != 1 || il < 0 || il >= LAYERS) return ask ? false : true;
    if (ask) return true;
    size_t n = (size_t)ggml_nelements(t);
    if (n != (size_t)HD * (size_t)g_ref_tokens) return true;
    float *tmp = malloc(n * sizeof *tmp);
    ggml_backend_tensor_get(t, tmp, 0, n * sizeof *tmp);
    for (int k = 0; k < g_ref_tokens; k++) memcpy(g_ref + ((size_t)il * MAXT + (size_t)k) * HD, tmp + (size_t)k * HD, HD * sizeof(float));
    free(tmp);
    return true;
}

static void softmax(const float *x, size_t n, double *p) {
    double mx = x[0]; for (size_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    double z = 0; for (size_t i = 0; i < n; i++) { p[i] = exp((double)x[i] - mx); z += p[i]; }
    for (size_t i = 0; i < n; i++) p[i] /= z;
}

static void top5(const float *x, size_t n, size_t out[5]) {
    for (int k = 0; k < 5; k++) { size_t b = (size_t)-1; for (size_t i = 0; i < n; i++) { int used = 0; for (int j = 0; j < k; j++) if (out[j] == i) used = 1; if (!used && (b == (size_t)-1 || x[i] > x[b])) b = i; } out[k] = b; }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL_DIR PROMPT [--no-think] [--gpu]\n", argv[0]); return 2; }
    const char *dir = argv[1], *prompt = argv[2]; int no_think = 0, use_gpu = 0;
    for (int i = 3; i < argc; i++) { if (!strcmp(argv[i], "--no-think")) no_think = 1; if (!strcmp(argv[i], "--gpu")) use_gpu = 1; }
    char *paths[8]; size_t np = find_shards(dir, paths, 8);
    if (!np) { fprintf(stderr, "no shards in %s\n", dir); return 2; }
    char msg[512];
    lmq_model_options mo = { 0, 0, use_gpu != 0, false, 0, false, NULL, 0, 0 };
    lmq_model *m = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg);
    if (!m) { fprintf(stderr, "open failed: %s\n", msg); return 2; }
    lmq_chat_msg um = LMQ_MSG("user", prompt); lmq_chat_opts o = lmq_chat_default_opts(); if (no_think) o.enable_thinking = 0;
    int32_t ids[MAXT]; int64_t T = lmq_chat_render(lmq_model_tokenizer(m), &um, 1, &o, ids, MAXT);
    if (T < 1) { fprintf(stderr, "prompt does not fit %d tokens (error %lld)\n", MAXT, (long long)T); return 2; }
    const uint32_t V = lmq_model_vocab(m);
    printf("prompt: %lld tokens\n", (long long)T);

    g_ours = calloc((size_t)LAYERS * MAXT * HD, sizeof(float)); g_ref = calloc((size_t)LAYERS * MAXT * HD, sizeof(float));
    float *lo = malloc((size_t)T * V * sizeof(float)), *lr = malloc((size_t)T * V * sizeof(float));
    lmq_set_layer_hook(ours_hook, NULL);
    lmq_session *s = lmq_session_new(m);
    double t0 = now();
    for (int64_t i = 0; i < T; i++) { g_tok = (int)i; if (!lmq_forward(m, s, (uint32_t)ids[i], lmq_model_layers(m), lo + (size_t)i * V)) { fprintf(stderr, "our forward failed at token %lld\n", (long long)i); return 1; } }
    printf("ours: %.1f s\n", now() - t0);
    lmq_session_free(s); lmq_model_close(m); lmq_set_layer_hook(NULL, NULL);

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    struct llama_model *rm = llama_model_load_from_file(paths[0], mp);
    if (!rm) { fprintf(stderr, "reference model load failed\n"); return 1; }
    struct llama_context_params cp = llama_context_default_params(); cp.n_ctx = 512; cp.n_batch = MAXT; cp.n_ubatch = MAXT; cp.cb_eval = ref_cb;
    struct llama_context *rc = llama_init_from_model(rm, cp);
    if (!rc) { fprintf(stderr, "reference context failed\n"); return 1; }
    struct llama_batch b = llama_batch_init((int32_t)T, 0, 1);
    for (int64_t i = 0; i < T; i++) { b.token[i] = ids[i]; b.pos[i] = (llama_pos)i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
    b.n_tokens = (int32_t)T; g_ref_tokens = (int)T;
    t0 = now();
    if (llama_decode(rc, b) != 0) { fprintf(stderr, "reference decode failed\n"); return 1; }
    printf("reference: %.1f s\n", now() - t0);
    for (int64_t i = 0; i < T; i++) memcpy(lr + (size_t)i * V, llama_get_logits_ith(rc, (int32_t)i), (size_t)V * sizeof(float));

    int worst_layer = -1; double first_bad = -1;
    printf("\nresidual streams (relative L2 difference at each layer, worst over positions):\n");
    for (int il = 0; il < LAYERS; il++) {
        double worst = 0;
        for (int64_t t = 0; t < T; t++) {
            const float *a = g_ours + ((size_t)il * MAXT + (size_t)t) * HD, *r = g_ref + ((size_t)il * MAXT + (size_t)t) * HD;
            double dn = 0, rn = 0; for (int i = 0; i < HD; i++) { double d = (double)a[i] - r[i]; dn += d * d; rn += (double)r[i] * r[i]; }
            double rel = sqrt(dn / (rn + 1e-30)); if (rel > worst) worst = rel;
        }
        printf("  layer %2d  %.3e%s\n", il, worst, worst > 5e-2 ? "  <-- diverged" : "");
        if (worst > 5e-2 && first_bad < 0) { first_bad = il; worst_layer = il; }
    }
    if (first_bad >= 0) printf("first diverging layer: %d\n", worst_layer); else printf("no layer diverges above 5e-2\n");

    printf("\nlogits per position:\n");
    int top1_ok = 0;
    double *pa = malloc(V * sizeof *pa), *pb = malloc(V * sizeof *pb);
    for (int64_t t = 0; t < T; t++) {
        const float *a = lo + (size_t)t * V, *r = lr + (size_t)t * V;
        size_t ta[5], tr[5]; top5(a, V, ta); top5(r, V, tr);
        int overlap = 0; for (int i = 0; i < 5; i++) for (int j = 0; j < 5; j++) if (ta[i] == tr[j]) overlap++;
        double md = 0; for (uint32_t i = 0; i < V; i++) { double d = fabs((double)a[i] - r[i]); if (d > md) md = d; }
        softmax(a, V, pa); softmax(r, V, pb);
        double kl = 0; for (uint32_t i = 0; i < V; i++) if (pb[i] > 1e-30) kl += pb[i] * (log(pb[i]) - log(pa[i] > 1e-300 ? pa[i] : 1e-300));
        int same = ta[0] == tr[0]; top1_ok += same;
        printf("  pos %2lld  top1 %s (ours %zu, ref %zu)  top5 overlap %d/5  KL %.3e  max|dlogit| %.3e\n", (long long)t, same ? "match" : "DIFFER", ta[0], tr[0], overlap, kl, md);
    }
    printf("\ntop-1 agreement: %d/%lld positions\n", top1_ok, (long long)T);
    llama_batch_free(b); llama_free(rc); llama_model_free(rm);
    return top1_ok == T ? 0 : 1;
}
