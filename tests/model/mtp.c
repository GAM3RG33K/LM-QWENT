/* MTP block check: no reference output exists for it, so measure what it is for. After each
 * greedy main-model step the block drafts the next three tokens (chaining its own hidden
 * state); a correct head predicts the main model's actual next tokens far more often than
 * chance, a broken one almost never. Also checks that drafting leaves the main model's
 * output untouched (same text with and without drafts) and reports draft acceptance by depth.
 * Usage: test-mtp MODEL_DIR [--gpu] [--ggml-compat] [--steps N] "prompt" */
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "chat.h"
#include "model.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
static size_t find_shards(const char *dir, char **paths, size_t max) {
    char sub[1024]; snprintf(sub, sizeof sub, "%s/UD-IQ1_S", dir);
    DIR *d = opendir(sub); const char *base = sub;
    if (!d) { d = opendir(dir); base = dir; }
    if (!d) return 0;
    size_t n = 0; struct dirent *e;
    while ((e = readdir(d)) && n < max) { size_t l = strlen(e->d_name); if (l > 5 && !strcmp(e->d_name + l - 5, ".gguf") && strncmp(e->d_name, "mmproj", 6)) { paths[n] = malloc(strlen(base) + l + 2); sprintf(paths[n], "%s/%s", base, e->d_name); n++; } }
    closedir(d); qsort(paths, n, sizeof *paths, cmp_str);
    return n;
}
static uint32_t argmax(const float *x, uint32_t n) { uint32_t b = 0; for (uint32_t i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL_DIR [--gpu] [--ggml-compat] [--steps N] PROMPT\n", argv[0]); return 2; }
    int gpu = 0, compat = 0, steps = 48; const char *prompt = NULL;
    for (int i = 2; i < argc; i++) { if (!strcmp(argv[i], "--gpu")) gpu = 1; else if (!strcmp(argv[i], "--ggml-compat")) compat = 1; else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]); else prompt = argv[i]; }
    if (!prompt) return 2;
    char *paths[8]; size_t np = find_shards(argv[1], paths, 8); if (!np) return 2;
    char msg[400]; lmq_model_options mo = { 0, 0, gpu != 0, compat != 0, 0, true, NULL, 0, 0 };
    lmq_model *m = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg); if (!m) { fprintf(stderr, "open: %s\n", msg); return 1; }
    const uint32_t V = lmq_model_vocab(m), full = lmq_model_layers(m), HD = 8192;
    int32_t ids[256]; lmq_chat_msg um = LMQ_MSG("user", prompt); lmq_chat_opts co = lmq_chat_default_opts(); co.enable_thinking = 0;
    int64_t T = lmq_chat_render(lmq_model_tokenizer(m), &um, 1, &co, ids, 256); if (T < 1) return 2;
    float *logits = malloc((size_t)V * 4), *dl = malloc((size_t)V * 4), *h = malloc(HD * 4), *h2 = malloc(HD * 4);
    lmq_session *s = lmq_session_new(m);
    for (int64_t i = 0; i < T; i++) if (!lmq_forward(m, s, (uint32_t)ids[i], full, i + 1 == T ? logits : NULL)) { fprintf(stderr, "prefill failed\n"); return 1; }
    /* greedy generation; at each step first draft three tokens with the MTP block */
    uint32_t seq[512], draft[512][3]; int have_draft[512] = {0}; int n = 0; double tm = 0; int step_ok = 0;
    uint32_t t = argmax(logits, V);
    for (int i = 0; i < steps && n < 500; i++) {
        uint32_t P = lmq_session_position(s);
        memcpy(h, lmq_session_last_h(s), HD * 4);
        double t0 = now(); int ok = 1;
        uint32_t cur = t;
        for (int d = 0; d < 3 && ok; d++) {
            ok = lmq_mtp_step(m, s, cur, h, P + (uint32_t)d, dl, h2);
            if (ok) { draft[n][d] = argmax(dl, V); cur = draft[n][d]; memcpy(h, h2, HD * 4); }
        }
        tm += now() - t0; have_draft[n] = ok; step_ok += ok;
        seq[n++] = t;
        if (!lmq_forward(m, s, t, full, logits)) { fprintf(stderr, "forward failed\n"); return 1; }
        t = argmax(logits, V);
    }
    seq[n] = t;  /* the token after the last fed one is known as well */
    /* draft[i][d] predicts seq[i+1+d] */
    int cnt[3] = {0, 0, 0}, hit[3] = {0, 0, 0}, chain2 = 0, chain3 = 0;
    for (int i = 0; i < n; i++) {
        if (!have_draft[i]) continue;
        for (int d = 0; d < 3; d++) if (i + 1 + d <= n) { cnt[d]++; if (draft[i][d] == seq[i + 1 + d]) hit[d]++; }
        if (i + 2 <= n && draft[i][0] == seq[i + 1] && draft[i][1] == seq[i + 2]) { chain2++; if (i + 3 <= n && draft[i][2] == seq[i + 3]) chain3++; }
    }
    printf("generated %d tokens; text: ", n);
    for (int i = 0; i < n; i++) { char pc[128]; int64_t k = lmq_tokenizer_piece(lmq_model_tokenizer(m), (int32_t)seq[i], false, pc, sizeof pc); if (k > 0) fwrite(pc, 1, (size_t)k, stdout); }
    printf("\n");
    printf("draft acceptance (draft equals the main model's actual token, chance is ~1/%u):\n", V);
    for (int d = 0; d < 3; d++) printf("  depth %d: %d/%d = %.0f%%\n", d + 1, hit[d], cnt[d], cnt[d] ? 100.0 * hit[d] / cnt[d] : 0.0);
    int c1 = hit[0]; double exp_tokens = 1.0 + (cnt[0] ? (double)c1 / cnt[0] : 0) + (cnt[0] ? (double)chain2 / cnt[0] : 0) + (cnt[0] ? (double)chain3 / cnt[0] : 0);
    printf("  consecutive hits: depth1 %d, depth1+2 %d, depth1+2+3 %d of %d steps -> expected %.2f tokens per verified step at depth 3\n", c1, chain2, chain3, cnt[0], exp_tokens);
    printf("  drafting cost %.0f ms per step (three MTP steps)\n", step_ok ? tm / step_ok * 1e3 : 0.0);
    {   /* drafting must not change the main model: a fresh session without any draft gives the same tokens */
        lmq_session *s2 = lmq_session_new(m); float *l2 = malloc((size_t)V * 4); int same = 1;
        for (int64_t i = 0; i < T; i++) lmq_forward(m, s2, (uint32_t)ids[i], full, i + 1 == T ? l2 : NULL);
        uint32_t tt = argmax(l2, V);
        for (int i = 0; i < n && same; i++) { if (tt != seq[i]) same = 0; lmq_forward(m, s2, tt, full, l2); tt = argmax(l2, V); }
        printf("generation without drafts %s the run with drafts\n", same ? "equals" : "DIFFERS FROM");
        if (!same) return 1;
        lmq_session_free(s2); free(l2);
    }
    int good = cnt[0] && hit[0] * 10 >= cnt[0] * 3;   /* at least 30% depth-1 acceptance */
    printf("%s\n", good ? "passed" : "FAILED: depth-1 acceptance below 30%");
    return good ? 0 : 1;
}
