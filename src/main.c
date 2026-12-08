/* lmq: command-line front end.
 *   lmq info  MODEL_DIR
 *   lmq chat  MODEL_DIR [options] PROMPT
 * MODEL_DIR holds the shards, directly or in a UD-IQ1_S subdirectory.
 * The full-depth run pages ~22 GB of weights from SSD through the page cache and
 * is slow on this CPU-only engine; run it with other heavy apps closed. */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <mach/mach.h>

#include "chat.h"
#include "model.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

static size_t phys_footprint(void) {
    task_vm_info_data_t info; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) != KERN_SUCCESS) return 0;
    return (size_t)info.phys_footprint;
}

static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

static size_t find_shards(const char *dir, char **paths, size_t max) {
    char sub[1024]; snprintf(sub, sizeof sub, "%s/UD-IQ1_S", dir);
    DIR *d = opendir(sub); const char *base = sub;
    if (!d) { d = opendir(dir); base = dir; }
    if (!d) return 0;
    size_t n = 0; struct dirent *e;
    while ((e = readdir(d)) && n < max) {
        size_t l = strlen(e->d_name);
        if (l > 5 && !strcmp(e->d_name + l - 5, ".gguf") && strncmp(e->d_name, "mmproj", 6)) {
            paths[n] = malloc(strlen(base) + l + 2); sprintf(paths[n], "%s/%s", base, e->d_name); n++;
        }
    }
    closedir(d);
    qsort(paths, n, sizeof *paths, cmp_str);
    return n;
}

static uint64_t rng_state = 88172645463325252ull;
static double urand(void) { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (double)(rng_state >> 11) / 9007199254740992.0; }

typedef struct { float temp; int top_k; float top_p; } sampler;

static uint32_t sample(const sampler *s, const float *logits, uint32_t vocab, float *scratch, uint32_t *idx) {
    if (s->temp <= 0) { uint32_t b = 0; for (uint32_t i = 1; i < vocab; i++) if (logits[i] > logits[b]) b = i; return b; }
    uint32_t k = s->top_k > 0 && (uint32_t)s->top_k < vocab ? (uint32_t)s->top_k : 64;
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

/* prints complete UTF-8 sequences only; keeps an incomplete tail for the next token */
typedef struct { unsigned char pend[8]; size_t n; } utf8out;
static void emit(utf8out *u, const char *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (u->n == sizeof u->pend) { fwrite(u->pend, 1, u->n, stdout); u->n = 0; } /* never expected: malformed run */
        u->pend[u->n++] = (unsigned char)p[i];
    }
    size_t cut = u->n;
    for (size_t k = 1; k <= 3 && k <= u->n; k++) {
        unsigned char c = u->pend[u->n - k];
        if ((c & 0xc0) == 0x80) continue;
        size_t need = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
        if (need > k) cut = u->n - k;
        break;
    }
    fwrite(u->pend, 1, cut, stdout);
    memmove(u->pend, u->pend + cut, u->n - cut); u->n -= cut;
}

static void usage(void) {
    fprintf(stderr, "usage: lmq info MODEL_DIR\n"
                    "       lmq chat MODEL_DIR [--system TEXT] [--max-tokens N] [--temp T] [--top-k K] [--top-p P] [--seed S]\n"
                    "                           [--effort xhigh|high|low|off] [--no-think] [--context N] [--gpu] [--ggml-compat] PROMPT\n");
}

int main(int argc, char **argv) {
    if (argc < 3) { usage(); return 2; }
    const char *cmd = argv[1], *dir = argv[2];
    char *paths[8]; size_t np = find_shards(dir, paths, 8);
    if (np == 0) { fprintf(stderr, "no .gguf shards found in %s\n", dir); return 1; }
    char msg[512];
    double t0 = now();
    lmq_model_options mopt = { 0, 0, false, false, 0, false };
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--context") && i + 1 < argc) mopt.max_context = (uint32_t)strtoul(argv[i + 1], NULL, 10);
        if (!strcmp(argv[i], "--gpu")) mopt.use_gpu = true;
        if (!strcmp(argv[i], "--ggml-compat")) mopt.ggml_compat = true;
    }
    lmq_model *m = lmq_model_open_ex((const char *const *)paths, np, &mopt, msg, sizeof msg);
    if (!m) { fprintf(stderr, "cannot open model: %s\n", msg); return 1; }
    fprintf(stderr, "model ready in %.2f s (%zu shards, %u layers, vocab %u, context window %u); footprint %.0f MB\n",
            now() - t0, np, lmq_model_layers(m), lmq_model_vocab(m), lmq_model_window(m), (double)phys_footprint() / 1e6);

    if (!strcmp(cmd, "info")) {
        lmq_session *s = lmq_session_new(m);
        printf("session state %.1f MB, tokenizer %.1f MB\n", s ? (double)lmq_session_bytes(s) / 1e6 : 0.0, (double)lmq_tokenizer_bytes(lmq_model_tokenizer(m)) / 1e6);
        lmq_session_free(s); lmq_model_close(m);
        return 0;
    }
    if (strcmp(cmd, "chat")) { usage(); return 2; }

    const char *system = NULL, *prompt = NULL, *effort = NULL; int max_tokens = 256; int no_think = 0; sampler sm = { 0, 40, 0.95f };
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--system") && i + 1 < argc) system = argv[++i];
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) sm.temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) sm.top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) sm.top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) rng_state ^= strtoull(argv[++i], NULL, 10) * 0x9E3779B97F4A7C15ull;
        else if (!strcmp(argv[i], "--effort") && i + 1 < argc) effort = argv[++i];
        else if (!strcmp(argv[i], "--no-think")) no_think = 1;
        else if (!strcmp(argv[i], "--context") && i + 1 < argc) i++; /* read before the model opens */
        else if (!strcmp(argv[i], "--gpu") || !strcmp(argv[i], "--ggml-compat")) { /* read before the model opens */ }
        else if (argv[i][0] != '-' && !prompt) prompt = argv[i];
        else { usage(); return 2; }
    }
    if (!prompt || max_tokens < 1) { usage(); return 2; }

    lmq_chat_msg msgs[2]; size_t nm = 0;
    if (system) msgs[nm++] = (lmq_chat_msg){ "system", system, NULL };
    msgs[nm++] = (lmq_chat_msg){ "user", prompt, NULL };
    lmq_chat_opts opts = lmq_chat_default_opts();
    opts.reasoning_effort = effort; if (no_think) opts.enable_thinking = 0;
    const lmq_tokenizer *tok = lmq_model_tokenizer(m);
    uint32_t window = lmq_model_window(m);
    int32_t *ids = malloc(window * sizeof *ids);
    int64_t np_ = lmq_chat_render(tok, msgs, nm, &opts, ids, window);
    if (np_ < 0) { fprintf(stderr, "cannot render the prompt (error %lld; prompt too long for a %u-token window?)\n", (long long)np_, window); return 1; }
    if ((uint32_t)np_ + (uint32_t)max_tokens > window) { max_tokens = (int)(window - (uint32_t)np_); fprintf(stderr, "note: generation limited to %d tokens by the %u-token window\n", max_tokens, window); }
    if (max_tokens < 1) { fprintf(stderr, "prompt fills the context window\n"); return 1; }

    lmq_session *s = lmq_session_new(m);
    float *logits = malloc((size_t)lmq_model_vocab(m) * sizeof *logits), *scratch = malloc(4096 * sizeof *scratch);
    uint32_t *idx = malloc(4096 * sizeof *idx);
    if (!s || !logits || !scratch || !idx) { fprintf(stderr, "out of memory\n"); return 1; }
    uint32_t full = lmq_model_layers(m);
    double tp = now();
    for (int64_t i = 0; i < np_; i++) {
        if (!lmq_forward(m, s, (uint32_t)ids[i], full, i + 1 == np_ ? logits : NULL)) { fprintf(stderr, "forward failed at prompt token %lld\n", (long long)i); return 1; }
        if (i == 0 || (i + 1) % 8 == 0 || i + 1 == np_) fprintf(stderr, "\rprompt %lld/%lld", (long long)i + 1, (long long)np_);
    }
    fprintf(stderr, "\rprompt %lld tokens in %.1f s (%.2f tok/s)\n", (long long)np_, now() - tp, (double)np_ / (now() - tp));

    int32_t stop = lmq_tokenizer_find(tok, "<|im_end|>", 10), eos = lmq_tokenizer_find(tok, "<|endoftext|>", 13);
    utf8out u = { {0}, 0 }; double tg = now(); int gen = 0;
    for (; gen < max_tokens; gen++) {
        uint32_t next = sample(&sm, logits, lmq_model_vocab(m), scratch, idx);
        if ((int32_t)next == stop || (int32_t)next == eos) break;
        char piece[256]; int64_t pn = lmq_tokenizer_piece(tok, (int32_t)next, true, piece, sizeof piece);
        if (pn > 0) emit(&u, piece, (size_t)pn);
        fflush(stdout);
        if (!lmq_forward(m, s, next, full, logits)) { fprintf(stderr, "\nforward failed while generating\n"); break; }
    }
    printf("\n");
    fprintf(stderr, "generated %d tokens in %.1f s (%.2f tok/s); peak footprint %.0f MB\n", gen, now() - tg, gen / (now() - tg), (double)phys_footprint() / 1e6);
    lmq_session_free(s); lmq_model_close(m);
    return 0;
}
