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
#include <unistd.h>
#include <mach/mach.h>

#include "agent.h"
#include "chat.h"
#include "linear.h"
#include "model.h"
#include "budget.h"
#include "mtl.h"
#include "vision.h"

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

static bool approve_tool(void *ctx, const char *tool, const char *args) {
    (void)ctx;
    fprintf(stderr, "\nThe model wants to run %s %s\nAllow? [y/N] ", tool, args); fflush(stderr);
    char line[16]; if (!fgets(line, sizeof line, stdin)) return false;
    return line[0] == 'y' || line[0] == 'Y';
}
static void show_tool(void *ctx, const char *tool, const char *args, const char *result, bool bad) {
    (void)ctx; char shown[301]; snprintf(shown, sizeof shown, "%s", result);
    fprintf(stderr, "[tool %s%s] %s -> %s%s\n", tool, bad ? " failed" : "", args, shown, strlen(result) > 300 ? "..." : "");
}

/* One-line live status on stderr: phase, bar, count, rate, ETA, memory, expert-cache hit rate. */
static void status(const lmq_model *m, const char *phase, long done, long total, double t0, bool final_line) {
    const double el = now() - t0, rate = el > 0 ? (double)done / el : 0, eta = rate > 0 && total > done ? (double)(total - done) / rate : 0;
    lmq_model_stats st = lmq_model_get_stats(m);
    const double hit = st.cache_hits + st.cache_misses ? 100.0 * (double)st.cache_hits / (double)(st.cache_hits + st.cache_misses) : 0;
    char bar[25]; const int fill = total > 0 ? (int)(24 * done / total) : 0;
    for (int i = 0; i < 24; i++) bar[i] = i < fill ? '#' : '.'; bar[24] = 0;
    fprintf(stderr, "\r\033[K[%-7s %s] %ld/%ld %3ld%%  %.2f tok/s  elapsed %.0fs  eta %dm%02ds  mem %.1f GB  experts hit %.0f%%%s",
            phase, bar, done, total, total ? 100 * done / total : 0, rate, el, (int)eta / 60, (int)eta % 60, (double)phys_footprint() / 1e9, hit, final_line ? "\n" : "");
    fflush(stderr);
}

/* the part of a reply after its thinking block */
static const char *answer_of(const char *reply) {
    const char *e = strstr(reply, "</think>"); const char *a = e ? e + 8 : reply;
    while (*a == '\n' || *a == ' ') a++;
    return a;
}

static void usage(void) {
    fprintf(stderr, "usage: lmq info MODEL_DIR\n"
                    "       lmq chat MODEL_DIR [--system TEXT] [--max-tokens N] [--temp T] [--top-k K] [--top-p P] [--seed S]\n"
                    "                           [--effort xhigh|high|low|off] [--no-think] [--interactive|-i] [--context N] [--ram-fraction 0.45..0.5 | --ram-gb N] [--os-cache on|off] [--gpu] [--ggml-compat]\n                           [--kv-dir DIR] [--kv-resident PAGES]\n                           [--mmproj FILE --image FILE ... [--image-tokens N]]\n                           [--video FILE [--video-frames N] [--video-tokens N]]\n                           [--no-batch] [--exact-dot] [--cpu] [--expert-cache-mb N] [--tools] [--tools-config FILE] [--yes-tools] [--max-rounds N] PROMPT\n");
}

int main(int argc, char **argv) {
    if (argc < 3) { usage(); return 2; }
    const char *cmd = argv[1], *dir = argv[2];
    char *paths[8]; size_t np = find_shards(dir, paths, 8);
    if (np == 0) { fprintf(stderr, "no .gguf shards found in %s\n", dir); return 1; }
    char msg[512];
    double t0 = now();
    bool exact = false, cpu_only = false;
    lmq_model_options mopt = { 0, 0, false, false, 0, false, NULL, 0 };
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--context") && i + 1 < argc) mopt.max_context = (uint32_t)strtoul(argv[i + 1], NULL, 10);
        if (!strcmp(argv[i], "--ram-fraction") && i + 1 < argc) { uint64_t cap = lmq_budget_cap_from_fraction(strtod(argv[i + 1], NULL)); if (!cap) { fprintf(stderr, "--ram-fraction must be between 0.45 and 0.5\n"); return 2; } lmq_budget_set_cap(cap); }
        if (!strcmp(argv[i], "--os-cache") && i + 1 < argc) lmq_model_set_os_cache(strcmp(argv[i + 1], "off") != 0);
        if (!strcmp(argv[i], "--ram-gb") && i + 1 < argc) {      /* explicit budget in GB, for long contexts; may exceed the 45-50% default but never Metal's recommended working set or 75% of memory */
            (void)lmq_mtl_available(); const double gb = strtod(argv[i + 1], NULL); const uint64_t cap = (uint64_t)(gb * 1e9), mem75 = lmq_budget_cap_from_fraction(0.5) / 2 * 3, rec = lmq_mtl_recommended_bytes();
            if (cap < 2000000000ull || (mem75 && cap > mem75) || (rec && cap > rec)) { fprintf(stderr, "--ram-gb must be between 2 and %.1f (75%% of memory, Metal working set %.1f)\n", (double)(rec && rec < mem75 ? rec : mem75) / 1e9, (double)rec / 1e9); return 2; }
            lmq_budget_set_cap(cap);
        }
        if (!strcmp(argv[i], "--gpu")) mopt.use_gpu = true;
        if (!strcmp(argv[i], "--cpu")) cpu_only = true;
        if (!strcmp(argv[i], "--expert-cache-mb") && i + 1 < argc) mopt.expert_cache_bytes = strtoull(argv[i + 1], NULL, 10) << 20;
        if (!strcmp(argv[i], "--ggml-compat")) mopt.ggml_compat = true;
        if (!strcmp(argv[i], "--kv-dir") && i + 1 < argc) mopt.kv_ssd_dir = argv[i + 1];
        if (!strcmp(argv[i], "--kv-resident") && i + 1 < argc) mopt.kv_resident_pages = (uint32_t)strtoul(argv[i + 1], NULL, 10);
        if (!strcmp(argv[i], "--mtp")) mopt.use_mtp = true;
        if (!strcmp(argv[i], "--exact-dot")) exact = true;
    }
    lmq_set_exact_dot(exact); lmq_set_qdot(!exact);     /* default: integer dots as llama.cpp; --exact-dot: float activations, all-double accumulation */
    if (!cpu_only && !mopt.kv_ssd_dir && !exact && !mopt.ggml_compat && !mopt.use_mtp) mopt.use_gpu = true;      /* Metal is the default engine; --cpu, --kv-dir, --mtp and --exact-dot use the CPU path */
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

    const char *system = NULL, *prompt = NULL, *effort = NULL, *tools_config = NULL; int max_tokens = 256; int no_think = 0, no_batch = 0, use_tools = 0, yes_tools = 0, max_rounds = 6, interactive = 0; const char *mmproj = NULL, *img_files[8], *video_file = NULL; int n_img_files = 0, image_tokens = 256, video_frames = 8, video_tokens = 512; sampler sm = { 0, 40, 0.95f };
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--system") && i + 1 < argc) system = argv[++i];
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) sm.temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) sm.top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) sm.top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) rng_state ^= strtoull(argv[++i], NULL, 10) * 0x9E3779B97F4A7C15ull;
        else if (!strcmp(argv[i], "--effort") && i + 1 < argc) effort = argv[++i];
        else if (!strcmp(argv[i], "--no-think")) no_think = 1;
        else if (!strcmp(argv[i], "--no-batch")) no_batch = 1;
        else if (!strcmp(argv[i], "--interactive") || !strcmp(argv[i], "-i")) interactive = 1;
        else if (!strcmp(argv[i], "--tools")) use_tools = 1;
        else if (!strcmp(argv[i], "--tools-config") && i + 1 < argc) { tools_config = argv[++i]; use_tools = 1; }
        else if (!strcmp(argv[i], "--yes-tools")) yes_tools = 1;
        else if (!strcmp(argv[i], "--max-rounds") && i + 1 < argc) max_rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mmproj") && i + 1 < argc) mmproj = argv[++i];
        else if (!strcmp(argv[i], "--image") && i + 1 < argc) { if (n_img_files >= 8) { fprintf(stderr, "at most 8 images\n"); return 2; } img_files[n_img_files++] = argv[++i]; }
        else if (!strcmp(argv[i], "--video") && i + 1 < argc) video_file = argv[++i];
        else if (!strcmp(argv[i], "--video-frames") && i + 1 < argc) video_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--video-tokens") && i + 1 < argc) video_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--image-tokens") && i + 1 < argc) image_tokens = atoi(argv[++i]);
        else if ((!strcmp(argv[i], "--context") || !strcmp(argv[i], "--ram-gb") || !strcmp(argv[i], "--os-cache") || !strcmp(argv[i], "--ram-fraction") || !strcmp(argv[i], "--kv-dir") || !strcmp(argv[i], "--kv-resident") || !strcmp(argv[i], "--expert-cache-mb")) && i + 1 < argc) i++; /* read before the model opens */
        else if (!strcmp(argv[i], "--gpu") || !strcmp(argv[i], "--ggml-compat") || !strcmp(argv[i], "--mtp") || !strcmp(argv[i], "--exact-dot") || !strcmp(argv[i], "--cpu")) { /* read before the model opens */ }
        else if (argv[i][0] != '-' && !prompt) prompt = argv[i];
        else { usage(); return 2; }
    }
    static char first_line[65536];
    if (interactive && use_tools) { fprintf(stderr, "--interactive does not support --tools yet\n"); return 2; }
    if (interactive && !prompt) {            /* the first message comes from the terminal */
        fprintf(stderr, "> "); if (!fgets(first_line, sizeof first_line, stdin)) return 0;
        size_t l = strlen(first_line); while (l && (first_line[l - 1] == '\n' || first_line[l - 1] == '\r')) first_line[--l] = 0;
        if (!l) return 0; prompt = first_line;
    }
    if (!prompt || max_tokens < 1 || max_rounds < 1) { usage(); return 2; }

    lmq_toolset *ts = NULL; char **schemas = NULL; size_t ns = 0;
    if (use_tools) {
        char terr[300], *warn = NULL;
        if (tools_config) ts = lmq_toolset_from_config_file(tools_config, &warn, terr, sizeof terr);
        else { lmq_tools_config tc; memset(&tc, 0, sizeof tc); ts = lmq_toolset_new(&tc); if (ts && !lmq_toolset_add_builtins(ts)) { lmq_toolset_free(ts); ts = NULL; snprintf(terr, sizeof terr, "cannot set up the built-in tools"); } }
        if (!ts) { fprintf(stderr, "tools: %s\n", terr); return 1; }
        if (warn) { fprintf(stderr, "tools: warning: %s", warn); free(warn); }
        schemas = lmq_toolset_schemas(ts, &ns);
        fprintf(stderr, "tools: %zu available", lmq_toolset_count(ts)); for (size_t i = 0; i < lmq_toolset_count(ts); i++) fprintf(stderr, "%s%s", i ? ", " : " (", lmq_toolset_name(ts, i)); fprintf(stderr, ")\n");
    }

    /* images: decode and encode up front, each becomes a block of embeddings fed in place of one <|image_pad|> */
    lmq_vision_image imgs[128]; memset(imgs, 0, sizeof imgs); char labels[128][40]; const char *label_ptr[128] = { 0 }; int n_imgs = 0; uint32_t img_extra = 0;
    if ((n_img_files || video_file) && !mmproj) { fprintf(stderr, "--image needs --mmproj FILE\n"); return 2; }
    if (n_img_files || video_file) {
        char verr[256]; lmq_vision *vis = lmq_vision_open(mmproj, verr, sizeof verr);
        if (!vis) { fprintf(stderr, "vision: %s\n", verr); return 1; }
        if ((uint32_t)lmq_vision_embd_dim(vis) != lmq_model_embd(m)) { fprintf(stderr, "vision: projector width %d does not match the model's %u\n", lmq_vision_embd_dim(vis), lmq_model_embd(m)); return 1; }
        for (int k = 0; k < n_img_files; k++) {
            FILE *f = fopen(img_files[k], "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", img_files[k]); return 1; }
            fseek(f, 0, SEEK_END); long fl = ftell(f); fseek(f, 0, SEEK_SET);
            void *buf = fl > 0 && fl < (256l << 20) ? malloc((size_t)fl) : NULL;
            if (!buf || fread(buf, 1, (size_t)fl, f) != (size_t)fl) { fprintf(stderr, "cannot read %s\n", img_files[k]); fclose(f); return 1; }
            fclose(f);
            int iw, ih; uint8_t *rgb = lmq_image_decode(buf, (size_t)fl, &iw, &ih); free(buf);
            if (!rgb) { fprintf(stderr, "cannot decode %s as an image\n", img_files[k]); return 1; }
            double tv = now();
            if (!lmq_vision_encode(vis, rgb, iw, ih, image_tokens, &imgs[n_imgs], verr, sizeof verr)) { fprintf(stderr, "vision: %s\n", verr); free(rgb); return 1; }
            free(rgb);
            fprintf(stderr, "image %s: %dx%d -> %d tokens (%dx%d) in %.1f s\n", img_files[k], iw, ih, imgs[n_imgs].n_tokens, imgs[n_imgs].grid_w, imgs[n_imgs].grid_h, now() - tv);
            img_extra += (uint32_t)imgs[n_imgs].n_tokens - 1; n_imgs++;
        }
        if (video_file) {
            int vw, vh, total; double fps;
            if (!lmq_video_info(video_file, &vw, &vh, &fps, &total)) { fprintf(stderr, "cannot read video %s\n", video_file); return 1; }
            /* mtmd sampling: 2 fps, 4..768 frames, at most the source frames; capped by --video-frames */
            int nf = (int)((double)total / fps * 2.0); if (nf < 4) nf = 4; if (nf > 768) nf = 768; if (nf > total) nf = total;
            if (video_frames > 0 && nf > video_frames) nf = video_frames;
            if (nf > 240) nf = 240;
            if (nf < 1) { fprintf(stderr, "video has no frames\n"); return 1; }
            int fw, fh; if (!lmq_vision_video_frame_size(vis, nf, vw, vh, video_tokens > 0 ? (int64_t)video_tokens * 2 * 1024 : 0, &fw, &fh)) { fprintf(stderr, "bad video size\n"); return 1; }
            double tv = now(); double sfps; int stotal;
            uint8_t **fr = lmq_video_frames(video_file, nf, fw, fh, &sfps, &stotal);
            if (!fr) { fprintf(stderr, "cannot decode frames of %s\n", video_file); return 1; }
            fprintf(stderr, "video %s: %dx%d %.1f fps %d frames; sampling %d frames at %dx%d (%d tokens per pair)\n", video_file, vw, vh, fps, total, nf, fw, fh, (fw / 32) * (fh / 32));
            const double step = nf > 1 ? (double)(total - 1) / (nf - 1) : 0.0;
            for (int g = 0; g * 2 < nf; g++) {
                if (n_imgs >= 128) { fprintf(stderr, "too many images and video groups\n"); return 1; }
                const int first = g * 2, last = first + 1 < nf ? first + 1 : nf - 1;
                snprintf(labels[n_imgs], sizeof labels[0], "<%.1f seconds>", (nearbyint(first * step) / fps + nearbyint(last * step) / fps) / 2.0);
                label_ptr[n_imgs] = labels[n_imgs];
                double tg = now();
                if (!lmq_vision_encode_group(vis, fr[first], first + 1 < nf ? fr[first + 1] : NULL, fw, fh, &imgs[n_imgs], verr, sizeof verr)) { fprintf(stderr, "vision: %s\n", verr); return 1; }
                fprintf(stderr, "\rvideo group %d/%d: %d tokens (%.1f s)", g + 1, (nf + 1) / 2, imgs[n_imgs].n_tokens, now() - tg);
                img_extra += (uint32_t)imgs[n_imgs].n_tokens - 1; n_imgs++;
            }
            fprintf(stderr, "\nvideo encoded in %.1f s\n", now() - tv);
            for (int k = 0; k < nf; k++) free(fr[k]);
            free(fr);
        }
        lmq_vision_free(vis);
    }
    lmq_conv *conv = lmq_conv_new();
    if (system) lmq_conv_add(conv, "system", system);
    lmq_conv_add_images(conv, "user", prompt, (size_t)n_imgs, label_ptr);
    lmq_chat_opts opts = lmq_chat_default_opts();
    opts.reasoning_effort = effort; if (no_think) opts.enable_thinking = 0;
    opts.tools = (const char *const *)schemas; opts.n_tools = ns;
    lmq_agent agent = { ts, yes_tools ? NULL : approve_tool, NULL, show_tool, NULL, schemas, ns, 0 };
    const lmq_tokenizer *tok = lmq_model_tokenizer(m);
    const uint32_t window = lmq_model_window(m), full = lmq_model_layers(m), V = lmq_model_vocab(m);
    int32_t *ids = malloc(window * sizeof *ids), *fed = malloc(window * sizeof *fed); size_t nfed = 0;
    float *logits = malloc((size_t)V * sizeof *logits), *scratch = malloc(4096 * sizeof *scratch); uint32_t *idx = malloc(4096 * sizeof *idx);
    char *reply = malloc(1 << 20);
    lmq_session *s = NULL;
    if (!ids || !fed || !logits || !scratch || !idx || !reply) { fprintf(stderr, "out of memory\n"); return 1; }
    const int32_t pad = lmq_tokenizer_find(tok, "<|image_pad|>", 13), stop = lmq_tokenizer_find(tok, "<|im_end|>", 10), eos = lmq_tokenizer_find(tok, "<|endoftext|>", 13);
    int exit_code = 0;

    char *pending_user = NULL; int phase = 0, budget_cap = 0;      /* phase 1: the model is writing a summary to compress the conversation; pending_user: the message that triggered it */
    int32_t *pending = NULL; size_t pending_n = 0;       /* interactive: the next turn's tokens, appended to what the session already holds */
    for (int round = 0; round < max_rounds || interactive; round++) {
        int64_t np_;
        if (pending_n) { memcpy(ids, fed, nfed * sizeof *ids); memcpy(ids + nfed, pending, pending_n * sizeof *ids); np_ = (int64_t)(nfed + pending_n); pending_n = 0; }
        else { size_t nm; const lmq_chat_msg *msgs = lmq_conv_messages(conv, &nm); np_ = lmq_chat_render(tok, msgs, nm, &opts, ids, window); }
        if (np_ < 0) { fprintf(stderr, "cannot render the conversation (error %lld; too long for the %u-token window?)\n", (long long)np_, window); exit_code = 1; break; }
        int budget = max_tokens; if ((uint32_t)np_ + img_extra + (uint32_t)budget > window) budget = (int)(window - (uint32_t)np_ - img_extra);
        if (budget_cap > 0) budget = budget_cap;          /* the summary may be longer than a normal reply limit */
        if ((uint32_t)np_ + img_extra >= window) budget = 0;
        if (budget < 1) { fprintf(stderr, "the conversation fills the context window\n"); exit_code = 1; break; }
        /* continue the session when what it already processed is a prefix of the new prompt, otherwise start over */
        size_t cp = 0; while (cp < nfed && cp < (size_t)np_ && fed[cp] == ids[cp]) cp++;
        if (!s || cp != nfed) { lmq_session_free(s); s = lmq_session_new(m); nfed = 0; if (!s) { fprintf(stderr, "out of memory\n"); exit_code = 1; break; } }
        double tp = now(); int64_t todo = np_ - (int64_t)nfed;
        long total_slots = (long)todo, done_slots = 0;
        for (int64_t q = 0; q < todo; q++) if (pad >= 0 && ids[nfed + (size_t)q] == pad) { size_t w = 0; for (size_t z = 0; z < nfed + (size_t)q; z++) if (ids[z] == pad) w++; if ((int)w < n_imgs) total_slots += imgs[w].n_tokens - 1; }
        const size_t D = lmq_model_embd(m);
        for (int64_t i = 0; i < todo && !exit_code;) {
            if (pad >= 0 && ids[nfed] == pad) {
                size_t which = 0; for (size_t q = 0; q < nfed; q++) if (ids[q] == pad) which++;
                if ((int)which >= n_imgs) { fprintf(stderr, "image placeholder without an image\n"); exit_code = 1; break; }
                const lmq_vision_image *im = &imgs[which]; const uint32_t base = lmq_session_next_position(s);
                for (int k = 0; k < im->n_tokens && !exit_code;) {
                    const int B = no_batch ? 1 : (im->n_tokens - k < LMQ_PREFILL_BLOCK ? im->n_tokens - k : LMQ_PREFILL_BLOCK);
                    lmq_prefill_item items[LMQ_PREFILL_BLOCK];
                    for (int b = 0; b < B; b++) { const int r = (k + b) / im->grid_w, c = (k + b) % im->grid_w; items[b] = (lmq_prefill_item){ 0, im->embd + (size_t)(k + b) * D, true, { base, base + (uint32_t)r, base + (uint32_t)c } }; }
                    if (!lmq_prefill(m, s, items, (size_t)B)) { fprintf(stderr, "\nforward failed in image %zu\n", which); exit_code = 1; break; }
                    k += B; done_slots += B;
                    status(m, "prefill", done_slots, total_slots, tp, false);
                }
                if (exit_code) break;
                lmq_session_skip_positions(s, (uint32_t)(im->grid_w > im->grid_h ? im->grid_w : im->grid_h));
                fed[nfed] = ids[nfed]; nfed++; i++;
                continue;
            }
            /* a run of plain tokens; the last prompt token goes alone through lmq_forward for its logits */
            int64_t run = 0;
            while (!no_batch && run < LMQ_PREFILL_BLOCK && i + run < todo - 1 && !(pad >= 0 && ids[nfed + (size_t)run] == pad)) run++;
            if (run > 0) {
                lmq_prefill_item items[LMQ_PREFILL_BLOCK];
                for (int64_t b = 0; b < run; b++) items[b] = (lmq_prefill_item){ (uint32_t)ids[nfed + (size_t)b], NULL, false, { 0, 0, 0 } };
                if (!lmq_prefill(m, s, items, (size_t)run)) { fprintf(stderr, "\nforward failed at prompt token %zu\n", nfed); exit_code = 1; break; }
            } else {
                run = 1;
                if (!lmq_forward(m, s, (uint32_t)ids[nfed], full, i + 1 == todo ? logits : NULL)) { fprintf(stderr, "\nforward failed at prompt token %zu\n", nfed); exit_code = 1; break; }
            }
            for (int64_t b = 0; b < run; b++) fed[nfed + (size_t)b] = ids[nfed + (size_t)b];
            nfed += (size_t)run; i += run; done_slots += (long)run;
            status(m, "prefill", done_slots, total_slots, tp, false);
        }
        if (exit_code) break;
        if (todo > 0) fprintf(stderr, "\r\033[Kprompt %lld new tokens in %.1f s (%.2f tok/s)%s\n", (long long)todo, now() - tp, (double)todo / (now() - tp), todo < np_ ? " (earlier tokens reused)" : "");
        else { fprintf(stderr, "no new prompt tokens\n"); exit_code = 1; break; }

        utf8out u = { {0}, 0 }; double tg = now(); int gen = 0; size_t rl = 0;
        for (; gen < budget; gen++) {
            uint32_t next = sample(&sm, logits, V, scratch, idx);
            if ((int32_t)next == stop || (int32_t)next == eos) break;
            char piece[256]; int64_t pn = lmq_tokenizer_piece(tok, (int32_t)next, true, piece, sizeof piece);
            if (pn > 0) { emit(&u, piece, (size_t)pn); if (rl + (size_t)pn < (1u << 20) - 1) { memcpy(reply + rl, piece, (size_t)pn); rl += (size_t)pn; } }
            fflush(stdout);
            if (!isatty(1) && isatty(2)) status(m, "generate", gen + 1, budget, tg, false);   /* text goes elsewhere: show a live bar */
            if (!lmq_forward(m, s, next, full, logits)) { fprintf(stderr, "\nforward failed while generating\n"); exit_code = 1; break; }
            fed[nfed++] = (int32_t)next;
        }
        reply[rl] = 0; printf("\n"); if (!isatty(1) && isatty(2)) fprintf(stderr, "\n");
        if (getenv("LMQ_PROF")) lmq_prof_report();
        { lmq_model_stats st = lmq_model_get_stats(m); fprintf(stderr, "generated %d tokens in %.1f s (%.2f tok/s); peak footprint %.0f MB; experts: %.1f%% hits, %.2f GB read from SSD, %u of %u slots used\n", gen, now() - tg, gen / (now() - tg), (double)phys_footprint() / 1e6, st.cache_hits + st.cache_misses ? 100.0 * (double)st.cache_hits / (double)(st.cache_hits + st.cache_misses) : 0.0, (double)st.cache_bytes_read / 1e9, st.cache_used, st.cache_slots); }
        if (exit_code) break;
        if (!use_tools && interactive) {
            const char *ans = answer_of(reply);
            if (phase == 1) {                       /* the summary is written: rebuild the conversation as system + summary + the last few messages + the waiting user message */
                size_t nm0; const lmq_chat_msg *om = lmq_conv_messages(conv, &nm0);
                lmq_conv *nc = lmq_conv_new(); size_t keep_from = nm0 > 4 ? nm0 - 4 : 0; while (keep_from < nm0 && strcmp(om[keep_from].role, "user")) keep_from++;
                bool okc = nc != NULL;
                if (okc && system) okc = lmq_conv_add(nc, "system", system);
                char *note = malloc(strlen(ans) + 200);
                if (okc && note) { snprintf(note, strlen(ans) + 200, "Summary of our conversation so far (older messages were removed to free context):\n%s", ans); okc = lmq_conv_add(nc, "user", note) && lmq_conv_add(nc, "assistant", "Understood. I will continue from this summary."); } else okc = false;
                for (size_t q = keep_from; okc && q < nm0; q++) if (strcmp(om[q].role, "system")) okc = lmq_conv_add(nc, om[q].role, om[q].content);
                if (okc) okc = lmq_conv_add(nc, "user", pending_user);
                free(note);
                if (!okc) { fprintf(stderr, "compaction failed\n"); lmq_conv_free(nc); break; }
                lmq_conv_free(conv); conv = nc; phase = 0; budget_cap = 0; free(pending_user); pending_user = NULL; pending_n = 0;
                fprintf(stderr, "\n[context compressed: the conversation was replaced by a summary and the last messages]\n");
                continue;                           /* the next round renders the rebuilt conversation (a new session: it is read once) and answers the waiting message */
            }
            lmq_conv_add(conv, "assistant", ans);
            static char line[65536]; fprintf(stderr, "\n> "); fflush(stderr);
            if (!fgets(line, sizeof line, stdin)) break;
            size_t l = strlen(line); while (l && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = 0;
            if (!l || !strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
            /* the template text with a marker where the user's words go; only the template parts may carry special tokens, the user's text is encoded as plain text */
            static const char marker[] = "@@LMQ_USER_TEXT@@";
            const bool compact = window >= 4096 && (double)nfed + (double)l / 2.0 + 96.0 + (double)max_tokens >= 0.9 * (double)window;
            lmq_chat_opts topt = opts; if (compact) topt.enable_thinking = 0;
            lmq_chat_msg um = LMQ_MSG("user", marker);
            char tail[4096]; int64_t tl = lmq_chat_render_text(&um, 1, &topt, tail, sizeof tail);
            char *at = tl > 0 && (size_t)tl < sizeof tail ? strstr(tail, marker) : NULL;
            if (!at) { fprintf(stderr, "cannot render the message\n"); break; }
            char before[4200], after[4200]; snprintf(before, sizeof before, "<|im_end|>\n%.*s", (int)(at - tail), tail); snprintf(after, sizeof after, "%s", at + sizeof marker - 1);
            static const char ask[] = "Summarize our conversation so far for your own later use. Keep every fact, decision, name, number, file path and open task. Be concise (under 400 words). Output only the summary.";
            const char *utext = line; size_t ulen = l;
            if (compact) { free(pending_user); pending_user = strdup(line); utext = ask; ulen = sizeof ask - 1; phase = 1; budget_cap = (int)(window - (uint32_t)nfed - 128 > 700 ? 700 : (int)(window - (uint32_t)nfed) - 128); if (budget_cap < 64) { fprintf(stderr, "no room left to compress; start a new conversation\n"); break; }
                       fprintf(stderr, "[the next message would fill the context (%.0f%% used): compressing the conversation first]\n", 100.0 * (double)nfed / (double)window); }
            else lmq_conv_add(conv, "user", line);
            free(pending); pending = malloc(window * sizeof *pending);
            if (!pending) { fprintf(stderr, "out of memory\n"); break; }
            int64_t n1 = lmq_tokenizer_encode(tok, before, strlen(before), true, pending, window);
            int64_t n2 = n1 < 0 ? n1 : lmq_tokenizer_encode_plain(tok, utext, ulen, pending + n1, window - (size_t)n1);
            int64_t n3 = n2 < 0 ? n2 : lmq_tokenizer_encode(tok, after, strlen(after), true, pending + n1 + n2, window - (size_t)(n1 + n2));
            if (n3 < 0) { fprintf(stderr, "cannot tokenize the message\n"); break; }
            int64_t pn = n1 + n2 + n3;
            pending_n = (size_t)pn; continue;
        }
        if (!use_tools) break;
        char perr[300] = ""; int k = lmq_agent_add_reply(conv, &agent, reply, perr, sizeof perr);
        if (k < 0) { fprintf(stderr, "tools: the reply held a malformed tool call (%s); stopping\n", perr); break; }
        if (k == 0) break;
        if (round + 1 == max_rounds) fprintf(stderr, "tools: reached the limit of %d rounds\n", max_rounds);
    }
    for (int k = 0; k < n_imgs; k++) lmq_vision_image_free(&imgs[k]);
    lmq_session_free(s); lmq_conv_free(conv); lmq_toolset_free_schemas(schemas, ns); lmq_toolset_free(ts); lmq_model_close(m);
    return exit_code;
}
