/* Full-model verification session: runs one prompt through the llama.cpp reference
 * and this engine, teacher-forced on the reference's greedy continuation, and writes
 * everything needed to answer later questions without loading the model again.
 *
 *   lmq-session MODEL_DIR OUT_DIR "prompt" [--gen N] [--no-think] [--gpu] [--context N]
 *
 * Output files (all in OUT_DIR):
 *   env.txt, prompt.txt, tokens.txt          machine, versions, ids and pieces
 *   streams_{ref,ours}.bin                   residual streams after every layer, float32 [layer][pos][8192]
 *   final_{ref,ours}.bin                     final hidden (output norm), float32 [pos][2048]
 *   logits_{ref,ours}.bin                    float32 [pos][vocab]
 *   routes_{ref,ours}.csv                    chosen experts per layer and position (ours also the weights)
 *   ours_tokens.csv, ours_layer_times.csv    per-token time, footprint, expert-cache stats; per-layer milliseconds
 *   top20_{ref,ours}.csv                     highest logits per position
 *   stages_{ref,ours}.bin, stages_compare.csv   intermediate tensors (layers 0-5, 38-39): records of name[48], u32 layer, occ, pos, n, floats[n]
 *   compare_layers.csv, compare_logits.csv, compare_routes.csv, summary.txt
 * Binary files start with a 16-byte header: "LMQ1", then three little-endian u32 (dims).
 * Exit 0 when the top-1 token agrees at every position. Run only with free RAM: the
 * model is loaded twice, one after the other, and paged from SSD. */
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <mach/mach.h>

#include "chat.h"
#include "debug.h"
#include "gguf.h"
#include "ggml-backend.h"
#include "llama.h"
#include "model.h"

#define LAYERS 40
#define HD 8192
#define EMB 2048
#define NU 8
#define MAXPOS 200

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static double footprint_mb(void) {
    task_vm_info_data_t i; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    return task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&i, &n) == KERN_SUCCESS ? (double)i.phys_footprint / 1e6 : 0;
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
        if (l > 5 && !strcmp(e->d_name + l - 5, ".gguf") && strncmp(e->d_name, "mmproj", 6)) { paths[n] = malloc(strlen(base) + l + 2); sprintf(paths[n], "%s/%s", base, e->d_name); n++; }
    }
    closedir(d); qsort(paths, n, sizeof *paths, cmp_str);
    return n;
}

static char OUT[900];
static FILE *fopen_out(const char *name, const char *mode) { char p[1000]; snprintf(p, sizeof p, "%s/%s", OUT, name); FILE *f = fopen(p, mode); if (!f) { fprintf(stderr, "cannot write %s\n", p); exit(1); } return f; }
static void write_bin(const char *name, const void *data, size_t bytes, uint32_t a, uint32_t b, uint32_t c) {
    FILE *f = fopen_out(name, "wb"); fwrite("LMQ1", 1, 4, f); fwrite(&a, 4, 1, f); fwrite(&b, 4, 1, f); fwrite(&c, 4, 1, f); fwrite(data, 1, bytes, f); fclose(f);
}
static void sh(const char *fmt, const char *what) { char cmd[2000]; snprintf(cmd, sizeof cmd, fmt, what, OUT); if (system(cmd) != 0) fprintf(stderr, "note: command failed: %s\n", cmd); }

/* ---- capture buffers ---- */
static float *r_streams, *o_streams, *r_final, *o_final, *r_logits, *o_logits;
static int32_t r_routes[LAYERS][MAXPOS][NU], o_routes[LAYERS][MAXPOS][NU]; static float o_rw[LAYERS][MAXPOS][NU];
static uint8_t r_have_route[LAYERS][MAXPOS], o_have_route[LAYERS][MAXPOS];
static float o_layer_ms[MAXPOS][LAYERS + 1];
static int g_base, g_ntok;     /* reference: first position and size of the batch being decoded */
static int g_pos;              /* ours: position being processed */
static double g_t_prev;

#define SP(buf, l, p) ((buf) + ((size_t)(l) * MAXPOS + (size_t)(p)) * HD)


/* ---- intermediate-tensor capture (both sides), keyed by name, layer and occurrence ---- */
typedef struct { char name[48]; uint32_t layer, occ, n; float *data; uint8_t have[MAXPOS]; int last_mark; int order; } stage;
typedef struct { stage *v; size_t n, cap; int next_order; } stage_set;
static stage_set S_ref, S_ours;
static int g_batch;

static int detail_layer(int l) { return l <= 5 || l >= 38; }

static stage *stage_slot(stage_set *set, const char *name, uint32_t layer, int mark, uint32_t n) {
    uint32_t occ = 0;
    for (size_t i = 0; i < set->n; i++) {
        stage *st = &set->v[i];
        if (st->layer != layer || strcmp(st->name, name)) continue;
        if (st->last_mark != mark) { st->last_mark = mark; return st->n == n ? st : NULL; }
        occ++;
    }
    if (set->n == set->cap) { set->cap = set->cap ? set->cap * 2 : 512; set->v = realloc(set->v, set->cap * sizeof *set->v); }
    stage *st = &set->v[set->n++]; memset(st, 0, sizeof *st);
    snprintf(st->name, sizeof st->name, "%s", name); st->layer = layer; st->occ = occ; st->n = n; st->last_mark = mark; st->order = set->next_order++;
    st->data = calloc((size_t)MAXPOS * n, 4);
    return st;
}

static void ours_stage(void *ctx, const char *name, uint32_t layer, const float *x, size_t n) {
    (void)ctx; if (!detail_layer((int)layer) || g_pos >= MAXPOS) return;
    stage *st = stage_slot(&S_ours, name, layer, g_pos + 1, (uint32_t)n);
    if (!st) return; memcpy(st->data + (size_t)g_pos * n, x, n * 4); st->have[g_pos] = 1;
}

static const char *ref_names[] = { "hc_norm", "hc_inject", "hc_gate", "hc_mixed", "linear_attn_qkvz", "conv_output_silu", "q_conv_predelta", "k_conv_predelta",
    "attn_output", "final_output", "linear_attn_out", "Qcur", "Kcur", "Vcur", "attn_pregate", "attn_gated", "ffn_moe_logits", "ffn_moe_out", "ffn_shexp",
    "ffn_out", "ple_gated_value", "ple_conv_out", "ple_embd", "model.input_embed", "hc_combine", NULL };

/* splits "name-12" into name and layer; names without a numeric suffix get layer 0 */
static int split_name(const char *full, char *name, size_t cap, int *layer) {
    const char *dash = strrchr(full, '-'); *layer = 0;
    if (dash && dash[1] >= '0' && dash[1] <= '9') { *layer = atoi(dash + 1); snprintf(name, cap, "%.*s", (int)(dash - full), full); }
    else snprintf(name, cap, "%s", full);
    for (int i = 0; ref_names[i]; i++) if (!strcmp(name, ref_names[i])) return 1;
    return 0;
}

static void ref_capture_stage(struct ggml_tensor *t) {
    char name[48]; int layer;
    if (!split_name(t->name, name, sizeof name, &layer) || !detail_layer(layer) || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || g_ntok < 1) return;
    size_t total = (size_t)ggml_nelements(t); if (total % (size_t)g_ntok) return;
    size_t n = total / (size_t)g_ntok;
    stage *st = stage_slot(&S_ref, name, (uint32_t)layer, g_batch, (uint32_t)n); if (!st) return;
    float *tmp = malloc(total * 4); ggml_backend_tensor_get(t, tmp, 0, total * 4);
    for (int k = 0; k < g_ntok; k++) { memcpy(st->data + (size_t)(g_base + k) * n, tmp + (size_t)k * n, n * 4); st->have[g_base + k] = 1; }
    free(tmp);
}

static bool ref_cb(struct ggml_tensor *t, bool ask, void *ud) {
    (void)ud; int il;
    bool streams = sscanf(t->name, "l_last-%d", &il) == 1 && il >= 0 && il < LAYERS;
    bool final = !strcmp(t->name, "result_norm");
    bool route = sscanf(t->name, "ffn_moe_topk-%d", &il) == 1 && il >= 0 && il < LAYERS;
    char nm_[48]; int ly_;
    bool stg = split_name(t->name, nm_, sizeof nm_, &ly_) && detail_layer(ly_);
    if (ask) return streams || final || route || stg;
    if (stg) ref_capture_stage(t);
    if (!streams && !final && !route) return true;
    size_t n = (size_t)ggml_nelements(t);
    if (route) {
        /* the top-k result is a view into a wider tensor: read each token's 8 ids at its own row stride */
        if (t->type != GGML_TYPE_I32 || t->ne[0] != NU || (int)t->ne[1] != g_ntok) return true;
        for (int k = 0; k < g_ntok; k++) { ggml_backend_tensor_get(t, r_routes[il][g_base + k], (size_t)k * t->nb[1], NU * 4); r_have_route[il][g_base + k] = 1; }
        return true;
    }
    size_t per = streams ? HD : EMB;
    if (n != per * (size_t)g_ntok) return true;
    float *tmp = malloc(n * 4); ggml_backend_tensor_get(t, tmp, 0, n * 4);
    for (int k = 0; k < g_ntok; k++) memcpy(streams ? SP(r_streams, il, g_base + k) : r_final + (size_t)(g_base + k) * EMB, tmp + (size_t)k * per, per * 4);
    free(tmp); return true;
}

static void ours_hook(void *ctx, uint32_t layer, const float *x, size_t count) {
    (void)ctx; double t = now();
    if (layer < LAYERS && count == HD) { memcpy(SP(o_streams, layer, g_pos), x, HD * 4); o_layer_ms[g_pos][layer] = (float)((t - g_t_prev) * 1e3); }
    else if (layer == LAYERS && count == EMB) { memcpy(o_final + (size_t)g_pos * EMB, x, EMB * 4); o_layer_ms[g_pos][LAYERS] = (float)((t - g_t_prev) * 1e3); }
    g_t_prev = t;
}
static void ours_route(void *ctx, uint32_t layer, uint32_t pos, const uint32_t *ex, const float *w, uint32_t n) {
    (void)ctx; if (layer >= LAYERS || pos >= MAXPOS || n > NU) return;
    for (uint32_t i = 0; i < n; i++) { o_routes[layer][pos][i] = (int32_t)ex[i]; o_rw[layer][pos][i] = w[i]; }
    o_have_route[layer][pos] = 1;
}

static void top_k(const float *x, size_t n, int k, size_t *out) {
    for (int a = 0; a < k; a++) { size_t b = (size_t)-1; for (size_t i = 0; i < n; i++) { int used = 0; for (int j = 0; j < a; j++) if (out[j] == i) used = 1; if (!used && (b == (size_t)-1 || x[i] > x[b])) b = i; } out[a] = b; }
}
static void softmax(const float *x, size_t n, double *p) {
    double mx = x[0]; for (size_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    double z = 0; for (size_t i = 0; i < n; i++) { p[i] = exp((double)x[i] - mx); z += p[i]; }
    for (size_t i = 0; i < n; i++) p[i] /= z;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s MODEL_DIR OUT_DIR PROMPT [--gen N] [--no-think] [--gpu] [--compat] [--context N]\n", argv[0]); return 2; }
    const char *dir = argv[1], *prompt = argv[3]; snprintf(OUT, sizeof OUT, "%s", argv[2]);
    int gen = 16, no_think = 0, use_gpu = 0, use_compat = 0; uint32_t ctx = 0;
    for (int i = 4; i < argc; i++) { if (!strcmp(argv[i], "--gen") && i + 1 < argc) gen = atoi(argv[++i]); else if (!strcmp(argv[i], "--no-think")) no_think = 1; else if (!strcmp(argv[i], "--gpu")) use_gpu = 1; else if (!strcmp(argv[i], "--compat")) use_compat = 1; else if (!strcmp(argv[i], "--context") && i + 1 < argc) ctx = (uint32_t)atoi(argv[++i]); }
    if (gen < 1) gen = 1;
    char cmd[1200]; snprintf(cmd, sizeof cmd, "mkdir -p '%s'", OUT); if (system(cmd) != 0) { fprintf(stderr, "cannot create %s\n", OUT); return 2; }
    char *paths[8]; size_t np = find_shards(dir, paths, 8);
    if (!np) { fprintf(stderr, "no shards in %s\n", dir); return 2; }

    /* ---- environment ---- */
    { FILE *f = fopen_out("env.txt", "w"); fprintf(f, "session started: "); fclose(f); }
    sh("date >> '%2$s/env.txt'; echo '--- sw_vers' >> '%2$s/env.txt'; sw_vers >> '%2$s/env.txt'; echo '--- chip' >> '%2$s/env.txt'; sysctl -n machdep.cpu.brand_string hw.memsize hw.ncpu hw.perflevel0.logicalcpu hw.perflevel1.logicalcpu >> '%2$s/env.txt'; echo '--- %1$s'", "uname");
    sh("echo '--- memory before run' >> '%2$s/env.txt'; vm_stat >> '%2$s/env.txt'; memory_pressure 2>&1 | tail -4 >> '%2$s/env.txt'; echo '--- disk' >> '%2$s/env.txt'; df -h %1$s >> '%2$s/env.txt'", dir);
    sh("echo '--- engine git' >> '%2$s/env.txt'; git rev-parse HEAD >> '%2$s/env.txt' 2>&1; git status --short | head -5 >> '%2$s/env.txt'; echo '--- shards (%1$s)' >> '%2$s/env.txt'; ls -l %1$s/UD-IQ1_S/*.gguf %1$s/*.gguf >> '%2$s/env.txt' 2>&1", dir);
    { FILE *f = fopen_out("env.txt", "a"); fprintf(f, "--- command: gen=%d no_think=%d gpu=%d ggml_compat=%d context=%u\n", gen, no_think, use_gpu, use_compat, ctx);
      fprintf(f, "--- reference: llama.cpp b12977 (1579b0254), CPU, n_gpu_layers=0, default KV settings\n"); fclose(f); }

    r_streams = calloc((size_t)LAYERS * MAXPOS * HD, 4); o_streams = calloc((size_t)LAYERS * MAXPOS * HD, 4);
    r_final = calloc((size_t)MAXPOS * EMB, 4); o_final = calloc((size_t)MAXPOS * EMB, 4);

    /* ---- render the prompt with this engine's chat renderer ---- */
    lmq_model_options mo = { 0, 0, use_gpu != 0, use_compat != 0, ctx, false, NULL, 0, 0 };
    char msg[512];
    int32_t ids[MAXPOS]; int T;
    uint32_t V;
    {   /* the tokenizer only needs the metadata; open the model once here to render and read V */
        lmq_model *m0 = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg);
        if (!m0) { fprintf(stderr, "open failed: %s\n", msg); return 2; }
        lmq_chat_msg um = LMQ_MSG("user", prompt); lmq_chat_opts co = lmq_chat_default_opts(); if (no_think) co.enable_thinking = 0;
        int64_t r = lmq_chat_render(lmq_model_tokenizer(m0), &um, 1, &co, ids, 150);
        if (r < 1) { fprintf(stderr, "prompt does not fit 150 tokens (error %lld)\n", (long long)r); return 2; }
        T = (int)r; V = lmq_model_vocab(m0);
        FILE *f = fopen_out("prompt.txt", "w"); fprintf(f, "%s\n", prompt); fclose(f);
        f = fopen_out("tokens.txt", "w");
        for (int i = 0; i < T; i++) { char pc[256]; int64_t pn = lmq_tokenizer_piece(lmq_model_tokenizer(m0), ids[i], true, pc, sizeof pc); fprintf(f, "%d\t%d\t", i, ids[i]); if (pn > 0) fwrite(pc, 1, (size_t)pn, f); fprintf(f, "\n"); }
        fclose(f);
        lmq_model_close(m0);
    }
    if (T + gen > MAXPOS) gen = MAXPOS - T;
    printf("prompt %d tokens, generating %d (teacher forced), vocab %u\n", T, gen, V);
    r_logits = calloc((size_t)MAXPOS * V, 4); o_logits = calloc((size_t)MAXPOS * V, 4);
    int32_t toks[MAXPOS]; memcpy(toks, ids, (size_t)T * 4);
    int P = T; /* positions with logits; grows as the reference generates */

    /* ================= reference ================= */
    printf("reference: loading...\n"); fflush(stdout);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    double t0 = now();
    struct llama_model *rm = llama_model_load_from_file(paths[0], mp);
    if (!rm) { fprintf(stderr, "reference model load failed\n"); return 1; }
    double t_rload = now() - t0;
    struct llama_context_params cp = llama_context_default_params(); cp.n_ctx = 1024; cp.n_batch = 256; cp.n_ubatch = 256; cp.cb_eval = ref_cb;
    struct llama_context *rc = llama_init_from_model(rm, cp);
    if (!rc) { fprintf(stderr, "reference context failed\n"); return 1; }
    const struct llama_vocab *vocab = llama_model_get_vocab(rm);
    double t_rpre, t_rdec = 0;
    { struct llama_batch b = llama_batch_init(T, 0, 1);
      for (int i = 0; i < T; i++) { b.token[i] = ids[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
      b.n_tokens = T; g_base = 0; g_ntok = T; g_batch++; t0 = now();
      if (llama_decode(rc, b) != 0) { fprintf(stderr, "reference prefill failed\n"); return 1; }
      t_rpre = now() - t0;
      for (int i = 0; i < T; i++) memcpy(r_logits + (size_t)i * V, llama_get_logits_ith(rc, i), (size_t)V * 4);
      llama_batch_free(b); }
    printf("reference: load %.1f s, prefill %.1f s\n", t_rload, t_rpre); fflush(stdout);
    int n_gen = 0; char gen_text[8192] = {0}; size_t gl = 0;
    int32_t stop = -1; { const char *s = "<|im_end|>"; llama_token tk[4]; int n = llama_tokenize(vocab, s, (int32_t)strlen(s), tk, 4, false, true); if (n == 1) stop = tk[0]; }
    for (int g = 0; g < gen; g++) {
        const float *lg = r_logits + (size_t)(T + g - 1) * V; size_t best = 0; for (size_t i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
        char pc[256]; int pn = llama_token_to_piece(vocab, (llama_token)best, pc, sizeof pc, 0, 1);
        if (pn > 0 && gl + (size_t)pn < sizeof gen_text) { memcpy(gen_text + gl, pc, (size_t)pn); gl += (size_t)pn; }
        toks[T + g] = (int32_t)best; n_gen = g + 1;
        if ((int32_t)best == stop || g == gen - 1) break;
        struct llama_batch b = llama_batch_init(1, 0, 1);
        b.token[0] = (llama_token)best; b.pos[0] = T + g; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1; g_base = T + g; g_ntok = 1; g_batch++; t0 = now();
        if (llama_decode(rc, b) != 0) { fprintf(stderr, "reference decode failed at step %d\n", g); return 1; }
        t_rdec += now() - t0;
        memcpy(r_logits + (size_t)(T + g) * V, llama_get_logits_ith(rc, 0), (size_t)V * 4);
        llama_batch_free(b);
    }
    P = T + n_gen - 1;          /* positions that have logits: prompt plus all but the last generated token */
    printf("reference: generated %d tokens in %.1f s: %s\n", n_gen, t_rdec, gen_text); fflush(stdout);
    { FILE *f = fopen_out("gen_ref.txt", "w"); fprintf(f, "%s\n", gen_text); fclose(f); }
    { FILE *f = fopen_out("all_tokens.txt", "w"); for (int i = 0; i < T + n_gen; i++) fprintf(f, "%d\n", toks[i]); fclose(f); }
    llama_free(rc); llama_model_free(rm);

    /* ================= ours ================= */
    printf("ours: loading...\n"); fflush(stdout);
    t0 = now();
    lmq_model *m = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg);
    if (!m) { fprintf(stderr, "open failed: %s\n", msg); return 1; }
    double t_oload = now() - t0;
    lmq_set_layer_hook(ours_hook, NULL); lmq_set_route_hook(ours_route, NULL); lmq_debug_set(ours_stage, NULL);
    lmq_session *s = lmq_session_new(m);
    FILE *ft = fopen_out("ours_tokens.csv", "w"); fprintf(ft, "pos,token,seconds,footprint_mb,cache_hits,cache_misses,cache_evictions,cache_bytes_read\n");
    double t_oall = now();
    for (int p = 0; p < P; p++) {
        g_pos = p; double ts = now(); g_t_prev = ts;
        if (!lmq_forward(m, s, (uint32_t)toks[p], lmq_model_layers(m), o_logits + (size_t)p * V)) { fprintf(stderr, "our forward failed at position %d\n", p); return 1; }
        lmq_model_stats st = lmq_model_get_stats(m);
        fprintf(ft, "%d,%d,%.4f,%.1f,%llu,%llu,%llu,%llu\n", p, toks[p], now() - ts, footprint_mb(), (unsigned long long)st.cache_hits, (unsigned long long)st.cache_misses, (unsigned long long)st.cache_evictions, (unsigned long long)st.cache_bytes_read);
        fflush(ft); printf("\rours: position %d/%d (%.2f s)   ", p + 1, P, now() - ts); fflush(stdout);
    }
    fclose(ft); printf("\n");
    double t_otot = now() - t_oall;
    lmq_model_stats st = lmq_model_get_stats(m);
    printf("ours: load %.1f s, %d positions in %.1f s\n", t_oload, P, t_otot);
    lmq_set_layer_hook(NULL, NULL); lmq_set_route_hook(NULL, NULL); lmq_debug_set(NULL, NULL);

    /* ================= write artifacts ================= */
    write_bin("streams_ref.bin", r_streams, (size_t)LAYERS * MAXPOS * HD * 4, LAYERS, MAXPOS, HD);
    write_bin("streams_ours.bin", o_streams, (size_t)LAYERS * MAXPOS * HD * 4, LAYERS, MAXPOS, HD);
    write_bin("final_ref.bin", r_final, (size_t)P * EMB * 4, (uint32_t)P, EMB, 0); write_bin("final_ours.bin", o_final, (size_t)P * EMB * 4, (uint32_t)P, EMB, 0);
    write_bin("logits_ref.bin", r_logits, (size_t)P * V * 4, (uint32_t)P, V, 0); write_bin("logits_ours.bin", o_logits, (size_t)P * V * 4, (uint32_t)P, V, 0);
    { FILE *a = fopen_out("routes_ref.csv", "w"), *b = fopen_out("routes_ours.csv", "w"), *c = fopen_out("ours_layer_times.csv", "w");
      fprintf(a, "pos,layer,e0,e1,e2,e3,e4,e5,e6,e7\n"); fprintf(b, "pos,layer,e0,e1,e2,e3,e4,e5,e6,e7,w0,w1,w2,w3,w4,w5,w6,w7\n"); fprintf(c, "pos,layer,ms\n");
      for (int p = 0; p < P; p++) for (int l = 0; l < LAYERS; l++) {
          if (r_have_route[l][p]) { fprintf(a, "%d,%d", p, l); for (int i = 0; i < NU; i++) fprintf(a, ",%d", r_routes[l][p][i]); fprintf(a, "\n"); }
          if (o_have_route[l][p]) { fprintf(b, "%d,%d", p, l); for (int i = 0; i < NU; i++) fprintf(b, ",%d", o_routes[l][p][i]); for (int i = 0; i < NU; i++) fprintf(b, ",%.6f", o_rw[l][p][i]); fprintf(b, "\n"); }
          fprintf(c, "%d,%d,%.3f\n", p, l, o_layer_ms[p][l]);
      }
      fclose(a); fclose(b); fclose(c); }
    {   /* per-expert slice sizes straight from the checkpoint, so cache simulations need no model */
        FILE *f = fopen_out("expert_slices.csv", "w"); fprintf(f, "layer,matrix,type,bytes_per_expert\n");
        for (size_t i = 0; i < np; i++) {
            int fd = open(paths[i], O_RDONLY); const char *err; lmq_gguf *g = fd >= 0 ? lmq_gguf_open_fd(fd, &err) : NULL; if (!g) continue;
            for (uint64_t k = 0; k < g->tensor_count; k++) {
                const lmq_gguf_tensor *t = &g->tensors[k]; int layer; char kind[32];
                if (t->n_dims == 3 && sscanf(t->name, "blk.%d.ffn_%31[a-z]_exps.weight", &layer, kind) == 2) {
                    uint64_t off, n; if (lmq_gguf_expert_slice(t, 0, &off, &n)) fprintf(f, "%d,%s,%u,%llu\n", layer, kind, t->type, (unsigned long long)n);
                }
            }
            lmq_gguf_free(g); close(fd);
        }
        fclose(f);
    }


    {   /* intermediate tensors: one record per (tensor, position), readable without the model */
        for (int side = 0; side < 2; side++) {
            stage_set *set = side ? &S_ours : &S_ref; FILE *f = fopen_out(side ? "stages_ours.bin" : "stages_ref.bin", "wb");
            for (size_t i = 0; i < set->n; i++) for (int p = 0; p < P; p++) if (set->v[i].have[p]) {
                stage *st = &set->v[i]; char nm[48] = {0}; memcpy(nm, st->name, sizeof nm - 1);
                uint32_t hdr[4] = { st->layer, st->occ, (uint32_t)p, st->n };
                fwrite(nm, 1, 48, f); fwrite(hdr, 4, 4, f); fwrite(st->data + (size_t)p * st->n, 4, st->n, f);
            }
            fclose(f);
        }
    }

    /* ================= compare ================= */
    FILE *sum = fopen_out("summary.txt", "w");
    #define BOTH(...) do { printf(__VA_ARGS__); fprintf(sum, __VA_ARGS__); } while (0)
    BOTH("prompt: %d tokens; reference continuation (%d tokens): %s\n", T, n_gen, gen_text);
    BOTH("timing: reference load %.1f s, prefill %.1f s (%.2f tok/s), decode %.2f tok/s | ours load %.1f s, %d positions in %.1f s (%.2f tok/s)\n",
         t_rload, t_rpre, T / t_rpre, n_gen > 1 ? (n_gen - 1) / t_rdec : 0.0, t_oload, P, t_otot, P / t_otot);
    BOTH("ours: peak footprint %.0f MB, expert cache %u slots, %llu hits / %llu misses / %llu evictions, %.1f MB read, ledger high water %.2f GB\n",
         footprint_mb(), st.cache_slots, (unsigned long long)st.cache_hits, (unsigned long long)st.cache_misses, (unsigned long long)st.cache_evictions, (double)st.cache_bytes_read / 1e6, (double)st.ledger_high_water / 1e9);
    FILE *fl = fopen_out("compare_layers.csv", "w"); fprintf(fl, "layer,worst_rel_l2,mean_rel_l2,worst_pos\n");
    int first_bad = -1;
    BOTH("\nresidual streams, relative L2 difference per layer (worst / mean over %d positions):\n", P);
    for (int l = 0; l < LAYERS; l++) {
        double worst = 0, sumr = 0; int wp = 0;
        for (int p = 0; p < P; p++) {
            const float *a = SP(o_streams, l, p), *r = SP(r_streams, l, p); double dn = 0, rn = 0;
            for (int i = 0; i < HD; i++) { double d = (double)a[i] - r[i]; dn += d * d; rn += (double)r[i] * r[i]; }
            double rel = sqrt(dn / (rn + 1e-30)); sumr += rel; if (rel > worst) { worst = rel; wp = p; }
        }
        fprintf(fl, "%d,%.6e,%.6e,%d\n", l, worst, sumr / P, wp);
        BOTH("  layer %2d  worst %.3e (pos %d)  mean %.3e%s\n", l, worst, wp, sumr / P, worst > 5e-2 ? "  <-- diverged" : "");
        if (worst > 5e-2 && first_bad < 0) first_bad = l;
    }
    fclose(fl);
    if (first_bad >= 0) BOTH("first diverging layer: %d\n", first_bad); else BOTH("no layer above 5e-2\n");
    { double worst = 0; for (int p = 0; p < P; p++) { double dn = 0, rn = 0; for (int i = 0; i < EMB; i++) { double d = (double)o_final[(size_t)p * EMB + i] - r_final[(size_t)p * EMB + i]; dn += d * d; rn += (double)r_final[(size_t)p * EMB + i] * r_final[(size_t)p * EMB + i]; } double rel = sqrt(dn / (rn + 1e-30)); if (rel > worst) worst = rel; }
      BOTH("final hidden (output norm): worst relative L2 %.3e\n", worst); }


    {   /* stage-by-stage comparison in execution order: where does the first real difference appear? */
        FILE *fs = fopen_out("stages_compare.csv", "w"); fprintf(fs, "order,layer,name,occ,n,rel_pos0,worst_rel,worst_pos,mean_rel\n");
        BOTH("\nintermediate tensors (relative L2, in execution order; only layers 0-5 and 38-39 are captured):\n");
        double first_bad_rel = 0; const char *first_name = NULL; int first_layer = -1, first_occ = 0, listed = 0;
        for (size_t oi = 0; oi < S_ours.n; oi++) {
            stage *o = &S_ours.v[oi]; stage *r = NULL;
            for (size_t j = 0; j < S_ref.n; j++) if (S_ref.v[j].layer == o->layer && S_ref.v[j].occ == o->occ && !strcmp(S_ref.v[j].name, o->name) && S_ref.v[j].n == o->n) { r = &S_ref.v[j]; break; }
            if (!r) continue;
            double worst = 0, sumr = 0, rel0 = -1; int wp = 0, cnt = 0;
            for (int p = 0; p < P; p++) if (o->have[p] && r->have[p]) {
                const float *a = o->data + (size_t)p * o->n, *b = r->data + (size_t)p * o->n; double dn = 0, rn = 0;
                for (uint32_t i = 0; i < o->n; i++) { double d = (double)a[i] - b[i]; dn += d * d; rn += (double)b[i] * b[i]; }
                double rel = sqrt(dn / (rn + 1e-30)); if (p == 0) rel0 = rel; sumr += rel; cnt++; if (rel > worst) { worst = rel; wp = p; }
            }
            if (!cnt) continue;
            fprintf(fs, "%d,%u,%s,%u,%u,%.4e,%.4e,%d,%.4e\n", o->order, o->layer, o->name, o->occ, o->n, rel0, worst, wp, sumr / cnt);
            if (!first_name && rel0 > 2e-3) { first_name = o->name; first_layer = (int)o->layer; first_occ = (int)o->occ; first_bad_rel = rel0; }
            if (listed < 400 && (o->layer <= 1 || worst > 2e-3)) { BOTH("  L%-2u %-18s occ%u n=%-6u pos0 %.2e  worst %.2e (pos %d)\n", o->layer, o->name, o->occ, o->n, rel0, worst, wp); listed++; }
        }
        fclose(fs);
        if (first_name) BOTH("FIRST STAGE ABOVE 2e-3 AT POSITION 0: layer %d %s (occurrence %d), relative L2 %.3e\n", first_layer, first_name, first_occ, first_bad_rel);
        else BOTH("no captured stage above 2e-3 at position 0\n");
    }

    int route_set_ok = 0, route_exact = 0, route_total = 0; long route_shared = 0; FILE *fr = fopen_out("compare_routes.csv", "w"); fprintf(fr, "layer,positions,same_set,same_order\n");
    for (int l = 0; l < LAYERS; l++) {
        int tot = 0, ss = 0, so = 0;
        for (int p = 0; p < P; p++) if (r_have_route[l][p] && o_have_route[l][p]) {
            tot++; int same_order = 1, same_set = 1;
            for (int i = 0; i < NU; i++) if (r_routes[l][p][i] != o_routes[l][p][i]) same_order = 0;
            for (int i = 0; i < NU && same_set; i++) { int f = 0; for (int j = 0; j < NU; j++) if (o_routes[l][p][i] == r_routes[l][p][j]) f = 1; if (!f) same_set = 0; }
            ss += same_set; so += same_order;
            for (int i = 0; i < NU; i++) for (int j = 0; j < NU; j++) if (o_routes[l][p][i] == r_routes[l][p][j]) route_shared++;
        }
        fprintf(fr, "%d,%d,%d,%d\n", l, tot, ss, so); route_total += tot; route_set_ok += ss; route_exact += so;
    }
    fclose(fr);
    BOTH("expert routes: %d of %d (layer, position) pairs choose the same 8 experts (%d in the same order); on average %.2f of 8 experts shared; reference route capture %s\n", route_set_ok, route_total, route_exact, route_total ? (double)route_shared / route_total : 0.0, route_total ? "available" : "MISSING");

    FILE *fg = fopen_out("compare_logits.csv", "w"); fprintf(fg, "pos,token_fed,top1_ours,top1_ref,match,top5_overlap,kl_ref_ours,max_abs_logit_diff\n");
    FILE *ta = fopen_out("top20_ours.csv", "w"), *tb = fopen_out("top20_ref.csv", "w"); fprintf(ta, "pos,rank,token,logit\n"); fprintf(tb, "pos,rank,token,logit\n");
    double *pa = malloc(V * sizeof *pa), *pb = malloc(V * sizeof *pb); int top1_ok = 0; double worst_kl = 0, worst_md = 0;
    BOTH("\nlogits per position (teacher forced on the reference continuation):\n");
    for (int p = 0; p < P; p++) {
        const float *a = o_logits + (size_t)p * V, *r = r_logits + (size_t)p * V; size_t ta5[20], tr5[20]; top_k(a, V, 20, ta5); top_k(r, V, 20, tr5);
        int overlap = 0; for (int i = 0; i < 5; i++) for (int j = 0; j < 5; j++) if (ta5[i] == tr5[j]) overlap++;
        double md = 0; for (uint32_t i = 0; i < V; i++) { double d = fabs((double)a[i] - r[i]); if (d > md) md = d; }
        softmax(a, V, pa); softmax(r, V, pb); double kl = 0; for (uint32_t i = 0; i < V; i++) if (pb[i] > 1e-30) kl += pb[i] * (log(pb[i]) - log(pa[i] > 1e-300 ? pa[i] : 1e-300));
        int same = ta5[0] == tr5[0]; top1_ok += same; if (kl > worst_kl) worst_kl = kl; if (md > worst_md) worst_md = md;
        fprintf(fg, "%d,%d,%zu,%zu,%d,%d,%.6e,%.6e\n", p, toks[p], ta5[0], tr5[0], same, overlap, kl, md);
        for (int i = 0; i < 20; i++) { fprintf(ta, "%d,%d,%zu,%.5f\n", p, i, ta5[i], a[ta5[i]]); fprintf(tb, "%d,%d,%zu,%.5f\n", p, i, tr5[i], r[tr5[i]]); }
        if (!same || p < 3 || p >= P - 3) BOTH("  pos %3d  top1 %s (ours %zu, ref %zu)  top5 overlap %d/5  KL %.3e  max|dlogit| %.3e\n", p, same ? "match " : "DIFFER", ta5[0], tr5[0], overlap, kl, md);
    }
    fclose(fg); fclose(ta); fclose(tb);
    BOTH("\nTOP-1 AGREEMENT: %d/%d positions; worst KL %.3e; worst max|dlogit| %.3e\n", top1_ok, P, worst_kl, worst_md);
    fclose(sum);
    lmq_session_free(s); lmq_model_close(m);
    return top1_ok == P ? 0 : 1;
}
