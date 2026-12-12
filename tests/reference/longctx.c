/* Long-context check: llama.cpp and this engine on the same N token ids (text file tokenized and repeated),
 * logits compared at chosen positions, including positions beyond 2048 where the sparse indexer engages.
 *   lmq-longctx MODEL_DIR TEXT_FILE N [--exact] [--kv-dir DIR --kv-resident PAGES] [--skip-ref LOGITS_FILE | --save-ref LOGITS_FILE]
 * Reference logits can be saved and reused so the reference runs once. Exit 0 when top-1 agrees at most chosen
 * positions and mean KL is below 0.5 (the chaotic-amplification level seen in the short runs). */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <mach/mach.h>

#include "linear.h"
#include "llama.h"
#include "model.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static double footprint(void) { task_vm_info_data_t i; mach_msg_type_number_t c = TASK_VM_INFO_COUNT; task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&i, &c); return (double)i.phys_footprint / 1e6; }

static size_t find_shards(const char *dir, char **out, size_t max) {
    char sub[1024]; snprintf(sub, sizeof sub, "%s/UD-IQ1_S", dir);
    DIR *d = opendir(sub); if (!d) { d = opendir(dir); snprintf(sub, sizeof sub, "%s", dir); } if (!d) return 0;
    size_t n = 0; struct dirent *e;
    while ((e = readdir(d)) && n < max) { size_t l = strlen(e->d_name); if (l > 5 && !strcmp(e->d_name + l - 5, ".gguf")) { char p[2048]; snprintf(p, sizeof p, "%s/%s", sub, e->d_name); out[n++] = strdup(p); } }
    closedir(d);
    for (size_t i = 0; i < n; i++) for (size_t j = i + 1; j < n; j++) if (strcmp(out[i], out[j]) > 0) { char *t = out[i]; out[i] = out[j]; out[j] = t; }
    return n;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: lmq-longctx MODEL_DIR TEXT_FILE N [--exact] [--kv-dir DIR --kv-resident P] [--skip-ref F|--save-ref F]\n"); return 2; }
    const char *dir = argv[1], *textf = argv[2]; const int N = atoi(argv[3]);
    bool exact = false, use_gpu = false; const char *kvdir = NULL, *skip_ref = NULL, *save_ref = NULL; uint32_t kvres = 0;
    for (int i = 4; i < argc; i++) {
        if (!strcmp(argv[i], "--exact")) exact = true;
        else if (!strcmp(argv[i], "--gpu")) use_gpu = true;
        else if (!strcmp(argv[i], "--kv-dir") && i + 1 < argc) kvdir = argv[++i];
        else if (!strcmp(argv[i], "--kv-resident") && i + 1 < argc) kvres = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--skip-ref") && i + 1 < argc) skip_ref = argv[++i];
        else if (!strcmp(argv[i], "--save-ref") && i + 1 < argc) save_ref = argv[++i];
    }
    char *paths[8]; size_t np = find_shards(dir, paths, 8); if (!np) { fprintf(stderr, "no shards\n"); return 1; }
    char msg[512];
    lmq_model_options mo = { 0, 0, use_gpu, false, (uint32_t)N + 8, false, kvdir, kvres, 0 };
    lmq_model *m = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg);
    if (!m) { fprintf(stderr, "open: %s\n", msg); return 1; }
    const uint32_t V = lmq_model_vocab(m);
    /* token ids: the text, repeated until N tokens */
    FILE *f = fopen(textf, "rb"); if (!f) { fprintf(stderr, "cannot read %s\n", textf); return 1; }
    fseek(f, 0, SEEK_END); long fl = ftell(f); fseek(f, 0, SEEK_SET); char *txt = malloc((size_t)fl + 1); if (fread(txt, 1, (size_t)fl, f) != (size_t)fl) return 1; txt[fl] = 0; fclose(f);
    int32_t *ids = malloc((size_t)N * 4); int cnt = 0; int32_t *tmp = malloc((size_t)(fl + 16) * 4);
    int64_t k = lmq_tokenizer_encode_plain(lmq_model_tokenizer(m), txt, (size_t)fl, tmp, (size_t)fl + 16);
    if (k <= 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    while (cnt < N) for (int64_t i = 0; i < k && cnt < N; i++) ids[cnt++] = tmp[i];
    printf("%d tokens from %s (%lld unique-pass tokens)\n", N, textf, (long long)k);
    int cand[] = { 64, 1024, 2040, 2047, 2048, 2049, 2052, 2100, 2200, N - 1 }; int pos[16], np_ = 0;
    for (size_t i = 0; i < sizeof cand / sizeof *cand; i++) if (cand[i] >= 0 && cand[i] < N) { int dup = 0; for (int j = 0; j < np_; j++) if (pos[j] == cand[i]) dup = 1; if (!dup) pos[np_++] = cand[i]; }
    for (int i = 0; i < np_; i++) for (int j = i + 1; j < np_; j++) if (pos[j] < pos[i]) { int t = pos[i]; pos[i] = pos[j]; pos[j] = t; }
    float *ref = malloc((size_t)np_ * V * 4), *our = malloc((size_t)np_ * V * 4);
    lmq_model_close(m);

    if (skip_ref) {
        FILE *rf = fopen(skip_ref, "rb"); if (!rf || fread(ref, 4, (size_t)np_ * V, rf) != (size_t)np_ * V) { fprintf(stderr, "cannot read saved reference logits\n"); return 1; } fclose(rf);
        printf("reference logits loaded from %s\n", skip_ref);
    } else {
        printf("reference: loading...\n"); fflush(stdout);
        llama_backend_init();
        struct llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
        struct llama_model *rm = llama_model_load_from_file(paths[0], mp); if (!rm) { fprintf(stderr, "reference load failed\n"); return 1; }
        struct llama_context_params cp = llama_context_default_params(); cp.n_ctx = (uint32_t)N + 8; cp.n_batch = 512; cp.n_ubatch = 512;
        struct llama_context *rc = llama_init_from_model(rm, cp); if (!rc) { fprintf(stderr, "reference context failed\n"); return 1; }
        double t0 = now();
        for (int s = 0; s < N; s += 512) {
            const int n = N - s < 512 ? N - s : 512;
            struct llama_batch b = llama_batch_init(n, 0, 1);
            int idx_of[16]; for (int j = 0; j < 16; j++) idx_of[j] = -1;
            for (int i = 0; i < n; i++) { b.token[i] = ids[s + i]; b.pos[i] = s + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 0;
                for (int j = 0; j < np_; j++) if (pos[j] == s + i) { b.logits[i] = 1; idx_of[j] = i; } }
            b.n_tokens = n;
            if (llama_decode(rc, b) != 0) { fprintf(stderr, "reference decode failed at %d\n", s); return 1; }
            for (int j = 0; j < np_; j++) if (idx_of[j] >= 0) memcpy(ref + (size_t)j * V, llama_get_logits_ith(rc, idx_of[j]), (size_t)V * 4);
            llama_batch_free(b);
            printf("reference: %d/%d tokens, %.0f s\n", s + n, N, now() - t0); fflush(stdout);
        }
        llama_free(rc); llama_model_free(rm);
        if (save_ref) { FILE *wf = fopen(save_ref, "wb"); fwrite(ref, 4, (size_t)np_ * V, wf); fclose(wf); }
    }

    lmq_set_ggml_compat(true); lmq_set_exact_dot(exact); lmq_set_qdot(!exact);
    m = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg);
    if (!m) { fprintf(stderr, "open: %s\n", msg); return 1; }
    lmq_session *s = lmq_session_new(m); const uint32_t full = lmq_model_layers(m);
    double t0 = now(); int done = 0, ci = 0; double peak = 0;
    while (done < N) {
        const int target = ci < np_ ? pos[ci] : N;
        const int run = target - done;                       /* tokens before the next logits position, via batched prefill */
        for (int i = 0; i < run;) { const int B = run - i < LMQ_PREFILL_BLOCK ? run - i : LMQ_PREFILL_BLOCK; lmq_prefill_item it[LMQ_PREFILL_BLOCK]; for (int b = 0; b < B; b++) it[b] = (lmq_prefill_item){ (uint32_t)ids[done + i + b], NULL, false, { 0, 0, 0 } };
            if (!lmq_prefill(m, s, it, (size_t)B)) { fprintf(stderr, "prefill failed at %d\n", done + i); return 1; } i += B;
            double fp = footprint(); if (fp > peak) peak = fp;
            if (((done + i) & 127) < 64) { fprintf(stderr, "\rours: %d/%d  %.0f s  %.1f tok/s  footprint %.0f MB", done + i, N, now() - t0, (double)(done + i) / (now() - t0), fp); } }
        done = target;
        if (ci < np_) { if (!lmq_forward(m, s, (uint32_t)ids[done], full, our + (size_t)ci * V)) { fprintf(stderr, "forward failed at %d\n", done); return 1; } done++; ci++; }
    }
    fprintf(stderr, "\n");
    printf("ours: %d tokens in %.0f s, peak footprint %.0f MB (%s%s%s)\n", N, now() - t0, peak, exact ? "exact-dot" : "integer dots", kvdir ? ", KV paged to SSD" : "", use_gpu ? ", GPU decode path below 2048 positions" : "");

    int agree = 0; double klsum = 0;
    printf("pos  top1(ref) top1(ours) agree  KL(ref||ours)  max|dlogit| top20  top5 overlap\n");
    for (int j = 0; j < np_; j++) {
        const float *a = ref + (size_t)j * V, *b = our + (size_t)j * V;
        size_t ta = 0, tb = 0; for (size_t i = 1; i < V; i++) { if (a[i] > a[ta]) ta = i; if (b[i] > b[tb]) tb = i; }
        double za = 0, zb = 0; for (size_t i = 0; i < V; i++) { za += exp(a[i] - a[ta]); zb += exp(b[i] - b[tb]); }
        double kl = 0; for (size_t i = 0; i < V; i++) { double pa = exp(a[i] - a[ta]) / za; if (pa > 1e-12) kl += pa * ((a[i] - a[ta] - log(za)) - (b[i] - b[tb] - log(zb))); }
        double md = 0; for (size_t i = 0; i < V; i++) if (a[i] > a[ta] - 8) { double d = fabs((double)a[i] - b[i]); if (d > md) md = d; }
        size_t top5a[5] = {0}, top5b[5] = {0}; for (int r = 0; r < 5; r++) { size_t ba = 0, bb = 0; float va = -1e30f, vb = -1e30f; for (size_t i = 0; i < V; i++) { int ua = 0, ub = 0; for (int q = 0; q < r; q++) { if (top5a[q] == i) ua = 1; if (top5b[q] == i) ub = 1; } if (!ua && a[i] > va) { va = a[i]; ba = i; } if (!ub && b[i] > vb) { vb = b[i]; bb = i; } } top5a[r] = ba; top5b[r] = bb; }
        int ov = 0; for (int p = 0; p < 5; p++) for (int q = 0; q < 5; q++) if (top5a[p] == top5b[q]) ov++;
        printf("%4d  %8zu  %9zu  %s  %12.4f  %12.3f  %d/5\n", pos[j], ta, tb, ta == tb ? "yes" : "NO ", kl, md, ov);
        agree += ta == tb; klsum += kl;
    }
    printf("top-1 agreement %d/%d, mean KL %.4f\n", agree, np_, klsum / np_);
    lmq_session_free(s); lmq_model_close(m);
    return agree * 4 >= np_ * 3 && klsum / np_ < 0.5 ? 0 : 1;
}
