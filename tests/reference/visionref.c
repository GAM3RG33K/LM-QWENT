/* Image prompt through llama.cpp + libmtmd and through this engine, final logits compared. The chunk list
 * (text token ids, image token count) comes from mtmd, so the layout and the positions of the reference are
 * what the engine must reproduce; image embeddings come from this engine's own encoder.
 *   lmq-visionref MODEL_DIR MMPROJ IMAGE [IMAGE_TOKENS] [TEXT_AFTER] */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linear.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "model.h"
#include "vision.h"

static size_t find_shards(const char *dir, char **out, size_t max) {
    char sub[1024]; snprintf(sub, sizeof sub, "%s/UD-IQ1_S", dir);
    DIR *d = opendir(sub); if (!d) { d = opendir(dir); snprintf(sub, sizeof sub, "%s", dir); } if (!d) return 0;
    size_t n = 0; struct dirent *e;
    while ((e = readdir(d)) && n < max) { size_t l = strlen(e->d_name); if (l > 5 && !strcmp(e->d_name + l - 5, ".gguf")) { char p[2048]; snprintf(p, sizeof p, "%s/%s", sub, e->d_name); out[n++] = strdup(p); } }
    closedir(d);
    for (size_t i = 0; i < n; i++) for (size_t j = i + 1; j < n; j++) if (strcmp(out[i], out[j]) > 0) { char *t = out[i]; out[i] = out[j]; out[j] = t; }
    return n;
}

typedef struct { bool image; int32_t *tok; size_t n; int nx, ny; } chunk;

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: lmq-visionref MODEL_DIR MMPROJ IMAGE [IMAGE_TOKENS] [TEXT_AFTER]\n"); return 2; }
    const int IT = argc > 4 ? atoi(argv[4]) : 64;
    const char *after = argc > 5 ? argv[5] : "What is this?";
    char *paths[8]; size_t np = find_shards(argv[1], paths, 8); if (!np) { fprintf(stderr, "no shards\n"); return 1; }
    FILE *f = fopen(argv[3], "rb"); if (!f) return 1; fseek(f, 0, SEEK_END); long fl = ftell(f); fseek(f, 0, SEEK_SET); void *buf = malloc((size_t)fl); if (fread(buf, 1, (size_t)fl, f) != (size_t)fl) return 1; fclose(f);
    int iw, ih; uint8_t *rgb = lmq_image_decode(buf, (size_t)fl, &iw, &ih); if (!rgb) { fprintf(stderr, "decode failed\n"); return 1; }
    char text[1024]; snprintf(text, sizeof text, "%s\n%s", mtmd_default_marker(), after);

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    struct llama_model *rm = llama_model_load_from_file(paths[0], mp); if (!rm) { fprintf(stderr, "reference load failed\n"); return 1; }
    struct llama_context_params cp = llama_context_default_params(); cp.n_ctx = 1024; cp.n_batch = 256; cp.n_ubatch = 256;
    struct llama_context *rc = llama_init_from_model(rm, cp); if (!rc) return 1;
    struct mtmd_context_params mcp = mtmd_context_params_default(); mcp.use_gpu = false; mcp.warmup = false; mcp.image_max_tokens = IT; mcp.n_threads = 8;
    mtmd_context *mc = mtmd_init_from_file(argv[2], rm, mcp); if (!mc) { fprintf(stderr, "mtmd init failed\n"); return 1; }
    mtmd_bitmap *bm = mtmd_bitmap_init((uint32_t)iw, (uint32_t)ih, rgb);
    mtmd_input_text it = { text, strlen(text), false, true };
    mtmd_input_chunks *ch = mtmd_input_chunks_init(); const mtmd_bitmap *bms[1] = { bm };
    if (mtmd_tokenize(mc, ch, &it, bms, 1)) { fprintf(stderr, "tokenize failed\n"); return 1; }
    size_t nc = mtmd_input_chunks_size(ch); chunk *cs = calloc(nc, sizeof *cs);
    for (size_t i = 0; i < nc; i++) {
        const mtmd_input_chunk *c = mtmd_input_chunks_get(ch, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            cs[i].image = true; cs[i].n = mtmd_input_chunk_get_n_tokens(c);
            const mtmd_image_tokens *t = mtmd_input_chunk_get_tokens_image(c);
            cs[i].nx = (int)(mtmd_image_tokens_get_decoder_pos(t, 0, 1).x - mtmd_image_tokens_get_decoder_pos(t, 0, 0).x ? 0 : 0);
            (void)t;
        } else { size_t n; const llama_token *t = mtmd_input_chunk_get_tokens_text(c, &n); cs[i].n = n; cs[i].tok = malloc(n * 4); for (size_t j = 0; j < n; j++) cs[i].tok[j] = t[j]; }
    }
    llama_pos npast = 0; double t0 = 0; (void)t0;
    if (mtmd_helper_eval_chunks(mc, rc, ch, 0, 0, 256, true, &npast)) { fprintf(stderr, "reference eval failed\n"); return 1; }
    const uint32_t V = (uint32_t)llama_vocab_n_tokens(llama_model_get_vocab(rm));
    float *ref = malloc((size_t)V * 4); memcpy(ref, llama_get_logits_ith(rc, -1), (size_t)V * 4);
    printf("reference: %zu chunks, final n_past %d\n", nc, (int)npast);
    for (size_t i = 0; i < nc; i++) printf("  chunk %zu: %s %zu tokens\n", i, cs[i].image ? "image" : "text", cs[i].n);
    mtmd_input_chunks_free(ch); mtmd_bitmap_free(bm); mtmd_free(mc); llama_free(rc); llama_model_free(rm);

    /* ours */
    lmq_set_ggml_compat(true); lmq_set_qdot(true);
    char msg[512]; lmq_model_options mo = { 0, 0, false, false, 1024, false, NULL, 0, 0 };
    lmq_model *m = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg); if (!m) { fprintf(stderr, "open: %s\n", msg); return 1; }
    lmq_vision *vis = lmq_vision_open(argv[2], msg, sizeof msg); if (!vis) { fprintf(stderr, "vision: %s\n", msg); return 1; }
    lmq_vision_image img; if (!lmq_vision_encode(vis, rgb, iw, ih, IT, &img, msg, sizeof msg)) { fprintf(stderr, "encode: %s\n", msg); return 1; }
    lmq_session *s = lmq_session_new(m); const uint32_t full = lmq_model_layers(m), D = lmq_model_embd(m);
    float *our = malloc((size_t)V * 4);
    for (size_t i = 0; i < nc; i++) {
        if (cs[i].image) {
            if ((size_t)img.n_tokens != cs[i].n) { printf("FAIL image tokens: reference %zu, ours %d\n", cs[i].n, img.n_tokens); return 1; }
            const uint32_t base = lmq_session_next_position(s);
            for (int k = 0; k < img.n_tokens; k += LMQ_PREFILL_BLOCK) { const int B = img.n_tokens - k < LMQ_PREFILL_BLOCK ? img.n_tokens - k : LMQ_PREFILL_BLOCK; lmq_prefill_item items[LMQ_PREFILL_BLOCK];
                for (int b = 0; b < B; b++) { const int r = (k + b) / img.grid_w, c = (k + b) % img.grid_w; items[b] = (lmq_prefill_item){ 0, img.embd + (size_t)(k + b) * D, true, { base, base + (uint32_t)r, base + (uint32_t)c } }; }
                if (!lmq_prefill(m, s, items, (size_t)B)) { fprintf(stderr, "image prefill failed\n"); return 1; } }
            lmq_session_skip_positions(s, (uint32_t)(img.grid_w > img.grid_h ? img.grid_w : img.grid_h));
        } else {
            const size_t last = i + 1 == nc ? cs[i].n - 1 : cs[i].n;
            for (size_t k = 0; k < last; k += LMQ_PREFILL_BLOCK) { const size_t B = last - k < LMQ_PREFILL_BLOCK ? last - k : LMQ_PREFILL_BLOCK; lmq_prefill_item items[LMQ_PREFILL_BLOCK]; for (size_t b = 0; b < B; b++) items[b] = (lmq_prefill_item){ (uint32_t)cs[i].tok[k + b], NULL, false, { 0, 0, 0 } };
                if (!lmq_prefill(m, s, items, B)) { fprintf(stderr, "text prefill failed\n"); return 1; } }
            if (i + 1 == nc && !lmq_forward(m, s, (uint32_t)cs[i].tok[cs[i].n - 1], full, our)) { fprintf(stderr, "forward failed\n"); return 1; }
        }
    }
    size_t ta = 0, tb = 0; for (size_t i = 1; i < V; i++) { if (ref[i] > ref[ta]) ta = i; if (our[i] > our[tb]) tb = i; }
    double za = 0, zb = 0; for (size_t i = 0; i < V; i++) { za += exp(ref[i] - ref[ta]); zb += exp(our[i] - our[tb]); }
    double kl = 0, md = 0; for (size_t i = 0; i < V; i++) { double pa = exp(ref[i] - ref[ta]) / za; if (pa > 1e-12) kl += pa * ((ref[i] - ref[ta] - log(za)) - (our[i] - our[tb] - log(zb))); if (ref[i] > ref[ta] - 8) { double d = fabs((double)ref[i] - our[i]); if (d > md) md = d; } }
    printf("final logits: top-1 reference %zu, ours %zu (%s), KL %.4f, max |dlogit| over reference top range %.3f\n", ta, tb, ta == tb ? "agree" : "DIFFER", kl, md);
    printf("%s\n", ta == tb && kl < 0.5 ? "PASS" : "FAIL");
    return ta == tb && kl < 0.5 ? 0 : 1;
}
