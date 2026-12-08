/* Compares our vision encoder with libmtmd on a synthetic image (no weights in repo).
 * usage: test-vision <mmproj.gguf> <text model gguf (first shard)> [w h max_tokens] */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "llama.h"
#include "mtmd.h"
#include "vision.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage\n"); return 2; }
    int W = argc > 3 ? atoi(argv[3]) : 200, H = argc > 4 ? atoi(argv[4]) : 150, MT = argc > 5 ? atoi(argv[5]) : 256;
    uint8_t *rgb = malloc((size_t)W * H * 3);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            uint8_t *p = rgb + ((size_t)y * W + x) * 3;
            p[0] = (uint8_t)(x * 255 / W);
            p[1] = (uint8_t)(y * 255 / H);
            p[2] = (uint8_t)(((x / 16 + y / 16) & 1) ? 220 : 30);
            if ((x - W / 2) * (x - W / 2) + (y - H / 2) * (y - H / 2) < 900) { p[0] = 250; p[1] = 20; p[2] = 20; }
        }
    char err[256];
    lmq_vision *v = lmq_vision_open(argv[1], err, sizeof err);
    if (!v) { fprintf(stderr, "open: %s\n", err); return 1; }
    int tw, th;
    lmq_vision_target_size(v, W, H, MT, &tw, &th);
    double t0 = now();
    lmq_vision_image ours;
    if (!lmq_vision_encode(v, rgb, W, H, MT, &ours, err, sizeof err)) { fprintf(stderr, "encode: %s\n", err); return 1; }
    printf("ours: %dx%d -> %dx%d, %d tokens (%dx%d) in %.2fs\n", W, H, tw, th, ours.n_tokens, ours.grid_w, ours.grid_h, now() - t0);

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    struct llama_model *model = llama_model_load_from_file(argv[2], mp);
    struct mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.warmup = false;
    cp.image_max_tokens = MT;
    cp.n_threads = 8;
    mtmd_context *mc = mtmd_init_from_file(argv[1], model, cp);
    if (!mc) { fprintf(stderr, "mtmd init failed\n"); return 1; }
    mtmd_bitmap *bm = mtmd_bitmap_init(W, H, rgb);
    mtmd_input_text txt = { mtmd_default_marker(), strlen(mtmd_default_marker()), false, true };
    mtmd_input_chunks *ch = mtmd_input_chunks_init();
    const mtmd_bitmap *bms[1] = { bm };
    int rc = mtmd_tokenize(mc, ch, &txt, bms, 1);
    if (rc) { fprintf(stderr, "tokenize rc=%d\n", rc); return 1; }
    const mtmd_input_chunk *ic = NULL;
    for (size_t i = 0; i < mtmd_input_chunks_size(ch); i++)
        if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(ch, i)) == MTMD_INPUT_CHUNK_TYPE_IMAGE) ic = mtmd_input_chunks_get(ch, i);
    size_t nt = mtmd_input_chunk_get_n_tokens(ic);
    t0 = now();
    if (mtmd_encode_chunk(mc, ic)) { fprintf(stderr, "ref encode failed\n"); return 1; }
    printf("ref: %zu tokens in %.2fs\n", nt, now() - t0);
    const float *ref = mtmd_get_output_embd(mc);
    int D = lmq_vision_embd_dim(v);
    if ((int)nt != ours.n_tokens) { printf("FAIL token count %zu vs %d\n", nt, ours.n_tokens); return 1; }
    double maxd = 0, sd = 0, sr = 0, dot = 0, no = 0;
    for (size_t i = 0; i < (size_t)nt * D; i++) {
        double d = fabs((double)ref[i] - ours.embd[i]);
        if (d > maxd) maxd = d;
        sd += d * d;
        sr += (double)ref[i] * ref[i];
        dot += (double)ref[i] * ours.embd[i];
        no += (double)ours.embd[i] * ours.embd[i];
    }
    printf("max abs diff %.5f  rel rms %.5f  cosine %.6f\n", maxd, sqrt(sd / sr), dot / sqrt(sr * no));
    /* resize check against the reference preprocessing is implicit in the embedding match */
    return (dot / sqrt(sr * no) > 0.999) ? 0 : 1;
}
