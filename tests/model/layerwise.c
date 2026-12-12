/* Layer-by-layer check against a recorded session: each layer is run on the
 * reference's own input streams (so earlier layers' errors do not pile up) and its
 * output is compared with the reference's output of that layer. A layer whose local
 * error is far above its neighbours' points at a real bug in that layer.
 *
 * Usage: lmq-layerwise MODEL_DIR SESSION_DIR [--compat] [--gpu] [--layers a-b]
 * SESSION_DIR is a directory written by lmq-session: it supplies streams_ref.bin,
 * routes_ref.csv and the token ids (ours_tokens.csv). Writes layerwise.csv there. */
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"

#define LAYERS 40
#define HD 8192
#define MAXPOS 200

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

static int ref_routes[LAYERS][MAXPOS][8], have_ref[LAYERS][MAXPOS];
static int our_routes[LAYERS][MAXPOS][8], have_our[LAYERS][MAXPOS];
static void route_hook(void *ctx, uint32_t layer, uint32_t pos, const uint32_t *ex, const float *w, uint32_t n) {
    (void)ctx; (void)w; if (layer < LAYERS && pos < MAXPOS && n == 8) { for (int i = 0; i < 8; i++) our_routes[layer][pos][i] = (int)ex[i]; have_our[layer][pos] = 1; }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL_DIR SESSION_DIR [--compat] [--gpu] [--layers a-b]\n", argv[0]); return 2; }
    int compat = 0, gpu = 0, l0 = 0, l1 = LAYERS - 1;
    for (int i = 3; i < argc; i++) { if (!strcmp(argv[i], "--compat")) compat = 1; else if (!strcmp(argv[i], "--gpu")) gpu = 1; else if (!strcmp(argv[i], "--layers") && i + 1 < argc) sscanf(argv[++i], "%d-%d", &l0, &l1); }
    char *paths[8]; size_t np = find_shards(argv[1], paths, 8); if (!np) { fprintf(stderr, "no shards\n"); return 2; }
    char f[1100]; snprintf(f, sizeof f, "%s/streams_ref.bin", argv[2]);
    FILE *fs = fopen(f, "rb"); if (!fs) { fprintf(stderr, "cannot open %s\n", f); return 2; }
    uint32_t hdr[4]; if (fread(hdr, 4, 4, fs) != 4 || memcmp(hdr, "LMQ1", 4) || hdr[1] != LAYERS || hdr[2] != MAXPOS || hdr[3] != HD) { fprintf(stderr, "bad streams file\n"); return 2; }
    float *ref = malloc((size_t)LAYERS * MAXPOS * HD * 4); if (fread(ref, 4, (size_t)LAYERS * MAXPOS * HD, fs) != (size_t)LAYERS * MAXPOS * HD) { fprintf(stderr, "short streams file\n"); return 2; } fclose(fs);
    snprintf(f, sizeof f, "%s/ours_tokens.csv", argv[2]); FILE *ft = fopen(f, "r"); if (!ft) { fprintf(stderr, "cannot open %s\n", f); return 2; }
    int toks[MAXPOS], P = 0; char line[256]; if (!fgets(line, sizeof line, ft)) return 2;
    while (fgets(line, sizeof line, ft) && P < MAXPOS) { int pos, tok; if (sscanf(line, "%d,%d", &pos, &tok) == 2 && pos == P) toks[P++] = tok; }
    fclose(ft);
    snprintf(f, sizeof f, "%s/routes_ref.csv", argv[2]); FILE *fr = fopen(f, "r");
    if (fr) { if (!fgets(line, sizeof line, fr)) return 2; while (fgets(line, sizeof line, fr)) { int p, l, e[8]; if (sscanf(line, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d", &p, &l, &e[0], &e[1], &e[2], &e[3], &e[4], &e[5], &e[6], &e[7]) == 10 && l < LAYERS && p < MAXPOS) { memcpy(ref_routes[l][p], e, sizeof e); have_ref[l][p] = 1; } } fclose(fr); }

    char msg[400]; lmq_model_options mo = { 0, 0, gpu != 0, compat != 0, 0, false, NULL, 0, 0 };
    lmq_model *m = lmq_model_open_ex((const char *const *)paths, np, &mo, msg, sizeof msg); if (!m) { fprintf(stderr, "open failed: %s\n", msg); return 2; }
    lmq_set_route_hook(route_hook, NULL);
    snprintf(f, sizeof f, "%s/layerwise%s.csv", argv[2], compat ? "_compat" : ""); FILE *out = fopen(f, "w");
    fprintf(out, "layer,kind,mean_rel_l2,worst_rel_l2,worst_pos,pos0_rel_l2,route_positions,route_same_set,route_mean_shared\n");
    printf("layer-by-layer on %d recorded positions, %s numerics\n  layer kind  mean rel   worst rel (pos)   pos0 rel   routes: same set / shared of 8\n", P, compat ? "llama.cpp-compatible" : "full-float");
    float *in = malloc(HD * 4); double all_mean = 0; int counted = 0;
    for (int il = l0; il <= l1; il++) {
        lmq_session *s = lmq_session_new(m); double sum = 0, worst = 0, rel0 = 0; int wp = 0;
        for (int p = 0; p < P; p++) {
            if (!lmq_layerwise_begin(m, s, (uint32_t)toks[p], in)) { fprintf(stderr, "begin failed\n"); return 1; }
            if (il > 0) memcpy(in, ref + ((size_t)(il - 1) * MAXPOS + (size_t)p) * HD, HD * 4);
            if (!lmq_layerwise_run(m, s, (uint32_t)il, in)) { fprintf(stderr, "layer %d failed at %d\n", il, p); return 1; }
            const float *want = ref + ((size_t)il * MAXPOS + (size_t)p) * HD; double dn = 0, rn = 0;
            for (int i = 0; i < HD; i++) { double d = (double)in[i] - want[i]; dn += d * d; rn += (double)want[i] * want[i]; }
            double rel = sqrt(dn / (rn + 1e-30)); if (p == 0) rel0 = rel; sum += rel; if (rel > worst) { worst = rel; wp = p; }
            lmq_layerwise_end(s);
        }
        int rt = 0, same = 0; long shared = 0;
        for (int p = 0; p < P; p++) if (have_ref[il][p] && have_our[il][p]) { rt++; int ok = 1; for (int i = 0; i < 8; i++) { int f2 = 0; for (int j = 0; j < 8; j++) if (our_routes[il][p][i] == ref_routes[il][p][j]) f2 = 1; shared += f2; if (!f2) ok = 0; } same += ok; }
        const char *kind = il % 4 == 3 ? "attn" : "gdn ";
        printf("  %5d %s  %.3e  %.3e (%2d)  %.3e   %d/%d  %.2f\n", il, kind, sum / P, worst, wp, rel0, same, rt, rt ? (double)shared / rt : 0.0);
        fprintf(out, "%d,%s,%.6e,%.6e,%d,%.6e,%d,%d,%.4f\n", il, kind, sum / P, worst, wp, rel0, rt, same, rt ? (double)shared / rt : 0.0);
        fflush(stdout); all_mean += sum / P; counted++;
        lmq_session_free(s);
    }
    fclose(out); printf("mean over layers of the mean local error: %.3e\n", all_mean / (counted ? counted : 1));
    lmq_set_route_hook(NULL, NULL); lmq_model_close(m);
    return 0;
}
