/* Diagnostic: reproduce layer 0's shared expert from a recorded input under
 * different hypotheses and compare with the reference's recorded ffn_shexp.
 * Usage: analyze-ffn STAGES_OURS.bin STAGES_REF.bin SHARD1.gguf [pos] */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf.h"
#include "iquant.h"
#include "linear.h"

static float *find(const char *file, const char *name, uint32_t layer, uint32_t occ, uint32_t pos, uint32_t *n_out) {
    FILE *f = fopen(file, "rb"); char nm[48]; uint32_t h[4];
    while (f && fread(nm, 1, 48, f) == 48 && fread(h, 4, 4, f) == 4) {
        float *d = malloc((size_t)h[3] * 4); if (fread(d, 4, h[3], f) != h[3]) { free(d); break; }
        if (!strcmp(nm, name) && h[0] == layer && h[1] == occ && h[2] == pos) { *n_out = h[3]; fclose(f); return d; }
        free(d);
    }
    if (f) fclose(f); return NULL;
}
static double rel(const float *a, const float *b, size_t n) { double dn = 0, rn = 0; for (size_t i = 0; i < n; i++) { double d = (double)a[i] - b[i]; dn += d * d; rn += (double)b[i] * b[i]; } return sqrt(dn / (rn + 1e-30)); }
static void *load(int fd, const lmq_gguf_tensor *t) { void *p = malloc(t->nbytes); uint64_t g = 0; while (p && g < t->nbytes) { ssize_t n = pread(fd, (char *)p + g, t->nbytes - g, (off_t)(t->abs_offset + g)); if (n <= 0) return NULL; g += (uint64_t)n; } return p; }
static float silu(float x) { return x / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    uint32_t pos = argc > 4 ? (uint32_t)atoi(argv[4]) : 0, n1, n2, n3;
    float *x = find(argv[1], "ffn_in", 0, 0, pos, &n1), *sh_ref = find(argv[2], "ffn_shexp", 0, 0, pos, &n2), *sh_ours = find(argv[1], "ffn_shexp", 0, 0, pos, &n3);
    if (!x || !sh_ref) { puts("records missing"); return 2; }
    int fd = open(argv[3], O_RDONLY); const char *err; lmq_gguf *g = lmq_gguf_open_fd(fd, &err);
    const lmq_gguf_tensor *tg = lmq_gguf_find(g, "blk.0.ffn_gate_shexp.weight"), *tu = lmq_gguf_find(g, "blk.0.ffn_up_shexp.weight"), *td = lmq_gguf_find(g, "blk.0.ffn_down_shexp.weight");
    void *dg = load(fd, tg), *du = load(fd, tu), *dd = load(fd, td);
    lmq_weight wg = { tg->type, tg->dims[1], tg->dims[0], dg }, wu = { tu->type, tu->dims[1], tu->dims[0], du }, wd = { td->type, td->dims[1], td->dims[0], dd };
    printf("shared expert types: gate %u up %u down %u; engine's own recorded ffn_shexp vs reference: %.3e\n", tg->type, tu->type, td->type, sh_ours ? rel(sh_ours, sh_ref, 2048) : -1.0);
    const char *names[] = { "float activations", "ggml-style activations", "ggml-style, gate and up swapped", "ggml-style, silu on up (instead of gate)" };
    for (int h = 0; h < 4; h++) {
        lmq_set_ggml_compat(h >= 1);
        float a[512], b[512], y[2048];
        lmq_matvec(h == 2 ? &wu : &wg, x, a); lmq_matvec(h == 2 ? &wg : &wu, x, b);
        float m[512]; for (int i = 0; i < 512; i++) m[i] = h == 3 ? silu(b[i]) * a[i] : silu(a[i]) * b[i];
        lmq_matvec(&wd, m, y);
        printf("%-44s shexp vs reference: %.3e\n", names[h], rel(y, sh_ref, 2048));
    }
    (void)n2; (void)n3; return 0;
}
