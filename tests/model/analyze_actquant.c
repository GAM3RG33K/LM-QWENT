/* Diagnostic: does the reference's difference from this engine come from ggml
 * quantizing the activation vector before each quantized matmul? Takes the
 * reference's own recorded input of layer 0's hyper-connection mix (hc_norm), pushes it
 * through the same two matmuls twice -- with float activations (this engine) and with
 * ggml's activation quantization (Q8_0 for Q8_0 weights, Q8_K for K-quants) -- and
 * compares both with the reference's recorded hc_gate and hc_inject.
 * Usage: analyze-actquant STAGES_REF.bin SHARD1.gguf libggml-base.dylib [position] */
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf.h"
#include "iquant.h"

typedef void (*to_float_t)(const void *, float *, int64_t);
typedef void (*from_float_t)(const float *, void *, int64_t);
struct traits { const char *n; int64_t bs; int64_t bsi; size_t ts; bool q; to_float_t to_float; from_float_t from_float_ref; };
typedef const struct traits *(*get_traits_t)(int);

static float *find(FILE *f, const char *name, uint32_t layer, uint32_t occ, uint32_t pos, uint32_t *n_out) {
    fseek(f, 0, SEEK_SET); char nm[48]; uint32_t h[4];
    while (fread(nm, 1, 48, f) == 48 && fread(h, 4, 4, f) == 4) {
        float *d = malloc((size_t)h[3] * 4); if (fread(d, 4, h[3], f) != h[3]) { free(d); return NULL; }
        if (!strcmp(nm, name) && h[0] == layer && h[1] == occ && h[2] == pos) { *n_out = h[3]; return d; }
        free(d);
    }
    return NULL;
}

static double rel(const float *a, const float *b, size_t n) { double dn = 0, rn = 0; for (size_t i = 0; i < n; i++) { double d = (double)a[i] - b[i]; dn += d * d; rn += (double)b[i] * b[i]; } return sqrt(dn / (rn + 1e-30)); }

static void *load(int fd, const lmq_gguf_tensor *t) { void *p = malloc(t->nbytes); uint64_t g = 0; while (p && g < t->nbytes) { ssize_t n = pread(fd, (char *)p + g, t->nbytes - g, (off_t)(t->abs_offset + g)); if (n <= 0) return NULL; g += (uint64_t)n; } return p; }

static void matvec(const lmq_gguf_tensor *t, const void *data, const float *x, float *y) {
    size_t rb = lmq_gguf_row_bytes(t->type, t->dims[0]); float *row = malloc(t->dims[0] * 4);
    for (uint64_t r = 0; r < t->dims[1]; r++) { lmq_dequant_row(t->type, (const char *)data + r * rb, rb, row, t->dims[0]); double a = 0; for (uint64_t c = 0; c < t->dims[0]; c++) a += (double)row[c] * x[c]; y[r] = (float)a; }
    free(row);
}

/* round-trip an activation vector through a ggml quantized type */
static float *requant(get_traits_t gt, int type, const float *x, size_t n) {
    if (type == 15) {   /* Q8_K: ggml's quantize_row_q8_K_ref, 256 values per block with one float scale */
        float *y = malloc(n * 4);
        for (size_t b = 0; b < n / 256; b++) {
            const float *xb = x + b * 256; float amax = 0, mx = 0;
            for (int i = 0; i < 256; i++) { float a = fabsf(xb[i]); if (a > amax) { amax = a; mx = xb[i]; } }
            if (!amax) { for (int i = 0; i < 256; i++) y[b * 256 + i] = 0; continue; }
            float iscale = -127.f / mx, d = 1.0f / iscale;
            for (int i = 0; i < 256; i++) { int q = (int)nearbyintf(iscale * xb[i]); if (q > 127) q = 127; y[b * 256 + i] = d * (float)q; }
        }
        return y;
    }
    const struct traits *tr = gt(type);
    if (!tr || !tr->from_float_ref || !tr->to_float) { fprintf(stderr, "ggml type %d has no quantize/dequantize functions here\n", type); exit(3); }
    size_t nb = n / (size_t)tr->bs; void *buf = malloc(nb * tr->ts); float *y = malloc(n * 4);
    tr->from_float_ref(x, buf, (int64_t)n); tr->to_float(buf, y, (int64_t)n); free(buf); return y;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s STAGES_REF.bin SHARD1.gguf libggml-base.dylib [pos]\n", argv[0]); return 2; }
    setvbuf(stdout, NULL, _IONBF, 0);
    uint32_t pos = argc > 4 ? (uint32_t)atoi(argv[4]) : 0;
    void *h = dlopen(argv[3], RTLD_NOW); get_traits_t gt = h ? (get_traits_t)dlsym(h, "ggml_get_type_traits") : NULL; if (!gt) { puts("no ggml"); return 2; }
    FILE *f = fopen(argv[1], "rb"); uint32_t n1, n2, n3, n4;
    float *xn = find(f, "hc_norm", 0, 0, pos, &n1), *gate_ref = find(f, "hc_gate", 0, 0, pos, &n2), *inj_ref = find(f, "hc_inject", 0, 0, pos, &n3), *mixed_ref = find(f, "hc_mixed", 0, 0, pos, &n4);
    if (!xn || !gate_ref) { puts("stage records not found"); return 2; }
    int fd = open(argv[2], O_RDONLY); const char *err; lmq_gguf *g = lmq_gguf_open_fd(fd, &err);
    const lmq_gguf_tensor *td = lmq_gguf_find(g, "blk.0.hc_attn_down_inject.weight"), *tu = lmq_gguf_find(g, "blk.0.hc_attn_up.weight");
    void *dd = load(fd, td), *du = load(fd, tu);
    printf("weights: down_inject type %u [%llu->%llu], up type %u [%llu->%llu]\n", td->type, (unsigned long long)td->dims[0], (unsigned long long)td->dims[1], tu->type, (unsigned long long)tu->dims[0], (unsigned long long)tu->dims[1]);
    int act_down = td->type == 8 ? 8 : 15, act_up = tu->type == 8 ? 8 : 15;   /* Q8_0 or Q8_K, as ggml pairs them */
    for (int quant = 0; quant < 2; quant++) {
        float *x = quant ? requant(gt, act_down, xn, 8192) : xn;
        float lo[260], gate[8192];
        matvec(td, dd, x, lo); for (int i = 0; i < 260; i++) lo[i] /= 4.0f;
        float inj[4]; memcpy(inj, lo + 256, 16);
        float l2[256]; for (int i = 0; i < 256; i++) l2[i] = lo[i] / (1.0f + expf(-lo[i]));
        float *l3 = quant ? requant(gt, act_up, l2, 256) : l2;
        matvec(tu, du, l3, gate);
        printf("%-34s hc_gate vs reference: %.3e   hc_inject vs reference: %.3e (-1: not recorded, it is a view)\n", quant ? "ggml-style quantized activations:" : "float activations (this engine):", rel(gate, gate_ref, 8192), inj_ref ? rel(inj, inj_ref, 4) : -1.0);
    }
    printf("(a difference near zero for the quantized-activation line and ~1e-2 for the float line means the gap is the reference's activation quantization, not an engine bug)\n");
    (void)mixed_ref; (void)n3; (void)n4;
    return 0;
}
