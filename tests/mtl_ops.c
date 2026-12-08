/* GPU kernels of the engine against the CPU reference on synthetic weights: hyper-connection mix and combine,
 * and several tokens of a gated delta-net layer (state carried between tokens on both sides). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gdn.h"
#include "linear.h"
#include "mtl.h"
#include "mtl_ops.h"
#include "qwen4_ops.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
static uint64_t rng = 0x243F6A8885A308D3ull;
static double urand(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0; }
static float *galloc(size_t n, double scale) { float *p = lmq_mtl_alloc(n * 4); for (size_t i = 0; i < n; i++) p[i] = (float)(urand() * scale); return p; }
static double normwise(const float *a, const float *b, size_t n) { double mx = 1e-12, w = 0; for (size_t i = 0; i < n; i++) if (fabs(b[i]) > mx) mx = fabs(b[i]); for (size_t i = 0; i < n; i++) { double d = fabs((double)a[i] - b[i]) / mx; if (d > w) w = d; } return w; }
static lmq_weight W(size_t rows, size_t cols, double scale) { return (lmq_weight){ 0, rows, cols, (const uint8_t *)galloc(rows * cols, scale) }; }

static void test_hc(void) {
    const uint32_t E = 256, hc = 4, L = 32; const size_t hd = (size_t)E * hc;
    for (int with_inject = 1; with_inject >= 0; with_inject--) {
        lmq_hc_mix_weights w = { E, hc, L, 1e-6f, galloc(hd, 1.0), {0}, {0}, {0} };
        for (size_t i = 0; i < hd; i++) ((float *)w.w_norm)[i] += 1.0f;
        if (with_inject) w.down_inject = W(L + hc, hd, 0.05); else w.down = W(L, hd, 0.05);
        w.up = W(hd, L, 0.5);
        float *streams = galloc(hd, 2.0), *mixed = lmq_mtl_alloc(E * 4), *inject = lmq_mtl_alloc(16 * 4), *scratch = lmq_mtl_alloc(lmq_mtl_hc_scratch_floats(&w) * 4);
        float cm[256], ci[16] = {0};
        CHECK(lmq_hc_mix(&w, streams, cm, with_inject ? ci : NULL), "cpu hc_mix failed");
        lmq_mtl_cmd *c = lmq_mtl_begin();
        CHECK(lmq_mtl_enc_hc_mix(c, &w, streams, mixed, inject, scratch), "encode hc_mix failed");
        float *blk = galloc(E, 1.0); float cs[1024]; memcpy(cs, streams, sizeof cs);
        if (with_inject) CHECK(lmq_mtl_enc_hc_combine(c, streams, blk, inject, E, hc), "encode combine failed");
        CHECK(lmq_mtl_commit(c, true), "GPU run failed");
        double em = normwise(mixed, cm, E), ei = with_inject ? normwise(inject, ci, hc) : 0, ec = 0;
        if (with_inject) { lmq_hc_combine(cs, blk, ci, E, hc); ec = normwise(streams, cs, hd); }
        printf("hc mix %s: mixed %.1e, inject %.1e, combine %.1e\n", with_inject ? "with inject" : "output head", em, ei, ec);
        CHECK(em < 1e-4 && ei < 1e-4 && ec < 1e-4, "hc mix differs");
    }
}

static void test_gdn(void) {
    const uint32_t E = 256, Hk = 4, Hv = 8, D = 128, K = 4; const uint32_t C = (2 * Hk + Hv) * D, Z = Hv * D;
    lmq_gdn g = { E, Hk, Hv, D, K, 1e-6f, W(C + Z, E, 0.3), W(2 * Hv, E, 0.5), galloc((size_t)C * K, 0.5), galloc(Hv, 0.5), galloc(Hv, 0.5), galloc(D, 0.5), W(E, Z, 0.2) };
    for (uint32_t i = 0; i < Hv; i++) ((float *)g.a)[i] = -fabsf(((float *)g.a)[i]) - 0.1f;          /* a = -exp(A_log) < 0 */
    for (uint32_t i = 0; i < D; i++) ((float *)g.norm)[i] += 1.0f;
    const size_t sf = lmq_gdn_state_floats(&g);
    float *sc = calloc(sf, 4), *sg = lmq_mtl_alloc(sf * 4), *scratch = lmq_mtl_alloc(lmq_mtl_gdn_scratch_floats(&g) * 4);
    float *x = lmq_mtl_alloc(E * 4), *out = lmq_mtl_alloc(E * 4), oc[256]; double worst = 0, worst_state = 0;
    lmq_set_exact_dot(true); lmq_set_qdot(false);
    for (int t = 0; t < 8; t++) {
        for (uint32_t i = 0; i < E; i++) x[i] = (float)(urand() * 1.5);
        CHECK(lmq_gdn_forward(&g, sc, x, oc), "cpu gdn failed");
        lmq_mtl_cmd *c = lmq_mtl_begin();
        CHECK(lmq_mtl_enc_gdn(c, &g, sg, x, out, scratch), "encode gdn failed");
        CHECK(lmq_mtl_commit(c, true), "GPU run failed");
        double e = normwise(out, oc, E); if (e > worst) worst = e;
        double es = normwise(sg, sc, sf); if (es > worst_state) worst_state = es;
    }
    printf("gdn layer, 8 tokens with carried state: output worst %.1e, state worst %.1e\n", worst, worst_state);
    CHECK(worst < 2e-3 && worst_state < 2e-3, "gdn differs");
}

int main(void) {
    if (!lmq_mtl_available()) { printf("no Metal\n"); return 1; }
    lmq_set_exact_dot(true); lmq_set_qdot(false);
    test_hc(); test_gdn();
    printf(fails ? "FAILED\n" : "passed\n");
    return fails != 0;
}
