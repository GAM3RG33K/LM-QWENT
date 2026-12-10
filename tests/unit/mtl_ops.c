/* GPU kernels of the engine against the CPU reference on synthetic weights: hyper-connection mix and combine,
 * and several tokens of a gated delta-net layer (state carried between tokens on both sides). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gdn.h"
#include "moe.h"
#include "routing.h"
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

static void test_attn(void) {
    const uint32_t E = 64, H = 4, KH = 2, D = 64, RD = 16, KP = 4, TOP = 16, IH = 2, ID = 32, T = 40, CAP = 64;
    for (int variant = 0; variant < 8; variant++) {
        const bool half = variant & 1, grid = variant & 2, q8 = variant & 4;
        lmq_attn a = { E, H, KH, D, RD, 10000.0f, 1e-6f, W((size_t)H * D * 2, E, 0.4), W((size_t)KH * D, E, 0.4), W((size_t)KH * D, E, 0.4), W(E, (size_t)H * D, 0.3), galloc(D, 0.5), galloc(D, 0.5),
                       KP, TOP, IH, ID, W((size_t)IH * ID, E, 0.5), W(ID, E, 0.5), galloc(ID, 0.5), galloc(ID, 0.5), half, { 2, 1, 1 } };
        for (uint32_t i = 0; i < D; i++) { ((float *)a.q_norm)[i] += 1.0f; ((float *)a.k_norm)[i] += 1.0f; }
        for (uint32_t i = 0; i < ID; i++) ((float *)a.idx_q_norm)[i] += 1.0f, ((float *)a.idx_k_norm)[i] += 1.0f;
        lmq_attn_cache cc, cg, cf; lmq_attn_cache_opts go = { 16, 0, NULL, true };
        lmq_attn_set_kv_q8(false); if (!lmq_attn_cache_init(&a, &cf, CAP)) { printf("cache init failed\n"); fails++; return; }
        lmq_attn_set_kv_q8(q8);
        if (!lmq_attn_cache_init(&a, &cc, CAP) || !lmq_attn_cache_init_ex(&a, &cg, CAP, &go)) { printf("cache init failed\n"); fails++; return; }
        float *x = lmq_mtl_alloc(E * 4), *out = lmq_mtl_alloc(E * 4), *scratch = lmq_mtl_alloc(lmq_mtl_attn_scratch_floats(&a) * 4), oc[64], of[64]; double worst = 0, wpool = 0, wq = 0;
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t i = 0; i < E; i++) x[i] = (float)(urand() * 1.2);
            const uint32_t rp[3] = { t, grid && t >= 20 ? t + (t % 4) : t, grid && t >= 20 ? t + (t % 3) : t };   /* a few image-like positions */
            CHECK(lmq_attn_forward_pos(&a, &cc, t, rp, x, oc), "cpu attention failed");
            if (q8) { CHECK(lmq_attn_forward_pos(&a, &cf, t, rp, x, of), "cpu float attention failed"); double eq = normwise(oc, of, E); if (eq > wq) wq = eq; }
            lmq_mtl_cmd *c = lmq_mtl_begin(); CHECK(lmq_mtl_enc_attn(c, &a, &cg, t, rp, x, out, scratch), "encode attention failed"); CHECK(lmq_mtl_commit(c, true), "GPU run failed");
            double e = normwise(out, oc, E); if (e > worst) worst = e;
        }
        wpool = normwise(cg.pooled, cc.pooled, (size_t)(T / KP) * ID);
        printf("attention variant %d (%s KV, %s positions): 40 tokens, GPU vs CPU output worst %.1e, pooled indexer keys %.1e%s", variant, q8 ? "int8" : half ? "half" : "float", grid ? "grid" : "plain", worst, wpool, q8 ? "" : "\n");
        if (q8) printf("; int8 cache vs float cache (CPU) %.1e\n", wq);
        CHECK(worst < (q8 || half ? 5e-3 : 5e-4) && wpool < (half || q8 ? 5e-3 : 5e-4), "attention differs");
        if (q8) CHECK(wq < 3e-2, "int8 KV too far from float");
        lmq_attn_cache_free(&cc); lmq_attn_cache_free(&cg); lmq_attn_cache_free(&cf);
        lmq_attn_set_kv_q8(false);
    }
}

static void test_moe(void) {
    const uint32_t E = 128, NE = 24, U = 4, FF = 64, SFF = 48, HC = 4, SLOTS = 40; const size_t slot_floats = (size_t)FF * E;     /* gate/up/down slices all hold FF*E floats */
    float *router = galloc((size_t)NE * E, 1.0), *sgi = galloc(E, 1.0);
    float *experts[3]; for (int k = 0; k < 3; k++) experts[k] = galloc((size_t)NE * slot_floats, 0.4);
    lmq_weight shg = W(SFF, E, 0.4), shu = W(SFF, E, 0.4), shd = W(E, SFF, 0.4);
    float *slab = lmq_mtl_alloc((size_t)SLOTS * slot_floats * 4);
    /* CPU side fetch: straight from the stacks */
    typedef struct { float *e[3]; } cpuctx; cpuctx cx = { { experts[0], experts[1], experts[2] } };
    lmq_moe m = { E, NE, U, FF, SFF, { 0, NE, E, (const uint8_t *)router }, { 0, 1, E, (const uint8_t *)sgi }, shg, shu, shd, NULL, NULL, NULL, NULL, NULL, NULL };
    /* CPU fetch callback */
    extern bool lmq_test_fetch(void *ctx, int which, uint32_t e, lmq_weight *o);
    m.fetch = lmq_test_fetch; m.fetch_ctx = &cx;
    float *x = lmq_mtl_alloc(E * 4), *logits = lmq_mtl_alloc(NE * 4), *streams = galloc((size_t)E * HC, 1.5), *inject = galloc(HC, 1.0), *wts = lmq_mtl_alloc(U * 4); int32_t *ids = lmq_mtl_alloc(3 * U * 4);
    float *scratch = lmq_mtl_alloc(lmq_mtl_moe_scratch_floats(&m) * 4); float cs[512];
    double worst = 0;
    for (int tok = 0; tok < 6; tok++) {
        for (uint32_t i = 0; i < E; i++) x[i] = (float)(urand() * 1.2);
        float cout[128]; uint32_t sel[8]; float swt[8];
        CHECK(lmq_moe_forward(&m, x, cout, sel, swt), "cpu moe failed");
        memcpy(cs, streams, sizeof cs); lmq_hc_combine(cs, cout, inject, E, HC);
        lmq_mtl_cmd *c = lmq_mtl_begin(); CHECK(lmq_mtl_enc_moe_router(c, &m, x, logits), "router encode"); CHECK(lmq_mtl_commit(c, true), "router run");
        size_t rid[8]; float rw[8]; CHECK(lmq_qwen4_route(logits, NE, U, 1.0f, rid, rw), "route");
        for (uint32_t i = 0; i < U; i++) CHECK(rid[i] == sel[i], "router picked a different expert (%zu vs %u)", rid[i], sel[i]);
        for (uint32_t i = 0; i < U; i++) for (int k = 0; k < 3; k++) {       /* load expert slices into slots (shuffled) */
            const uint32_t slot = (uint32_t)((i * 3 + k) * 7 + tok) % SLOTS; ids[k * U + i] = (int32_t)slot;
            memcpy(slab + (size_t)slot * slot_floats, experts[k] + (size_t)rid[i] * slot_floats, slot_floats * 4); }
        for (uint32_t i = 0; i < U; i++) wts[i] = rw[i];
        /* slots must be distinct per call */
        lmq_mtl_moe_slab sl = { 0, 0, 0, slab, slot_floats * 4 };
        c = lmq_mtl_begin(); CHECK(lmq_mtl_enc_moe_experts(c, &m, &sl, ids, wts, x, streams, inject, HC, scratch), "experts encode"); CHECK(lmq_mtl_commit(c, true), "experts run");
        double e = normwise(streams, cs, (size_t)E * HC); if (e > worst) worst = e;
        memcpy(streams, cs, sizeof cs);                                      /* continue from the CPU streams so errors do not compound */
    }
    printf("moe layer: 6 tokens, 4 of 24 experts + shared expert, streams after combine worst %.1e\n", worst);
    CHECK(worst < 1e-4, "moe differs");
}

static bool test_fetch_impl(void *ctx, int which, uint32_t e, lmq_weight *o) {
    float **ex = ((float **)ctx); const size_t slot = (size_t)64 * 128;
    *o = which == LMQ_EXPERT_DOWN ? (lmq_weight){ 0, 128, 64, (const uint8_t *)(ex[which] + (size_t)e * slot) } : (lmq_weight){ 0, 64, 128, (const uint8_t *)(ex[which] + (size_t)e * slot) };
    return true;
}
bool lmq_test_fetch(void *ctx, int which, uint32_t e, lmq_weight *o) { return test_fetch_impl(ctx, which, e, o); }

/* ---- token-batched ops against the CPU path run token by token ---- */
static void test_batch(void) {
    const uint32_t N = 40;
    /* hyper-connection */
    {
        const uint32_t E = 256, hc = 4, L = 32; const size_t hd = (size_t)E * hc;
        lmq_hc_mix_weights w = { E, hc, L, 1e-6f, galloc(hd, 1.0), W(L + hc, hd, 0.05), {0}, W(hd, L, 0.5) };
        for (size_t i = 0; i < hd; i++) ((float *)w.w_norm)[i] += 1.0f;
        float *streams = galloc((size_t)N * hd, 2.0), *mixed = lmq_mtl_alloc((size_t)N * E * 4), *inject = lmq_mtl_alloc((size_t)N * hc * 4), *scratch = lmq_mtl_alloc(lmq_mtl_hc_scratch_floats_n(&w, N) * 4);
        float *blk = galloc((size_t)N * E, 1.0), *cs = malloc((size_t)N * hd * 4); memcpy(cs, streams, (size_t)N * hd * 4);
        float *cm = malloc((size_t)N * E * 4), *ci = malloc((size_t)N * hc * 4);
        for (uint32_t t = 0; t < N; t++) { CHECK(lmq_hc_mix(&w, streams + t * hd, cm + (size_t)t * E, ci + (size_t)t * hc), "cpu hc"); lmq_hc_combine(cs + t * hd, blk + (size_t)t * E, ci + (size_t)t * hc, E, hc); }
        lmq_mtl_cmd *c = lmq_mtl_begin(); CHECK(lmq_mtl_enc_hc_mix_n(c, &w, streams, mixed, inject, scratch, N), "enc hc_n"); CHECK(lmq_mtl_enc_hc_combine_n(c, streams, blk, inject, E, hc, N), "enc combine_n"); CHECK(lmq_mtl_commit(c, true), "run");
        double e1 = normwise(mixed, cm, (size_t)N * E), e2 = normwise(inject, ci, (size_t)N * hc), e3 = normwise(streams, cs, (size_t)N * hd);
        printf("batched hc mix, %u tokens: mixed %.1e, inject %.1e, streams after combine %.1e\n", N, e1, e2, e3);
        CHECK(e1 < 5e-3 && e2 < 5e-3 && e3 < 5e-3, "batched hc differs");
    }
    /* delta-net */
    {
        const uint32_t E = 256, Hk = 4, Hv = 8, D = 128, K = 4; const uint32_t C = (2 * Hk + Hv) * D, Z = Hv * D;
        lmq_gdn g = { E, Hk, Hv, D, K, 1e-6f, W(C + Z, E, 0.3), W(2 * Hv, E, 0.5), galloc((size_t)C * K, 0.5), galloc(Hv, 0.5), galloc(Hv, 0.5), galloc(D, 0.5), W(E, Z, 0.2) };
        for (uint32_t i = 0; i < Hv; i++) ((float *)g.a)[i] = -fabsf(((float *)g.a)[i]) - 0.1f;
        for (uint32_t i = 0; i < D; i++) ((float *)g.norm)[i] += 1.0f;
        const size_t sf = lmq_gdn_state_floats(&g);
        float *sc = calloc(sf, 4), *sg = lmq_mtl_alloc(sf * 4), *x = galloc((size_t)N * E, 1.5), *out = lmq_mtl_alloc((size_t)N * E * 4), *oc = malloc((size_t)N * E * 4);
        float *scratch = lmq_mtl_alloc(lmq_mtl_gdn_scratch_floats_n(&g, N) * 4);
        lmq_set_exact_dot(true); lmq_set_qdot(false);
        for (uint32_t t = 0; t < N; t++) CHECK(lmq_gdn_forward(&g, sc, x + (size_t)t * E, oc + (size_t)t * E), "cpu gdn");
        lmq_mtl_cmd *c = lmq_mtl_begin(); CHECK(lmq_mtl_enc_gdn_n(c, &g, sg, x, out, scratch, N), "enc gdn_n"); CHECK(lmq_mtl_commit(c, true), "run gdn_n");
        double eo = normwise(out, oc, (size_t)N * E), es = normwise(sg, sc, sf);
        printf("batched delta-net layer, %u tokens: output %.1e, final state %.1e\n", N, eo, es);
        CHECK(eo < 1e-2 && es < 1e-2, "batched gdn differs");
    }
    /* attention: a few single tokens first, then a block that continues the sequence (variant 1: int8 cache, 8 query heads per key/value head, head size 256: the key/value-sharing kernel) */
    for (int var = 0; var < 2; var++) {
        const bool q8v = var == 1; lmq_attn_set_kv_q8(q8v);
        const uint32_t E = 64, H = q8v ? 16 : 4, KH = 2, D = q8v ? 256 : 64, RD = q8v ? 64 : 16, KP = 4, TOP = 32, IH = 2, ID = q8v ? 128 : 32, CAP = 128, T0 = 7;
        lmq_attn a = { E, H, KH, D, RD, 10000.0f, 1e-6f, W((size_t)H * D * 2, E, 0.4), W((size_t)KH * D, E, 0.4), W((size_t)KH * D, E, 0.4), W(E, (size_t)H * D, 0.3), galloc(D, 0.5), galloc(D, 0.5),
                       KP, TOP, IH, ID, W((size_t)IH * ID, E, 0.5), W(ID, E, 0.5), galloc(ID, 0.5), galloc(ID, 0.5), false, { 2, 1, 1 } };
        for (uint32_t i = 0; i < D; i++) { ((float *)a.q_norm)[i] += 1.0f; ((float *)a.k_norm)[i] += 1.0f; }
        for (uint32_t i = 0; i < ID; i++) ((float *)a.idx_k_norm)[i] += 1.0f;
        lmq_attn_cache cc, cg; lmq_attn_cache_opts go = { 16, 0, NULL, true };
        CHECK(lmq_attn_cache_init(&a, &cc, CAP) && lmq_attn_cache_init_ex(&a, &cg, CAP, &go), "attn caches");
        float *x = galloc((size_t)(T0 + N) * E, 1.2), *out = lmq_mtl_alloc((size_t)N * E * 4), *oc = malloc((size_t)(T0 + N) * E * 4); uint32_t *rps = lmq_mtl_alloc((size_t)N * 12);
        float *scratch1 = lmq_mtl_alloc(lmq_mtl_attn_scratch_floats(&a) * 4), *scratch = lmq_mtl_alloc(lmq_mtl_attn_scratch_floats_n(&a, N) * 4), *o1 = lmq_mtl_alloc(E * 4);
        for (uint32_t t = 0; t < T0 + N; t++) {
            const uint32_t rp[3] = { t, t >= 20 ? t + (t % 4) : t, t >= 20 ? t + (t % 3) : t };
            CHECK(lmq_attn_forward_pos(&a, &cc, t, rp, x + (size_t)t * E, oc + (size_t)t * E), "cpu attn");
            if (t < T0) { lmq_mtl_cmd *c = lmq_mtl_begin(); CHECK(lmq_mtl_enc_attn(c, &a, &cg, t, rp, x + (size_t)t * E, o1, scratch1), "enc attn"); CHECK(lmq_mtl_commit(c, true), "run attn"); }
            else { rps[(t - T0) * 3] = rp[0]; rps[(t - T0) * 3 + 1] = rp[1]; rps[(t - T0) * 3 + 2] = rp[2]; }
        }
        lmq_mtl_cmd *c = lmq_mtl_begin(); CHECK(lmq_mtl_enc_attn_n(c, &a, &cg, T0, rps, x + (size_t)T0 * E, out, scratch, N), "enc attn_n"); CHECK(lmq_mtl_commit(c, true), "run attn_n");
        double e = normwise(out, oc + (size_t)T0 * E, (size_t)N * E), ep = normwise(cg.pooled, cc.pooled, (size_t)((T0 + N) / KP) * ID);
        printf("batched attention%s, %u tokens after %u single ones: output %.1e, pooled keys %.1e\n", q8v ? " (int8, 8 heads per key/value head, D 256)" : "", N, T0, e, ep);
        CHECK(e < 1e-2 && ep < 1e-2, "batched attention differs");
        lmq_attn_set_kv_q8(false);
    }
    /* sparse attention: a small indexer budget so that the top-k selection is active; single tokens, then a block, then single tokens again */
    for (int var = 0; var < 2; var++) {
        const bool q8v = var == 1; lmq_attn_set_kv_q8(q8v);
        const uint32_t E = 64, H = q8v ? 16 : 4, KH = 2, D = q8v ? 256 : 64, RD = q8v ? 64 : 16, KP = 4, TOP = 6, IH = 2, ID = q8v ? 128 : 32, CAP = 160, T0 = 40, NB = 50, T1 = 30;
        lmq_attn a = { E, H, KH, D, RD, 10000.0f, 1e-6f, W((size_t)H * D * 2, E, 0.4), W((size_t)KH * D, E, 0.4), W((size_t)KH * D, E, 0.4), W(E, (size_t)H * D, 0.3), galloc(D, 0.5), galloc(D, 0.5),
                       KP, TOP, IH, ID, W((size_t)IH * ID, E, 0.5), W(ID, E, 0.5), galloc(ID, 0.5), galloc(ID, 0.5), false, { 2, 1, 1 } };
        for (uint32_t i = 0; i < D; i++) { ((float *)a.q_norm)[i] += 1.0f; ((float *)a.k_norm)[i] += 1.0f; }
        for (uint32_t i = 0; i < ID; i++) { ((float *)a.idx_k_norm)[i] += 1.0f; ((float *)a.idx_q_norm)[i] += 1.0f; }
        lmq_attn_cache cc, cg; lmq_attn_cache_opts go = { 16, 0, NULL, true };
        CHECK(lmq_attn_cache_init(&a, &cc, CAP) && lmq_attn_cache_init_ex(&a, &cg, CAP, &go), "sparse attn caches");
        const uint32_t TT = T0 + NB + T1;
        float *x = galloc((size_t)TT * E, 1.2), *out = lmq_mtl_alloc((size_t)NB * E * 4), *oc = malloc((size_t)TT * E * 4), *o1 = lmq_mtl_alloc(E * 4);
        uint32_t *rps = lmq_mtl_alloc((size_t)NB * 12);
        float *scratch1 = lmq_mtl_alloc(lmq_mtl_attn_scratch_floats(&a) * 4), *scratch = lmq_mtl_alloc(lmq_mtl_attn_scratch_floats_n(&a, NB) * 4);
        double worst = 0; uint32_t wt = 0;
        for (uint32_t t = 0; t < TT; t++) {
            const uint32_t rp[3] = { t, t, t };
            CHECK(lmq_attn_forward_pos(&a, &cc, t, rp, x + (size_t)t * E, oc + (size_t)t * E), "cpu sparse attn");
            if (t < T0 || t >= T0 + NB) {
                CHECK(lmq_mtl_attn_gpu_ok(&a, &cg, t, 1), "gpu_ok single");
                lmq_mtl_cmd *c = lmq_mtl_begin(); CHECK(lmq_mtl_enc_attn(c, &a, &cg, t, rp, x + (size_t)t * E, o1, scratch1), "enc sparse single"); CHECK(lmq_mtl_commit(c, true), "run sparse single");
                double e = normwise(o1, oc + (size_t)t * E, E); if (e > worst) { worst = e; wt = t; }
            } else { rps[(t - T0) * 3] = rps[(t - T0) * 3 + 1] = rps[(t - T0) * 3 + 2] = t; }
            if (t == T0 + NB - 1) {
                lmq_mtl_cmd *c = lmq_mtl_begin(); CHECK(lmq_mtl_enc_attn_n(c, &a, &cg, T0, rps, x + (size_t)T0 * E, out, scratch, NB), "enc sparse block"); CHECK(lmq_mtl_commit(c, true), "run sparse block");
                double e = normwise(out, oc + (size_t)T0 * E, (size_t)NB * E); if (e > worst) { worst = e; wt = 1000 + t; }
            }
        }
        printf("sparse attention%s (top %u of up to %u blocks, %u tokens): worst output difference %.1e (at %u)\n", q8v ? " (int8, D 256)" : "", TOP, TT / KP, TT, worst, wt);
        CHECK(worst < 1e-2, "sparse attention differs");
        lmq_attn_set_kv_q8(false);
    }
    /* MoE with host routing and per-expert grouping */
    {
        const uint32_t E = 128, NE = 24, U = 4, FF = 64, SFF = 48, HC = 4, SLOTS = 80; const size_t slot_floats = (size_t)FF * E;
        float *router = galloc((size_t)NE * E, 1.0), *sgi = galloc(E, 1.0); float *experts[3]; for (int k = 0; k < 3; k++) experts[k] = galloc((size_t)NE * slot_floats, 0.4);
        lmq_weight shg = W(SFF, E, 0.4), shu = W(SFF, E, 0.4), shd = W(E, SFF, 0.4); float *slab = lmq_mtl_alloc((size_t)SLOTS * slot_floats * 4);
        float *cx[3] = { experts[0], experts[1], experts[2] };
        lmq_moe m = { E, NE, U, FF, SFF, { 0, NE, E, (const uint8_t *)router }, { 0, 1, E, (const uint8_t *)sgi }, shg, shu, shd, lmq_test_fetch, cx, NULL, NULL, NULL, NULL };
        float *x = galloc((size_t)N * E, 1.2), *logits = lmq_mtl_alloc((size_t)N * NE * 4), *streams = galloc((size_t)N * E * HC, 1.5), *inject = galloc((size_t)N * HC, 1.0), *wts = lmq_mtl_alloc((size_t)N * U * 4);
        float *scratch = lmq_mtl_alloc(lmq_mtl_moe_scratch_floats_n(&m, N) * 4), *cs = malloc((size_t)N * E * HC * 4); memcpy(cs, streams, (size_t)N * E * HC * 4);
        uint32_t *tok = lmq_mtl_alloc((size_t)N * U * 4), *dst = lmq_mtl_alloc((size_t)N * U * 4);
        for (uint32_t t = 0; t < N; t++) { float co[128]; CHECK(lmq_moe_forward(&m, x + (size_t)t * E, co, NULL, NULL), "cpu moe"); lmq_hc_combine(cs + (size_t)t * E * HC, co, inject + (size_t)t * HC, E, HC); }
        lmq_mtl_cmd *c = lmq_mtl_begin(); CHECK(lmq_mtl_enc_moe_router_n(c, &m, x, logits, N), "router_n"); CHECK(lmq_mtl_commit(c, true), "router run");
        uint32_t cnt[24] = {0}, start[25]; size_t ids[N][4];
        for (uint32_t t = 0; t < N; t++) { float rw[4]; CHECK(lmq_qwen4_route(logits + (size_t)t * NE, NE, U, 1.0f, ids[t], rw), "route"); for (uint32_t k = 0; k < U; k++) { wts[t * U + k] = rw[k]; cnt[ids[t][k]]++; } }
        start[0] = 0; for (uint32_t e = 0; e < NE; e++) start[e + 1] = start[e] + cnt[e];
        uint32_t fill[24] = {0}; for (uint32_t t = 0; t < N; t++) for (uint32_t k = 0; k < U; k++) { const uint32_t e = (uint32_t)ids[t][k], i = start[e] + fill[e]++; tok[i] = t; dst[i] = t * U + k; }
        lmq_mtl_moe_slab sl = { 0, 0, 0, slab, slot_floats * 4 };
        c = lmq_mtl_begin(); uint32_t next_slot = 0;
        for (uint32_t e = 0; e < NE; e++) {
            if (!cnt[e]) continue;
            const uint32_t sg_ = next_slot++, su = next_slot++, sd = next_slot++;
            memcpy(slab + (size_t)sg_ * slot_floats, experts[0] + (size_t)e * slot_floats, slot_floats * 4); memcpy(slab + (size_t)su * slot_floats, experts[1] + (size_t)e * slot_floats, slot_floats * 4); memcpy(slab + (size_t)sd * slot_floats, experts[2] + (size_t)e * slot_floats, slot_floats * 4);
            CHECK(lmq_mtl_enc_moe_expert_n(c, &m, &sl, sg_, su, sd, x, tok + start[e], dst + start[e], cnt[e], scratch, N), "expert_n");
            if (next_slot + 3 > SLOTS) break;
        }
        CHECK(lmq_mtl_enc_moe_shared_n(c, &m, x, scratch, N), "shared_n"); CHECK(lmq_mtl_enc_moe_combine_n(c, &m, wts, streams, inject, HC, scratch, N), "combine_n"); CHECK(lmq_mtl_commit(c, true), "moe run");
        double e = normwise(streams, cs, (size_t)N * E * HC);
        printf("batched moe, %u tokens (%u experts of %u used), streams after combine %.1e\n", N, next_slot / 3, NE, e);
        CHECK(e < 1e-2, "batched moe differs");
    }
}

int main(void) {
    if (!lmq_mtl_available()) { printf("no Metal\n"); return 1; }
    lmq_set_exact_dot(true); lmq_set_qdot(false);
    lmq_attn_set_gpu_alloc(lmq_mtl_alloc, lmq_mtl_free);
    test_hc(); test_gdn(); test_attn(); test_moe(); test_batch();
    printf(fails ? "FAILED\n" : "passed\n");
    return fails != 0;
}
