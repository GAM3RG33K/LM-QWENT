/* CPU dequantizers for every GGUF codec the engine accepts. Each is a port of
 * the matching ggml dequantize_row_* and is checked bit-for-bit against ggml in
 * tests/iquant.c. Block layouts follow ggml-common.h. */
#include "iquant.h"

#include <math.h>
#include <string.h>

#include "gguf.h"
#include "iq1_grid.h"
#include "iq_tables.h"

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

static float h2f(const uint8_t *p) {
    uint16_t h = (uint16_t)(p[0] | (p[1] << 8));
    _Float16 f;
    memcpy(&f, &h, 2);
    return (float)f;
}
static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t rd32(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
static float e8m0_half(uint8_t x) {
    uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    float f; memcpy(&f, &bits, 4); return f;
}
static void sc_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static void grid8(uint64_t e, float dl, float delta, float *y) {
    for (int j = 0; j < 8; j++) y[j] = dl * ((int8_t)(e >> (8 * j)) + delta);
}

static void f32_(const uint8_t *b, float *y) { memcpy(y, b, 4); }
static void f16_(const uint8_t *b, float *y) { y[0] = h2f(b); }
static void bf16_(const uint8_t *b, float *y) { uint32_t w = (uint32_t)rd16(b) << 16; memcpy(y, &w, 4); }

static void q4_0(const uint8_t *b, float *y) {
    float d = h2f(b);
    for (int j = 0; j < 16; j++) { y[j] = ((b[2 + j] & 0xF) - 8) * d; y[j + 16] = ((b[2 + j] >> 4) - 8) * d; }
}
static void q4_1(const uint8_t *b, float *y) {
    float d = h2f(b), m = h2f(b + 2);
    for (int j = 0; j < 16; j++) { y[j] = (b[4 + j] & 0xF) * d + m; y[j + 16] = (b[4 + j] >> 4) * d + m; }
}
static void q5_0(const uint8_t *b, float *y) {
    float d = h2f(b); uint32_t qh = rd32(b + 2);
    for (int j = 0; j < 16; j++) {
        uint8_t h0 = (uint8_t)(((qh >> j) << 4) & 0x10), h1 = (uint8_t)((qh >> (j + 12)) & 0x10);
        y[j] = (int32_t)(((b[6 + j] & 0xF) | h0) - 16) * d;
        y[j + 16] = (int32_t)(((b[6 + j] >> 4) | h1) - 16) * d;
    }
}
static void q5_1(const uint8_t *b, float *y) {
    float d = h2f(b), m = h2f(b + 2); uint32_t qh = rd32(b + 4);
    for (int j = 0; j < 16; j++) {
        uint8_t h0 = (uint8_t)(((qh >> j) << 4) & 0x10), h1 = (uint8_t)((qh >> (j + 12)) & 0x10);
        y[j] = ((b[8 + j] & 0xF) | h0) * d + m;
        y[j + 16] = ((b[8 + j] >> 4) | h1) * d + m;
    }
}
static void q8_0(const uint8_t *b, float *y) {
    float d = h2f(b);
    for (int j = 0; j < 32; j++) y[j] = (int8_t)b[2 + j] * d;
}
static void mxfp4(const uint8_t *b, float *y) {
    float d = e8m0_half(b[0]);
    for (int j = 0; j < 16; j++) { y[j] = lmq_kvalues_fp4[b[1 + j] & 0xF] * d; y[j + 16] = lmq_kvalues_fp4[b[1 + j] >> 4] * d; }
}

/* K-quants. */
static void q2_k(const uint8_t *b, float *y) {
    const uint8_t *sc = b, *q = b + 16;
    float d = h2f(b + 80), min = h2f(b + 82);
    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t s = sc[is++];
            float dl = d * (s & 0xF), ml = min * (s >> 4);
            for (int l = 0; l < 16; l++) *y++ = dl * (int8_t)((q[l] >> shift) & 3) - ml;
            s = sc[is++];
            dl = d * (s & 0xF); ml = min * (s >> 4);
            for (int l = 0; l < 16; l++) *y++ = dl * (int8_t)((q[l + 16] >> shift) & 3) - ml;
            shift += 2;
        }
        q += 32;
    }
}
static void q3_k(const uint8_t *b, float *y) {
    const uint8_t *hm = b, *q = b + 32;
    float d_all = h2f(b + 108);
    uint32_t aux[4]; memcpy(aux, b + 96, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);
    aux[0] = (aux[0] & 0x0f0f0f0f) | (((tmp >> 0) & 0x03030303) << 4);
    aux[1] = (aux[1] & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);
    const int8_t *scales = (const int8_t *)aux;
    uint8_t m = 1; int is = 0;
    for (int n = 0; n < 256; n += 128) {
        int shift = 0;
        for (int j = 0; j < 4; j++) {
            float dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; l++) *y++ = dl * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
            dl = d_all * (scales[is++] - 32);
            for (int l = 0; l < 16; l++) *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
            shift += 2; m <<= 1;
        }
        q += 32;
    }
}
static void q4_k(const uint8_t *b, float *y) {
    float d = h2f(b), min = h2f(b + 2);
    const uint8_t *sc = b + 4, *q = b + 16;
    int is = 0; uint8_t s, m;
    for (int j = 0; j < 256; j += 64) {
        sc_min_k4(is, sc, &s, &m); float d1 = d * s, m1 = min * m;
        sc_min_k4(is + 1, sc, &s, &m); float d2 = d * s, m2 = min * m;
        for (int l = 0; l < 32; l++) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; l++) *y++ = d2 * (q[l] >> 4) - m2;
        q += 32; is += 2;
    }
}
static void q5_k(const uint8_t *b, float *y) {
    float d = h2f(b), min = h2f(b + 2);
    const uint8_t *sc = b + 4, *qh = b + 16, *ql = b + 48;
    int is = 0; uint8_t s, m, u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        sc_min_k4(is, sc, &s, &m); float d1 = d * s, m1 = min * m;
        sc_min_k4(is + 1, sc, &s, &m); float d2 = d * s, m2 = min * m;
        for (int l = 0; l < 32; l++) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
        for (int l = 0; l < 32; l++) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
    }
}
static void q6_k(const uint8_t *b, float *y) {
    const uint8_t *ql = b, *qh = b + 128;
    const int8_t *sc = (const int8_t *)(b + 192);
    float d = h2f(b + 208);
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; l++) {
            int is = l / 16;
            int8_t q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l] = d * sc[is + 0] * q1; y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

/* IQ family. */
static void iq2_xxs(const uint8_t *b, float *y) {
    float d = h2f(b);
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *q = b + 2 + 8 * ib;
        uint32_t a1 = rd32(q + 4);
        float db = d * (0.5f + (a1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            uint64_t g = lmq_iq2xxs_grid[q[l]];
            uint8_t signs = lmq_ksigns_iq2xs[(a1 >> (7 * l)) & 127];
            for (int j = 0; j < 8; j++) y[j] = db * (uint8_t)(g >> (8 * j)) * (signs & lmq_kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}
static void iq2_xs(const uint8_t *b, float *y) {
    float d = h2f(b);
    const uint8_t *sc = b + 66;
    for (int ib = 0; ib < 8; ib++) {
        float db[2] = { d * (0.5f + (sc[ib] & 0xf)) * 0.25f, d * (0.5f + (sc[ib] >> 4)) * 0.25f };
        for (int l = 0; l < 4; l++) {
            uint16_t qv = rd16(b + 2 + 2 * (4 * ib + l));
            uint64_t g = lmq_iq2xs_grid[qv & 511];
            uint8_t signs = lmq_ksigns_iq2xs[qv >> 9];
            for (int j = 0; j < 8; j++) y[j] = db[l / 2] * (uint8_t)(g >> (8 * j)) * (signs & lmq_kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}
static void iq2_s(const uint8_t *b, float *y) {
    float d = h2f(b);
    const uint8_t *qs = b + 2, *qh = b + 66, *scales = b + 74, *signs = qs + 32;
    for (int ib = 0; ib < 8; ib++) {
        float db[2] = { d * (0.5f + (scales[ib] & 0xf)) * 0.25f, d * (0.5f + (scales[ib] >> 4)) * 0.25f };
        for (int l = 0; l < 4; l++) {
            uint64_t g = lmq_iq2s_grid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
            for (int j = 0; j < 8; j++) y[j] = db[l / 2] * (uint8_t)(g >> (8 * j)) * (signs[l] & lmq_kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
        qs += 4; signs += 4;
    }
}
static void iq3_xxs(const uint8_t *b, float *y) {
    float d = h2f(b);
    const uint8_t *qs = b + 2, *ss = qs + 64;
    for (int ib = 0; ib < 8; ib++) {
        uint32_t a = rd32(ss + 4 * ib);
        float db = d * (0.5f + (a >> 28)) * 0.5f;
        for (int l = 0; l < 4; l++) {
            uint8_t signs = lmq_ksigns_iq2xs[(a >> (7 * l)) & 127];
            uint32_t g1 = lmq_iq3xxs_grid[qs[2 * l]], g2 = lmq_iq3xxs_grid[qs[2 * l + 1]];
            for (int j = 0; j < 4; j++) {
                y[j] = db * (uint8_t)(g1 >> (8 * j)) * (signs & lmq_kmask_iq2xs[j] ? -1.f : 1.f);
                y[j + 4] = db * (uint8_t)(g2 >> (8 * j)) * (signs & lmq_kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}
static void iq3_s(const uint8_t *b, float *y) {
    float d = h2f(b);
    const uint8_t *qs = b + 2, *qh = b + 66, *signs = b + 74, *scales = b + 106;
    for (int ib = 0; ib < 8; ib += 2) {
        float db1 = d * (1 + 2 * (scales[ib / 2] & 0xf)), db2 = d * (1 + 2 * (scales[ib / 2] >> 4));
        for (int half = 0; half < 2; half++) {
            float db = half ? db2 : db1;
            for (int l = 0; l < 4; l++) {
                uint32_t g1 = lmq_iq3s_grid[qs[2 * l] | ((qh[half] << (8 - 2 * l)) & 256)];
                uint32_t g2 = lmq_iq3s_grid[qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256)];
                for (int j = 0; j < 4; j++) {
                    y[j] = db * (uint8_t)(g1 >> (8 * j)) * (signs[l] & lmq_kmask_iq2xs[j] ? -1.f : 1.f);
                    y[j + 4] = db * (uint8_t)(g2 >> (8 * j)) * (signs[l] & lmq_kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8; signs += 4;
        }
        qh += 2;
    }
}
static void iq1_s(const uint8_t *b, float *y) {
    float d = h2f(b);
    const uint8_t *qs = b + 2, *qh = b + 34;
    for (int ib = 0; ib < 8; ib++) {
        uint16_t h = rd16(qh + 2 * ib);
        float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
        float delta = (h & 0x8000) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; l++) { grid8(lmq_iq1s_grid[qs[l] | (((h >> (3 * l)) & 7) << 8)], dl, delta, y); y += 8; }
        qs += 4;
    }
}
static void iq1_m(const uint8_t *b, float *y) {
    const uint8_t *qs = b, *qh = b + 32, *sc = b + 48;
    uint16_t s[4] = { rd16(sc), rd16(sc + 2), rd16(sc + 4), rd16(sc + 6) };
    uint16_t sb = (uint16_t)((s[0] >> 12) | ((s[1] >> 8) & 0x00f0) | ((s[2] >> 4) & 0x0f00) | (s[3] & 0xf000));
    uint8_t sbb[2] = { (uint8_t)(sb & 0xff), (uint8_t)(sb >> 8) };
    float d = h2f(sbb);
    for (int ib = 0; ib < 8; ib++) {
        float dl1 = d * (float)(2 * ((s[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
        float dl2 = d * (float)(2 * ((s[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
        uint16_t idx[4] = { (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700)), (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700)),
                            (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700)), (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700)) };
        float dt[4] = { (qh[0] & 0x08) ? -0.125f : 0.125f, (qh[0] & 0x80) ? -0.125f : 0.125f,
                        (qh[1] & 0x08) ? -0.125f : 0.125f, (qh[1] & 0x80) ? -0.125f : 0.125f };
        for (int l = 0; l < 4; l++) { grid8(lmq_iq1s_grid[idx[l]], l < 2 ? dl1 : dl2, dt[l], y); y += 8; }
        qs += 4; qh += 2;
    }
}
static void iq4_nl(const uint8_t *b, float *y) {
    float d = h2f(b);
    for (int j = 0; j < 16; j++) { y[j] = d * kvalues_iq4nl[b[2 + j] & 0xf]; y[j + 16] = d * kvalues_iq4nl[b[2 + j] >> 4]; }
}
static void iq4_xs(const uint8_t *b, float *y) {
    float d = h2f(b);
    uint16_t sh = rd16(b + 2);
    const uint8_t *sl = b + 4, *qs = b + 8;
    for (int ib = 0; ib < 8; ib++) {
        int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
        float dl = d * (ls - 32);
        for (int j = 0; j < 16; j++) { y[j] = dl * kvalues_iq4nl[qs[j] & 0xf]; y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4]; }
        y += 32; qs += 16;
    }
}

typedef void (*block_fn)(const uint8_t *, float *);
static block_fn lookup(uint32_t type) {
    switch (type) {
    case LMQ_TYPE_F32: return f32_;       case LMQ_TYPE_F16: return f16_;     case LMQ_TYPE_BF16: return bf16_;
    case LMQ_TYPE_Q4_0: return q4_0;      case LMQ_TYPE_Q4_1: return q4_1;
    case LMQ_TYPE_Q5_0: return q5_0;      case LMQ_TYPE_Q5_1: return q5_1;    case LMQ_TYPE_Q8_0: return q8_0;
    case LMQ_TYPE_Q2_K: return q2_k;      case LMQ_TYPE_Q3_K: return q3_k;    case LMQ_TYPE_Q4_K: return q4_k;
    case LMQ_TYPE_Q5_K: return q5_k;      case LMQ_TYPE_Q6_K: return q6_k;
    case LMQ_TYPE_IQ2_XXS: return iq2_xxs; case LMQ_TYPE_IQ2_XS: return iq2_xs; case LMQ_TYPE_IQ2_S: return iq2_s;
    case LMQ_TYPE_IQ3_XXS: return iq3_xxs; case LMQ_TYPE_IQ3_S: return iq3_s;
    case LMQ_TYPE_IQ1_S: return iq1_s;    case LMQ_TYPE_IQ1_M: return iq1_m;
    case LMQ_TYPE_IQ4_NL: return iq4_nl;  case LMQ_TYPE_IQ4_XS: return iq4_xs; case LMQ_TYPE_MXFP4: return mxfp4;
    default: return NULL;
    }
}

bool lmq_dequant_row(uint32_t type, const void *src, size_t src_bytes, float *dst, size_t n) {
    block_fn fn = lookup(type);
    size_t expect = lmq_gguf_row_bytes(type, n);
    if (!fn || !expect || expect != src_bytes) return false;
    size_t be = lmq_gguf_block_elems(type), bb = src_bytes / (n / be);
    const uint8_t *p = src;
    for (size_t i = 0; i < n / be; i++) fn(p + i * bb, dst + i * be);
    return true;
}
