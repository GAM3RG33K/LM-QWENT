#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf.h"
#include "gpu.h"
#include "iq1_grid.h"
#include "iq_tables.h"

static const char *kSource =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct Args { uint type; uint cols; uint rows; uint rowBytes; };\n"
"static inline uint rd16(device const uchar *p) { return uint(p[0]) | (uint(p[1]) << 8); }\n"
"static inline uint rd32(device const uchar *p) { return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24); }\n"
"static inline float h2f(device const uchar *p) { return float(as_type<half>(ushort(rd16(p)))); }\n"
"static inline void g8(ulong e, float dl, float delta, thread float *y) { for (uint j = 0; j < 8; j++) y[j] = dl * (float(char(e >> (8 * j))) + delta); }\n"
"static inline void sck4(uint j, device const uchar *q, thread uchar &d, thread uchar &m) {\n"
"  if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; } else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); } }\n"
"struct Tabs { device const ulong *iq1s; device const ulong *iq2xxs; device const ulong *iq2xs; device const uchar *ksigns; device const char *kv4; device const char *kvfp4; };\n"
"constant uchar kmask[8] = {1,2,4,8,16,32,64,128};\n"
"static void dq(uint type, device const uchar *b, thread float *y, thread const Tabs &T) {\n"
"  switch (type) {\n"
"  case 0: { y[0] = as_type<float>(rd32(b)); break; }\n"
"  case 1: { y[0] = h2f(b); break; }\n"
"  case 30: { y[0] = as_type<float>(rd16(b) << 16); break; }\n"
"  case 2: { float d = h2f(b); for (uint j = 0; j < 16; j++) { y[j] = (float(int(b[2+j] & 0xF) - 8)) * d; y[j+16] = (float(int(b[2+j] >> 4) - 8)) * d; } break; }\n"
"  case 3: { float d = h2f(b), m = h2f(b+2); for (uint j = 0; j < 16; j++) { y[j] = float(b[4+j] & 0xF) * d + m; y[j+16] = float(b[4+j] >> 4) * d + m; } break; }\n"
"  case 6: { float d = h2f(b); uint qh = rd32(b+2); for (uint j = 0; j < 16; j++) { uint h0 = ((qh >> j) << 4) & 0x10, h1 = (qh >> (j + 12)) & 0x10; y[j] = float(int((b[6+j] & 0xF) | h0) - 16) * d; y[j+16] = float(int((b[6+j] >> 4) | h1) - 16) * d; } break; }\n"
"  case 7: { float d = h2f(b), m = h2f(b+2); uint qh = rd32(b+4); for (uint j = 0; j < 16; j++) { uint h0 = ((qh >> j) << 4) & 0x10, h1 = (qh >> (j + 12)) & 0x10; y[j] = float((b[8+j] & 0xF) | h0) * d + m; y[j+16] = float((b[8+j] >> 4) | h1) * d + m; } break; }\n"
"  case 8: { float d = h2f(b); for (uint j = 0; j < 32; j++) y[j] = float(char(b[2+j])) * d; break; }\n"
"  case 39: { uint e = b[0]; uint bits = e < 2 ? (0x00200000u << e) : ((e - 1) << 23); float d = as_type<float>(bits); for (uint j = 0; j < 16; j++) { y[j] = float(T.kvfp4[b[1+j] & 0xF]) * d; y[j+16] = float(T.kvfp4[b[1+j] >> 4]) * d; } break; }\n"
"  case 20: { float d = h2f(b); for (uint j = 0; j < 16; j++) { y[j] = d * float(T.kv4[b[2+j] & 0xF]); y[j+16] = d * float(T.kv4[b[2+j] >> 4]); } break; }\n"
"  case 23: { float d = h2f(b); uint sh = rd16(b+2); device const uchar *sl = b+4, *qs = b+8; for (uint ib = 0; ib < 8; ib++) { int ls = ((sl[ib/2] >> (4*(ib%2))) & 0xf) | (((sh >> (2*ib)) & 3) << 4); float dl = d * float(ls - 32); for (uint j = 0; j < 16; j++) { y[ib*32+j] = dl * float(T.kv4[qs[ib*16+j] & 0xf]); y[ib*32+j+16] = dl * float(T.kv4[qs[ib*16+j] >> 4]); } } break; }\n"
"  case 10: { device const uchar *sc = b, *q = b + 16; float d = h2f(b+80), mn = h2f(b+82); uint is = 0, o = 0; for (uint n = 0; n < 256; n += 128) { uint shift = 0; for (uint j = 0; j < 4; j++) { uchar s = sc[is++]; float dl = d * float(s & 0xF), ml = mn * float(s >> 4); for (uint l = 0; l < 16; l++) y[o++] = dl * float(char((q[l] >> shift) & 3)) - ml; s = sc[is++]; dl = d * float(s & 0xF); ml = mn * float(s >> 4); for (uint l = 0; l < 16; l++) y[o++] = dl * float(char((q[l+16] >> shift) & 3)) - ml; shift += 2; } q += 32; } break; }\n"
"  case 11: { device const uchar *hm = b, *q = b + 32; float dall = h2f(b+108); uint aux[4]; aux[0] = rd32(b+96); aux[1] = rd32(b+100); aux[2] = rd32(b+104); uint tmp = aux[2];\n"
"    aux[2] = ((aux[0] >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4); aux[3] = ((aux[1] >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);\n"
"    aux[0] = (aux[0] & 0x0f0f0f0f) | (((tmp >> 0) & 0x03030303) << 4); aux[1] = (aux[1] & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);\n"
"    uchar m = 1; uint is = 0, o = 0; for (uint n = 0; n < 256; n += 128) { uint shift = 0; for (uint j = 0; j < 4; j++) { for (uint k = 0; k < 2; k++) { int sc = int((aux[is/4] >> (8*(is%4))) & 0xff); sc = char(uchar(sc)); is++; float dl = dall * float(sc - 32); for (uint l = 0; l < 16; l++) y[o++] = dl * float(int(char((q[l + 16*k] >> shift) & 3)) - ((hm[l + 16*k] & m) ? 0 : 4)); } shift += 2; m <<= 1; } q += 32; } break; }\n"
"  case 12: { float d = h2f(b), mn = h2f(b+2); device const uchar *sc = b+4, *q = b+16; uint is = 0, o = 0; uchar s, m; for (uint j = 0; j < 256; j += 64) { sck4(is, sc, s, m); float d1 = d * float(s), m1 = mn * float(m); sck4(is+1, sc, s, m); float d2 = d * float(s), m2 = mn * float(m); for (uint l = 0; l < 32; l++) y[o++] = d1 * float(q[l] & 0xF) - m1; for (uint l = 0; l < 32; l++) y[o++] = d2 * float(q[l] >> 4) - m2; q += 32; is += 2; } break; }\n"
"  case 13: { float d = h2f(b), mn = h2f(b+2); device const uchar *sc = b+4, *qh = b+16, *ql = b+48; uint is = 0, o = 0; uchar s, m, u1 = 1, u2 = 2; for (uint j = 0; j < 256; j += 64) { sck4(is, sc, s, m); float d1 = d * float(s), m1 = mn * float(m); sck4(is+1, sc, s, m); float d2 = d * float(s), m2 = mn * float(m); for (uint l = 0; l < 32; l++) y[o++] = d1 * float((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1; for (uint l = 0; l < 32; l++) y[o++] = d2 * float((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2; ql += 32; is += 2; u1 <<= 2; u2 <<= 2; } break; }\n"
"  case 14: { device const uchar *ql = b, *qh = b + 128; device const char *sc = (device const char *)(b + 192); float d = h2f(b+208); uint o = 0; for (uint n = 0; n < 256; n += 128) { for (uint l = 0; l < 32; l++) { uint is = l / 16; int q1 = int((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32; int q2 = int((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32; int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32; int q4 = int((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32; y[o+l] = d * float(sc[is]) * float(q1); y[o+l+32] = d * float(sc[is+2]) * float(q2); y[o+l+64] = d * float(sc[is+4]) * float(q3); y[o+l+96] = d * float(sc[is+6]) * float(q4); } o += 128; ql += 64; qh += 32; sc += 8; } break; }\n"
"  case 19: { float d = h2f(b); device const uchar *qs = b + 2; uint o = 0; for (uint ib = 0; ib < 8; ib++) { uint h = rd16(b + 34 + 2*ib); float dl = d * float(2 * ((h >> 12) & 7) + 1); float delta = (h & 0x8000) ? -0.125f : 0.125f; for (uint l = 0; l < 4; l++) { g8(T.iq1s[qs[ib*4+l] | (((h >> (3*l)) & 7) << 8)], dl, delta, y + o); o += 8; } } break; }\n"
"  case 29: { device const uchar *qs = b, *qh = b + 32; uint s0 = rd16(b+48), s1 = rd16(b+50), s2 = rd16(b+52), s3 = rd16(b+54); uint sc[4] = { s0, s1, s2, s3 }; uint sb = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000); float d = float(as_type<half>(ushort(sb))); uint o = 0;\n"
"    for (uint ib = 0; ib < 8; ib++) { float dl1 = d * float(2 * ((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1), dl2 = d * float(2 * ((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1); uint q0 = qs[ib*4], q1 = qs[ib*4+1], q2 = qs[ib*4+2], q3 = qs[ib*4+3]; uint h0 = qh[ib*2], h1 = qh[ib*2+1];\n"
"      uint idx[4] = { q0 | ((h0 << 8) & 0x700), q1 | ((h0 << 4) & 0x700), q2 | ((h1 << 8) & 0x700), q3 | ((h1 << 4) & 0x700) }; float dt[4] = { (h0 & 0x08) ? -0.125f : 0.125f, (h0 & 0x80) ? -0.125f : 0.125f, (h1 & 0x08) ? -0.125f : 0.125f, (h1 & 0x80) ? -0.125f : 0.125f };\n"
"      for (uint l = 0; l < 4; l++) { g8(T.iq1s[idx[l]], l < 2 ? dl1 : dl2, dt[l], y + o); o += 8; } } break; }\n"
"  case 16: { float d = h2f(b); uint o = 0; for (uint ib = 0; ib < 8; ib++) { device const uchar *q = b + 2 + 8*ib; uint a1 = rd32(q + 4); float db = d * (0.5f + float(a1 >> 28)) * 0.25f; for (uint l = 0; l < 4; l++) { ulong g = T.iq2xxs[q[l]]; uchar sg = T.ksigns[(a1 >> (7*l)) & 127]; for (uint j = 0; j < 8; j++) y[o+j] = db * float(uchar(g >> (8*j))) * ((sg & kmask[j]) ? -1.0f : 1.0f); o += 8; } } break; }\n"
"  case 17: { float d = h2f(b); device const uchar *sc = b + 66; uint o = 0; for (uint ib = 0; ib < 8; ib++) { float db0 = d * (0.5f + float(sc[ib] & 0xf)) * 0.25f, db1 = d * (0.5f + float(sc[ib] >> 4)) * 0.25f; for (uint l = 0; l < 4; l++) { uint qv = rd16(b + 2 + 2*(4*ib + l)); ulong g = T.iq2xs[qv & 511]; uchar sg = T.ksigns[qv >> 9]; float db = l < 2 ? db0 : db1; for (uint j = 0; j < 8; j++) y[o+j] = db * float(uchar(g >> (8*j))) * ((sg & kmask[j]) ? -1.0f : 1.0f); o += 8; } } break; }\n"
"  default: break; }\n"
"}\n"
"kernel void matvec(device const uchar *w [[buffer(0)]], constant Args &a [[buffer(1)]], device const float *x [[buffer(2)]], device float *yo [[buffer(3)]],\n"
"                   device const ulong *iq1s [[buffer(4)]], device const ulong *iq2xxs [[buffer(5)]], device const ulong *iq2xs [[buffer(6)]], device const uchar *ksigns [[buffer(7)]],\n"
"                   device const char *kv4 [[buffer(8)]], device const char *kvfp4 [[buffer(9)]], constant uint2 &blk [[buffer(10)]],\n"
"                   uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
"  threadgroup float xs[8192];\n"
"  const bool cached = a.cols <= 8192;\n"
"  if (cached) { for (uint i = tid; i < a.cols; i += 128) xs[i] = x[i]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
"  uint row = tg * 4 + sg;\n"
"  if (row >= a.rows) return;\n"
"  Tabs T = { iq1s, iq2xxs, iq2xs, ksigns, kv4, kvfp4 };\n"
"  uint be = blk.x, bb = blk.y, nb = a.cols / be;\n"
"  device const uchar *base = w + ulong(row) * a.rowBytes;\n"
"  float acc = 0;\n"
"  for (uint b = lane; b < nb; b += 32) { float y[256]; dq(a.type, base + ulong(b) * bb, y, T); if (cached) { for (uint i = 0; i < be; i++) acc += y[i] * xs[b * be + i]; } else { for (uint i = 0; i < be; i++) acc += y[i] * x[b * be + i]; } }\n"
"  acc = simd_sum(acc);\n"
"  if (lane == 0) yo[row] = acc;\n"
"}\n"
"#define PROLOGUE threadgroup float xs[8192]; if (a.cols <= 8192) { for (uint i = tid; i < a.cols; i += 128) xs[i] = x[i]; threadgroup_barrier(mem_flags::mem_threadgroup); } uint row = tg * 4 + sg; if (row >= a.rows) return;\n"
"#define KSIG device const uchar *w [[buffer(0)]], constant Args &a [[buffer(1)]], device const float *x [[buffer(2)]], device float *yo [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]\n"
"kernel void mv_q4k(KSIG) {\n"
"  PROLOGUE\n"
"  device const uchar *base = w + ulong(row) * a.rowBytes; uint nb = a.cols / 256; uint g = lane >> 3, p = lane & 7; float acc = 0;\n"
"  for (uint b = 0; b < nb; b++) {\n"
"    device const uchar *blk = base + ulong(b) * 144; float d = h2f(blk), mn = h2f(blk + 2); uchar s1, m1, s2, m2; sck4(2*g, blk + 4, s1, m1); sck4(2*g + 1, blk + 4, s2, m2);\n"
"    device const uchar *qs = blk + 16 + 32*g + 4*p; uint xo = b * 256 + 64*g + 4*p; float sl = 0, xl = 0, sh = 0, xh = 0;\n"
"    for (uint i = 0; i < 4; i++) { float lo = xs[xo + i], hi = xs[xo + 32 + i]; sl += float(qs[i] & 0xF) * lo; xl += lo; sh += float(qs[i] >> 4) * hi; xh += hi; }\n"
"    acc += d * float(s1) * sl - mn * float(m1) * xl + d * float(s2) * sh - mn * float(m2) * xh; }\n"
"  acc = simd_sum(acc); if (lane == 0) yo[row] = acc; }\n"
"kernel void mv_q5k(KSIG) {\n"
"  PROLOGUE\n"
"  device const uchar *base = w + ulong(row) * a.rowBytes; uint nb = a.cols / 256; uint g = lane >> 3, p = lane & 7; float acc = 0;\n"
"  for (uint b = 0; b < nb; b++) {\n"
"    device const uchar *blk = base + ulong(b) * 176; float d = h2f(blk), mn = h2f(blk + 2); uchar s1, m1, s2, m2; sck4(2*g, blk + 4, s1, m1); sck4(2*g + 1, blk + 4, s2, m2);\n"
"    device const uchar *qh = blk + 16 + 4*p, *qs = blk + 48 + 32*g + 4*p; uint xo = b * 256 + 64*g + 4*p; float sl = 0, xl = 0, sh = 0, xh = 0;\n"
"    for (uint i = 0; i < 4; i++) { float lo = xs[xo + i], hi = xs[xo + 32 + i]; float ql = float(qs[i] & 0xF) + (((qh[i] >> (2*g)) & 1) ? 16.0f : 0.0f), qhh = float(qs[i] >> 4) + (((qh[i] >> (2*g + 1)) & 1) ? 16.0f : 0.0f); sl += ql * lo; xl += lo; sh += qhh * hi; xh += hi; }\n"
"    acc += d * float(s1) * sl - mn * float(m1) * xl + d * float(s2) * sh - mn * float(m2) * xh; }\n"
"  acc = simd_sum(acc); if (lane == 0) yo[row] = acc; }\n"
"kernel void mv_q8(KSIG) {\n"
"  PROLOGUE\n"
"  device const uchar *base = w + ulong(row) * a.rowBytes; uint nb = a.cols / 32; float acc = 0;\n"
"  for (uint b = lane; b < nb; b += 32) { device const uchar *blk = base + ulong(b) * 34; float d = h2f(blk), s = 0; for (uint j = 0; j < 32; j++) s += float(char(blk[2 + j])) * xs[b * 32 + j]; acc += d * s; }\n"
"  acc = simd_sum(acc); if (lane == 0) yo[row] = acc; }\n"
"kernel void mv_f32(KSIG) {\n"
"  PROLOGUE\n"
"  device const float *r = (device const float *)(w + ulong(row) * a.rowBytes); float acc = 0; for (uint i = lane; i < a.cols; i += 32) acc += r[i] * xs[i];\n"
"  acc = simd_sum(acc); if (lane == 0) yo[row] = acc; }\n"
"kernel void mv_f16(KSIG) {\n"
"  PROLOGUE\n"
"  device const half *r = (device const half *)(w + ulong(row) * a.rowBytes); float acc = 0; for (uint i = lane; i < a.cols; i += 32) acc += float(r[i]) * xs[i];\n"
"  acc = simd_sum(acc); if (lane == 0) yo[row] = acc; }\n"
"kernel void mv_bf16(KSIG) {\n"
"  PROLOGUE\n"
"  device const ushort *r = (device const ushort *)(w + ulong(row) * a.rowBytes); float acc = 0; for (uint i = lane; i < a.cols; i += 32) acc += as_type<float>(uint(r[i]) << 16) * xs[i];\n"
"  acc = simd_sum(acc); if (lane == 0) yo[row] = acc; }\n"
"#define TSIG KSIG, device const ulong *iq1s [[buffer(4)]], device const ulong *iq2xxs [[buffer(5)]], device const ulong *iq2xs [[buffer(6)]], device const uchar *ksigns [[buffer(7)]]\n"
"kernel void mv_iq1s(TSIG) {\n"
"  PROLOGUE\n"
"  device const uchar *base = w + ulong(row) * a.rowBytes; uint nb = a.cols / 256; uint ib = lane >> 2, grp = lane & 3; float acc = 0;\n"
"  for (uint b = 0; b < nb; b++) {\n"
"    device const uchar *blk = base + ulong(b) * 50; float d = h2f(blk); uint h = rd16(blk + 34 + 2*ib);\n"
"    float dl = d * float(2 * ((h >> 12) & 7) + 1), delta = (h & 0x8000) ? -0.125f : 0.125f; ulong e = iq1s[blk[2 + ib*4 + grp] | (((h >> (3*grp)) & 7) << 8)];\n"
"    uint xo = b * 256 + ib * 32 + grp * 8; float s1 = 0, sx = 0; for (uint j = 0; j < 8; j++) { float xv = xs[xo + j]; s1 += float(char(e >> (8*j))) * xv; sx += xv; }\n"
"    acc += dl * (s1 + delta * sx); }\n"
"  acc = simd_sum(acc); if (lane == 0) yo[row] = acc; }\n"
"kernel void mv_iq1m(TSIG) {\n"
"  PROLOGUE\n"
"  device const uchar *base = w + ulong(row) * a.rowBytes; uint nb = a.cols / 256; uint ib = lane >> 2, grp = lane & 3; float acc = 0;\n"
"  for (uint b = 0; b < nb; b++) {\n"
"    device const uchar *blk = base + ulong(b) * 56; uint s0 = rd16(blk+48), s1_ = rd16(blk+50), s2 = rd16(blk+52), s3 = rd16(blk+54); uint scs[4] = { s0, s1_, s2, s3 };\n"
"    uint sb = (s0 >> 12) | ((s1_ >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000); float d = float(as_type<half>(ushort(sb)));\n"
"    float dl = d * float(2 * ((scs[ib/2] >> (6*(ib%2) + (grp < 2 ? 0 : 3))) & 7) + 1); uint hb = blk[32 + ib*2 + (grp >> 1)];\n"
"    uint idx = blk[ib*4 + grp] | ((hb << ((grp & 1) ? 4 : 8)) & 0x700); float delta = (hb & ((grp & 1) ? 0x80 : 0x08)) ? -0.125f : 0.125f; ulong e = iq1s[idx];\n"
"    uint xo = b * 256 + ib * 32 + grp * 8; float s1 = 0, sx = 0; for (uint j = 0; j < 8; j++) { float xv = xs[xo + j]; s1 += float(char(e >> (8*j))) * xv; sx += xv; }\n"
"    acc += dl * (s1 + delta * sx); }\n"
"  acc = simd_sum(acc); if (lane == 0) yo[row] = acc; }\n"
"kernel void mv_iq2xxs(TSIG) {\n"
"  PROLOGUE\n"
"  device const uchar *base = w + ulong(row) * a.rowBytes; uint nb = a.cols / 256; uint ib = lane >> 2, grp = lane & 3; float acc = 0;\n"
"  for (uint b = 0; b < nb; b++) {\n"
"    device const uchar *blk = base + ulong(b) * 66; float d = h2f(blk); device const uchar *q = blk + 2 + 8*ib; uint a1 = rd32(q + 4);\n"
"    float db = d * (0.5f + float(a1 >> 28)) * 0.25f; ulong g = iq2xxs[q[grp]]; uchar sg = ksigns[(a1 >> (7*grp)) & 127];\n"
"    uint xo = b * 256 + ib * 32 + grp * 8; float s = 0; for (uint j = 0; j < 8; j++) s += float(uchar(g >> (8*j))) * ((sg & (1u << j)) ? -xs[xo + j] : xs[xo + j]);\n"
"    acc += db * s; }\n"
"  acc = simd_sum(acc); if (lane == 0) yo[row] = acc; }\n"
"kernel void mv_iq2xs(TSIG) {\n"
"  PROLOGUE\n"
"  device const uchar *base = w + ulong(row) * a.rowBytes; uint nb = a.cols / 256; uint ib = lane >> 2, grp = lane & 3; float acc = 0;\n"
"  for (uint b = 0; b < nb; b++) {\n"
"    device const uchar *blk = base + ulong(b) * 74; float d = h2f(blk); uint sc = blk[66 + ib]; float db = d * (0.5f + float((sc >> (grp < 2 ? 0 : 4)) & 0xf)) * 0.25f;\n"
"    uint qv = rd16(blk + 2 + 2*(4*ib + grp)); ulong g = iq2xs[qv & 511]; uchar sg = ksigns[qv >> 9];\n"
"    uint xo = b * 256 + ib * 32 + grp * 8; float s = 0; for (uint j = 0; j < 8; j++) s += float(uchar(g >> (8*j))) * ((sg & (1u << j)) ? -xs[xo + j] : xs[xo + j]);\n"
"    acc += db * s; }\n"
"  acc = simd_sum(acc); if (lane == 0) yo[row] = acc; }\n";

typedef struct { uint32_t type, cols, rows, rowBytes; } Args;
typedef struct { void *base; size_t len; id<MTLBuffer> buf; } Region;

static id<MTLDevice> dev; static id<MTLCommandQueue> queue; static id<MTLComputePipelineState> pso, pso_q4k, pso_q5k, pso_q8, pso_f32, pso_f16, pso_bf16, pso_iq1s, pso_iq1m, pso_iq2xxs, pso_iq2xs;
static id<MTLBuffer> bIq1, bIq2xxs, bIq2xs, bKsigns, bKv4, bKvfp4;
static id<MTLBuffer> bx, by, bwcopy; static size_t cap_x, cap_y, cap_copy;
static Region regions[4096]; static size_t nregions; static int inited = -1;

static bool supports(uint32_t t) {
    switch (t) { case 0: case 1: case 30: case 2: case 3: case 6: case 7: case 8: case 10: case 11: case 12: case 13: case 14: case 16: case 17: case 19: case 20: case 23: case 29: case 39: return true; default: return false; }
}
bool lmq_gpu_supports(uint32_t t) { return supports(t); }

static void init_once(void) {
    if (inited >= 0) return;
    inited = 0;
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSource) options:nil error:&err];
        id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"matvec"] : nil;
        if (!fn) { fprintf(stderr, "metal: kernel compile failed: %s\n", err.localizedDescription.UTF8String); return; }
        pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        struct { const char *n; id<MTLComputePipelineState> __strong *p; } opt[] = { {"mv_q4k", &pso_q4k}, {"mv_q5k", &pso_q5k}, {"mv_q8", &pso_q8}, {"mv_f32", &pso_f32}, {"mv_f16", &pso_f16}, {"mv_bf16", &pso_bf16}, {"mv_iq1s", &pso_iq1s}, {"mv_iq1m", &pso_iq1m}, {"mv_iq2xxs", &pso_iq2xxs}, {"mv_iq2xs", &pso_iq2xs} };
        for (size_t i = 0; i < sizeof opt / sizeof *opt; i++) { id<MTLFunction> f2 = [lib newFunctionWithName:@(opt[i].n)]; *opt[i].p = f2 ? [dev newComputePipelineStateWithFunction:f2 error:&err] : nil; if (!*opt[i].p) { fprintf(stderr, "metal: %s failed\n", opt[i].n); return; } }
        queue = [dev newCommandQueue];
        if (!pso || !queue) return;
        bIq1 = [dev newBufferWithBytes:lmq_iq1s_grid length:sizeof lmq_iq1s_grid options:MTLResourceStorageModeShared];
        bIq2xxs = [dev newBufferWithBytes:lmq_iq2xxs_grid length:sizeof lmq_iq2xxs_grid options:MTLResourceStorageModeShared];
        bIq2xs = [dev newBufferWithBytes:lmq_iq2xs_grid length:sizeof lmq_iq2xs_grid options:MTLResourceStorageModeShared];
        bKsigns = [dev newBufferWithBytes:lmq_ksigns_iq2xs length:sizeof lmq_ksigns_iq2xs options:MTLResourceStorageModeShared];
        static const int8_t kv4[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
        bKv4 = [dev newBufferWithBytes:kv4 length:sizeof kv4 options:MTLResourceStorageModeShared];
        bKvfp4 = [dev newBufferWithBytes:lmq_kvalues_fp4 length:sizeof lmq_kvalues_fp4 options:MTLResourceStorageModeShared];
        if (!bIq1 || !bIq2xxs || !bIq2xs || !bKsigns || !bKv4 || !bKvfp4) return;
        inited = 1;
    }
}

bool lmq_gpu_available(void) { init_once(); return inited == 1; }
size_t lmq_gpu_scratch_bytes(void) { return cap_x + cap_y + cap_copy + sizeof lmq_iq1s_grid + sizeof lmq_iq2xxs_grid + sizeof lmq_iq2xs_grid + 4096; }

bool lmq_gpu_register_region(const void *base, size_t length) {
    init_once();
    if (inited != 1) return false;
    size_t pg = (size_t)getpagesize();
    if (((uintptr_t)base % pg) || (length % pg)) return false;
    size_t chunk = (size_t)dev.maxBufferLength; if (chunk > (1ull << 30)) chunk = 1ull << 30; chunk -= chunk % pg;
    @autoreleasepool {
        for (size_t off = 0; off < length; off += chunk) {
            size_t n = length - off < chunk ? length - off : chunk;
            if (nregions >= sizeof regions / sizeof *regions) return false;
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:(char *)base + off length:n options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) return false;
            regions[nregions++] = (Region){ (char *)base + off, n, b };
        }
    }
    return true;
}

static bool find_region(const uint8_t *p, size_t span, id<MTLBuffer> *buf, size_t *offset) {
    for (size_t i = 0; i < nregions; i++)
        if ((const char *)p >= (const char *)regions[i].base && (const char *)p + span <= (const char *)regions[i].base + regions[i].len) { *buf = regions[i].buf; *offset = (size_t)((const char *)p - (const char *)regions[i].base); return true; }
    return false;
}

static bool ensure(id<MTLBuffer> __strong *b, size_t *cap, size_t need) {
    if (*cap >= need) return true;
    id<MTLBuffer> n = [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    if (!n) return false;
    *b = n; *cap = need; return true;
}

bool lmq_gpu_matvec(uint32_t type, uint64_t rows, uint64_t cols, const uint8_t *data, const float *x, float *y) {
    init_once();
    if (inited != 1 || !supports(type) || !rows || !cols || rows > UINT32_MAX || cols > UINT32_MAX) return false;
    size_t rb = lmq_gguf_row_bytes(type, cols), be = lmq_gguf_block_elems(type);
    if (!rb || !be) return false;
    size_t span = rb * (size_t)rows;
    @autoreleasepool {
        id<MTLBuffer> wb = nil; size_t woff = 0;
        if (!find_region(data, span, &wb, &woff)) {
            if (!ensure(&bwcopy, &cap_copy, span)) return false;
            memcpy(bwcopy.contents, data, span); wb = bwcopy; woff = 0;
        }
        if (!ensure(&bx, &cap_x, cols * 4) || !ensure(&by, &cap_y, rows * 4)) return false;
        memcpy(bx.contents, x, cols * 4);
        Args a = { type, (uint32_t)cols, (uint32_t)rows, (uint32_t)rb };
        uint32_t blk[2] = { (uint32_t)be, (uint32_t)(rb / (cols / be)) };
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        id<MTLComputePipelineState> use = type == 12 ? pso_q4k : type == 13 ? pso_q5k : type == 8 ? pso_q8 : type == 0 ? pso_f32 : type == 1 ? pso_f16 : type == 30 ? pso_bf16 : type == 19 ? pso_iq1s : type == 29 ? pso_iq1m : type == 16 ? pso_iq2xxs : type == 17 ? pso_iq2xs : pso;
        [e setComputePipelineState:use];
        [e setBuffer:wb offset:woff atIndex:0]; [e setBytes:&a length:sizeof a atIndex:1];
        [e setBuffer:bx offset:0 atIndex:2]; [e setBuffer:by offset:0 atIndex:3];
        [e setBuffer:bIq1 offset:0 atIndex:4]; [e setBuffer:bIq2xxs offset:0 atIndex:5]; [e setBuffer:bIq2xs offset:0 atIndex:6];
        [e setBuffer:bKsigns offset:0 atIndex:7]; [e setBuffer:bKv4 offset:0 atIndex:8]; [e setBuffer:bKvfp4 offset:0 atIndex:9];
        [e setBytes:blk length:sizeof blk atIndex:10];
        [e dispatchThreadgroups:MTLSizeMake((rows + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        memcpy(y, by.contents, rows * 4);
    }
    return true;
}
