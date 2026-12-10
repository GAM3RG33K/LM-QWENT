// Engine kernels (appended after the llama.cpp kernels in one library). All activations are float32.
// Reductions use simd_sum plus one threadgroup array; threadgroups are at most 256 threads (8 simdgroups).

static inline float lmq_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float lmq_silu(float x) { return x / (1.0f + exp(-x)); }

static inline float lmq_tg_sum(float v, threadgroup float *sh, ushort tid, ushort nthreads, ushort lane, ushort sg) {
    v = simd_sum(v);
    if (lane == 0) sh[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ushort nsg = (nthreads + 31) / 32;
    float r = 0;
    for (ushort i = 0; i < nsg; i++) r += sh[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// ---- hyper-connection ----

struct hc_norm_args { uint E; uint hc; float eps; };
// one threadgroup per stream: out = x * rsqrt(mean(x^2) + eps) * gamma
kernel void lmq_hc_norm(constant hc_norm_args &a [[buffer(0)]], device const float *x_ [[buffer(1)]], device const float *gamma [[buffer(2)]], device float *out_ [[buffer(3)]],
                        uint3 sg2 [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort3 ntgv [[threads_per_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const ushort ntg = ntgv.x;
    threadgroup float sh[8];
    const uint s = sg2.x; const size_t tok = (size_t)sg2.y * a.hc * a.E;     // token index in grid y
    device const float *x = x_ + tok; device float *out = out_ + tok;
    device const float *xs = x + (size_t)s * a.E;
    float ss = 0;
    for (uint e = tid; e < a.E; e += ntg) ss += xs[e] * xs[e];
    ss = lmq_tg_sum(ss, sh, tid, ntg, lane, sg);
    const float scale = 1.0f / sqrt(ss / (float)a.E + a.eps);
    for (uint e = tid; e < a.E; e += ntg) out[(size_t)s * a.E + e] = xs[e] * scale * gamma[(size_t)s * a.E + e];
}

struct hc_low_args { uint L; uint hc; uint has_inject; };
// lo[0..L) = silu(lo / hc); inject[s] = lo[L + s] / hc
kernel void lmq_hc_lowrank(constant hc_low_args &a [[buffer(0)]], device float *lo_ [[buffer(1)]], device float *inject_ [[buffer(2)]], device float *act_ [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint i = g.x; device float *lo = lo_ + (size_t)g.y * (a.L + a.hc); device float *inject = inject_ + (size_t)g.y * a.hc; device float *act = act_ + (size_t)g.y * a.L;
    if (i < a.L) act[i] = lmq_silu(lo[i] / (float)a.hc);
    else if (a.has_inject && i < a.L + a.hc) inject[i - a.L] = lo[i] / (float)a.hc;
}

struct hc_out_args { uint E; uint hc; };
// mixed[e] = sum_s xn[s*E+e] * sigmoid(gate[s*E+e]) / hc
kernel void lmq_hc_out(constant hc_out_args &a [[buffer(0)]], device const float *xn_ [[buffer(1)]], device const float *gate_ [[buffer(2)]], device float *mixed_ [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint e = g.x; if (e >= a.E) return;
    device const float *xn = xn_ + (size_t)g.y * a.hc * a.E; device const float *gate = gate_ + (size_t)g.y * a.hc * a.E; device float *mixed = mixed_ + (size_t)g.y * a.E;
    float acc = 0;
    for (uint s = 0; s < a.hc; s++) acc += xn[(size_t)s * a.E + e] * lmq_sigmoid(gate[(size_t)s * a.E + e]);
    mixed[e] = acc / (float)a.hc;
}

// streams[s][e] += block[e] * 2 * sigmoid(inject[s])
kernel void lmq_hc_combine(constant hc_out_args &a [[buffer(0)]], device float *streams_ [[buffer(1)]], device const float *blk_ [[buffer(2)]], device const float *inject_ [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint i = g.x; if (i >= a.E * a.hc) return;
    device float *streams = streams_ + (size_t)g.y * a.E * a.hc; device const float *blk = blk_ + (size_t)g.y * a.E; device const float *inject = inject_ + (size_t)g.y * a.hc;
    const uint s = i / a.E, e = i % a.E;
    streams[i] += blk[e] * (2.0f * lmq_sigmoid(inject[s]));
}

// ---- gated delta-net ----

struct gdn_conv_args { uint C; uint K; };
// causal depthwise conv over the K-1 history values and the new one, silu, then shift the history
kernel void lmq_gdn_conv(constant gdn_conv_args &a [[buffer(0)]], device const float *qkvz [[buffer(1)]], device float *hist [[buffer(2)]], device const float *convw [[buffer(3)]], device float *conv [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    if (c >= a.C) return;
    float acc = 0;
    for (uint k = 0; k < a.K; k++) {
        const float v = k == a.K - 1 ? qkvz[c] : hist[(size_t)k * a.C + c];
        acc += v * convw[(size_t)c * a.K + k];
    }
    conv[c] = lmq_silu(acc);
    for (uint k = 0; k + 2 < a.K; k++) hist[(size_t)k * a.C + c] = hist[(size_t)(k + 1) * a.C + c];
    hist[(size_t)(a.K - 2) * a.C + c] = qkvz[c];
}

struct gdn_l2_args { uint D; float eps; uint C; };
// one threadgroup per q/k head: v /= sqrt(sum v^2 + eps)
kernel void lmq_gdn_l2(constant gdn_l2_args &a [[buffer(0)]], device float *conv_ [[buffer(1)]], uint3 hg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort3 ntgv [[threads_per_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const ushort ntg = ntgv.x;
    threadgroup float sh[8];
    const uint h = hg.x; device float *conv = conv_ + (size_t)hg.y * a.C;
    device float *v = conv + (size_t)h * a.D;
    float ss = 0;
    for (uint i = tid; i < a.D; i += ntg) ss += v[i] * v[i];
    ss = lmq_tg_sum(ss, sh, tid, ntg, lane, sg);
    const float inv = 1.0f / sqrt(ss + a.eps);
    for (uint i = tid; i < a.D; i += ntg) v[i] *= inv;
}

struct gdn_delta_args { uint Hk; uint Hv; float scale; };
// One threadgroup (4 simdgroups) per value head. State M[j][i] (row j contiguous, D = 128): per row one simdgroup holds
// four floats per lane: decay, read-out against k, delta, rank-1 update, read-out against q, write back.
kernel void lmq_gdn_delta(constant gdn_delta_args &a [[buffer(0)]], device const float *conv [[buffer(1)]], device const float *ba [[buffer(2)]], device const float *dt_bias [[buffer(3)]], device const float *amul [[buffer(4)]],
                          device float *S [[buffer(5)]], device float *o [[buffer(6)]], uint h [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint D = 128;
    device const float *q = conv, *k = conv + (size_t)a.Hk * D, *v = conv + (size_t)2 * a.Hk * D;
    const float beta = lmq_sigmoid(ba[h]);
    const float x = ba[a.Hv + h] + dt_bias[h];
    const float sp = x > 20.0f ? x : log(1.0f + exp(x));
    const float eg = exp(sp * amul[h]);
    const uint kh = h % a.Hk;
    const float4 k4 = ((device const float4 *)(k + (size_t)kh * D))[lane];
    const float4 q4 = ((device const float4 *)(q + (size_t)kh * D))[lane];
    device const float *vh = v + (size_t)h * D;
    device float *M = S + (size_t)h * D * D;
    for (uint j = sg; j < D; j += 4) {
        device float4 *row = (device float4 *)(M + (size_t)j * D);
        float4 r = row[lane] * eg;
        const float sk = simd_sum(dot(r, k4));
        const float delta = (vh[j] - sk) * beta;
        r += delta * k4;
        row[lane] = r;
        const float so = simd_sum(dot(r, q4));
        if (lane == 0) o[(size_t)h * D + j] = so * a.scale;
    }
}

struct gdn_gnorm_args { uint D; float eps; uint zoff; uint Z; uint zstride; };
// per value head: o = o * rsqrt(mean(o^2) + eps) * norm[i] * sigmoid(z[i])   (z = qkvz + C)
kernel void lmq_gdn_gnorm(constant gdn_gnorm_args &a [[buffer(0)]], device float *o_ [[buffer(1)]], device const float *z_ [[buffer(2)]], device const float *norm [[buffer(3)]], uint3 hg [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]], ushort3 ntgv [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const ushort ntg = ntgv.x;
    threadgroup float sh[8];
    const uint h = hg.x; device float *o = o_ + (size_t)hg.y * a.Z; device const float *z = z_ + (size_t)hg.y * a.zstride;
    device float *oh = o + (size_t)h * a.D;
    float ss = 0;
    for (uint i = tid; i < a.D; i += ntg) ss += oh[i] * oh[i];
    ss = lmq_tg_sum(ss, sh, tid, ntg, lane, sg);
    const float inv = 1.0f / sqrt(ss / (float)a.D + a.eps);
    for (uint i = tid; i < a.D; i += ntg) oh[i] = oh[i] * inv * norm[i] * lmq_sigmoid(z[(size_t)h * a.D + i]);
}

// ---- attention ----

struct attn_prep_args { uint H; uint KH; uint D; uint rope_dims; float base; float eps; uint pos; uint rp_t; uint rp_h; uint rp_w; uint sec_h; uint sec_w; uint kv_half; uint PG; };
// KV pages: [K plane: PG rows | V plane: PG rows] of KH*D elements, pages back to back
static inline uint lmq_kidx(uint p, uint kh, uint i, uint PG, uint KH, uint D) { return (p / PG) * (2 * PG * KH * D) + (p % PG) * (KH * D) + kh * D + i; }
static inline uint lmq_vidx(uint p, uint kh, uint i, uint PG, uint KH, uint D) { return lmq_kidx(p, kh, i, PG, KH, D) + PG * KH * D; }
// Key/value access for the three storage modes: 0 float, 1 half, 2 int8 with a half scale per 32 values (page: [K int8 | V int8 | K scales | V scales]).
static inline float lmq_kv_get(device const void *c, uint mode, uint which, uint p, uint kh, uint i, uint PG, uint KH, uint D) {
    if (mode < 2) {
        const uint idx = lmq_kidx(p, kh, i, PG, KH, D) + which * PG * KH * D;
        return mode ? (float)((device const half *)c)[idx] : ((device const float *)c)[idx];
    }
    const uint row = KH * D, pp = p % PG;
    device const char *pg = (device const char *)c + (ulong)(p / PG) * (ulong)(2 * PG * row + 4 * PG * (row / 32));
    const float sc = (float)((device const half *)(pg + 2 * PG * row))[which * PG * (row / 32) + pp * (row / 32) + kh * (D / 32) + i / 32];
    return (float)((device const char *)pg)[which * PG * row + pp * row + kh * D + i] * sc;
}
// All 32 lanes of a simdgroup must call this together with the 32 consecutive values i0..i0+31 of one row (the q8 mode takes the block's largest magnitude).
static inline void lmq_kv_put(device void *c, uint mode, uint which, uint p, uint kh, uint i, float v, uint PG, uint KH, uint D) {
    if (mode < 2) { const uint idx = lmq_kidx(p, kh, i, PG, KH, D) + which * PG * KH * D; if (mode) ((device half *)c)[idx] = (half)v; else ((device float *)c)[idx] = v; return; }
    const float m = simd_max(fabs(v));
    const half sh = (half)(m / 127.0f); const float sc = (float)sh, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    const uint row = KH * D, pp = p % PG;
    device char *pg = (device char *)c + (ulong)(p / PG) * (ulong)(2 * PG * row + 4 * PG * (row / 32));
    pg[which * PG * row + pp * row + kh * D + i] = (char)clamp(rint(v * inv), -127.0f, 127.0f);
    if ((i & 31) == 0) ((device half *)(pg + 2 * PG * row))[which * PG * (row / 32) + pp * (row / 32) + kh * (D / 32) + i / 32] = sh;
}
static inline void lmq_store_kv(device void *cache, uint idx, float v, uint half_) {
    if (half_) ((device half *)cache)[idx] = (half)v; else ((device float *)cache)[idx] = v;
}
// One threadgroup per head (H query heads, then KH key heads): rms norm, interleaved M-RoPE, cache write.
// qf rows: [h][q(D) | gate(D)]; q out: qo[h*D..]. K rows go to kc[pos][kh][D], V to vc.
kernel void lmq_attn_prep(constant attn_prep_args &a [[buffer(0)]], device const float *qf [[buffer(1)]], device const float *kn [[buffer(2)]], device const float *vn [[buffer(3)]],
                          device const float *qnorm [[buffer(4)]], device const float *knorm [[buffer(5)]], device float *qo [[buffer(6)]], device void *kc [[buffer(7)]], device void *vc [[buffer(8)]],
                          uint g [[threadgroup_position_in_grid]], ushort tid [[thread_position_in_threadgroup]], ushort ntg [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float buf[512];
    const bool is_q = g < a.H;
    const uint head = is_q ? g : g - a.H;
    device const float *src = is_q ? qf + (size_t)head * a.D * 2 : kn + (size_t)head * a.D;
    device const float *gam = is_q ? qnorm : knorm;
    float ss = 0;
    for (uint i = tid; i < a.D; i += ntg) { float v = src[i]; buf[i] = v; ss += v * v; }
    ss = lmq_tg_sum(ss, sh, tid, ntg, lane, sg);
    const float inv = 1.0f / sqrt(ss / (float)a.D + a.eps);
    for (uint i = tid; i < a.D; i += ntg) buf[i] = buf[i] * inv * gam[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_ = a.rope_dims / 2;
    const float scale = pow(a.base, -2.0f / (float)a.rope_dims);
    const bool plain = a.rp_t == a.rp_h && a.rp_h == a.rp_w;
    for (uint i = tid; i < a.D; i += ntg) {
        float val = buf[i];
        if (i < a.rope_dims) {
            const uint p = i < half_ ? i : i - half_;
            // theta = position * scale^p along the chosen axis (the same ladder for every axis)
            float pos_axis = (float)a.rp_t;
            if (!plain) {
                if (p % 3 == 1 && p < 3 * a.sec_h) pos_axis = (float)a.rp_h;
                else if (p % 3 == 2 && p < 3 * a.sec_w) pos_axis = (float)a.rp_w;
            }
            float theta = pos_axis;
            for (uint j = 0; j < p; j++) theta *= scale;       // repeated multiplication, as the reference rotation
            const float c = cos(theta), s = sin(theta);
            const float x0 = buf[p], x1 = buf[p + half_];
            val = i < half_ ? x0 * c - x1 * s : x0 * s + x1 * c;
        }
        if (is_q) qo[(size_t)head * a.D + i] = val;
        else {
            lmq_kv_put(kc, a.kv_half, 0, a.pos, head, i, val, a.PG, a.KH, a.D);
            lmq_kv_put(kc, a.kv_half, 1, a.pos, head, i, vn[(size_t)head * a.D + i], a.PG, a.KH, a.D);
        }
    }
}

struct attn_dec_args { uint H; uint KH; uint D; uint n; uint kv_half; uint PG; };

// Fast paths for the int8 storage mode (2): the row pointers are worked out once per position instead of once per element, and a
// block of 32 values shares one scale, so a dot product is integer-valued sums scaled per block.
static inline device const char *lmq_q8_row(device const void *c, uint which, uint p, uint kh, uint PG, uint KH, uint D) {
    const uint row = KH * D;
    return (device const char *)c + (ulong)(p / PG) * (ulong)(2 * PG * row + 4 * PG * (row / 32)) + (ulong)which * PG * row + (ulong)(p % PG) * row + kh * D;
}
static inline device const half *lmq_q8_scales(device const void *c, uint which, uint p, uint kh, uint PG, uint KH, uint D) {
    const uint row = KH * D;
    return (device const half *)((device const char *)c + (ulong)(p / PG) * (ulong)(2 * PG * row + 4 * PG * (row / 32)) + (ulong)2 * PG * row) + (ulong)which * PG * (row / 32) + (ulong)(p % PG) * (row / 32) + kh * (D / 32);
}
// q (threadgroup floats, D of them) . key row of position p
static inline float lmq_q8_kdot(device const void *kc, uint p, uint kh, threadgroup const float *qs, uint PG, uint KH, uint D) {
    device const char4 *kq = (device const char4 *)lmq_q8_row(kc, 0, p, kh, PG, KH, D);
    device const half *ks = lmq_q8_scales(kc, 0, p, kh, PG, KH, D);
    threadgroup const float4 *q4 = (threadgroup const float4 *)qs;
    float acc = 0;
    for (uint b = 0; b < D / 32; b++) {
        float4 s4 = 0;
        for (uint j = 0; j < 8; j++) s4 += float4(kq[b * 8 + j]) * q4[b * 8 + j];
        acc += (s4.x + s4.y + s4.z + s4.w) * (float)ks[b];
    }
    return acc;
}
static inline float lmq_load_kv(device const void *cache, uint idx, uint half_) { return half_ ? (float)((device const half *)cache)[idx] : ((device const float *)cache)[idx]; }
// One threadgroup (256 threads) per query head: dense causal softmax attention over n cached positions, times sigmoid(gate).
kernel void lmq_attn_decode(constant attn_dec_args &a [[buffer(0)]], device const float *qo [[buffer(1)]], device const void *kc [[buffer(2)]], device const void *vc [[buffer(3)]], device const float *qf [[buffer(4)]], device float *out [[buffer(5)]],
                            uint h [[threadgroup_position_in_grid]], ushort tid [[thread_position_in_threadgroup]], ushort ntg [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sc[2048];
    threadgroup float qs[512];
    threadgroup float sh[8];
    const uint group = a.H / a.KH, kh = h / group;
    for (uint i = tid; i < a.D; i += ntg) qs[i] = qo[(size_t)h * a.D + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 1.0f / sqrt((float)a.D);
    float mx = -INFINITY;
    for (uint p = tid; p < a.n; p += ntg) {
        float dot_ = 0;
        if (a.kv_half == 2) dot_ = lmq_q8_kdot(kc, p, kh, qs, a.PG, a.KH, a.D);
        else for (uint i = 0; i < a.D; i++) dot_ += qs[i] * lmq_kv_get(kc, a.kv_half, 0, p, kh, i, a.PG, a.KH, a.D);
        const float s = dot_ * scale;
        sc[p] = s; mx = max(mx, s);
    }
    mx = simd_max(mx);
    if (lane == 0) sh[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m2 = -INFINITY; for (ushort i = 0; i < (ntg + 31) / 32; i++) m2 = max(m2, sh[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint p = tid; p < a.n; p += ntg) { const float e = exp(sc[p] - m2); sc[p] = e; sum += e; }
    sum = lmq_tg_sum(sum, sh, tid, ntg, lane, sg);
    const float invs = 1.0f / sum;
    for (uint d = tid; d < a.D; d += ntg) {
        float acc = 0;
        if (a.kv_half == 2) { for (uint p = 0; p < a.n; p++) acc += sc[p] * (float)lmq_q8_row(vc, 1, p, kh, a.PG, a.KH, a.D)[d] * (float)lmq_q8_scales(vc, 1, p, kh, a.PG, a.KH, a.D)[d / 32]; }
        else for (uint p = 0; p < a.n; p++) acc += sc[p] * lmq_kv_get(vc, a.kv_half, 1, p, kh, d, a.PG, a.KH, a.D);
        out[(size_t)h * a.D + d] = acc * invs * lmq_sigmoid(qf[(size_t)h * a.D * 2 + a.D + d]);
    }
}

// ---- MoE ----

// h[i] = silu(g[i]) * u[i]
kernel void lmq_swiglu(constant uint &n [[buffer(0)]], device const float *g [[buffer(1)]], device const float *u [[buffer(2)]], device float *h [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < n) h[i] = lmq_silu(g[i]) * u[i];
}

struct moe_comb_args { uint E; uint hc; uint U; uint has_shared; };
// out[e] = sum_k w[k] * y[k][e] (+ ys[e] * sigmoid(gate)); streams[s][e] += out[e] * 2 * sigmoid(inject[s])
kernel void lmq_moe_combine(constant moe_comb_args &a [[buffer(0)]], device const float *y [[buffer(1)]], device const float *w [[buffer(2)]], device const float *ys [[buffer(3)]], device const float *gate [[buffer(4)]],
                            device float *streams [[buffer(5)]], device const float *inject [[buffer(6)]], uint e [[thread_position_in_grid]]) {
    if (e >= a.E) return;
    float acc = 0;
    for (uint k = 0; k < a.U; k++) acc += w[k] * y[(size_t)k * a.E + e];
    if (a.has_shared) acc += ys[e] * lmq_sigmoid(gate[0]);
    for (uint s = 0; s < a.hc; s++) streams[(size_t)s * a.E + e] += acc * (2.0f * lmq_sigmoid(inject[s]));
}

// ---- sparse-attention indexer keys (kept up to date while attention itself runs dense) ----

struct attn_idx_args { uint ID; uint KP; uint pos; uint rope_dims; float base; float eps; uint kv_half; uint rp_t; };
// one threadgroup of ID (=128) threads: store the raw key in the ring, and when a block completes pool it
// (mean, rms norm, rotation at the t position of the block's first slot, half rounding)
kernel void lmq_attn_idx(constant attn_idx_args &a [[buffer(0)]], device const float *rawk [[buffer(1)]], device float *ring [[buffer(2)]], device float *pooled [[buffer(3)]], device uint *slot_t [[buffer(4)]], device const float *knorm [[buffer(5)]],
                         ushort tid [[thread_position_in_threadgroup]], ushort ntg [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float buf[256];
    if (tid == 0) slot_t[a.pos] = a.rp_t;
    for (uint i = tid; i < a.ID; i += ntg) {
        float v = rawk[i];
        if (a.kv_half) v = (float)(half)v;
        ring[(a.pos % a.KP) * a.ID + i] = v;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if ((a.pos + 1) % a.KP != 0) return;
    const uint j = a.pos / a.KP;
    float ss = 0;
    for (uint i = tid; i < a.ID; i += ntg) {
        float s = 0;
        for (uint m = 0; m < a.KP; m++) s += ring[m * a.ID + i];
        const float v = s / (float)a.KP;
        buf[i] = v; ss += v * v;
    }
    ss = lmq_tg_sum(ss, sh, tid, ntg, lane, sg);
    const float inv = 1.0f / sqrt(ss / (float)a.ID + a.eps);
    for (uint i = tid; i < a.ID; i += ntg) buf[i] = buf[i] * inv * knorm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_ = a.rope_dims / 2;
    const float scale = pow(a.base, -2.0f / (float)a.rope_dims);
    const float t0 = (float)slot_t[j * a.KP];
    for (uint i = tid; i < a.ID; i += ntg) {
        float val = buf[i];
        if (i < a.rope_dims) {
            const uint p = i < half_ ? i : i - half_;
            float theta = t0; for (uint q = 0; q < p; q++) theta *= scale;
            const float c = cos(theta), s = sin(theta);
            const float x0 = buf[p], x1 = buf[p + half_];
            val = i < half_ ? x0 * c - x1 * s : x0 * s + x1 * c;
        }
        if (a.kv_half) val = (float)(half)val;
        pooled[j * a.ID + i] = val;
    }
}

// ---- token-batched kernels (prefill) ----

struct gdn_convn_args { uint C; uint K; uint N; uint qstride; uint cstride; };
// per channel, tokens in order: conv + silu from a register window of the history, history written back at the end
kernel void lmq_gdn_conv_n(constant gdn_convn_args &a [[buffer(0)]], device const float *qkvz [[buffer(1)]], device float *hist [[buffer(2)]], device const float *convw [[buffer(3)]], device float *conv [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    if (c >= a.C) return;
    float w[7];                                           // K - 1 <= 7 history values
    for (uint k = 0; k + 1 < a.K; k++) w[k] = hist[(size_t)k * a.C + c];
    for (uint t = 0; t < a.N; t++) {
        const float nv = qkvz[(size_t)t * a.qstride + c];
        float acc = 0;
        for (uint k = 0; k + 1 < a.K; k++) acc += w[k] * convw[(size_t)c * a.K + k];
        acc += nv * convw[(size_t)c * a.K + a.K - 1];
        conv[(size_t)t * a.cstride + c] = lmq_silu(acc);
        for (uint k = 0; k + 2 < a.K; k++) w[k] = w[k + 1];
        w[a.K - 2] = nv;
    }
    for (uint k = 0; k + 1 < a.K; k++) hist[(size_t)k * a.C + c] = w[k];
}

struct gdn_deltan_args { uint Hk; uint Hv; float scale; uint N; uint cstride; uint bastride; uint ostride; };
// One threadgroup (8 simdgroups) per value head. Each simdgroup owns 16 state rows kept in registers across all tokens
// (rows are independent given q, k, v), so the state is read once and written once per block.
kernel void lmq_gdn_delta_n(constant gdn_deltan_args &a [[buffer(0)]], device const float *conv [[buffer(1)]], device const float *ba [[buffer(2)]], device const float *dt_bias [[buffer(3)]], device const float *amul [[buffer(4)]],
                            device float *S [[buffer(5)]], device float *o [[buffer(6)]], uint h [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint D = 128;
    const uint kh = h % a.Hk;
    device float *M = S + (size_t)h * D * D;
    float4 rows[16];
    for (uint r = 0; r < 16; r++) rows[r] = ((device float4 *)(M + (size_t)(sg * 16 + r) * D))[lane];
    for (uint t = 0; t < a.N; t++) {
        device const float *cv = conv + (size_t)t * a.cstride;
        device const float *q = cv, *k = cv + (size_t)a.Hk * D, *v = cv + (size_t)2 * a.Hk * D;
        device const float *bat = ba + (size_t)t * a.bastride;
        const float beta = lmq_sigmoid(bat[h]);
        const float x = bat[a.Hv + h] + dt_bias[h];
        const float sp = x > 20.0f ? x : log(1.0f + exp(x));
        const float eg = exp(sp * amul[h]);
        const float4 k4 = ((device const float4 *)(k + (size_t)kh * D))[lane];
        const float4 q4 = ((device const float4 *)(q + (size_t)kh * D))[lane];
        device const float *vh = v + (size_t)h * D;
        for (uint r = 0; r < 16; r++) {
            const uint j = sg * 16 + r;
            float4 row = rows[r] * eg;
            const float sk = simd_sum(dot(row, k4));
            const float delta = (vh[j] - sk) * beta;
            row += delta * k4;
            rows[r] = row;
            const float so = simd_sum(dot(row, q4));
            if (lane == 0) o[(size_t)t * a.ostride + (size_t)h * D + j] = so * a.scale;
        }
    }
    for (uint r = 0; r < 16; r++) ((device float4 *)(M + (size_t)(sg * 16 + r) * D))[lane] = rows[r];
}

struct attn_prepn_args { uint H; uint KH; uint D; uint rope_dims; float base; float eps; uint pos0; uint sec_h; uint sec_w; uint kv_half; uint PG; uint qfstride; uint knstride; uint qostride; };
// grid (H + KH, N): the same work as lmq_attn_prep for token t at slot pos0 + t with rotary positions rp[t][0..2]
kernel void lmq_attn_prep_n(constant attn_prepn_args &a [[buffer(0)]], device const float *qf_ [[buffer(1)]], device const float *kn_ [[buffer(2)]], device const float *vn_ [[buffer(3)]],
                            device const float *qnorm [[buffer(4)]], device const float *knorm [[buffer(5)]], device float *qo_ [[buffer(6)]], device void *kc [[buffer(7)]], device void *vc [[buffer(8)]], device const uint *rps [[buffer(9)]],
                            uint3 gt [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort3 ntgv [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const ushort ntg = ntgv.x;
    threadgroup float sh[8];
    threadgroup float buf[512];
    const uint g = gt.x, t = gt.y;
    device const float *qf = qf_ + (size_t)t * a.qfstride, *kn = kn_ + (size_t)t * a.knstride, *vn = vn_ + (size_t)t * a.knstride;
    device float *qo = qo_ + (size_t)t * a.qostride;
    const uint pos = a.pos0 + t, rp_t = rps[t * 3], rp_h = rps[t * 3 + 1], rp_w = rps[t * 3 + 2];
    const bool is_q = g < a.H;
    const uint head = is_q ? g : g - a.H;
    device const float *src = is_q ? qf + (size_t)head * a.D * 2 : kn + (size_t)head * a.D;
    device const float *gam = is_q ? qnorm : knorm;
    float ss = 0;
    for (uint i = tid; i < a.D; i += ntg) { float v = src[i]; buf[i] = v; ss += v * v; }
    ss = lmq_tg_sum(ss, sh, tid, ntg, lane, sg);
    const float inv = 1.0f / sqrt(ss / (float)a.D + a.eps);
    for (uint i = tid; i < a.D; i += ntg) buf[i] = buf[i] * inv * gam[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_ = a.rope_dims / 2;
    const float scale = pow(a.base, -2.0f / (float)a.rope_dims);
    const bool plain = rp_t == rp_h && rp_h == rp_w;
    for (uint i = tid; i < a.D; i += ntg) {
        float val = buf[i];
        if (i < a.rope_dims) {
            const uint p = i < half_ ? i : i - half_;
            float pos_axis = (float)rp_t;
            if (!plain) {
                if (p % 3 == 1 && p < 3 * a.sec_h) pos_axis = (float)rp_h;
                else if (p % 3 == 2 && p < 3 * a.sec_w) pos_axis = (float)rp_w;
            }
            float theta = pos_axis;
            for (uint j = 0; j < p; j++) theta *= scale;
            const float c = cos(theta), s = sin(theta);
            const float x0 = buf[p], x1 = buf[p + half_];
            val = i < half_ ? x0 * c - x1 * s : x0 * s + x1 * c;
        }
        if (is_q) qo[(size_t)head * a.D + i] = val;
        else {
            lmq_kv_put(kc, a.kv_half, 0, pos, head, i, val, a.PG, a.KH, a.D);
            lmq_kv_put(kc, a.kv_half, 1, pos, head, i, vn[(size_t)head * a.D + i], a.PG, a.KH, a.D);
        }
    }
}

struct attn_decn_args { uint H; uint KH; uint D; uint pos0; uint kv_half; uint PG; uint qostride; uint qfstride; uint ostride; };
// grid (H, N): token t attends to positions 0 .. pos0 + t
kernel void lmq_attn_decode_n(constant attn_decn_args &a [[buffer(0)]], device const float *qo_ [[buffer(1)]], device const void *kc [[buffer(2)]], device const void *vc [[buffer(3)]], device const float *qf_ [[buffer(4)]], device float *out_ [[buffer(5)]],
                              uint3 ht [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort3 ntgv [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const ushort ntg = ntgv.x;
    threadgroup float sc[2048];
    threadgroup float qs[512];
    threadgroup float sh[8];
    const uint h = ht.x, t = ht.y, n = a.pos0 + t + 1;
    device const float *qo = qo_ + (size_t)t * a.qostride, *qf = qf_ + (size_t)t * a.qfstride; device float *out = out_ + (size_t)t * a.ostride;
    const uint group = a.H / a.KH, kh = h / group;
    for (uint i = tid; i < a.D; i += ntg) qs[i] = qo[(size_t)h * a.D + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 1.0f / sqrt((float)a.D);
    float mx = -INFINITY;
    for (uint p = tid; p < n; p += ntg) {
        float dot_ = 0;
        if (a.kv_half == 2) dot_ = lmq_q8_kdot(kc, p, kh, qs, a.PG, a.KH, a.D);
        else for (uint i = 0; i < a.D; i++) dot_ += qs[i] * lmq_kv_get(kc, a.kv_half, 0, p, kh, i, a.PG, a.KH, a.D);
        const float s = dot_ * scale;
        sc[p] = s; mx = max(mx, s);
    }
    mx = simd_max(mx);
    if (lane == 0) sh[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m2 = -INFINITY; for (ushort i = 0; i < (ntg + 31) / 32; i++) m2 = max(m2, sh[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint p = tid; p < n; p += ntg) { const float e = exp(sc[p] - m2); sc[p] = e; sum += e; }
    sum = lmq_tg_sum(sum, sh, tid, ntg, lane, sg);
    const float invs = 1.0f / sum;
    for (uint d = tid; d < a.D; d += ntg) {
        float acc = 0;
        if (a.kv_half == 2) { for (uint p = 0; p < n; p++) acc += sc[p] * (float)lmq_q8_row(vc, 1, p, kh, a.PG, a.KH, a.D)[d] * (float)lmq_q8_scales(vc, 1, p, kh, a.PG, a.KH, a.D)[d / 32]; }
        else for (uint p = 0; p < n; p++) acc += sc[p] * lmq_kv_get(vc, a.kv_half, 1, p, kh, d, a.PG, a.KH, a.D);
        out[(size_t)h * a.D + d] = acc * invs * lmq_sigmoid(qf[(size_t)h * a.D * 2 + a.D + d]);
    }
}

struct attn_idxn_args { uint ID; uint KP; uint pos0; uint N; uint rope_dims; float base; float eps; uint kv_half; uint rawstride; };
// one threadgroup, tokens in order (ring and pooled keys depend on the previous tokens)
kernel void lmq_attn_idx_n(constant attn_idxn_args &a [[buffer(0)]], device const float *rawk [[buffer(1)]], device float *ring [[buffer(2)]], device float *pooled [[buffer(3)]], device uint *slot_t [[buffer(4)]], device const float *knorm [[buffer(5)]],
                           device const uint *rps [[buffer(6)]], ushort tid [[thread_position_in_threadgroup]], ushort ntg [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[8];
    threadgroup float buf[256];
    const uint half_ = a.rope_dims / 2;
    const float scale = pow(a.base, -2.0f / (float)a.rope_dims);
    for (uint t = 0; t < a.N; t++) {
        const uint pos = a.pos0 + t;
        if (tid == 0) slot_t[pos] = rps[t * 3];
        for (uint i = tid; i < a.ID; i += ntg) {
            float v = rawk[(size_t)t * a.rawstride + i];
            if (a.kv_half) v = (float)(half)v;
            ring[(pos % a.KP) * a.ID + i] = v;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if ((pos + 1) % a.KP != 0) continue;
        const uint j = pos / a.KP;
        float ss = 0;
        for (uint i = tid; i < a.ID; i += ntg) {
            float s = 0;
            for (uint m = 0; m < a.KP; m++) s += ring[m * a.ID + i];
            const float v = s / (float)a.KP;
            buf[i] = v; ss += v * v;
        }
        ss = lmq_tg_sum(ss, sh, tid, ntg, lane, sg);
        const float inv = 1.0f / sqrt(ss / (float)a.ID + a.eps);
        for (uint i = tid; i < a.ID; i += ntg) buf[i] = buf[i] * inv * knorm[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float t0 = (float)slot_t[j * a.KP];
        for (uint i = tid; i < a.ID; i += ntg) {
            float val = buf[i];
            if (i < a.rope_dims) {
                const uint p = i < half_ ? i : i - half_;
                float theta = t0; for (uint q = 0; q < p; q++) theta *= scale;
                const float c = cos(theta), s = sin(theta);
                const float x0 = buf[p], x1 = buf[p + half_];
                val = i < half_ ? x0 * c - x1 * s : x0 * s + x1 * c;
            }
            if (a.kv_half) val = (float)(half)val;
            pooled[j * a.ID + i] = val;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

// ---- MoE helpers for prefill ----

struct gather_args { uint E; uint n; };
// xe[i] = x[tok[i]]
kernel void lmq_gather_rows(constant gather_args &a [[buffer(0)]], device const float *x [[buffer(1)]], device const uint *tok [[buffer(2)]], device float *xe [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= a.E || g.y >= a.n) return;
    xe[(size_t)g.y * a.E + g.x] = x[(size_t)tok[g.y] * a.E + g.x];
}

// y[dst[i]] = ye[i] (rows of E floats; dst = token * U + k)
kernel void lmq_scatter_rows(constant gather_args &a [[buffer(0)]], device const float *ye [[buffer(1)]], device const uint *dst [[buffer(2)]], device float *y [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    if (g.x >= a.E || g.y >= a.n) return;
    y[(size_t)dst[g.y] * a.E + g.x] = ye[(size_t)g.y * a.E + g.x];
}

struct moe_combn_args { uint E; uint hc; uint U; uint has_shared; };
// per token: out[e] = sum_k w[t][k] * y[t][k][e] (+ ys[t][e] * sigmoid(gate[t])); streams[t][s][e] += out * 2 * sigmoid(inject[t][s])
kernel void lmq_moe_combine_n(constant moe_combn_args &a [[buffer(0)]], device const float *y [[buffer(1)]], device const float *w [[buffer(2)]], device const float *ys [[buffer(3)]], device const float *gate [[buffer(4)]],
                              device float *streams [[buffer(5)]], device const float *inject [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    const uint e = g.x, t = g.y; if (e >= a.E) return;
    float acc = 0;
    for (uint k = 0; k < a.U; k++) acc += w[t * a.U + k] * y[((size_t)t * a.U + k) * a.E + e];
    if (a.has_shared) acc += ys[(size_t)t * a.E + e] * lmq_sigmoid(gate[t]);
    for (uint s = 0; s < a.hc; s++) streams[((size_t)t * a.hc + s) * a.E + e] += acc * (2.0f * lmq_sigmoid(inject[t * a.hc + s]));
}

// ---- sparse attention for indexer layers beyond the dense window: indexer query prep, block scores, top-k block selection, gathered attention ----

// Indexer queries: per (head, token) rms norm with the indexer's query norm and plain rotary embedding at the token's text position (as the CPU path).
struct idxq_args { uint ID; uint rope_dims; float base; float eps; uint stride; };
kernel void lmq_attn_idxq_n(constant idxq_args &a [[buffer(0)]], device float *iq [[buffer(1)]], device const float *qnorm [[buffer(2)]], device const uint *rps [[buffer(3)]],
                            uint2 ht [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort2 ntgv [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const ushort ntg = ntgv.x;
    threadgroup float sh[8];
    threadgroup float buf[512];
    device float *v = iq + (size_t)ht.y * a.stride + (size_t)ht.x * a.ID;
    float ss = 0;
    for (uint i = tid; i < a.ID; i += ntg) { const float x = v[i]; buf[i] = x; ss += x * x; }
    ss = lmq_tg_sum(ss, sh, tid, ntg, lane, sg);
    const float inv = 1.0f / sqrt(ss / (float)a.ID + a.eps);
    for (uint i = tid; i < a.ID; i += ntg) buf[i] = buf[i] * inv * qnorm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_ = a.rope_dims / 2;
    const float scale = pow(a.base, -2.0f / (float)a.rope_dims);
    const float pos = (float)rps[ht.y * 3];
    for (uint i = tid; i < a.ID; i += ntg) {
        float val = buf[i];
        if (i < a.rope_dims) {
            const uint p = i < half_ ? i : i - half_;
            float theta = pos; for (uint j = 0; j < p; j++) theta *= scale;
            const float c = cos(theta), s = sin(theta);
            const float x0 = buf[p], x1 = buf[p + half_];
            val = i < half_ ? x0 * c - x1 * s : x0 * s + x1 * c;
        }
        v[i] = val;
    }
}

// score[tt][j] = sum over indexer heads of max(0, <q_h, pooled_j>) / sqrt(ID), for the blocks visible to token t0 + tt (blocks ending at or before its position)
struct idxs_args { uint ID; uint IH; uint KP; uint pos0; uint t0; uint nvmax; float w; uint stride; };
kernel void lmq_idx_scores(constant idxs_args &a [[buffer(0)]], device const float *iq [[buffer(1)]], device const float *pooled [[buffer(2)]], device float *scores [[buffer(3)]],
                           uint2 gt [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t = a.t0 + gt.y, j = gt.x * 128 + tid;
    const uint nv = (a.pos0 + t + 1) / a.KP;
    if (j >= nv) return;
    device const float *pk = pooled + (size_t)j * a.ID;
    float s = 0;
    for (uint h = 0; h < a.IH; h++) {
        device const float *q = iq + (size_t)t * a.stride + (size_t)h * a.ID;
        float d = 0; for (uint i = 0; i < a.ID; i++) d += q[i] * pk[i];
        if (d > 0) s += d * a.w;
    }
    scores[(size_t)gt.y * a.nvmax + j] = s;
}

// Top `top` blocks by score (equal scores prefer the lower block), emitted as ascending positions followed by the positions of the unfinished last block.
// Scores are never negative, so their bit patterns order like the values. One threadgroup of 1024 threads per token.
struct topk_args { uint KP; uint top; uint pos0; uint t0; uint nvmax; uint selstride; };
static inline uint lmq_tg_scan(uint v, threadgroup uint *sh, ushort tid, ushort lane, ushort sg, thread uint &total) {
    const uint inc = simd_prefix_inclusive_sum(v);
    if (lane == 31) sh[sg] = inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0; total = 0;
    for (ushort i = 0; i < 32; i++) { const uint x = sh[i]; if (i < sg) base += x; total += x; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return base + inc - v;       // exclusive prefix over the threadgroup
}
kernel void lmq_idx_topk(constant topk_args &a [[buffer(0)]], device const float *scores [[buffer(1)]], device uint *sel [[buffer(2)]], device uint *nsel [[buffer(3)]],
                         uint gt [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint NT = 1024;
    threadgroup uint sh[32];
    const uint t = a.t0 + gt, pos = a.pos0 + t, nv = (pos + 1) / a.KP;
    device uint *out = sel + (size_t)t * a.selstride;
    device const float *sc = scores + (size_t)gt * a.nvmax;
    if (nv <= a.top) {                                    // everything is attended
        for (uint p = tid; p <= pos; p += NT) out[p] = p;
        if (tid == 0) nsel[t] = pos + 1;
        return;
    }
    // k-th largest key by bisection on the bit pattern
    uint prefix = 0, total;
    for (int bit = 31; bit >= 0; bit--) {
        const uint cand = prefix | (1u << bit);
        uint cnt = 0;
        for (uint j = tid; j < nv; j += NT) cnt += as_type<uint>(sc[j]) >= cand ? 1u : 0u;
        lmq_tg_scan(cnt, sh, tid, lane, sg, total);
        if (total >= a.top) prefix = cand;
    }
    const uint T = prefix;
    // contiguous segment per thread so that "lowest index first" among equal keys is a prefix over threads
    const uint seg = (nv + NT - 1) / NT, lo = min(nv, (uint)tid * seg), hi = min(nv, lo + seg);
    uint n_gt = 0, n_eq = 0;
    for (uint j = lo; j < hi; j++) { const uint k = as_type<uint>(sc[j]); n_gt += k > T ? 1u : 0u; n_eq += k == T ? 1u : 0u; }
    uint gt_total, eq_total;
    lmq_tg_scan(n_gt, sh, tid, lane, sg, gt_total);
    const uint eq_before = lmq_tg_scan(n_eq, sh, tid, lane, sg, eq_total);
    const uint need_eq = a.top - gt_total;                // equal keys to take, lowest indices first
    const uint allow = eq_before >= need_eq ? 0u : min(n_eq, need_eq - eq_before);
    const uint mine = n_gt + allow;
    uint chosen_total;
    uint off = lmq_tg_scan(mine, sh, tid, lane, sg, chosen_total);
    uint taken = 0;
    for (uint j = lo; j < hi; j++) {
        const uint k = as_type<uint>(sc[j]);
        bool pick = k > T;
        if (!pick && k == T && taken < allow) { pick = true; taken++; }
        if (pick) { for (uint m = 0; m < a.KP; m++) out[off * a.KP + m] = j * a.KP + m; off++; }
    }
    const uint n_tail = (pos + 1) % a.KP;
    if (tid < n_tail) out[chosen_total * a.KP + tid] = pos + 1 - n_tail + tid;
    if (tid == 0) nsel[t] = chosen_total * a.KP + n_tail;
}

// Dense kernel's twin over a selected position list: one threadgroup (256 threads) per (query head, token).
struct attn_decs_args { uint H; uint KH; uint D; uint kv_half; uint PG; uint qostride; uint qfstride; uint ostride; uint selstride; };
kernel void lmq_attn_decode_sparse(constant attn_decs_args &a [[buffer(0)]], device const float *qo_ [[buffer(1)]], device const void *kc [[buffer(2)]], device const void *vc [[buffer(3)]], device const float *qf_ [[buffer(4)]], device float *out_ [[buffer(5)]],
                                   device const uint *sel_ [[buffer(6)]], device const uint *nsel [[buffer(7)]],
                                   uint3 ht [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort3 ntgv [[threads_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const ushort ntg = ntgv.x;
    threadgroup float sc[2560];
    threadgroup float qs[512];
    threadgroup float sh[8];
    const uint h = ht.x, t = ht.y, n = nsel[t];
    device const uint *sel = sel_ + (size_t)t * a.selstride;
    device const float *qo = qo_ + (size_t)t * a.qostride, *qf = qf_ + (size_t)t * a.qfstride; device float *out = out_ + (size_t)t * a.ostride;
    const uint group = a.H / a.KH, kh = h / group;
    for (uint i = tid; i < a.D; i += ntg) qs[i] = qo[(size_t)h * a.D + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 1.0f / sqrt((float)a.D);
    float mx = -INFINITY;
    for (uint p = tid; p < n; p += ntg) {
        float dot_ = 0;
        if (a.kv_half == 2) dot_ = lmq_q8_kdot(kc, sel[p], kh, qs, a.PG, a.KH, a.D);
        else for (uint i = 0; i < a.D; i++) dot_ += qs[i] * lmq_kv_get(kc, a.kv_half, 0, sel[p], kh, i, a.PG, a.KH, a.D);
        const float s = dot_ * scale;
        sc[p] = s; mx = max(mx, s);
    }
    mx = simd_max(mx);
    if (lane == 0) sh[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m2 = -INFINITY; for (ushort i = 0; i < (ntg + 31) / 32; i++) m2 = max(m2, sh[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint p = tid; p < n; p += ntg) { const float e = exp(sc[p] - m2); sc[p] = e; sum += e; }
    sum = lmq_tg_sum(sum, sh, tid, ntg, lane, sg);
    const float invs = 1.0f / sum;
    for (uint d = tid; d < a.D; d += ntg) {
        float acc = 0;
        if (a.kv_half == 2) { for (uint p = 0; p < n; p++) acc += sc[p] * (float)lmq_q8_row(vc, 1, sel[p], kh, a.PG, a.KH, a.D)[d] * (float)lmq_q8_scales(vc, 1, sel[p], kh, a.PG, a.KH, a.D)[d / 32]; }
        else for (uint p = 0; p < n; p++) acc += sc[p] * lmq_kv_get(vc, a.kv_half, 1, sel[p], kh, d, a.PG, a.KH, a.D);
        out[(size_t)h * a.D + d] = acc * invs * lmq_sigmoid(qf[(size_t)h * a.D * 2 + a.D + d]);
    }
}

// ---- int8 KV, 8 query heads per key/value head, head size 256: one threadgroup per (key/value head, token) ----
// The 8 simdgroups are the 8 query heads of the group. Each tile of 32 positions of keys and values is read once (dequantization
// and global loads shared by all 8 heads); a simdgroup scores the tile with lane = position, keeps a running softmax (max, sum)
// and accumulates the values with lane = 8 of the 256 dimensions.
#define LMQ_TILE 32
#define LMQ_TROW 260
// loads the rows base..base+31 (key or value plane) of the key/value head into the tile (int8 rows, one scale per 32 values)
static inline void lmq_tile_load(device const void *kc, uint which, uint PG, uint KH, uint kh, uint base, uint n, bool sparse, device const uint *sel, threadgroup char *tile, threadgroup half *tsc, ushort tid) {
    for (uint u = tid; u < LMQ_TILE * 16; u += 256) {          // 32 rows x 16 chunks of 16 bytes
        const uint r = u >> 4, c = u & 15, i = base + r;
        uint4 v = 0;
        if (i < n) { const uint pos = sparse ? sel[i] : i; v = ((device const uint4 *)lmq_q8_row(kc, which, pos, kh, PG, KH, 256))[c]; }
        *((threadgroup uint4 *)(tile + r * LMQ_TROW + c * 16)) = v;
    }
    const uint r = tid >> 3, b = tid & 7, i = base + r; half sc = 0;
    if (i < n) { const uint pos = sparse ? sel[i] : i; sc = lmq_q8_scales(kc, which, pos, kh, PG, KH, 256)[b]; }
    tsc[r * 8 + b] = sc;
}
static inline void lmq_attn_tiled(device const void *kc, uint PG, uint KH, uint kh, uint n, bool sparse, device const uint *sel, threadgroup const float *qs_all, device const float *gate, device float *out,
                                  threadgroup char *tile, threadgroup half *tsc, ushort tid, ushort lane, ushort sg) {
    const float scale = 1.0f / 16.0f;                         // 1 / sqrt(256)
    float4 acc0 = 0, acc1 = 0; float m_run = -INFINITY, l_run = 0;
    threadgroup const float4 *q4 = (threadgroup const float4 *)(qs_all + sg * 256);
    for (uint base = 0; base < n; base += LMQ_TILE) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lmq_tile_load(kc, 0, PG, KH, kh, base, n, sparse, sel, tile, tsc, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s = -INFINITY;
        if (base + lane < n) {
            threadgroup const char4 *kr = (threadgroup const char4 *)(tile + lane * LMQ_TROW);
            float tot = 0;
            for (uint b = 0; b < 8; b++) {
                float4 s4 = 0;
                for (uint j = 0; j < 8; j++) s4 += float4(kr[b * 8 + j]) * q4[b * 8 + j];
                tot += (s4.x + s4.y + s4.z + s4.w) * (float)tsc[lane * 8 + b];
            }
            s = tot * scale;
        }
        const float m_new = max(m_run, simd_max(s));
        const float corr = exp(m_run - m_new);
        const float pj = exp(s - m_new);
        l_run = l_run * corr + simd_sum(pj);
        acc0 *= corr; acc1 *= corr; m_run = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        lmq_tile_load(kc, 1, PG, KH, kh, base, n, sparse, sel, tile, tsc, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < LMQ_TILE; j++) {
            const float w = simd_broadcast(pj, j);
            threadgroup const char4 *vr = (threadgroup const char4 *)(tile + j * LMQ_TROW + lane * 8);
            const float f = w * (float)tsc[j * 8 + (lane >> 2)];
            acc0 += f * float4(vr[0]); acc1 += f * float4(vr[1]);
        }
    }
    const float invs = 1.0f / l_run;
    for (uint i = 0; i < 8; i++) {
        const float v = (i < 4 ? acc0[i] : acc1[i - 4]) * invs * lmq_sigmoid(gate[lane * 8 + i]);
        out[lane * 8 + i] = v;
    }
}

kernel void lmq_attn_decode_n_q8(constant attn_decn_args &a [[buffer(0)]], device const float *qo_ [[buffer(1)]], device const void *kc [[buffer(2)]], device const void *vc [[buffer(3)]], device const float *qf_ [[buffer(4)]], device float *out_ [[buffer(5)]],
                                 uint3 ht [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qs[8 * 256]; threadgroup char tile[LMQ_TILE * LMQ_TROW]; threadgroup half tsc[LMQ_TILE * 8];
    const uint kh = ht.x, t = ht.y, n = a.pos0 + t + 1, h = kh * 8 + sg;
    for (uint i = tid; i < 8 * 256; i += 256) qs[i] = qo_[(size_t)t * a.qostride + (size_t)(kh * 8) * 256 + i];
    lmq_attn_tiled(kc, a.PG, a.KH, kh, n, false, nullptr, qs, qf_ + (size_t)t * a.qfstride + (size_t)h * 512 + 256, out_ + (size_t)t * a.ostride + (size_t)h * 256, tile, tsc, tid, lane, sg);
}
kernel void lmq_attn_decode_sparse_q8(constant attn_decs_args &a [[buffer(0)]], device const float *qo_ [[buffer(1)]], device const void *kc [[buffer(2)]], device const void *vc [[buffer(3)]], device const float *qf_ [[buffer(4)]], device float *out_ [[buffer(5)]],
                                      device const uint *sel_ [[buffer(6)]], device const uint *nsel [[buffer(7)]],
                                      uint3 ht [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qs[8 * 256]; threadgroup char tile[LMQ_TILE * LMQ_TROW]; threadgroup half tsc[LMQ_TILE * 8];
    const uint kh = ht.x, t = ht.y, n = nsel[t], h = kh * 8 + sg;
    for (uint i = tid; i < 8 * 256; i += 256) qs[i] = qo_[(size_t)t * a.qostride + (size_t)(kh * 8) * 256 + i];
    lmq_attn_tiled(kc, a.PG, a.KH, kh, n, true, sel_ + (size_t)t * a.selstride, qs, qf_ + (size_t)t * a.qfstride + (size_t)h * 512 + 256, out_ + (size_t)t * a.ostride + (size_t)h * 256, tile, tsc, tid, lane, sg);
}
