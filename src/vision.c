#define ACCELERATE_NEW_LAPACK 1
#include "vision.h"

#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf.h"
#include "linear.h"

struct lmq_vision {
    int fd;
    lmq_gguf *g;
    int patch, embd, ffn, layers, heads, merge, proj_dim, base_side;
    float eps, mean[3], std[3];
};

static void seterr(char *err, size_t n, const char *fmt, const char *a) {
    if (err && n) snprintf(err, n, fmt, a ? a : "");
}

/* Loads a whole tensor as float (dims[0] fastest). */
static float *load_f32(const lmq_vision *v, const char *name, size_t *count) {
    const lmq_gguf_tensor *orig = lmq_gguf_find(v->g, name);
    if (!orig) return NULL;
    lmq_gguf_tensor view = *orig; /* contiguous: present any rank as [dims[0], rest] */
    size_t cols = view.dims[0], rows = 1;
    for (uint32_t i = 1; i < view.n_dims; i++) rows *= view.dims[i];
    view.n_dims = 2;
    view.dims[1] = rows;
    const lmq_gguf_tensor *t = &view;
    float *out = malloc(cols * rows * sizeof(float));
    uint32_t *idx = malloc(rows * sizeof(uint32_t));
    if (!out || !idx) { free(out); free(idx); return NULL; }
    for (size_t i = 0; i < rows; i++) idx[i] = (uint32_t)i;
    bool ok = lmq_gather_rows(v->fd, t, idx, rows, out);
    free(idx);
    if (!ok) { free(out); return NULL; }
    if (count) *count = cols * rows;
    return out;
}

static bool get_u(const lmq_vision *v, const char *key, int *out) {
    uint64_t x;
    if (!lmq_gguf_get_u64(v->g, key, &x)) return false;
    *out = (int)x;
    return true;
}

lmq_vision *lmq_vision_open(const char *path, char *err, size_t err_size) {
    lmq_vision *v = calloc(1, sizeof *v);
    if (!v) return NULL;
    v->fd = open(path, O_RDONLY);
    if (v->fd < 0) { seterr(err, err_size, "cannot open %s", path); free(v); return NULL; }
    const char *e = NULL;
    v->g = lmq_gguf_open_fd(v->fd, &e);
    if (!v->g) { seterr(err, err_size, "%s", e); goto fail; }
    char pt[64];
    if (!lmq_gguf_get_string(v->g, v->fd, "clip.projector_type", pt, sizeof pt) || strcmp(pt, "qwen3vl_merger")) {
        seterr(err, err_size, "unsupported projector type %s", pt); goto fail;
    }
    int img_size = 0;
    bool ok = get_u(v, "clip.vision.patch_size", &v->patch) && get_u(v, "clip.vision.embedding_length", &v->embd) &&
              get_u(v, "clip.vision.feed_forward_length", &v->ffn) && get_u(v, "clip.vision.block_count", &v->layers) &&
              get_u(v, "clip.vision.attention.head_count", &v->heads) && get_u(v, "clip.vision.projection_dim", &v->proj_dim) &&
              get_u(v, "clip.vision.image_size", &img_size);
    v->merge = 2;
    get_u(v, "clip.vision.spatial_merge_size", &v->merge);
    double eps = 1e-6;
    lmq_gguf_get_f64(v->g, "clip.vision.attention.layer_norm_epsilon", &eps);
    v->eps = (float)eps;
    int64_t mean[1];
    (void)mean;
    const lmq_gguf_kv *km = lmq_gguf_kv_find(v->g, "clip.vision.image_mean");
    const lmq_gguf_kv *ks = lmq_gguf_kv_find(v->g, "clip.vision.image_std");
    if (!ok || !km || !ks || km->count != 3 || ks->count != 3 || v->merge != 2 || v->embd % v->heads) {
        seterr(err, err_size, "bad vision hyperparameters%s", ""); goto fail;
    }
    for (int i = 0; i < 3; i++) {
        float a, b;
        if (pread(v->fd, &a, 4, (off_t)(km->data_offset + 4 * i)) != 4 || pread(v->fd, &b, 4, (off_t)(ks->data_offset + 4 * i)) != 4) goto fail;
        v->mean[i] = a;
        v->std[i] = b;
    }
    const lmq_gguf_tensor *pe = lmq_gguf_find(v->g, "v.position_embd.weight");
    if (!pe || pe->dims[0] != (uint64_t)v->embd) { seterr(err, err_size, "missing position embeddings%s", ""); goto fail; }
    v->base_side = (int)lroundf(sqrtf((float)pe->dims[1]));
    if (v->base_side * v->base_side != (int)pe->dims[1]) { seterr(err, err_size, "position grid not square%s", ""); goto fail; }
    return v;
fail:
    lmq_vision_free(v);
    return NULL;
}

void lmq_vision_free(lmq_vision *v) {
    if (!v) return;
    if (v->g) lmq_gguf_free(v->g);
    if (v->fd >= 0) close(v->fd);
    free(v);
}

int lmq_vision_embd_dim(const lmq_vision *v) { return v->proj_dim; }

/* ---- preprocessing: transformers smart_resize as implemented in mtmd (float math) ---- */

bool lmq_vision_target_size(const lmq_vision *v, int width, int height, int max_tokens, int *ow, int *oh) {
    if (width <= 0 || height <= 0) return false;
    const int f = v->patch * v->merge;
    const int patch_area = f * f;
    if (max_tokens <= 0) max_tokens = 4096;
    const int min_pixels = 8 * patch_area, max_pixels = max_tokens * patch_area;
    int w_bar = (int)nearbyintf((float)width / (float)f) * f;
    int h_bar = (int)nearbyintf((float)height / (float)f) * f;
    if (w_bar < f) w_bar = f;
    if (h_bar < f) h_bar = f;
    if (h_bar * w_bar > max_pixels) {
        const float beta = sqrtf((float)height * width / max_pixels);
        h_bar = (int)floorf((float)height / beta / (float)f) * f;
        w_bar = (int)floorf((float)width / beta / (float)f) * f;
        if (h_bar < f) h_bar = f;
        if (w_bar < f) w_bar = f;
    } else if (h_bar * w_bar < min_pixels) {
        const float beta = sqrtf((float)min_pixels / ((float)height * width));
        h_bar = (int)ceilf((float)height * beta / (float)f) * f;
        w_bar = (int)ceilf((float)width * beta / (float)f) * f;
    }
    *ow = w_bar;
    *oh = h_bar;
    return true;
}

static double bicubic(double x) {
    const double a = -0.5;
    if (x < 0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

#define PREC 22

static int precompute(int in, int out, int **bounds, int32_t **weights) {
    double scale = (double)in / out, filterscale = scale < 1.0 ? 1.0 : scale;
    double support = 2.0 * filterscale;
    int ksize = (int)ceil(support) * 2 + 1;
    double *pre = malloc((size_t)out * ksize * sizeof(double));
    *bounds = malloc((size_t)out * 2 * sizeof(int));
    *weights = malloc((size_t)out * ksize * sizeof(int32_t));
    if (!pre || !*bounds || !*weights) { free(pre); free(*bounds); free(*weights); return 0; }
    for (int xx = 0; xx < out; xx++) {
        double center = (xx + 0.5) * scale, ww = 0, ss = 1.0 / filterscale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in) xmax = in;
        xmax -= xmin;
        int x;
        for (x = 0; x < xmax; x++) {
            double w = bicubic((x + xmin - center + 0.5) * ss);
            pre[(size_t)xx * ksize + x] = w;
            ww += w;
        }
        for (x = 0; x < xmax; x++)
            if (ww != 0.0) pre[(size_t)xx * ksize + x] /= ww;
        for (; x < ksize; x++) pre[(size_t)xx * ksize + x] = 0;
        (*bounds)[xx * 2] = xmin;
        (*bounds)[xx * 2 + 1] = xmax;
    }
    const double fxp = ldexp(1.0, PREC);
    for (size_t i = 0; i < (size_t)out * ksize; i++) {
        double r = pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5);
        (*weights)[i] = (int32_t)r;
    }
    free(pre);
    return ksize;
}

static uint8_t clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v; }

bool lmq_vision_resize_rgb(const uint8_t *src, int sw, int sh, int dw, int dh, uint8_t *dst) {
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 || dw > 65536 || dh > 65536) return false;
    const bool hz = dw != sw, vt = dh != sh;
    if (!hz && !vt) { memcpy(dst, src, (size_t)sw * sh * 3); return true; }
    int *bh = NULL, *bv = NULL;
    int32_t *wh = NULL, *wv = NULL;
    int kh = 0, kv = 0;
    uint8_t *tmp = NULL;
    bool ok = false;
    if (hz && !(kh = precompute(sw, dw, &bh, &wh))) goto done;
    if (vt && !(kv = precompute(sh, dh, &bv, &wv))) goto done;
    const uint8_t *mid = src;
    if (hz) {
        tmp = vt ? malloc((size_t)dw * sh * 3) : NULL;
        uint8_t *out = vt ? tmp : dst;
        if (vt && !tmp) goto done;
        for (int y = 0; y < sh; y++) {
            const uint8_t *row = src + (size_t)y * sw * 3;
            uint8_t *o = out + (size_t)y * dw * 3;
            for (int x = 0; x < dw; x++) {
                const int xmin = bh[x * 2], cnt = bh[x * 2 + 1];
                const int32_t *k = &wh[(size_t)x * kh];
                const uint8_t *p = row + (size_t)xmin * 3;
                int32_t s0 = 1 << (PREC - 1), s1 = s0, s2 = s0;
                for (int i = 0; i < cnt; i++, p += 3) { s0 += p[0] * k[i]; s1 += p[1] * k[i]; s2 += p[2] * k[i]; }
                o[x * 3] = clip8(s0 >> PREC);
                o[x * 3 + 1] = clip8(s1 >> PREC);
                o[x * 3 + 2] = clip8(s2 >> PREC);
            }
        }
        mid = out;
    }
    if (vt) {
        const size_t re = (size_t)dw * 3;
        int32_t *acc = malloc(re * sizeof(int32_t));
        if (!acc) goto done;
        for (int y = 0; y < dh; y++) {
            const int ymin = bv[y * 2], cnt = bv[y * 2 + 1];
            const int32_t *k = &wv[(size_t)y * kv];
            for (size_t i = 0; i < re; i++) acc[i] = 1 << (PREC - 1);
            for (int i = 0; i < cnt; i++) {
                const uint8_t *r = mid + (size_t)(ymin + i) * re;
                for (size_t j = 0; j < re; j++) acc[j] += r[j] * k[i];
            }
            uint8_t *o = dst + (size_t)y * re;
            for (size_t j = 0; j < re; j++) o[j] = clip8(acc[j] >> PREC);
        }
        free(acc);
    }
    ok = true;
done:
    free(bh); free(bv); free(wh); free(wv); free(tmp);
    return ok;
}

/* ---- encoder ---- */

static void layer_norm(float *x, int n, int dim, const float *w, const float *b, float eps) {
    for (int i = 0; i < n; i++) {
        float *r = x + (size_t)i * dim;
        double mean = 0;
        for (int j = 0; j < dim; j++) mean += r[j];
        mean /= dim;
        double var = 0;
        for (int j = 0; j < dim; j++) { double d = r[j] - mean; var += d * d; }
        const float inv = 1.0f / sqrtf((float)(var / dim) + eps);
        for (int j = 0; j < dim; j++) r[j] = (r[j] - (float)mean) * inv * w[j] + b[j];
    }
}

/* y[n x out] = x[n x in] * W^T + b; W loaded on demand. */
static bool linear(const lmq_vision *v, const char *wname, const char *bname, const float *x, int n, int in, int out, float *y) {
    float *w = load_f32(v, wname, NULL);
    float *b = load_f32(v, bname, NULL);
    if (!w || !b) { free(w); free(b); return false; }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, out, in, 1.0f, x, in, w, in, 0.0f, y, out);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < out; j++) y[(size_t)i * out + j] += b[j];
    free(w);
    free(b);
    return true;
}

static float gelu(float x) {
    const float c = 0.79788456080286535588f;
    return 0.5f * x * (1.0f + tanhf(c * x * (1.0f + 0.044715f * x * x)));
}

/* Rotary: first 18 pairs use row index, next 18 use column index (frequencies restart). */
static void rope_vision(float *qk, int n, int heads, int hd, const int *py, const int *px) {
    const int nd = hd / 2, sect = nd / 2;
    const float scale = powf(10000.0f, -2.0f / (float)nd);
    float *cs = malloc((size_t)nd * 2 * sizeof(float));
    for (int t = 0; t < n; t++) {
        float th_t = (float)py[t], th_h = (float)px[t];
        for (int s = 0; s < nd; s++) {
            if (s == 0) th_t = (float)py[t];
            if (s == sect) th_h = (float)px[t];
            const float th = s < sect ? th_t : th_h;
            cs[2 * s] = cosf(th);
            cs[2 * s + 1] = sinf(th);
            th_t *= scale;
            th_h *= scale;
        }
        for (int h = 0; h < heads; h++) {
            float *p = qk + (size_t)t * heads * hd + (size_t)h * hd;
            for (int s = 0; s < nd; s++) {
                const float x0 = p[s], x1 = p[s + nd];
                p[s] = x0 * cs[2 * s] - x1 * cs[2 * s + 1];
                p[s + nd] = x0 * cs[2 * s + 1] + x1 * cs[2 * s];
            }
        }
    }
    free(cs);
}

/* rgb1 non-NULL: a video group of two frames (each kernel of the temporal patch embedding sees
 * its own frame); NULL: a still image (both kernels see the same frame). */
static bool encode_core(lmq_vision *v, const uint8_t *rgb, const uint8_t *rgb1, int w, int h, int tw, int th,
                        lmq_vision_image *out, char *err, size_t err_size) {
    memset(out, 0, sizeof *out);
    const int P = v->patch, D = v->embd, HD = D / v->heads, NH = v->heads;
    const int gx = tw / P, gy = th / P, N = gx * gy;
    bool ok = false;
    uint8_t *img = malloc((size_t)tw * th * 3), *img1 = rgb1 ? malloc((size_t)tw * th * 3) : NULL;
    float *x = malloc((size_t)N * D * sizeof(float));
    float *pe = NULL, *pw = NULL, *res = NULL, *tmp = NULL, *qkv = NULL, *att = NULL, *scores = NULL, *hid = NULL;
    int *py = malloc((size_t)N * sizeof(int)), *px = malloc((size_t)N * sizeof(int));
    int *order = malloc((size_t)N * sizeof(int)); /* token -> raster patch index */
    if (!img || !x || !py || !px || !order) goto done;
    if (!lmq_vision_resize_rgb(rgb, w, h, tw, th, img) || (rgb1 && (!img1 || !lmq_vision_resize_rgb(rgb1, w, h, tw, th, img1)))) goto done;

    /* token order: 2x2 blocks (yo, xo, yi, xi) */
    {
        int t = 0;
        for (int yo = 0; yo < gy / 2; yo++)
            for (int xo = 0; xo < gx / 2; xo++)
                for (int yi = 0; yi < 2; yi++)
                    for (int xi = 0; xi < 2; xi++) {
                        const int y = yo * 2 + yi, xx = xo * 2 + xi;
                        order[t] = y * gx + xx;
                        py[t] = y;
                        px[t] = xx;
                        t++;
                    }
    }

    /* patch embedding: two conv kernels summed, flattened (c, y, x) per patch */
    {
        size_t cnt0, cnt1;
        float *k0 = load_f32(v, "v.patch_embd.weight", &cnt0);
        float *k1 = load_f32(v, "v.patch_embd.weight.1", &cnt1);
        float *bias = load_f32(v, "v.patch_embd.bias", NULL);
        const int K = P * P * 3;
        if (!k0 || !k1 || !bias || cnt0 != (size_t)K * D || cnt1 != cnt0) { free(k0); free(k1); free(bias); goto done; }
        if (!img1) { for (size_t i = 0; i < cnt0; i++) k0[i] += k1[i]; }
        float *patches = malloc((size_t)N * K * sizeof(float));
        if (!patches) { free(k0); free(k1); free(bias); goto done; }
        for (int f = 0; f < (img1 ? 2 : 1); f++) {
            const uint8_t *src = f ? img1 : img;
            for (int t = 0; t < N; t++) {
                const int pidx = order[t], y0 = (pidx / gx) * P, x0 = (pidx % gx) * P;
                float *dst = patches + (size_t)t * K;
                for (int c = 0; c < 3; c++)
                    for (int yy = 0; yy < P; yy++)
                        for (int xx = 0; xx < P; xx++) {
                            const float val = (float)src[((size_t)(y0 + yy) * tw + (x0 + xx)) * 3 + c] / 255.0f;
                            dst[c * P * P + yy * P + xx] = (val - v->mean[c]) / v->std[c];
                        }
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, D, K, 1.0f, patches, K, f ? k1 : k0, K, f ? 1.0f : 0.0f, x, D);
        }
        free(k1);
        for (int t = 0; t < N; t++)
            for (int j = 0; j < D; j++) x[(size_t)t * D + j] += bias[j];
        free(patches); free(k0); free(bias);
    }

    /* learned position embeddings, bilinear with align_corners to the patch grid */
    {
        pe = load_f32(v, "v.position_embd.weight", NULL);
        if (!pe) goto done;
        const int S = v->base_side;
        const float sfy = gy > 1 ? (float)(S - 1) / (float)(gy - 1) : 0.0f;
        const float sfx = gx > 1 ? (float)(S - 1) / (float)(gx - 1) : 0.0f;
        for (int t = 0; t < N; t++) {
            const int yy = py[t], xx = px[t];
            const float fy = (float)yy * sfy, fx = (float)xx * sfx;
            int y0 = (int)floorf(fy), x0 = (int)floorf(fx);
            const float dy = fy - (float)y0, dx = fx - (float)x0;
            int y1 = y0 + 1 < S ? y0 + 1 : S - 1, x1 = x0 + 1 < S ? x0 + 1 : S - 1;
            if (y0 > S - 1) y0 = S - 1;
            if (x0 > S - 1) x0 = S - 1;
            const float *a = pe + ((size_t)y0 * S + x0) * D, *b = pe + ((size_t)y0 * S + x1) * D;
            const float *c = pe + ((size_t)y1 * S + x0) * D, *d = pe + ((size_t)y1 * S + x1) * D;
            float *o = x + (size_t)t * D;
            for (int j = 0; j < D; j++) {
                const float top = a[j] * (1 - dx) + b[j] * dx;
                const float bot = c[j] * (1 - dx) + d[j] * dx;
                o[j] += top * (1 - dy) + bot * dy;
            }
        }
        free(pe);
        pe = NULL;
    }

    res = malloc((size_t)N * D * sizeof(float));
    tmp = malloc((size_t)N * D * sizeof(float));
    qkv = malloc((size_t)N * 3 * D * sizeof(float));
    att = malloc((size_t)N * D * sizeof(float));
    scores = malloc((size_t)N * N * sizeof(float));
    hid = malloc((size_t)N * v->ffn * sizeof(float));
    float *qh = malloc((size_t)N * HD * sizeof(float)), *kh = malloc((size_t)N * HD * sizeof(float)),
          *vh = malloc((size_t)N * HD * sizeof(float)), *oh = malloc((size_t)N * HD * sizeof(float));
    if (!res || !tmp || !qkv || !att || !scores || !hid || !qh || !kh || !vh || !oh) { free(qh); free(kh); free(vh); free(oh); goto done; }

    char wn[96], bn[96];
    ok = true;
    for (int l = 0; l < v->layers && ok; l++) {
        float *lw, *lb;
        memcpy(res, x, (size_t)N * D * sizeof(float));
        memcpy(tmp, x, (size_t)N * D * sizeof(float));
        snprintf(wn, sizeof wn, "v.blk.%d.ln1.weight", l);
        snprintf(bn, sizeof bn, "v.blk.%d.ln1.bias", l);
        lw = load_f32(v, wn, NULL); lb = load_f32(v, bn, NULL);
        if (!lw || !lb) { free(lw); free(lb); ok = false; break; }
        layer_norm(tmp, N, D, lw, lb, v->eps);
        free(lw); free(lb);
        snprintf(wn, sizeof wn, "v.blk.%d.attn_qkv.weight", l);
        snprintf(bn, sizeof bn, "v.blk.%d.attn_qkv.bias", l);
        if (!linear(v, wn, bn, tmp, N, D, 3 * D, qkv)) { ok = false; break; }
        /* qkv rows: [q (D) | k (D) | v (D)], each as heads x head_dim */
        {
            float *q = qkv, *k = qkv + D;
            /* rope needs a contiguous [n][heads][hd] layout with row stride 3D: do it per row */
            for (int t = 0; t < N; t++) {
                rope_vision(q + (size_t)t * 3 * D, 1, NH, HD, py + t, px + t);
                rope_vision(k + (size_t)t * 3 * D, 1, NH, HD, py + t, px + t);
            }
        }
        const float kq = 1.0f / sqrtf((float)HD);
        for (int hh = 0; hh < NH; hh++) {
            for (int t = 0; t < N; t++) {
                const float *row = qkv + (size_t)t * 3 * D + (size_t)hh * HD;
                memcpy(qh + (size_t)t * HD, row, HD * sizeof(float));
                memcpy(kh + (size_t)t * HD, row + D, HD * sizeof(float));
                memcpy(vh + (size_t)t * HD, row + 2 * D, HD * sizeof(float));
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, N, HD, kq, qh, HD, kh, HD, 0.0f, scores, N);
            for (int t = 0; t < N; t++) {
                float *s = scores + (size_t)t * N;
                float m = s[0];
                for (int j = 1; j < N; j++) if (s[j] > m) m = s[j];
                float sum = 0;
                for (int j = 0; j < N; j++) { s[j] = expf(s[j] - m); sum += s[j]; }
                const float inv = 1.0f / sum;
                for (int j = 0; j < N; j++) s[j] *= inv;
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, HD, N, 1.0f, scores, N, vh, HD, 0.0f, oh, HD);
            for (int t = 0; t < N; t++) memcpy(att + (size_t)t * D + (size_t)hh * HD, oh + (size_t)t * HD, HD * sizeof(float));
        }
        snprintf(wn, sizeof wn, "v.blk.%d.attn_out.weight", l);
        snprintf(bn, sizeof bn, "v.blk.%d.attn_out.bias", l);
        if (!linear(v, wn, bn, att, N, D, D, tmp)) { ok = false; break; }
        for (size_t i = 0; i < (size_t)N * D; i++) x[i] = res[i] + tmp[i];
        memcpy(res, x, (size_t)N * D * sizeof(float));
        memcpy(tmp, x, (size_t)N * D * sizeof(float));
        snprintf(wn, sizeof wn, "v.blk.%d.ln2.weight", l);
        snprintf(bn, sizeof bn, "v.blk.%d.ln2.bias", l);
        lw = load_f32(v, wn, NULL); lb = load_f32(v, bn, NULL);
        if (!lw || !lb) { free(lw); free(lb); ok = false; break; }
        layer_norm(tmp, N, D, lw, lb, v->eps);
        free(lw); free(lb);
        snprintf(wn, sizeof wn, "v.blk.%d.ffn_up.weight", l);
        snprintf(bn, sizeof bn, "v.blk.%d.ffn_up.bias", l);
        if (!linear(v, wn, bn, tmp, N, D, v->ffn, hid)) { ok = false; break; }
        for (size_t i = 0; i < (size_t)N * v->ffn; i++) hid[i] = gelu(hid[i]);
        snprintf(wn, sizeof wn, "v.blk.%d.ffn_down.weight", l);
        snprintf(bn, sizeof bn, "v.blk.%d.ffn_down.bias", l);
        if (!linear(v, wn, bn, hid, N, v->ffn, D, tmp)) { ok = false; break; }
        for (size_t i = 0; i < (size_t)N * D; i++) x[i] = res[i] + tmp[i];
    }
    free(qh); free(kh); free(vh); free(oh);
    if (!ok) goto done;
    ok = false;

    {
        float *lw = load_f32(v, "v.post_ln.weight", NULL), *lb = load_f32(v, "v.post_ln.bias", NULL);
        if (!lw || !lb) { free(lw); free(lb); goto done; }
        layer_norm(x, N, D, lw, lb, v->eps);
        free(lw); free(lb);
    }
    {
        const int M = N / 4, D4 = D * 4;
        float *m1 = malloc((size_t)M * D4 * sizeof(float));
        float *emb = malloc((size_t)M * v->proj_dim * sizeof(float));
        if (!m1 || !emb) { free(m1); free(emb); goto done; }
        if (!linear(v, "mm.0.weight", "mm.0.bias", x, M, D4, D4, m1)) { free(m1); free(emb); goto done; }
        for (size_t i = 0; i < (size_t)M * D4; i++) m1[i] = gelu(m1[i]);
        if (!linear(v, "mm.2.weight", "mm.2.bias", m1, M, D4, v->proj_dim, emb)) { free(m1); free(emb); goto done; }
        free(m1);
        out->embd = emb;
        out->n_tokens = M;
        out->grid_w = gx / 2;
        out->grid_h = gy / 2;
        ok = true;
    }
done:
    free(img); free(img1); free(x); free(pe); free(res); free(tmp); free(qkv); free(att); free(scores); free(hid);
    free(py); free(px); free(order); free(pw);
    if (!ok) seterr(err, err_size, "vision encode failed%s", "");
    return ok;
}

bool lmq_vision_encode(lmq_vision *v, const uint8_t *rgb, int w, int h, int max_tokens,
                       lmq_vision_image *out, char *err, size_t err_size) {
    int tw, th;
    if (!lmq_vision_target_size(v, w, h, max_tokens, &tw, &th)) { seterr(err, err_size, "bad image size%s", ""); return false; }
    return encode_core(v, rgb, NULL, w, h, tw, th, out, err, err_size);
}

/* mtmd qwen3vl video: frames are first resized to the smart_resize size for the whole clip
 * (temporal factor 2, 4096 .. max_pixels over all frames), then each edge rounds to a multiple of 32. */
bool lmq_vision_video_frame_size(const lmq_vision *v, int n_frames, int width, int height, int64_t max_pixels, int *ow, int *oh) {
    if (width <= 0 || height <= 0 || n_frames <= 0) return false;
    const int factor = v->patch * v->merge;
    double h = height, w = width;
    if (h < factor || w < factor) { const double sc = fmax(factor / h, factor / w); h = (int)(h * sc); w = (int)(w * sc); }
    const int64_t t_bar = (int64_t)nearbyint((double)n_frames / 2) * 2;
    if (max_pixels <= 0) max_pixels = 25165824;
    int h_bar = (int)nearbyint(h / factor) * factor, w_bar = (int)nearbyint(w / factor) * factor;
    if (t_bar * h_bar * w_bar > max_pixels) {
        const double beta = sqrt(n_frames * h * w / (double)max_pixels);
        h_bar = (int)floor(h / beta / factor) * factor;
        w_bar = (int)floor(w / beta / factor) * factor;
    } else if (t_bar * h_bar * w_bar < 4096) {
        const double beta = sqrt(4096.0 / (n_frames * h * w));
        h_bar = (int)ceil(h * beta / factor) * factor;
        w_bar = (int)ceil(w * beta / factor) * factor;
    }
    *ow = w_bar > factor ? w_bar : factor;
    *oh = h_bar > factor ? h_bar : factor;
    return true;
}

bool lmq_vision_encode_group(lmq_vision *v, const uint8_t *f0, const uint8_t *f1, int w, int h,
                             lmq_vision_image *out, char *err, size_t err_size) {
    const int f = v->patch * v->merge;
    if (w <= 0 || h <= 0) { seterr(err, err_size, "bad frame size%s", ""); return false; }
    int tw = (int)nearbyint((double)w / f) * f, th = (int)nearbyint((double)h / f) * f;
    if (tw < f) tw = f;
    if (th < f) th = f;
    return encode_core(v, f0, f1, w, h, tw, th, out, err, err_size);
}

void lmq_vision_image_free(lmq_vision_image *img) {
    if (!img) return;
    free(img->embd);
    memset(img, 0, sizeof *img);
}
