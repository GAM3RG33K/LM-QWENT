#include "debug.h"
#include "attn.h"

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

static void rms_norm_inplace(float *v, uint32_t n, const float *w, float eps) {
    double ss = 0; for (uint32_t i = 0; i < n; i++) ss += (double)v[i] * v[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + eps);
    for (uint32_t i = 0; i < n; i++) v[i] = v[i] * inv * w[i];
}

/* NeoX-style rotation of the first rope_dims channels: pair i with i + rope_dims/2. */
static void rope(float *v, uint32_t rope_dims, uint32_t pos, float base) {
    const uint32_t half = rope_dims / 2;
    const float scale = powf(base, -2.0f / (float)rope_dims);
    float theta = (float)pos;
    for (uint32_t i = 0; i < half; i++) {
        float c = cosf(theta), s = sinf(theta);
        float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
        theta *= scale;
    }
}

/* Interleaved M-RoPE (ggml IMROPE): pair i rotates by the t, h or w position for i % 3 == 0, 1, 2
 * while i stays inside that axis' section, with one shared frequency ladder. */
static void rope_m(float *v, uint32_t rope_dims, const uint32_t rp[3], const uint32_t sec[3], float base) {
    const uint32_t half = rope_dims / 2;
    const float scale = powf(base, -2.0f / (float)rope_dims);
    float tt = (float)rp[0], th = (float)rp[1], tw = (float)rp[2];
    for (uint32_t i = 0; i < half; i++) {
        float theta = tt;
        if (i % 3 == 1 && i < 3 * sec[1]) theta = th;
        else if (i % 3 == 2 && i < 3 * sec[2]) theta = tw;
        float c = cosf(theta), s = sinf(theta);
        float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
        tt *= scale; th *= scale; tw *= scale;
    }
}

static bool g_kv_q8;
void lmq_attn_set_kv_q8(bool on) { g_kv_q8 = on; }
bool lmq_attn_kv_q8(void) { return g_kv_q8 || getenv("LMQ_KV_Q8") != NULL; }     /* LMQ_KV_Q8=1: same as --kv-bits 8, for the test tools */
static bool use_q8(const lmq_attn *a, const lmq_attn_cache_opts *o) { return lmq_attn_kv_q8() && !(o && o->ssd_dir) && a->dim % 32 == 0 && ((size_t)a->n_head_kv * a->dim) % 32 == 0; }

static void geometry(const lmq_attn *a, uint32_t capacity, const lmq_attn_cache_opts *o, uint32_t *pg, uint32_t *n_pages, size_t *page_bytes, size_t *row) {
    *pg = o && o->page_positions ? o->page_positions : 128;
    *n_pages = (capacity + *pg - 1) / *pg;
    *row = (size_t)a->n_head_kv * a->dim;
    *page_bytes = use_q8(a, o) ? 2 * (size_t)*pg * *row + 4 * (size_t)*pg * (*row / 32) : 2 * (size_t)*pg * *row * (a->kv_half ? 2 : 4);
}

static void *(*g_gpu_alloc)(size_t); static void (*g_gpu_free)(void *);
void lmq_attn_set_gpu_alloc(void *(*alloc)(size_t), void (*release)(void *)) { g_gpu_alloc = alloc; g_gpu_free = release; }

size_t lmq_attn_cache_bytes_ex(const lmq_attn *a, uint32_t capacity, const lmq_attn_cache_opts *o) {
    uint32_t pg, np; size_t pb, row; geometry(a, capacity, o, &pg, &np, &pb, &row);
    size_t pages = o && o->ssd_dir && o->resident_pages && o->resident_pages < np ? o->resident_pages : np;
    size_t bytes = pages * pb + (size_t)np * sizeof(void *) * 3;
    if (a->kpool) bytes += (size_t)(capacity / a->kpool + 1) * a->idx_dim * sizeof(float) + (size_t)a->kpool * a->idx_dim * sizeof(float) + (size_t)capacity * sizeof(uint32_t) + (size_t)LMQ_IDX_SCORE_TOKENS * (capacity / a->kpool + 1) * sizeof(float);
    return bytes;
}
size_t lmq_attn_cache_bytes(const lmq_attn *a, uint32_t capacity) { return lmq_attn_cache_bytes_ex(a, capacity, NULL); }

bool lmq_attn_cache_init(const lmq_attn *a, lmq_attn_cache *c, uint32_t capacity) { return lmq_attn_cache_init_ex(a, c, capacity, NULL); }

bool lmq_attn_cache_init_ex(const lmq_attn *a, lmq_attn_cache *c, uint32_t capacity, const lmq_attn_cache_opts *o) {
    memset(c, 0, sizeof *c);
    geometry(a, capacity, o, &c->page_positions, &c->n_pages, &c->page_bytes, &c->row);
    c->capacity = capacity; c->half = a->kv_half; c->q8 = use_q8(a, o); c->esize = a->kv_half ? 2 : 4;
    c->pages = calloc(c->n_pages ? c->n_pages : 1, sizeof *c->pages); c->last_use = calloc(c->n_pages ? c->n_pages : 1, sizeof *c->last_use); c->flushed = calloc(c->n_pages ? c->n_pages : 1, 1);
    if (!c->pages || !c->last_use || !c->flushed) { lmq_attn_cache_free(c); return false; }
    c->kv.fd = -1;
    if (o && o->gpu) {
        if (!g_gpu_alloc || (o->ssd_dir) || !c->n_pages) { lmq_attn_cache_free(c); return false; }
        c->gpu_pages = g_gpu_alloc((size_t)c->n_pages * c->page_bytes);
        if (!c->gpu_pages) { lmq_attn_cache_free(c); return false; }
        for (uint32_t i = 0; i < c->n_pages; i++) c->pages[i] = (uint8_t *)c->gpu_pages + (size_t)i * c->page_bytes;
        c->resident = c->n_pages; c->max_resident = c->n_pages;
    } else if (o && o->ssd_dir) {
        if (c->n_pages == 0 || !lmq_kv_init(&c->kv, LMQ_KV_SSD, c->page_bytes, c->n_pages, o->ssd_dir, NULL)) { lmq_attn_cache_free(c); return false; }
        c->paged = true; c->max_resident = o->resident_pages && o->resident_pages < c->n_pages ? o->resident_pages : c->n_pages;
        if (c->max_resident < 2) c->max_resident = 2 < c->n_pages ? 2 : c->n_pages;
    } else c->max_resident = c->n_pages;
    if (a->kpool) {
        const bool gpu = o && o->gpu;
        c->raw_ring = gpu ? g_gpu_alloc((size_t)a->kpool * a->idx_dim * sizeof(float)) : calloc((size_t)a->kpool * a->idx_dim, sizeof(float));
        c->pooled = gpu ? g_gpu_alloc((size_t)(capacity / a->kpool + 1) * a->idx_dim * sizeof(float)) : calloc((size_t)(capacity / a->kpool + 1) * a->idx_dim, sizeof(float));
        c->slot_t = gpu ? g_gpu_alloc((size_t)(capacity ? capacity : 1) * sizeof(uint32_t)) : calloc(capacity ? capacity : 1, sizeof(uint32_t));
        if (gpu) c->idx_scores = g_gpu_alloc((size_t)LMQ_IDX_SCORE_TOKENS * (capacity / a->kpool + 1) * sizeof(float));
        if (!c->raw_ring || !c->pooled || !c->slot_t || (gpu && !c->idx_scores)) { lmq_attn_cache_free(c); return false; }
    }
    return true;
}

void lmq_attn_cache_free(lmq_attn_cache *c) {
    if (c->gpu_pages) {
        g_gpu_free(c->gpu_pages); g_gpu_free(c->raw_ring); g_gpu_free(c->pooled); g_gpu_free(c->slot_t); g_gpu_free(c->idx_scores);
        free(c->pages); free(c->last_use); free(c->flushed);
    } else {
        if (c->pages) for (uint32_t i = 0; i < c->n_pages; i++) free(c->pages[i]);
        free(c->pages); free(c->last_use); free(c->flushed); free(c->raw_ring); free(c->pooled); free(c->slot_t);
    }
    if (c->paged) lmq_kv_destroy(&c->kv);
    memset(c, 0, sizeof *c); c->kv.fd = -1;
}

/* evict the least recently used page that has been written to the spill file */
static bool evict_one(lmq_attn_cache *c, uint32_t keep) {
    uint32_t best = UINT32_MAX;
    for (uint32_t i = 0; i < c->n_pages; i++) if (c->pages[i] && c->flushed[i] && i != keep && (best == UINT32_MAX || c->last_use[i] < c->last_use[best])) best = i;
    if (best == UINT32_MAX) return false;
    free(c->pages[best]); c->pages[best] = NULL; c->resident--; return true;
}

/* writes every full page that is not on disk yet, in order */
static bool flush_full_pages(lmq_attn_cache *c, uint32_t pos_next) {
    if (!c->paged) return true;
    while (c->kv.count < c->n_pages) {
        uint32_t pi = (uint32_t)c->kv.count;
        if ((uint64_t)(pi + 1) * c->page_positions > pos_next || !c->pages[pi]) break;   /* not full yet */
        if (!lmq_kv_append(&c->kv, c->pages[pi])) return false;
        c->flushed[pi] = 1; c->writes++;
    }
    return true;
}

/* the page's buffer, loaded from the spill file if needed; valid until the next call */
static uint8_t *page_get(lmq_attn_cache *c, uint32_t pi, bool create) {
    c->tick++;
    if (c->pages[pi]) { c->last_use[pi] = c->tick; return c->pages[pi]; }
    if (!create && !c->flushed[pi]) return NULL;
    while (c->resident >= c->max_resident && evict_one(c, pi)) {}
    uint8_t *buf = create ? calloc(1, c->page_bytes) : malloc(c->page_bytes);
    if (!buf) return NULL;
    if (!create && !lmq_kv_read(&c->kv, pi, buf)) { free(buf); return NULL; }
    if (!create) c->reads++;
    c->pages[pi] = buf; c->resident++; c->last_use[pi] = c->tick;
    return buf;
}

static inline float load_el(const uint8_t *p, bool half, size_t i) { if (half) { _Float16 h; memcpy(&h, p + i * 2, 2); return (float)h; } float f; memcpy(&f, p + i * 4, 4); return f; }
static inline void store_el(uint8_t *p, bool half, size_t i, float v) { if (half) { _Float16 h = (_Float16)v; memcpy(p + i * 2, &h, 2); } else memcpy(p + i * 4, &v, 4); }

/* one position's row of one kind (which 0 key, 1 value) for kv-head kh: D floats out of a page / a whole row into a page */
static void kv_load_vec(const uint8_t *pg, bool q8, bool half, size_t PG, size_t row, int which, uint32_t pp, uint32_t kh, uint32_t D, float *out) {
    if (q8) {
        const int8_t *q = (const int8_t *)pg + (size_t)which * PG * row + (size_t)pp * row + (size_t)kh * D;
        const _Float16 *sc = (const _Float16 *)(const void *)(pg + 2 * PG * row) + (size_t)which * PG * (row / 32) + (size_t)pp * (row / 32) + (size_t)kh * (D / 32);
        for (uint32_t d = 0; d < D; d++) out[d] = (float)q[d] * (float)sc[d / 32];
        return;
    }
    const size_t off = (size_t)which * PG * row + (size_t)pp * row + (size_t)kh * D;
    for (uint32_t d = 0; d < D; d++) out[d] = load_el(pg, half, off + d);
}
static void kv_store_row(uint8_t *pg, bool q8, bool half, size_t PG, size_t row, int which, uint32_t pp, const float *v) {
    if (q8) {
        int8_t *q = (int8_t *)pg + (size_t)which * PG * row + (size_t)pp * row;
        _Float16 *sc = (_Float16 *)(void *)(pg + 2 * PG * row) + (size_t)which * PG * (row / 32) + (size_t)pp * (row / 32);
        for (size_t b = 0; b < row / 32; b++) {
            float m = 0; for (int i = 0; i < 32; i++) { const float a = fabsf(v[b * 32 + i]); if (a > m) m = a; }
            const _Float16 sh = (_Float16)(m / 127.0f); const float s = (float)sh, inv = s > 0 ? 1.0f / s : 0.0f;
            sc[b] = sh;
            for (int i = 0; i < 32; i++) { float r = nearbyintf(v[b * 32 + i] * inv); if (r > 127.0f) r = 127.0f; if (r < -127.0f) r = -127.0f; q[b * 32 + i] = (int8_t)r; }
        }
        return;
    }
    const size_t off = (size_t)which * PG * row + (size_t)pp * row;
    for (size_t i = 0; i < row; i++) store_el(pg, half, off + i, v[i]);
}

/* float dot with four partial sums (vectorizes); the attention and indexer loops below use it */
static inline float dotf(const float *a, const float *b, uint32_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0; uint32_t i = 0;
    for (; i + 4 <= n; i += 4) { s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1]; s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3]; }
    for (; i < n; i++) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

typedef struct { float score; uint32_t pool; } scored;

/* indexer scores of blocks [0, nv) split over threads */
typedef struct { const float *iq, *pooled; scored *sc; uint32_t nv, ID, IH, chunk; float w; } score_job;
static void run_score(void *ctx, size_t c) {
    const score_job *j = ctx; const uint32_t lo = (uint32_t)c * j->chunk, hi = lo + j->chunk < j->nv ? lo + j->chunk : j->nv;
    for (uint32_t b = lo; b < hi; b++) {
        const float *pk = j->pooled + (size_t)b * j->ID; float s = 0;
        for (uint32_t h = 0; h < j->IH; h++) { const float d = dotf(j->iq + (size_t)h * j->ID, pk, j->ID); if (d > 0) s += d * j->w; }
        j->sc[b] = (scored){ s, b };
    }
}

/* attention of one KV head group over the selected positions (pages already resolved); groups are independent */
typedef struct { uint8_t *const *pages; const uint32_t *sel; uint32_t n_sel, D, PG, group; size_t row; bool half, q8; const float *q; float *att, *mx, *lsum; float scale; } attn_job;
static void run_kh(void *ctx, size_t kh) {
    const attn_job *j = ctx; const uint32_t D = j->D; float kb[1024], vb[1024];
    for (uint32_t i = 0; i < j->n_sel; i++) {
        const uint8_t *pg = j->pages[j->sel[i] / j->PG]; const uint32_t pp = j->sel[i] % j->PG;
        kv_load_vec(pg, j->q8, j->half, j->PG, j->row, 0, pp, (uint32_t)kh, D, kb); kv_load_vec(pg, j->q8, j->half, j->PG, j->row, 1, pp, (uint32_t)kh, D, vb);
        for (uint32_t g = 0; g < j->group; g++) {
            const uint32_t h = (uint32_t)kh * j->group + g; const float *qh = j->q + (size_t)h * D;
            const float sc = dotf(qh, kb, D) * j->scale, m2 = sc > j->mx[h] ? sc : j->mx[h];
            const float corr = expf(j->mx[h] - m2), wgt = expf(sc - m2);
            float *ah = j->att + (size_t)h * D;
            for (uint32_t d = 0; d < D; d++) ah[d] = ah[d] * corr + wgt * vb[d];
            j->lsum[h] = j->lsum[h] * corr + wgt; j->mx[h] = m2;
        }
    }
}
/* best first; equal scores prefer the lower block index so selection is deterministic */
static int cmp_scored(const void *x, const void *y) {
    const scored *a = x, *b = y;
    if (a->score != b->score) return a->score > b->score ? -1 : 1;
    return a->pool < b->pool ? -1 : a->pool > b->pool;
}

static int cmp_u32(const void *x, const void *y) { uint32_t a = *(const uint32_t *)x, b = *(const uint32_t *)y; return a < b ? -1 : a > b; }

bool lmq_attn_forward(const lmq_attn *a, lmq_attn_cache *cache, uint32_t pos, const float *x, float *out) {
    const uint32_t rp[3] = { pos, pos, pos };
    return lmq_attn_forward_pos(a, cache, pos, rp, x, out);
}

bool lmq_attn_forward_pos(const lmq_attn *a, lmq_attn_cache *cache, uint32_t pos, const uint32_t rp[3], const float *x, float *out) {
    const uint32_t H = a->n_head, KH = a->n_head_kv, D = a->dim, E = a->n_embd;
    if (!H || !KH || H % KH || !D || a->rope_dims > D || a->rope_dims % 2 || pos >= cache->capacity) return false;
    if (a->wq.rows != (uint64_t)H * D * 2 || a->wk.rows != (uint64_t)KH * D || a->wv.rows != (uint64_t)KH * D || a->wo.rows != E || a->wo.cols != (uint64_t)H * D) return false;
    const uint32_t KP = a->kpool, ID = a->idx_dim, IH = a->idx_heads;
    if (KP) {
        if (!a->top_pools || !ID || !IH || a->rope_dims > ID || a->idx_q.rows != (uint64_t)IH * ID || a->idx_k.rows != ID || !cache->raw_ring || !cache->pooled) return false;
    }
    const size_t row = cache->row, PG = cache->page_positions;
    if (!flush_full_pages(cache, pos)) return false;           /* retry any page an earlier failure left unwritten */
    float *qf = malloc((size_t)H * D * 2 * 4), *gate = malloc((size_t)H * D * 4), *q = malloc((size_t)H * D * 4), *att = malloc((size_t)H * D * 4);
    float *kn = malloc(row * 4), *vn = malloc(row * 4), *kb = malloc(D * 4), *vb = malloc(D * 4);
    float *mx = malloc((size_t)H * 4), *lsum = malloc((size_t)H * 4);
    uint32_t *sel = malloc((size_t)(pos + 1) * sizeof *sel);   /* positions attended to */
    bool ok = qf && gate && q && att && kn && vn && kb && vb && mx && lsum && sel;
    uint32_t n_sel = 0;
    if (ok) ok = lmq_matvec(&a->wq, x, qf) && lmq_matvec(&a->wk, x, kn) && lmq_matvec(&a->wv, x, vn);
    if (ok) {
        for (uint32_t h = 0; h < H; h++) {
            memcpy(q + (size_t)h * D, qf + (size_t)h * D * 2, D * 4);
            memcpy(gate + (size_t)h * D, qf + (size_t)h * D * 2 + D, D * 4);
            rms_norm_inplace(q + (size_t)h * D, D, a->q_norm, a->eps);
            if (rp[0] == rp[1] && rp[1] == rp[2]) rope(q + (size_t)h * D, a->rope_dims, rp[0], a->rope_base);
            else rope_m(q + (size_t)h * D, a->rope_dims, rp, a->mrope, a->rope_base);
        }
        for (uint32_t h = 0; h < KH; h++) {
            rms_norm_inplace(kn + (size_t)h * D, D, a->k_norm, a->eps);
            if (rp[0] == rp[1] && rp[1] == rp[2]) rope(kn + (size_t)h * D, a->rope_dims, rp[0], a->rope_base);
            else rope_m(kn + (size_t)h * D, a->rope_dims, rp, a->mrope, a->rope_base);
        }
        LMQ_DBG("Qcur", q, (size_t)H * D); LMQ_DBG("Kcur", kn, row); LMQ_DBG("Vcur", vn, row);
        /* store this position's key and value row in its page (rounded to the page's precision) */
        uint8_t *pg = page_get(cache, pos / (uint32_t)PG, true);
        if (!pg) ok = false;
        else {
            kv_store_row(pg, cache->q8, cache->half, PG, row, 0, pos % (uint32_t)PG, kn); kv_store_row(pg, cache->q8, cache->half, PG, row, 1, pos % (uint32_t)PG, vn);
        }
    }
    /* ---- which positions does this token attend to ---- */
    if (ok && !KP) { for (uint32_t t = 0; t <= pos; t++) sel[n_sel++] = t; }
    if (ok && KP) {
        cache->slot_t[pos] = rp[0];
        float *rawk = cache->raw_ring + (size_t)(pos % KP) * ID;
        ok = lmq_matvec(&a->idx_k, x, rawk);
        if (ok && a->kv_half) for (uint32_t i = 0; i < ID; i++) rawk[i] = (float)(_Float16)rawk[i];
        if (ok && (pos + 1) % KP == 0) {              /* block complete: pool, norm, rotate at its first position */
            uint32_t j = pos / KP;
            float *pk = cache->pooled + (size_t)j * ID;
            for (uint32_t i = 0; i < ID; i++) { double s = 0; for (uint32_t m = 0; m < KP; m++) s += cache->raw_ring[(size_t)m * ID + i]; pk[i] = (float)(s / KP); }
            rms_norm_inplace(pk, ID, a->idx_k_norm, a->eps);
            rope(pk, a->rope_dims, cache->slot_t[j * KP], a->rope_base);
            if (a->kv_half) for (uint32_t i = 0; i < ID; i++) pk[i] = (float)(_Float16)pk[i];
        }
        const uint32_t nv = (pos + 1) / KP;           /* visible blocks: those ending at or before pos */
        if (ok && nv <= a->top_pools) {
            for (uint32_t t = 0; t <= pos; t++) sel[n_sel++] = t;
        } else if (ok) {
            float *iq = malloc((size_t)IH * ID * 4); scored *sc = malloc((size_t)nv * sizeof *sc);
            ok = iq && sc && lmq_matvec(&a->idx_q, x, iq);
            if (ok) {
                for (uint32_t h = 0; h < IH; h++) { rms_norm_inplace(iq + (size_t)h * ID, ID, a->idx_q_norm, a->eps); rope(iq + (size_t)h * ID, a->rope_dims, rp[0], a->rope_base); }
                const float w = 1.0f / sqrtf((float)ID);
                { score_job sj = { iq, cache->pooled, sc, nv, ID, IH, 0, w }; const uint32_t nchunk = nv >= 256 ? 8 : 1; sj.chunk = (nv + nchunk - 1) / nchunk;
                  if (nchunk > 1) dispatch_apply_f(nchunk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &sj, run_score); else run_score(&sj, 0); }
                qsort(sc, nv, sizeof *sc, cmp_scored);
                for (uint32_t r = 0; r < a->top_pools; r++) for (uint32_t m = 0; m < KP; m++) sel[n_sel++] = sc[r].pool * KP + m;
                const uint32_t n_tail = (pos + 1) % KP;
                for (uint32_t k = 0; k < n_tail; k++) sel[n_sel++] = pos - k;
                qsort(sel, n_sel, sizeof *sel, cmp_u32);   /* ascending, so each page is fetched once */
            }
            free(iq); free(sc);
        }
    }
    /* ---- attention over the selected positions: one pass over the pages with a running softmax ---- */
    if (ok) {
        const float scale = 1.0f / sqrtf((float)D);
        const uint32_t group = H / KH;
        for (uint32_t h = 0; h < H; h++) { mx[h] = -INFINITY; lsum[h] = 0; for (uint32_t d = 0; d < D; d++) att[(size_t)h * D + d] = 0; }
        uint32_t i = 0;
        if (!cache->paged && D <= 1024 && n_sel >= 64) {         /* all pages are in memory: the KV head groups run in parallel */
            uint8_t **pp = calloc(cache->n_pages, sizeof *pp);
            ok = pp != NULL;
            for (uint32_t k = 0; ok && k < n_sel; k++) { const uint32_t pi = sel[k] / (uint32_t)PG; if (!pp[pi]) { pp[pi] = page_get(cache, pi, false); if (!pp[pi]) ok = false; } }
            if (ok) {
                attn_job aj = { pp, sel, n_sel, D, (uint32_t)PG, group, row, cache->half, cache->q8, q, att, mx, lsum, scale };
                if (KH > 1) dispatch_apply_f(KH, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &aj, run_kh); else run_kh(&aj, 0);
                i = n_sel;
            }
            free(pp);
        }
        while (i < n_sel && ok) {
            const uint32_t pi = sel[i] / (uint32_t)PG;
            const uint8_t *pg = page_get(cache, pi, false);
            if (!pg) { ok = false; break; }
            for (; i < n_sel && sel[i] / (uint32_t)PG == pi; i++) {
                const uint32_t pp = sel[i] % (uint32_t)PG;
                for (uint32_t kh = 0; kh < KH; kh++) {
                    kv_load_vec(pg, cache->q8, cache->half, PG, row, 0, pp, kh, D, kb); kv_load_vec(pg, cache->q8, cache->half, PG, row, 1, pp, kh, D, vb);
                    for (uint32_t g = 0; g < group; g++) {
                        const uint32_t h = kh * group + g; const float *qh = q + (size_t)h * D;
                        double dot = 0; for (uint32_t d = 0; d < D; d++) dot += (double)qh[d] * kb[d];
                        float sc = (float)dot * scale, m2 = sc > mx[h] ? sc : mx[h];
                        float corr = expf(mx[h] - m2), wgt = expf(sc - m2);          /* corr is 0 on the first element (mx = -inf) */
                        float *ah = att + (size_t)h * D;
                        for (uint32_t d = 0; d < D; d++) ah[d] = ah[d] * corr + wgt * vb[d];
                        lsum[h] = lsum[h] * corr + wgt; mx[h] = m2;
                    }
                }
            }
        }
        if (ok) {
            for (uint32_t h = 0; h < H; h++) for (uint32_t d = 0; d < D; d++) att[(size_t)h * D + d] /= lsum[h];
            LMQ_DBG("attn_pregate", att, (size_t)H * D);
            for (uint32_t h = 0; h < H; h++) for (uint32_t d = 0; d < D; d++) att[(size_t)h * D + d] *= sigmoidf(gate[(size_t)h * D + d]);
            LMQ_DBG("attn_gated", att, (size_t)H * D);
            ok = lmq_matvec(&a->wo, att, out);
            if (ok) LMQ_DBG("attn_output", out, E);
        }
    }
    /* a page that this position completed goes to the spill file now; failure reports false and the call can be repeated */
    if (ok && cache->paged && (pos + 1) % PG == 0) ok = flush_full_pages(cache, pos + 1);
    if (ok && cache->paged) while (cache->resident > cache->max_resident && evict_one(cache, UINT32_MAX)) {}
    free(qf); free(gate); free(q); free(att); free(kn); free(vn); free(kb); free(vb); free(mx); free(lsum); free(sel);
    return ok;
}
