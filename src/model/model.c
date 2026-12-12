#include "debug.h"
#include "model.h"

#include <dispatch/dispatch.h>

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "attn.h"
#include "budget.h"
#include "ecache.h"
#include "gdn.h"
#include "mtl.h"
#include "mtl_ops.h"
#include "gguf.h"
#include "iquant.h"
#include "linear.h"
#include "moe.h"
#include "ngram.h"
#include "qwen4.h"
#include "qwen4_ops.h"
#include "routing.h"

#define MAXL LMQ_QWEN4_MAX_LAYERS
#define MAXSHARDS 8
#define FAIL(...) do { if (msg && msg_size) snprintf(msg, msg_size, __VA_ARGS__); goto fail; } while (0)

typedef struct { const lmq_model *m; uint32_t layer; } expert_ctx;

static void (*g_progress)(void *, const char *, uint64_t, uint64_t); static void *g_progress_ctx;
void lmq_model_set_progress(void (*cb)(void *, const char *, uint64_t, uint64_t), void *ctx) { g_progress = cb; g_progress_ctx = ctx; }
#define PROGRESS(stage, done, total) do { if (g_progress) g_progress(g_progress_ctx, (stage), (done), (total)); } while (0)

static bool g_os_cache = true;      /* expert reads go through the OS page cache (second level behind the engine's cache); off: F_NOCACHE */
void lmq_model_set_os_cache(bool on) { g_os_cache = on; }

/* GPU decode state: activations and scratch in shared memory (one token at a time). */
typedef struct {
    float *streams, *cur, *cur2, *blk, *inj1, *inj2, *mixed, *logits_r, *logits;
    float *s_hc, *s_gdn, *s_attn, *s_moe;
    int32_t *ids; float *wts;
    const uint8_t *slab; uint32_t slot_bytes;
    /* prefill block buffers (LMQ_PREFILL_BLOCK tokens) */
    float *streams_n, *cur_n, *cur2_n, *blk_n, *inj1_n, *inj2_n, *logits_rn, *wts_n, *shc_n, *sg_n, *sa_n, *sm_n;
    uint32_t *rps_n, *tok_n, *dst_n;
    float *ple_lent;        /* per-block PLE rows, carved from the lent cache slots (NULL: malloc per block) */
    void *pb_saved[15];     /* the 1,024-token buffers while larger ones borrowed from the expert cache are in use */
} gpu_ctx;

/* The prefill-block buffers, in allocation order (the larger block layout carved from lent cache slots uses the same order). */
#define PB_FIELDS(X) X(streams_n) X(cur_n) X(cur2_n) X(blk_n) X(inj1_n) X(inj2_n) X(logits_rn) X(wts_n) X(shc_n) X(sg_n) X(sa_n) X(sm_n) X(rps_n) X(tok_n) X(dst_n)
static void **pb_field(gpu_ctx *g, int i) {
    void **f[15]; int k = 0;
#define PB_ADDR(name) f[k++] = (void **)&g->name;
    PB_FIELDS(PB_ADDR)
#undef PB_ADDR
    return f[i];
}

static uint32_t g_pblock = 1024;     /* requested prefill block (lmq_set_prefill_block); larger than 1,024 borrows expert-cache slots while a long prompt is read */
void lmq_set_prefill_block(uint32_t n) { g_pblock = n < 1024 ? 1024 : n > LMQ_PREFILL_BLOCK_MAX ? LMQ_PREFILL_BLOCK_MAX : n / 1024 * 1024; }

typedef struct {
    bool recurrent;
    lmq_hc_mix_weights attn_mix, ffn_mix;
    lmq_gdn gdn;
    lmq_attn attn;
    lmq_moe moe;
    expert_ctx ectx;
    const lmq_gguf_tensor *gate_exps, *up_exps, *down_exps;
    size_t exp_shard[3];
} layer_t;

struct lmq_model {
    lmq_qwen4_config cfg;
    uint32_t experts_file;        /* the checkpoint's routed experts per token (cfg.n_expert_used may be lowered by experts_used) */
    lmq_gguf *g[MAXSHARDS]; int fd[MAXSHARDS], nfd[MAXSHARDS]; /* nfd: F_NOCACHE descriptors for explicit reads */ uint8_t *map[MAXSHARDS]; size_t maplen[MAXSHARDS]; size_t n;
    lmq_tokenizer *tok;
    layer_t layer[MAXL];
    uint32_t run_layers;
    lmq_weight token_embd, output, ple_table;
    lmq_hc_mix_weights head_mix;
    lmq_ple_weights ple;
    float *owned[256]; size_t n_owned;       /* converted tensors (F16 etc.), freed on close */
    uint32_t ple_ngram_vocab, max_context;
    bool gpu, compat, mtp;
    uint8_t *arena; size_t arena_used, arena_cap;   /* GPU mode: all hot weights and vectors live here */
    gpu_ctx *gx;                                    /* non-NULL in GPU mode */
    lmq_attn_cache_opts kvopt; char *kv_dir;
    lmq_weight mtp_eh; const float *mtp_enorm, *mtp_hnorm; lmq_hc_mix_weights mtp_head;
    lmq_budget ledger; lmq_ecache *ecache; uint64_t hot_bytes, session_bytes;
    uint32_t pb_n, pb_slots; size_t pb_sz[15], pb_bytes, pb_ple_off;   /* larger prefill block: tokens, cache slots it borrows, buffer sizes and their total (pb_n 0: off) */
    const lmq_gguf_tensor *tok_t, *ple_t; size_t tok_shard, ple_shard;
    lmq_ngram_config ngram;
    uint64_t snap_model_id;
    char name[128];                                 /* general.name of the checkpoint */                         /* identity of the weight files (sizes and modification times), part of a snapshot's signature */
};

struct lmq_session {
    const lmq_model *m;
    uint32_t pos;       /* next slot */
    uint32_t next_pos;  /* next rotary position of a text token (differs from pos after images) */
    float *gdn_state[MAXL];
    lmq_attn_cache acache[MAXL];
    float *ple_hist, *ple_emb, *h_last;
    lmq_ngram_history hist;
    size_t bytes;
};

/* ---- binding helpers ---- */

static const lmq_gguf_tensor *find(const lmq_model *m, const char *name, size_t *shard) {
    for (size_t i = 0; i < m->n; i++) { const lmq_gguf_tensor *t = lmq_gguf_find(m->g[i], name); if (t) { *shard = i; return t; } }
    return NULL;
}

static void *arena_put(lmq_model *m, const void *src, size_t n) {
    const size_t off = (m->arena_used + 63) & ~(size_t)63;
    if (!m->arena || off + n > m->arena_cap) return NULL;
    memcpy(m->arena + off, src, n);
    m->arena_used = off + n;
    return m->arena + off;
}

static bool wt(lmq_model *m, const char *name, lmq_weight *w) {
    size_t s; const lmq_gguf_tensor *t = find(m, name, &s);
    if (!t || t->n_dims != 2 || !t->nbytes) return false;
    *w = (lmq_weight){ t->type, t->dims[1], t->dims[0], m->map[s] + t->abs_offset };
    if (m->arena && strcmp(name, "token_embd.weight") && strcmp(name, "per_layer_token_embd.weight")) {   /* the two big tables stay on disk */
        void *p = arena_put(m, w->data, t->nbytes);
        if (!p) return false;
        w->data = p;
    }
    return true;
}

/* float vector: zero-copy for F32 (offsets are 32-byte aligned), converted copy otherwise; GPU mode copies into the arena */
static const float *vec(lmq_model *m, const char *name, uint64_t expect_n) {
    size_t s; const lmq_gguf_tensor *t = find(m, name, &s);
    if (!t || !t->nbytes) return NULL;
    uint64_t n = 1; for (uint32_t d = 0; d < t->n_dims; d++) n *= t->dims[d];
    if (n != expect_n) return NULL;
    if (t->type == LMQ_TYPE_F32) return m->arena ? (const float *)arena_put(m, m->map[s] + t->abs_offset, n * sizeof(float)) : (const float *)(const void *)(m->map[s] + t->abs_offset);
    if (m->n_owned >= 256) return NULL;
    float *f = malloc(n * sizeof *f);
    size_t rb = lmq_gguf_row_bytes(t->type, t->dims[0]);
    if (!f || !rb) { free(f); return NULL; }
    uint64_t rows = n / t->dims[0];
    for (uint64_t r = 0; r < rows; r++)
        if (!lmq_dequant_row(t->type, m->map[s] + t->abs_offset + r * rb, rb, f + r * t->dims[0], t->dims[0])) { free(f); return NULL; }
    if (m->arena) { const float *r = (const float *)arena_put(m, f, n * sizeof *f); free(f); return r; }
    m->owned[m->n_owned++] = f;
    return f;
}

/* Byte sizes of the 15 prefill-block buffers (PB_FIELDS order) for blocks of NB tokens. */
static void pb_sizes(const lmq_model *m, uint32_t NB, uint32_t bind_layers, size_t sz[15]) {
    const lmq_qwen4_config *c = &m->cfg; const uint32_t U = c->n_expert_used, E = c->n_embd, HC = c->hc_count; const size_t HD = (size_t)E * HC;
    size_t hcn = lmq_mtl_hc_scratch_floats_n(&m->head_mix, NB), gdnn = 0, attnn = 0, moen = 0;
    for (uint32_t il = 0; il < bind_layers; il++) {
        size_t t = lmq_mtl_hc_scratch_floats_n(&m->layer[il].attn_mix, NB); if (t > hcn) hcn = t;
        if (m->layer[il].recurrent) { t = lmq_mtl_gdn_scratch_floats_n(&m->layer[il].gdn, NB); if (t > gdnn) gdnn = t; } else { t = lmq_mtl_attn_scratch_floats_n(&m->layer[il].attn, NB); if (t > attnn) attnn = t; }
        t = lmq_mtl_moe_scratch_floats_n(&m->layer[il].moe, NB); if (t > moen) moen = t;
    }
    const size_t v[15] = { (size_t)NB * HD * 4, (size_t)NB * E * 4, (size_t)NB * E * 4, (size_t)NB * E * 4, (size_t)NB * HC * 4, (size_t)NB * HC * 4,
        (size_t)NB * c->n_expert * 4, (size_t)NB * U * 4, hcn * 4, gdnn * 4 + 64, attnn * 4 + 64, moen * 4, (size_t)NB * 12, (size_t)NB * U * 4, (size_t)NB * U * 4 };
    memcpy(sz, v, sizeof v);
}

/* Bytes of the GPU decode and prefill-block scratch buffers (mirrors the allocations in lmq_model_open_ex) */
static uint64_t gpu_scratch_bytes(const lmq_model *m, uint32_t bind_layers) {
    const lmq_qwen4_config *c = &m->cfg; const uint32_t NB = LMQ_PREFILL_BLOCK, U = c->n_expert_used, E = c->n_embd, HC = c->hc_count;
    const size_t HD = (size_t)E * HC;
    size_t hcn = lmq_mtl_hc_scratch_floats_n(&m->head_mix, NB), gdnn = 0, attnn = 0, moen = 0, hcs = lmq_mtl_hc_scratch_floats(&m->head_mix), gdns = 0, attns = 0, moes = 0;
    for (uint32_t il = 0; il < bind_layers; il++) {
        const layer_t *L = &m->layer[il]; size_t t;
        t = lmq_mtl_hc_scratch_floats_n(&L->attn_mix, NB); if (t > hcn) hcn = t;
        t = lmq_mtl_hc_scratch_floats(&L->attn_mix); if (t > hcs) hcs = t;
        if (L->recurrent) { t = lmq_mtl_gdn_scratch_floats_n(&L->gdn, NB); if (t > gdnn) gdnn = t; t = lmq_mtl_gdn_scratch_floats(&L->gdn); if (t > gdns) gdns = t; }
        else { t = lmq_mtl_attn_scratch_floats_n(&L->attn, NB); if (t > attnn) attnn = t; t = lmq_mtl_attn_scratch_floats(&L->attn); if (t > attns) attns = t; }
        t = lmq_mtl_moe_scratch_floats_n(&L->moe, NB); if (t > moen) moen = t;
        t = lmq_mtl_moe_scratch_floats(&L->moe); if (t > moes) moes = t;
    }
    uint64_t f = HD + 3 * (uint64_t)E + 32 + c->n_expert + c->vocab + hcs + gdns + attns + moes + 64;                    /* decode buffers (floats) */
    f += (uint64_t)NB * (HD + 3 * (uint64_t)E + 2 * (uint64_t)HC + c->n_expert + U) + hcn + gdnn + attnn + moen;          /* prefill block buffers (floats) */
    return f * 4 + (uint64_t)NB * (12 + 2 * U * 4) + 3 * 16384;                                                          /* + rotary positions and token/destination lists */
}

static double g_t_gwait, g_t_ghost, g_t_gcpu_total; static unsigned long g_n_gpu_tokens;
static unsigned long g_car_layers, g_car_missing, g_car_swapped, g_car_dropped;
static double g_pf_dense, g_pf_route, g_pf_fetch, g_pf_expert, g_pf_setup;   /* prefill wall time: dense half (encode + wait), host routing, expert reads, expert step wait, token setup */
static double g_t_pre, g_t_moe, g_t_fetch, g_t_head, g_t_mix1, g_t_blk_gdn, g_t_blk_attn, g_t_mix2; static unsigned long g_n_layer;
static double wall(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

static void expert_prefetch(void *ctx, const uint32_t *experts, size_t n) {
    const expert_ctx *c = ctx;
    lmq_model *m = (lmq_model *)c->m;
    const layer_t *L = &m->layer[c->layer];
    uint32_t keys[96], nb[96]; int fds[96]; uint64_t offs[96]; size_t k = 0;
    if (n > 32) n = 32;
    double tf = wall();
    for (size_t i = 0; i < n; i++) for (int w = 0; w < 3; w++) {
        const lmq_gguf_tensor *t = w == LMQ_EXPERT_GATE ? L->gate_exps : w == LMQ_EXPERT_UP ? L->up_exps : L->down_exps;
        uint64_t off, nn;
        if (!lmq_gguf_expert_slice(t, experts[i], &off, &nn) || nn > UINT32_MAX) continue;
        keys[k] = ((uint32_t)c->layer * 3u + (uint32_t)w) * m->cfg.n_expert + experts[i]; fds[k] = m->nfd[L->exp_shard[w]]; offs[k] = off; nb[k] = (uint32_t)nn; k++;
    }
    lmq_ecache_prefetch(m->ecache, k, keys, fds, offs, nb);
    g_t_fetch += wall() - tf;
}

static void *expert_prefetch_begin(void *ctx, const uint32_t *experts, size_t n, int *job_of_slice) {
    const expert_ctx *c = ctx;
    lmq_model *m = (lmq_model *)c->m;
    const layer_t *L = &m->layer[c->layer];
    uint32_t keys[96], nb[96]; int fds[96], jobs[96]; uint64_t offs[96]; size_t k = 0;
    if (n > 32) n = 32;
    for (size_t i = 0; i < n; i++) for (int w = 0; w < 3; w++) {
        const lmq_gguf_tensor *t = w == LMQ_EXPERT_GATE ? L->gate_exps : w == LMQ_EXPERT_UP ? L->up_exps : L->down_exps;
        uint64_t off, nn;
        if (!lmq_gguf_expert_slice(t, experts[i], &off, &nn) || nn > UINT32_MAX) return NULL;
        keys[k] = ((uint32_t)c->layer * 3u + (uint32_t)w) * m->cfg.n_expert + experts[i]; fds[k] = m->nfd[L->exp_shard[w]]; offs[k] = off; nb[k] = (uint32_t)nn; k++;
    }
    lmq_prefetch *h = lmq_ecache_prefetch_begin(m->ecache, k, keys, fds, offs, nb, jobs);
    if (h && job_of_slice) memcpy(job_of_slice, jobs, k * sizeof(int));
    return h;
}
static bool expert_prefetch_wait(void *h, int job) { return lmq_prefetch_wait(h, job); }
static bool expert_prefetch_end(void *h) { return lmq_prefetch_end(h); }

static bool expert_fetch(void *ctx, int which, uint32_t e, lmq_weight *out) {
    double tf = wall();
    const expert_ctx *c = ctx;
    lmq_model *m = (lmq_model *)c->m;
    const layer_t *L = &m->layer[c->layer];
    const lmq_gguf_tensor *t = which == LMQ_EXPERT_GATE ? L->gate_exps : which == LMQ_EXPERT_UP ? L->up_exps : L->down_exps;
    uint64_t off, n;
    if (!lmq_gguf_expert_slice(t, e, &off, &n) || n > UINT32_MAX) return false;
    uint32_t key = ((uint32_t)c->layer * 3u + (uint32_t)which) * m->cfg.n_expert + e;
    const uint8_t *p = lmq_ecache_get(m->ecache, key, m->nfd[L->exp_shard[which]], off, (uint32_t)n);
    g_t_fetch += wall() - tf;
    if (!p) return false;
    *out = (lmq_weight){ t->type, t->dims[1], t->dims[0], p };
    return true;
}

void lmq_model_close(lmq_model *m) {
    if (!m) return;
    lmq_ecache_free(m->ecache); free(m->kv_dir);
    if (m->gx) { gpu_ctx *g = m->gx; float *fl[] = { g->streams, g->cur, g->cur2, g->blk, g->inj1, g->inj2, g->mixed, g->logits_r, g->logits, g->s_hc, g->s_gdn, g->s_attn, g->s_moe, g->wts, g->streams_n, g->cur_n, g->cur2_n, g->blk_n, g->inj1_n, g->inj2_n, g->logits_rn, g->wts_n, g->shc_n, g->sg_n, g->sa_n, g->sm_n }; for (size_t i = 0; i < sizeof fl / sizeof *fl; i++) lmq_mtl_free(fl[i]); lmq_mtl_free(g->ids); lmq_mtl_free(g->rps_n); lmq_mtl_free(g->tok_n); lmq_mtl_free(g->dst_n); free(g); }
    if (m->arena) lmq_mtl_free(m->arena);
    lmq_tokenizer_free(m->tok);
    for (size_t i = 0; i < m->n_owned; i++) free(m->owned[i]);
    for (size_t i = 0; i < m->n; i++) {
        if (m->map[i] && m->map[i] != MAP_FAILED) munmap(m->map[i], m->maplen[i]);
        if (m->fd[i] >= 0) close(m->fd[i]);
        if (m->nfd[i] >= 0) close(m->nfd[i]);
        lmq_gguf_free(m->g[i]);
    }
    free(m);
}

const lmq_tokenizer *lmq_model_tokenizer(const lmq_model *m) { return m->tok; }
uint32_t lmq_model_vocab(const lmq_model *m) { return m->cfg.vocab; }
uint32_t lmq_model_embd(const lmq_model *m) { return m->cfg.n_embd; }
uint32_t lmq_model_layers(const lmq_model *m) { return m->run_layers; }
uint32_t lmq_model_window(const lmq_model *m) { return m->max_context; }
const char *lmq_model_name(const lmq_model *m) { return m->name; }

lmq_model *lmq_model_open(const char *const *paths, size_t n_shards, char *msg, size_t msg_size) { return lmq_model_open_ex(paths, n_shards, NULL, msg, msg_size); }

lmq_model *lmq_model_open_ex(const char *const *paths, size_t n_shards, const lmq_model_options *opts, char *msg, size_t msg_size) {
    if (n_shards == 0 || n_shards > MAXSHARDS) { if (msg && msg_size) snprintf(msg, msg_size, "shard count out of range"); return NULL; }
    lmq_model *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    for (size_t i = 0; i < MAXSHARDS; i++) m->fd[i] = m->nfd[i] = -1;
    for (size_t i = 0; i < n_shards; i++) {
        PROGRESS("reading the model files", i, n_shards);
        const char *err = NULL;
        m->fd[i] = open(paths[i], O_RDONLY);
        if (m->fd[i] < 0) FAIL("cannot open %s", paths[i]);
        m->nfd[i] = open(paths[i], O_RDONLY);
        if (m->nfd[i] < 0 || (!g_os_cache && fcntl(m->nfd[i], F_NOCACHE, 1) != 0)) FAIL("cannot open %s uncached", paths[i]);
        m->n = i + 1;
        m->g[i] = lmq_gguf_open_fd(m->fd[i], &err);
        if (!m->g[i]) FAIL("%s: %s", paths[i], err ? err : "parse error");
        char cm[200];
        if (!lmq_gguf_check_codecs(m->g[i], cm, sizeof cm)) FAIL("%s", cm);
        { struct stat sb; if (fstat(m->fd[i], &sb) == 0) { m->snap_model_id = m->snap_model_id * 1099511628211ull + (uint64_t)sb.st_size; m->snap_model_id = m->snap_model_id * 1099511628211ull + (uint64_t)sb.st_mtime; } }
        m->maplen[i] = (size_t)m->g[i]->file_size;
        m->map[i] = mmap(NULL, m->maplen[i], PROT_READ, MAP_PRIVATE, m->fd[i], 0);
        if (m->map[i] == MAP_FAILED) FAIL("cannot map %s", paths[i]);
    }
    if (opts && opts->ggml_compat) m->compat = true;
    if (opts && opts->use_mtp) m->mtp = true;
    if (opts && opts->kv_ssd_dir) { m->kv_dir = strdup(opts->kv_ssd_dir); m->kvopt.ssd_dir = m->kv_dir; m->kvopt.resident_pages = opts->kv_resident_pages ? opts->kv_resident_pages : 8; }
    lmq_set_ggml_compat(m->compat);
    if (opts && opts->use_gpu) {
        PROGRESS("compiling the GPU kernels", 0, 0);
        if (!lmq_mtl_available()) FAIL("GPU requested but no Metal device or kernel compile failed");
        if (opts->kv_ssd_dir) FAIL("the GPU path keeps the attention cache in memory: do not combine --gpu with --kv-dir");
        m->gpu = true;
        for (size_t i = 0; i < n_shards; i++) for (uint64_t ti = 0; ti < m->g[i]->tensor_count; ti++) {   /* refuse at open, not at the first forward */
            const lmq_gguf_tensor *t = &m->g[i]->tensors[ti];
            if (t->n_dims < 2 || t->dims[0] < 32 || !strncmp(t->name, "token_embd", 10) || !strncmp(t->name, "per_layer_token_embd", 20)) continue;
            if (!lmq_mtl_supports_mv(t->type)) FAIL("tensor %s uses codec type %u that the Metal engine does not implement yet; run with --cpu", t->name, (unsigned)t->type);
        }
        lmq_attn_set_gpu_alloc(lmq_mtl_alloc, lmq_mtl_free);
    }
    if (!lmq_qwen4_config_load(m->g[0], m->fd[0], &m->cfg, msg, msg_size)) goto fail;
    m->experts_file = m->cfg.n_expert_used;
    if (opts && opts->experts_used) {
        if (opts->experts_used > m->cfg.n_expert_used) FAIL("--experts %u: the checkpoint routes %u experts per token, use a value from 1 to %u", opts->experts_used, m->cfg.n_expert_used, m->cfg.n_expert_used);
        m->cfg.n_expert_used = opts->experts_used;
    }
    { const lmq_gguf *gs[MAXSHARDS]; for (size_t i = 0; i < n_shards; i++) gs[i] = m->g[i];
      if (!lmq_qwen4_check_tensors(&m->cfg, gs, n_shards, msg, msg_size)) goto fail; }
    if (!lmq_gguf_get_string(m->g[0], m->fd[0], "general.name", m->name, sizeof m->name) || !m->name[0]) snprintf(m->name, sizeof m->name, "Qwen4");
    PROGRESS("loading the tokenizer", 0, 0);
    m->tok = lmq_tokenizer_load(m->g[0], m->fd[0], msg, msg_size);
    if (!m->tok) goto fail;
    if (lmq_tokenizer_vocab_size(m->tok) != m->cfg.vocab) FAIL("tokenizer size differs from vocab");

    const lmq_qwen4_config *c = &m->cfg;
    const uint32_t E = c->n_embd, HC = c->hc_count;
    const size_t HD = (size_t)E * HC;
    m->run_layers = c->n_layers - c->mtp_layers;
    if (m->mtp && c->mtp_layers != 1) FAIL("MTP requested but the checkpoint has %u MTP layers (expected 1)", c->mtp_layers);
    const uint32_t bind_layers = m->run_layers + (m->mtp ? 1u : 0u);
    char nm[128];
    if (m->gpu) {      /* every hot weight and vector is copied once into shared memory the GPU reads in place */
        uint64_t need = 0;
        for (size_t i = 0; i < m->n; i++) for (uint64_t k = 0; k < m->g[i]->tensor_count; k++) {
            const lmq_gguf_tensor *t = &m->g[i]->tensors[k];
            bool mtp = !strncmp(t->name, "blk.", 4) && (uint32_t)atoi(t->name + 4) >= bind_layers;
            if (mtp || strstr(t->name, "_exps.weight") || !strcmp(t->name, "per_layer_token_embd.weight") || !strcmp(t->name, "token_embd.weight")) continue;
            need += t->nbytes + 64;
        }
        m->arena_cap = (size_t)need + (160u << 20);
        m->arena = lmq_mtl_alloc(m->arena_cap);
        if (!m->arena) FAIL("cannot allocate %.2f GB of GPU memory for the weights", (double)m->arena_cap / 1e9);
    }
    PROGRESS("loading the layers", 0, bind_layers);
    for (uint32_t il = 0; il < bind_layers; il++) {
        layer_t *L = &m->layer[il];
        PROGRESS("loading the layers", il, bind_layers);
        L->recurrent = c->recurrent[il];
        #define N(fmt) (snprintf(nm, sizeof nm, "blk.%u." fmt, il), nm)
        #define WT(fmt, dst) do { if (!wt(m, N(fmt), &(dst))) FAIL("cannot bind %s", nm); } while (0)
        #define VEC(fmt, n, dst) do { (dst) = vec(m, N(fmt), (n)); if (!(dst)) FAIL("cannot bind %s", nm); } while (0)
        for (int k = 0; k < 2; k++) {
            lmq_hc_mix_weights *h = k ? &L->ffn_mix : &L->attn_mix;
            *h = (lmq_hc_mix_weights){ E, HC, c->hc_low_rank, c->rms_eps, NULL, {0}, {0}, {0} };
            if (k) { VEC("hc_ffn_norm.weight", HD, h->w_norm); WT("hc_ffn_down_inject.weight", h->down_inject); WT("hc_ffn_up.weight", h->up); }
            else   { VEC("hc_attn_norm.weight", HD, h->w_norm); WT("hc_attn_down_inject.weight", h->down_inject); WT("hc_attn_up.weight", h->up); }
        }
        if (L->recurrent) {
            lmq_gdn *g = &L->gdn;
            *g = (lmq_gdn){ E, c->ssm_groups, c->ssm_rank, c->ssm_state, c->ssm_conv, c->rms_eps, {0}, {0}, NULL, NULL, NULL, NULL, {0} };
            WT("attn_qkv_gate.weight", g->qkvz); WT("ssm_beta_alpha.weight", g->beta_alpha); WT("ssm_out.weight", g->out);
            VEC("ssm_conv1d.weight", (uint64_t)lmq_gdn_conv_channels(g) * c->ssm_conv, g->conv_w);
            VEC("ssm_dt.bias", c->ssm_rank, g->dt_bias); VEC("ssm_a", c->ssm_rank, g->a); VEC("ssm_norm.weight", c->ssm_state, g->norm);
        } else {
            lmq_attn *a = &L->attn;
            uint32_t kp = c->compress_ratio[il];
            *a = (lmq_attn){ E, c->n_head, c->n_head_kv, c->key_len, c->rope_dims, c->rope_base, c->rms_eps, {0}, {0}, {0}, {0}, NULL, NULL,
                             kp, kp ? c->idx_top_k / kp : 0, c->idx_heads, c->idx_key_len, {0}, {0}, NULL, NULL, m->compat || m->gpu, { c->rope_sections[0], c->rope_sections[1], c->rope_sections[2] } };
            if (kp) { WT("indexer.q_proj.weight", a->idx_q); WT("indexer.k_proj.weight", a->idx_k); VEC("indexer.q_norm.weight", c->idx_key_len, a->idx_q_norm); VEC("indexer.k_norm.weight", c->idx_key_len, a->idx_k_norm); }
            WT("attn_q.weight", a->wq); WT("attn_k.weight", a->wk); WT("attn_v.weight", a->wv); WT("attn_output.weight", a->wo);
            VEC("attn_q_norm.weight", c->key_len, a->q_norm); VEC("attn_k_norm.weight", c->key_len, a->k_norm);
        }
        lmq_moe *mo = &L->moe;
        *mo = (lmq_moe){ E, c->n_expert, c->n_expert_used, c->expert_ff, c->shared_ff, {0}, {0}, {0}, {0}, {0}, expert_fetch, &L->ectx, expert_prefetch, expert_prefetch_begin, expert_prefetch_wait, expert_prefetch_end };
        WT("ffn_gate_inp.weight", mo->router);
        { size_t sh; const lmq_gguf_tensor *gt = find(m, N("ffn_gate_inp_shexp.weight"), &sh);   /* stored as a 1-D F32 vector of n_embd */
          if (!gt || gt->n_dims != 1 || gt->type != LMQ_TYPE_F32 || gt->dims[0] != E) FAIL("cannot bind %s", nm);
          mo->shared_gate_in = (lmq_weight){ LMQ_TYPE_F32, 1, E, m->map[sh] + gt->abs_offset };
          if (m->arena) { mo->shared_gate_in.data = arena_put(m, mo->shared_gate_in.data, E * sizeof(float)); if (!mo->shared_gate_in.data) FAIL("GPU memory exhausted"); } }
        WT("ffn_gate_shexp.weight", mo->shared_gate); WT("ffn_up_shexp.weight", mo->shared_up); WT("ffn_down_shexp.weight", mo->shared_down);
        { size_t s;
          L->gate_exps = find(m, N("ffn_gate_exps.weight"), &s); L->exp_shard[0] = s;
          L->up_exps = find(m, N("ffn_up_exps.weight"), &s);     L->exp_shard[1] = s;
          L->down_exps = find(m, N("ffn_down_exps.weight"), &s); L->exp_shard[2] = s; }
        L->ectx = (expert_ctx){ m, il };
        #undef WT
        #undef VEC
        #undef N
    }
    if (m->mtp) {
        char nn[96]; const uint32_t il = m->run_layers; const size_t HDm = (size_t)E * HC;
        snprintf(nn, sizeof nn, "blk.%u.nextn.eh_proj.weight", il); if (!wt(m, nn, &m->mtp_eh)) FAIL("cannot bind %s", nn);
        snprintf(nn, sizeof nn, "blk.%u.nextn.enorm.weight", il); m->mtp_enorm = vec(m, nn, E); if (!m->mtp_enorm) FAIL("cannot bind %s", nn);
        snprintf(nn, sizeof nn, "blk.%u.nextn.hnorm.weight", il); m->mtp_hnorm = vec(m, nn, HDm); if (!m->mtp_hnorm) FAIL("cannot bind %s", nn);
        m->mtp_head = (lmq_hc_mix_weights){ E, HC, c->hc_low_rank, c->rms_eps, NULL, {0}, {0}, {0} };
        snprintf(nn, sizeof nn, "blk.%u.nextn.hc_head_norm.weight", il); m->mtp_head.w_norm = vec(m, nn, HDm); if (!m->mtp_head.w_norm) FAIL("cannot bind %s", nn);
        snprintf(nn, sizeof nn, "blk.%u.nextn.hc_head_down.weight", il); if (!wt(m, nn, &m->mtp_head.down)) FAIL("cannot bind %s", nn);
        snprintf(nn, sizeof nn, "blk.%u.nextn.hc_head_up.weight", il); if (!wt(m, nn, &m->mtp_head.up)) FAIL("cannot bind %s", nn);
        if (m->mtp_eh.rows != E || m->mtp_eh.cols != 2ull * E) FAIL("nextn.eh_proj has shape %llu x %llu, expected %u x %u", (unsigned long long)m->mtp_eh.cols, (unsigned long long)m->mtp_eh.rows, 2 * E, E);
    }
    if (!wt(m, "token_embd.weight", &m->token_embd) || !wt(m, "output.weight", &m->output) || !wt(m, "per_layer_token_embd.weight", &m->ple_table)) FAIL("cannot bind embeddings");
    m->tok_t = find(m, "token_embd.weight", &m->tok_shard); m->ple_t = find(m, "per_layer_token_embd.weight", &m->ple_shard);
    m->head_mix = (lmq_hc_mix_weights){ E, HC, c->hc_low_rank, c->rms_eps, vec(m, "output_hc_norm.weight", HD), {0}, {0}, {0} };
    if (!m->head_mix.w_norm || !wt(m, "output_hc_down.weight", &m->head_mix.down) || !wt(m, "output_hc_up.weight", &m->head_mix.up)) FAIL("cannot bind output head");
    {   /* PLE block (one layer) */
        snprintf(nm, sizeof nm, "blk.%u.ple_key.weight", c->ple_layer);
        lmq_ple_weights *p = &m->ple;
        *p = (lmq_ple_weights){ E, HC, c->ple_conv, c->ple_ngram, c->rms_eps, {0}, {0}, NULL, NULL, NULL, NULL };
        char a[96], b[96], d[96], e[96], f[96];
        snprintf(a, sizeof a, "blk.%u.ple_key.weight", c->ple_layer); snprintf(b, sizeof b, "blk.%u.ple_value.weight", c->ple_layer);
        snprintf(d, sizeof d, "blk.%u.ple_norm_key.weight", c->ple_layer); snprintf(e, sizeof e, "blk.%u.ple_norm_query.weight", c->ple_layer);
        snprintf(f, sizeof f, "blk.%u.ple_norm_conv.weight", c->ple_layer);
        char g2[96]; snprintf(g2, sizeof g2, "blk.%u.ple_conv1d.weight", c->ple_layer);
        p->norm_key = vec(m, d, HD); p->norm_query = vec(m, e, HD); p->norm_conv = vec(m, f, HD); p->conv_w = vec(m, g2, HD * c->ple_conv);
        if (!wt(m, a, &p->key) || !wt(m, b, &p->value) || !p->norm_key || !p->norm_query || !p->norm_conv || !p->conv_w) FAIL("cannot bind PLE block");
    }
    m->ngram.vocab_size = c->vocab; m->ngram.eos = c->ple_eos;
    for (int i = 0; i < 3; i++) m->ngram.multipliers[i] = (uint64_t)c->ple_multipliers[i];
    for (uint32_t i = 0; i < c->ple_head_count && i < LMQ_NGRAM_HEADS; i++) m->ngram.head_sizes[i] = (uint32_t)c->ple_head_vocab[i];
    /* ---- ledger: charge everything the engine owns, then size the expert cache ---- */
    {
        lmq_model_options o = opts ? *opts : (lmq_model_options){ 0, 0, false, false, 0, false, NULL, 0, 0 };
        m->max_context = o.max_context ? o.max_context : 8192;
        if (!o.headroom_bytes) o.headroom_bytes = 250000000ull;
        if (!lmq_budget_init(&m->ledger, o.headroom_bytes)) FAIL("headroom exceeds the engine cap");
        uint64_t hot = 0, expert_total = 0; uint32_t slot = 0;
        for (size_t i = 0; i < m->n; i++) for (uint64_t k = 0; k < m->g[i]->tensor_count; k++) {
            const lmq_gguf_tensor *t = &m->g[i]->tensors[k];
            bool mtp = !strncmp(t->name, "blk.", 4) && (uint32_t)atoi(t->name + 4) >= bind_layers;
            if (mtp || !strcmp(t->name, "per_layer_token_embd.weight") || !strcmp(t->name, "token_embd.weight")) continue;
            if (strstr(t->name, "_exps.weight")) { expert_total += t->nbytes; uint64_t off, n; if (lmq_gguf_expert_slice(t, 0, &off, &n) && n > slot) slot = (uint32_t)n; }
            else hot += t->nbytes;
        }
        m->hot_bytes = hot;
        uint64_t sess = 0;
        for (uint32_t il = 0; il < bind_layers; il++)
            sess += m->layer[il].recurrent ? (uint64_t)lmq_gdn_state_floats(&m->layer[il].gdn) * 4 : (uint64_t)lmq_attn_cache_bytes_ex(&m->layer[il].attn, m->max_context, &m->kvopt);
        sess += (uint64_t)lmq_ple_history_floats(&m->ple) * 4 + 65536;
        m->session_bytes = sess;
        uint64_t fixed = hot + lmq_tokenizer_bytes(m->tok) + sess;
        for (size_t i = 0; i < m->n_owned; i++) fixed += 0; /* converted vectors are tiny (F16 conv weights); counted in the slack below */
        fixed += (m->gpu ? gpu_scratch_bytes(m, bind_layers) : 0) + (64ull << 20); /* scratch buffers (GPU prefill blocks included), converted vectors and allocator slack */
        if (!lmq_budget_reserve(&m->ledger, fixed)) {
            if (msg && msg_size) snprintf(msg, msg_size, "capacity error: working weights %.2f GB + tokenizer + one session %.2f GB exceed the %.2f GB usable under the engine cap (headroom %.2f GB)",
                (double)hot / 1e9, (double)(fixed - hot) / 1e9, (double)(m->ledger.capacity_bytes - o.headroom_bytes) / 1e9, (double)o.headroom_bytes / 1e9);
            goto fail;
        }
        PROGRESS("reserving the expert cache", 0, 0);
        uint64_t avail = (m->ledger.capacity_bytes - o.headroom_bytes) - m->ledger.reserved_bytes;
        uint64_t want = o.expert_cache_bytes ? o.expert_cache_bytes : avail;
        if (want > expert_total) want = expert_total;
        if (want > avail) FAIL("capacity error: expert cache of %.2f GB does not fit (%.2f GB left)", (double)want / 1e9, (double)avail / 1e9);
        m->ecache = m->gpu ? lmq_ecache_new_with(&m->ledger, want, slot, m->cfg.n_expert * 3u * bind_layers, lmq_mtl_alloc, lmq_mtl_free) : lmq_ecache_new(&m->ledger, want, slot, m->cfg.n_expert * 3u * bind_layers);
        if (!m->ecache) FAIL("capacity error: expert cache could not be reserved%s", m->gpu ? " in GPU-visible memory" : "");
    }
    lmq_set_matvec_hook(NULL);
    PROGRESS("preparing the GPU buffers", 0, 0);
    if (m->gpu) {
        gpu_ctx *g = calloc(1, sizeof *g); m->gx = g;
        if (!g) FAIL("out of memory");
        size_t hcs = lmq_mtl_hc_scratch_floats(&m->head_mix), gdns = 0, attns = 0, moes = 0;
        for (uint32_t il = 0; il < bind_layers; il++) {
            size_t t = lmq_mtl_hc_scratch_floats(&m->layer[il].attn_mix); if (t > hcs) hcs = t;
            if (m->layer[il].recurrent) { t = lmq_mtl_gdn_scratch_floats(&m->layer[il].gdn); if (t > gdns) gdns = t; }
            else { t = lmq_mtl_attn_scratch_floats(&m->layer[il].attn); if (t > attns) attns = t; }
            t = lmq_mtl_moe_scratch_floats(&m->layer[il].moe); if (t > moes) moes = t;
        }
        const uint32_t U = c->n_expert_used;
        g->streams = lmq_mtl_alloc(HD * 4); g->cur = lmq_mtl_alloc(E * 4); g->cur2 = lmq_mtl_alloc(E * 4); g->blk = lmq_mtl_alloc(E * 4); g->inj1 = lmq_mtl_alloc(64); g->inj2 = lmq_mtl_alloc(64);
        g->mixed = lmq_mtl_alloc(E * 4); g->logits_r = lmq_mtl_alloc((size_t)c->n_expert * 4); g->logits = lmq_mtl_alloc((size_t)c->vocab * 4);
        g->s_hc = lmq_mtl_alloc(hcs * 4); g->s_gdn = lmq_mtl_alloc((gdns + 16) * 4); g->s_attn = lmq_mtl_alloc((attns + 16) * 4); g->s_moe = lmq_mtl_alloc(moes * 4);
        g->ids = lmq_mtl_alloc(3 * U * 4); g->wts = lmq_mtl_alloc(U * 4);
        g->slab = lmq_ecache_slab(m->ecache, &g->slot_bytes);
        {   size_t sz[15]; pb_sizes(m, LMQ_PREFILL_BLOCK, bind_layers, sz);
            for (int i = 0; i < 15; i++) *pb_field(g, i) = lmq_mtl_alloc(sz[i]);
            /* a larger block borrows the end of the expert cache while a long prompt is read (at most a third of the slots) */
            if (g_pblock > LMQ_PREFILL_BLOCK && m->ecache && g->slot_bytes) {
                pb_sizes(m, g_pblock, bind_layers, m->pb_sz); m->pb_bytes = 0;
                for (int i = 0; i < 15; i++) m->pb_bytes += (m->pb_sz[i] + 255) / 256 * 256;
                m->pb_ple_off = m->pb_bytes; m->pb_bytes += (size_t)g_pblock * c->ple_layer_dim * LMQ_NGRAM_HEADS * 4;     /* the PLE rows of a block live there too, so the borrowed memory covers all of the larger block */
                const uint64_t ns = (m->pb_bytes + g->slot_bytes - 1) / g->slot_bytes; const uint32_t total = lmq_ecache_stats_get(m->ecache).slots;
                if (ns <= total / 3) { m->pb_n = g_pblock; m->pb_slots = (uint32_t)ns; }
            }
            if (!g->streams_n || !g->cur_n || !g->cur2_n || !g->blk_n || !g->inj1_n || !g->inj2_n || !g->logits_rn || !g->wts_n || !g->shc_n || !g->sg_n || !g->sa_n || !g->sm_n || !g->rps_n || !g->tok_n || !g->dst_n) FAIL("cannot allocate GPU prefill buffers");
        }
        if (!g->streams || !g->cur || !g->cur2 || !g->blk || !g->inj1 || !g->inj2 || !g->mixed || !g->logits_r || !g->logits || !g->s_hc || !g->s_gdn || !g->s_attn || !g->s_moe || !g->ids || !g->wts) FAIL("cannot allocate GPU scratch memory");
    }
    return m;
fail:
    lmq_model_close(m);
    return NULL;
}

/* ---- session ---- */

lmq_session *lmq_session_new(const lmq_model *m) {
    /* the model reserved one session's worth at open; further sessions would need their own reservation */
    lmq_session *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->m = m;
    s->hist = (lmq_ngram_history){ m->cfg.ple_eos, m->cfg.ple_eos };
    for (uint32_t il = 0; il < m->run_layers + (m->mtp ? 1u : 0u); il++) {
        if (m->layer[il].recurrent) {
            s->gdn_state[il] = m->gx ? lmq_mtl_alloc(lmq_gdn_state_floats(&m->layer[il].gdn) * sizeof(float)) : calloc(lmq_gdn_state_floats(&m->layer[il].gdn), sizeof(float));
            s->bytes += lmq_gdn_state_floats(&m->layer[il].gdn) * sizeof(float);
            if (!s->gdn_state[il]) { lmq_session_free(s); return NULL; }
        } else {
            lmq_attn_cache_opts ko = m->kvopt; ko.gpu = m->gx != NULL;
            if (!lmq_attn_cache_init_ex(&m->layer[il].attn, &s->acache[il], m->max_context, &ko)) { lmq_session_free(s); return NULL; }
            s->bytes += lmq_attn_cache_bytes_ex(&m->layer[il].attn, m->max_context, &m->kvopt);
        }
    }
    size_t hn = lmq_ple_history_floats(&m->ple);
    s->ple_hist = calloc(hn, sizeof(float)); s->bytes += hn * sizeof(float);
    s->ple_emb = calloc((size_t)m->cfg.ple_layer_dim * LMQ_NGRAM_HEADS, sizeof(float));
    s->h_last = calloc((size_t)m->cfg.n_embd * m->cfg.hc_count, sizeof(float));
    if (!s->ple_hist || !s->ple_emb || !s->h_last) { lmq_session_free(s); return NULL; }
    return s;
}

void lmq_session_free(lmq_session *s) {
    if (!s) return;
    for (uint32_t i = 0; i < MAXL; i++) { if (s->m && s->m->gx) lmq_mtl_free(s->gdn_state[i]); else free(s->gdn_state[i]); lmq_attn_cache_free(&s->acache[i]); }
    free(s->ple_hist); free(s->ple_emb); free(s->h_last);
    free(s);
}


/* ---- disk snapshots of a session (state after a prompt prefix; restoring one replaces re-reading that prefix) ---- */

typedef struct { char magic[8]; uint32_t version, n_layers, max_context, pos, next_pos, page_positions; uint64_t sig; lmq_ngram_history hist; } snap_hdr;

static bool snap_write(FILE *f, const void *p, size_t n) { return !n || fwrite(p, 1, n, f) == n; }
static bool snap_read(FILE *f, void *p, size_t n) { return !n || fread(p, 1, n, f) == n; }

/* what must match for a snapshot to be usable with this model and session geometry */
static uint64_t snap_sig(const lmq_model *m) {
    uint64_t h = 1469598103934665603ull;
    const uint64_t v[] = { m->cfg.n_embd, m->cfg.n_layers, m->cfg.vocab, m->cfg.hc_count, m->max_context, m->run_layers, m->layer[0].recurrent, (uint64_t)m->kvopt.page_positions, m->snap_model_id };
    for (size_t i = 0; i < sizeof v / sizeof *v; i++) { h ^= v[i]; h *= 1099511628211ull; }
    h ^= lmq_attn_kv_q8() ? 7u : 11u; h *= 1099511628211ull;
    if (m->cfg.n_expert_used != m->experts_file) { h ^= 0x45585000u + m->cfg.n_expert_used; h *= 1099511628211ull; }   /* fewer experts give a different state; the default keeps its old signature */
    for (uint32_t il = 0; il < m->run_layers; il++) { h ^= m->layer[il].recurrent ? 1u : 2u; h *= 1099511628211ull; if (!m->layer[il].recurrent) { h ^= m->layer[il].attn.kv_half ? 3u : 5u; h *= 1099511628211ull; } }
    return h;
}

bool lmq_session_save(const lmq_session *s, const char *path) {
    const lmq_model *m = s->m;
    for (uint32_t il = 0; il < m->run_layers; il++) if (!m->layer[il].recurrent && (s->acache[il].paged || !s->acache[il].pages)) return false;
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb"); if (!f) return false;
    snap_hdr h; memset(&h, 0, sizeof h); memcpy(h.magic, "LMQSNAP1", 8); h.version = 1; h.n_layers = m->run_layers; h.max_context = m->max_context; h.pos = s->pos; h.next_pos = s->next_pos;
    h.page_positions = 0; for (uint32_t il = 0; il < m->run_layers; il++) if (!m->layer[il].recurrent) { h.page_positions = s->acache[il].page_positions; break; }
    h.sig = snap_sig(m); h.hist = s->hist;
    bool ok = snap_write(f, &h, sizeof h);
    for (uint32_t il = 0; ok && il < m->run_layers; il++) {
        const layer_t *L = &m->layer[il];
        if (L->recurrent) { ok = snap_write(f, s->gdn_state[il], lmq_gdn_state_floats(&L->gdn) * sizeof(float)); continue; }
        const lmq_attn_cache *c = &s->acache[il];
        const uint32_t np = (s->pos + c->page_positions - 1) / c->page_positions;
        for (uint32_t pi = 0; ok && pi < np; pi++) ok = c->pages[pi] && snap_write(f, c->pages[pi], c->page_bytes);
        if (ok && L->attn.kpool) {
            ok = snap_write(f, c->raw_ring, (size_t)L->attn.kpool * L->attn.idx_dim * sizeof(float)) && snap_write(f, c->pooled, (size_t)(s->pos / L->attn.kpool) * L->attn.idx_dim * sizeof(float)) && snap_write(f, c->slot_t, (size_t)s->pos * sizeof(uint32_t));
        }
    }
    ok = ok && snap_write(f, s->ple_hist, lmq_ple_history_floats(&m->ple) * sizeof(float)) && snap_write(f, s->h_last, (size_t)m->cfg.n_embd * m->cfg.hc_count * sizeof(float));
    ok = (fclose(f) == 0) && ok;
    if (ok) ok = rename(tmp, path) == 0;
    if (!ok) remove(tmp);
    return ok;
}

/* Loads a snapshot into a fresh session (position 0). On failure the session may hold partial state and must be freed. */
bool lmq_session_load(lmq_session *s, const char *path) {
    const lmq_model *m = s->m;
    if (s->pos) return false;
    FILE *f = fopen(path, "rb"); if (!f) return false;
    snap_hdr h; bool ok = snap_read(f, &h, sizeof h) && !memcmp(h.magic, "LMQSNAP1", 8) && h.version == 1 && h.n_layers == m->run_layers && h.max_context == m->max_context && h.sig == snap_sig(m) && h.pos < m->max_context;
    for (uint32_t il = 0; ok && il < m->run_layers; il++) {
        const layer_t *L = &m->layer[il];
        if (L->recurrent) { ok = snap_read(f, s->gdn_state[il], lmq_gdn_state_floats(&L->gdn) * sizeof(float)); continue; }
        lmq_attn_cache *c = &s->acache[il];
        if (c->paged || c->page_positions != h.page_positions) { ok = false; break; }
        const uint32_t np = (h.pos + c->page_positions - 1) / c->page_positions;
        for (uint32_t pi = 0; ok && pi < np; pi++) ok = c->pages[pi] && snap_read(f, c->pages[pi], c->page_bytes);
        if (ok && L->attn.kpool) {
            ok = snap_read(f, c->raw_ring, (size_t)L->attn.kpool * L->attn.idx_dim * sizeof(float)) && snap_read(f, c->pooled, (size_t)(h.pos / L->attn.kpool) * L->attn.idx_dim * sizeof(float)) && snap_read(f, c->slot_t, (size_t)h.pos * sizeof(uint32_t));
        }
    }
    ok = ok && snap_read(f, s->ple_hist, lmq_ple_history_floats(&m->ple) * sizeof(float)) && snap_read(f, s->h_last, (size_t)m->cfg.n_embd * m->cfg.hc_count * sizeof(float));
    fclose(f);
    if (ok) { s->pos = h.pos; s->next_pos = h.next_pos; s->hist = h.hist; }
    return ok;
}

uint64_t lmq_model_snapshot_id(const lmq_model *m) { return snap_sig(m); }

uint32_t lmq_session_position(const lmq_session *s) { return s->pos; }
size_t lmq_session_bytes(const lmq_session *s) { return s->bytes; }

/* ---- forward ---- */

static lmq_layer_hook g_hook; static void *g_hook_ctx;
static lmq_route_hook g_rhook; static void *g_rhook_ctx;
void lmq_set_route_hook(lmq_route_hook fn, void *ctx) { g_rhook = fn; g_rhook_ctx = ctx; }
void lmq_set_layer_hook(lmq_layer_hook fn, void *ctx) { g_hook = fn; g_hook_ctx = ctx; }

#ifdef LMQ_DEBUG
#include <math.h>
#define STAGE(name, buf, n, il) do { size_t bad_ = 0; double mx_ = 0; for (size_t i_ = 0; i_ < (size_t)(n); i_++) { if (!isfinite((buf)[i_])) bad_++; else if (fabs((buf)[i_]) > mx_) mx_ = fabs((buf)[i_]); } \
    fprintf(stderr, "  [layer %u] %-10s max|x|=%.4g nonfinite=%zu\n", (unsigned)(il), name, mx_, bad_); } while (0)
#else
#define STAGE(name, buf, n, il) ((void)0)
#endif

/* One layer for the token at s->pos: PLE on its layer, attention-side mix and block, FFN-side mix and MoE. */
/* First half of a layer: PLE on its layer, attention-side mix and block, FFN-side mix. Leaves the FFN input in cur. */
static bool layer_pre(const lmq_model *m, lmq_session *s, uint32_t il, uint32_t pos, const uint32_t *rp, const float *ple_emb, float *streams, float *cur, float *blk, float *inject) {
    const lmq_qwen4_config *c = &m->cfg;
    const uint32_t E = c->n_embd, HC = c->hc_count;
    const size_t HD = (size_t)E * HC;
    const layer_t *L = &m->layer[il];
    bool ok = true;
    lmq_debug_set_layer(il);
    STAGE("streams_in", streams, HD, il);
    if (il == c->ple_layer) { ok = lmq_ple_apply(&m->ple, ple_emb, s->ple_hist, streams); STAGE("after_ple", streams, HD, il); }
    double q0 = wall();
    if (ok) ok = lmq_hc_mix(&L->attn_mix, streams, cur, inject);
    STAGE("attn_mix", cur, E, il);
    double q1 = wall(); g_t_mix1 += q1 - q0;
    if (ok) ok = L->recurrent ? lmq_gdn_forward(&L->gdn, s->gdn_state[il], cur, blk)
                              : (rp ? lmq_attn_forward_pos(&L->attn, &s->acache[il], pos, rp, cur, blk) : lmq_attn_forward(&L->attn, &s->acache[il], pos, cur, blk));
    STAGE("block_out", blk, E, il);
    double q2 = wall(); if (L->recurrent) g_t_blk_gdn += q2 - q1; else g_t_blk_attn += q2 - q1;
    if (ok) { lmq_hc_combine(streams, blk, inject, E, HC); LMQ_DBG("hc_combine", streams, HD); ok = lmq_hc_mix(&L->ffn_mix, streams, cur, inject); }
    g_t_mix2 += wall() - q2;
    STAGE("ffn_mix", cur, E, il);
    LMQ_DBG("ffn_in", cur, E);
    return ok;
}

/* Second half: add the MoE output (ffn) into the streams. */
static void layer_post(const lmq_model *m, uint32_t il, float *streams, const float *ffn, const float *inject) {
    const uint32_t E = m->cfg.n_embd, HC = m->cfg.hc_count;
    const size_t HD = (size_t)E * HC;
    STAGE("moe_out", ffn, E, il);
    LMQ_DBG("ffn_out", ffn, E);
    lmq_hc_combine(streams, ffn, inject, E, HC); LMQ_DBG("hc_combine", streams, HD);
    if (g_hook) g_hook(g_hook_ctx, il, streams, HD);
}

/* Optional timing (LMQ_PROF=1): seconds spent in the attention-side half, the MoE and the expert fetches. */
void lmq_prof_report(void) { if (g_pf_dense > 0) fprintf(stderr, "prof prefill wall: token setup %.2f s, dense half %.2f s, host routing %.2f s, expert reads %.2f s, expert step %.2f s\n", g_pf_setup, g_pf_dense, g_pf_route, g_pf_fetch, g_pf_expert); if (g_car_layers) fprintf(stderr, "prof cache-aware routing: %lu layer-steps, %lu chosen experts missing, %lu swapped for a resident one, %lu dropped\n", g_car_layers, g_car_missing, g_car_swapped, g_car_dropped); if (g_n_gpu_tokens) fprintf(stderr, "prof gpu: %lu tokens: encode dense half %.2f s, wait for dense half + router %.2f s, host routing + expert reads %.2f s; GPU busy: gdn layers %.2f s, attention layers %.2f s, expert step %.2f s, head %.2f s\n", g_n_gpu_tokens, g_t_ghost, g_t_gwait, g_t_gcpu_total, lmq_mtl_gpu_seconds(0), lmq_mtl_gpu_seconds(1), lmq_mtl_gpu_seconds(2), lmq_mtl_gpu_seconds(3)); if (g_n_layer) fprintf(stderr, "prof: %lu layer-steps: attention/gdn half %.2f s, moe %.2f s (of which expert fetch %.2f s), output head %.2f s\nprof: attn-side hc mix %.2f s, gdn block %.2f s, attention block %.2f s, combine+ffn-side mix %.2f s\n", g_n_layer, g_t_pre, g_t_moe, g_t_fetch, g_t_head, g_t_mix1, g_t_blk_gdn, g_t_blk_attn, g_t_mix2); }

/* One layer for the token at slot pos. */
static bool layer_body(const lmq_model *m, lmq_session *s, uint32_t il, uint32_t pos, const uint32_t *rp, const float *ple_emb, float *streams, float *cur, float *blk, float *ffn, float *inject) {
    const layer_t *L = &m->layer[il];
    double t0 = wall();
    bool ok = layer_pre(m, s, il, pos, rp, ple_emb, streams, cur, blk, inject);
    double t1 = wall(); g_t_pre += t1 - t0; g_n_layer++;
    if (ok) {
        uint32_t sel[64]; float swt[64];
        ok = lmq_moe_forward(&L->moe, cur, ffn, sel, swt);
        g_t_moe += wall() - t1;
        if (ok && g_rhook) g_rhook(g_rhook_ctx, il, pos, sel, swt, L->moe.n_used);
    }
    if (ok) layer_post(m, il, streams, ffn, inject);
    return ok;
}

/* ---- GPU token: dense half and router in one command buffer, host expert selection, expert step in a second ---- */

/* Dense half of layer il (hyper-connection mix, delta-net or attention block, combine, second mix, router): encoded, not committed. */
static lmq_mtl_cmd *gpu_encode_dense(const lmq_model *m, lmq_session *s, uint32_t il, const uint32_t *rp) {
    gpu_ctx *g = m->gx; const layer_t *L = &m->layer[il];
    const uint32_t E = m->cfg.n_embd, HC = m->cfg.hc_count;
    if (!L->recurrent && !lmq_mtl_attn_gpu_ok(&L->attn, &s->acache[il], s->pos, 1)) {
        /* beyond the GPU attention kernel's range (sparse indexer): the layer's attention block runs on the CPU on the shared KV pages, the rest stays on the GPU */
        lmq_mtl_cmd *c1 = lmq_mtl_begin();
        if (!c1) return NULL;
        lmq_mtl_set_tag(c1, 1);
        if (!lmq_mtl_enc_hc_mix(c1, &L->attn_mix, g->streams, g->cur, g->inj1, g->s_hc)) { lmq_mtl_commit(c1, false); return NULL; }
        if (!lmq_mtl_commit(c1, true)) return NULL;
        if (!lmq_attn_forward_pos(&L->attn, &s->acache[il], s->pos, rp, g->cur, g->blk)) return NULL;
        lmq_mtl_cmd *c2 = lmq_mtl_begin();
        if (!c2) return NULL;
        lmq_mtl_set_tag(c2, 1);
        if (!lmq_mtl_enc_hc_combine(c2, g->streams, g->blk, g->inj1, E, HC) || !lmq_mtl_enc_hc_mix(c2, &L->ffn_mix, g->streams, g->cur2, g->inj2, g->s_hc) ||
            !lmq_mtl_enc_moe_router(c2, &L->moe, g->cur2, g->logits_r)) { lmq_mtl_commit(c2, false); return NULL; }
        return c2;
    }
    lmq_mtl_cmd *cb = lmq_mtl_begin();
    if (!cb) return NULL;
    lmq_mtl_set_tag(cb, L->recurrent ? 0 : 1);
    bool ok = lmq_mtl_enc_hc_mix(cb, &L->attn_mix, g->streams, g->cur, g->inj1, g->s_hc);
    if (ok) ok = L->recurrent ? lmq_mtl_enc_gdn(cb, &L->gdn, s->gdn_state[il], g->cur, g->blk, g->s_gdn)
                              : lmq_mtl_enc_attn(cb, &L->attn, &s->acache[il], s->pos, rp, g->cur, g->blk, g->s_attn);
    if (ok) ok = lmq_mtl_enc_hc_combine(cb, g->streams, g->blk, g->inj1, E, HC) &&
                 lmq_mtl_enc_hc_mix(cb, &L->ffn_mix, g->streams, g->cur2, g->inj2, g->s_hc) &&
                 lmq_mtl_enc_moe_router(cb, &L->moe, g->cur2, g->logits_r);
    if (!ok) { lmq_mtl_commit(cb, false); return NULL; }
    return cb;
}

static lmq_mtl_cmd *gpu_encode_head(const lmq_model *m) {
    gpu_ctx *g = m->gx;
    lmq_mtl_cmd *cb = lmq_mtl_begin();
    if (!cb) return NULL;
    lmq_mtl_set_tag(cb, 3);
    if (!lmq_mtl_enc_hc_mix(cb, &m->head_mix, g->streams, g->mixed, NULL, g->s_hc) ||
        !lmq_mtl_enc_mv(cb, m->output.type, m->output.data, m->output.rows, m->output.cols, g->mixed, g->logits)) { lmq_mtl_commit(cb, false); return NULL; }
    return cb;
}

/* Cache-aware routing (LMQ_CACHE_ROUTE="SKIP[,MARGIN]", off by default): after the normal top-k, a chosen expert whose
 * slices are not all in the cache and whose routing weight is below SKIP is replaced by the best-ranked resident expert
 * outside the top-k whose logit is within MARGIN of it, or else dropped; at most 2 changes per layer. The weights are
 * the softmax over the final set, as the model would compute it for that set. Decode only; prefill is unchanged. */
static int g_car_on = -1; static float g_car_skip = 0.05f, g_car_margin = 0.5f;
uint32_t lmq_model_prefill_block(const lmq_model *m) { return m && m->pb_n ? m->pb_n : LMQ_PREFILL_BLOCK; }
uint32_t lmq_model_prefill_block_slots(const lmq_model *m) { return m ? m->pb_slots : 0; }
void lmq_set_cache_route(float skip, float margin) { g_car_on = skip > 0; if (skip > 0) g_car_skip = skip; if (margin >= 0) g_car_margin = margin; }
static bool expert_resident(const lmq_model *m, uint32_t il, uint32_t e) {
    for (uint32_t w = 0; w < 3; w++) if (!lmq_ecache_has(m->ecache, (il * 3u + w) * m->cfg.n_expert + e)) return false;
    return true;
}
/* ex/wts hold the normal top-U choice; on return keep[i] says whether entry i is used (dropped entries get weight 0). */
static void cache_aware_route(const lmq_model *m, uint32_t il, const float *logits, uint32_t NE, uint32_t U, uint32_t *ex, float *wts, bool *keep) {
    for (uint32_t i = 0; i < U; i++) keep[i] = true;
    if (g_car_on < 0) { const char *e = getenv("LMQ_CACHE_ROUTE"); float a = 0, b = 0; const int n = e ? sscanf(e, "%f,%f", &a, &b) : 0; g_car_on = n >= 1 && a > 0; if (g_car_on) { g_car_skip = a; if (n >= 2 && b >= 0) g_car_margin = b; } }
    if (!g_car_on || !m->ecache || NE > 256) return;
    g_car_layers++;
    bool chosen[256] = { false }; for (uint32_t i = 0; i < U; i++) chosen[ex[i]] = true;
    uint32_t changes = 0;
    for (int pass = 0; pass < (int)U && changes < 2; pass++) {
        /* the lowest-weight missing expert not handled yet */
        int lo = -1;
        for (uint32_t i = 0; i < U; i++) if (keep[i] && wts[i] < g_car_skip && !expert_resident(m, il, ex[i]) && (lo < 0 || wts[i] < wts[lo])) lo = (int)i;
        if (lo < 0) break;
        if (pass == 0) for (uint32_t i = 0; i < U; i++) if (!expert_resident(m, il, ex[i])) g_car_missing++;
        int best = -1;
        for (uint32_t e = 0; e < NE; e++) if (!chosen[e] && logits[e] >= logits[ex[lo]] - g_car_margin && expert_resident(m, il, e) && (best < 0 || logits[e] > logits[best])) best = (int)e;
        if (best >= 0) { chosen[ex[lo]] = false; ex[lo] = (uint32_t)best; chosen[best] = true; g_car_swapped++; wts[lo] = 1.0f;   /* resident now: not picked again */ }
        else { keep[lo] = false; g_car_dropped++; }
        changes++;
    }
    if (!changes) return;
    float mx = -INFINITY; for (uint32_t i = 0; i < U; i++) if (keep[i] && logits[ex[i]] > mx) mx = logits[ex[i]];
    double z = 0; for (uint32_t i = 0; i < U; i++) if (keep[i]) z += exp((double)logits[ex[i]] - mx);
    for (uint32_t i = 0; i < U; i++) wts[i] = keep[i] ? (float)(exp((double)logits[ex[i]] - mx) / z) : 0.0f;
}

/* LMQ_ROUTE_TRACE=file: append one record per layer step (uint8 layer, uint8 count, uint16 expert ids) for offline cache-policy replay (scripts/cachesim.py) */
static void route_trace(uint32_t il, const uint32_t *ex, uint32_t n) {
    static FILE *f; static int init;
    if (!init) { init = 1; const char *p = getenv("LMQ_ROUTE_TRACE"); if (p && *p) f = fopen(p, "wb"); }
    if (!f) return;
    uint8_t hdr[2] = { (uint8_t)il, (uint8_t)n }; uint16_t e[64];
    for (uint32_t i = 0; i < n && i < 64; i++) e[i] = (uint16_t)ex[i];
    fwrite(hdr, 1, 2, f); fwrite(e, 2, n, f); fflush(f);
}

static bool gpu_layers(const lmq_model *m, lmq_session *s, const float *ple_emb, const uint32_t *rp, bool want_logits, float *logits_out) {
    gpu_ctx *g = m->gx; const lmq_qwen4_config *c = &m->cfg;
    const uint32_t E = c->n_embd, HC = c->hc_count, U = c->n_expert_used, NL = m->run_layers; const size_t HD = (size_t)E * HC;
    lmq_mtl_cmd *dense = NULL;      /* dense half of the layer about to be waited on, already encoded */
    for (uint32_t il = 0; il < NL; il++) {
        const layer_t *L = &m->layer[il];
        double t0 = wall();
        if (!dense) {
            if (il == c->ple_layer) { lmq_mtl_sync(); if (!lmq_ple_apply(&m->ple, ple_emb, s->ple_hist, g->streams)) return false; }
            dense = gpu_encode_dense(m, s, il, rp);
            if (!dense) return false;
        }
        double t1 = wall();
        if (!lmq_mtl_commit(dense, true)) return false;
        dense = NULL;
        double t2 = wall(); g_t_ghost += t1 - t0; g_t_gwait += t2 - t1;
        size_t ids[64]; float wts[64]; uint32_t ex[64];
        if (!lmq_qwen4_route(g->logits_r, c->n_expert, U, 1.0f, ids, wts)) return false;
        for (uint32_t i = 0; i < U; i++) ex[i] = (uint32_t)ids[i];
        bool keep[64]; cache_aware_route(m, il, g->logits_r, c->n_expert, U, ex, wts, keep);
        route_trace(il, ex, U);
        uint32_t kex[64], kidx[64], nk = 0; for (uint32_t i = 0; i < U; i++) if (keep[i]) { kidx[nk] = i; kex[nk++] = ex[i]; }
        int kjobs[3 * 64], jobs[3 * 64]; void *pf = L->moe.prefetch_begin(L->moe.fetch_ctx, kex, nk, kjobs);
        if (!pf) return false;
        for (uint32_t i = 0; i < U; i++) jobs[3 * i] = jobs[3 * i + 1] = jobs[3 * i + 2] = -1;
        for (uint32_t j = 0; j < nk; j++) for (int k = 0; k < 3; k++) jobs[3 * kidx[j] + k] = kjobs[3 * j + k];
        /* resident experts first: they and the shared expert run while the missing slices are still being read; dropped entries last, never computed */
        uint32_t order[64], nres = 0, nmiss = 0, ndrop = 0;
        for (uint32_t i = 0; i < U; i++) { const bool pend = jobs[3 * i] >= 0 || jobs[3 * i + 1] >= 0 || jobs[3 * i + 2] >= 0; if (keep[i] && !pend) order[nres++] = i; }
        for (uint32_t i = 0; i < U; i++) { const bool pend = jobs[3 * i] >= 0 || jobs[3 * i + 1] >= 0 || jobs[3 * i + 2] >= 0; if (keep[i] && pend) order[nres + nmiss++] = i; }
        for (uint32_t i = 0; i < U; i++) if (!keep[i]) order[nres + nmiss + ndrop++] = i;
        lmq_mtl_moe_slab sl = { 0, 0, 0, g->slab, g->slot_bytes };
        bool ok = true;
        if (ndrop) {   /* the combine step reads all U output rows: zero the dropped ones (the GPU finished with this scratch before the dense half returned) */
            float *Y = g->s_moe + (size_t)3 * U * c->expert_ff;
            for (uint32_t r = nres + nmiss; r < U; r++) { memset(Y + (size_t)r * c->n_embd, 0, (size_t)c->n_embd * sizeof(float)); g->wts[r] = 0.0f; for (int k = 0; k < 3; k++) g->ids[k * U + r] = 0; }
        }
        for (uint32_t r = 0; r < nres + nmiss && ok; r++) {
            const uint32_t i = order[r];
            for (int k = 0; k < 3; k++) {
                lmq_weight w;
                if (!L->moe.fetch(L->moe.fetch_ctx, k, ex[i], &w)) { ok = false; break; }
                g->ids[k * U + r] = (int32_t)(((const uint8_t *)w.data - g->slab) / g->slot_bytes);
                if (k == 0) sl.type_gate = w.type; else if (k == 1) sl.type_up = w.type; else sl.type_down = w.type;
            }
            g->wts[r] = wts[i];
        }
        if (!ok) { L->moe.prefetch_end(pf); return false; }
        /* a layer's three expert stacks may use different codecs per expert only if the checkpoint says so; one type per stack per layer is assumed */
        lmq_mtl_cmd *c2 = lmq_mtl_begin(); lmq_mtl_set_tag(c2, 2);
        bool enc = c2 && lmq_mtl_enc_moe_part(c2, &L->moe, &sl, g->ids, 0, nres, g->cur2, g->s_moe) && lmq_mtl_enc_moe_shared(c2, &L->moe, g->cur2, g->s_moe);
        if (enc && nmiss == 0) enc = lmq_mtl_enc_moe_combine(c2, &L->moe, g->wts, g->streams, g->inj2, HC, g->s_moe);
        if (!enc) { if (c2) lmq_mtl_commit(c2, false); L->moe.prefetch_end(pf); return false; }
        if (!lmq_mtl_commit(c2, false)) { L->moe.prefetch_end(pf); return false; }
        if (!L->moe.prefetch_end(pf)) return false;                    /* the GPU is busy with the resident experts meanwhile */
        if (nmiss) {
            lmq_mtl_cmd *c3 = lmq_mtl_begin(); lmq_mtl_set_tag(c3, 2);
            if (!c3 || !lmq_mtl_enc_moe_part(c3, &L->moe, &sl, g->ids, nres, nmiss, g->cur2, g->s_moe) || !lmq_mtl_enc_moe_combine(c3, &L->moe, g->wts, g->streams, g->inj2, HC, g->s_moe)) { if (c3) lmq_mtl_commit(c3, false); return false; }
            if (!lmq_mtl_commit(c3, false)) return false;
        }
        /* encode the next dense half while the GPU runs the expert step */
        if (il + 1 < NL && il + 1 != c->ple_layer) { dense = gpu_encode_dense(m, s, il + 1, rp); if (!dense) return false; }
        g_t_gcpu_total += wall() - t2;
    }
    if (want_logits) {
        lmq_mtl_cmd *cb = gpu_encode_head(m);
        if (!cb || !lmq_mtl_commit(cb, true)) return false;
        memcpy(logits_out, g->logits, (size_t)c->vocab * 4);
    } else lmq_mtl_sync();
    memcpy(s->h_last, g->streams, HD * sizeof(float));
    g_n_gpu_tokens++;
    return true;
}

/* One token through the stack. embd (n_embd floats) replaces the token-embedding row when given;
 * `token` then only feeds the PLE n-gram hash. rp: rotary positions, or NULL for the session's
 * next text position (which advances). */
static bool forward_core(const lmq_model *m, lmq_session *s, uint32_t token, const float *embd, const uint32_t *rp_in, uint32_t n_layers, float *logits) {
    const lmq_qwen4_config *c = &m->cfg;
    const uint32_t E = c->n_embd, HC = c->hc_count;
    const size_t HD = (size_t)E * HC;
    if (token >= c->vocab || n_layers > m->run_layers || s->pos >= m->max_context) return false;
    const bool gpu_path = m->gx && n_layers == m->run_layers && !g_hook && !g_rhook && !lmq_debug_enabled();
    if (m->gx && !gpu_path) lmq_mtl_sync();
    float *emb = malloc(E * 4), *streams = m->gx ? m->gx->streams : malloc(HD * 4), *cur = malloc(E * 4), *blk = malloc(E * 4), *ffn = malloc(E * 4);
    float *ple_emb = malloc((size_t)c->ple_layer_dim * LMQ_NGRAM_HEADS * 4);
    float inject[16];
    bool ok = emb && streams && cur && blk && ffn && ple_emb && HC <= 16;
    if (ok) {
        if (embd) memcpy(emb, embd, (size_t)E * 4);
        else ok = lmq_gather_rows(m->nfd[m->tok_shard], m->tok_t, &token, 1, emb);
    }
    const uint32_t rp_text[3] = { s->next_pos, s->next_pos, s->next_pos };
    const uint32_t *rp = rp_in ? rp_in : rp_text;
    if (ok) {
        STAGE("embedding", emb, E, 0);
        lmq_hc_init(emb, E, HC, streams);
        lmq_debug_set_layer(0); LMQ_DBG("model.input_embed", emb, E);
        uint64_t rows64[LMQ_NGRAM_HEADS]; uint32_t rows[LMQ_NGRAM_HEADS];
        lmq_ngram_history h = s->hist;
        ok = lmq_ngram_step(&m->ngram, &h, token, rows64);
        if (ok) {
            for (int i = 0; i < LMQ_NGRAM_HEADS && ok; i++) {
                if (rows64[i] >= m->ple_table.rows) { ok = false; break; }
                rows[i] = (uint32_t)rows64[i];
            }
            if (ok) ok = lmq_gather_rows(m->nfd[m->ple_shard], m->ple_t, rows, LMQ_NGRAM_HEADS, ple_emb);
        }
        if (ok) { s->hist = h; LMQ_DBG("ple_embd", ple_emb, (size_t)c->ple_layer_dim * LMQ_NGRAM_HEADS); }
    }
    if (ok && gpu_path) {
        ok = gpu_layers(m, s, ple_emb, rp, logits != NULL, logits);
    } else {
    for (uint32_t il = 0; il < n_layers && ok; il++) ok = layer_body(m, s, il, s->pos, rp, ple_emb, streams, cur, blk, ffn, inject);
    if (ok && n_layers == m->run_layers) {
        memcpy(s->h_last, streams, HD * sizeof *streams);
        if (logits) { ok = lmq_hc_mix(&m->head_mix, streams, cur, NULL); if (ok && g_hook) g_hook(g_hook_ctx, m->run_layers, cur, E); double th = wall(); ok = ok && lmq_matvec(&m->output, cur, logits); g_t_head += wall() - th; } /* NULL: prefill, skip the head */
    } else if (ok && logits) {
        memcpy(logits, streams, HD * sizeof *streams); /* debug: partial depth returns the residual streams */
    }
    }
    if (ok) { s->pos++; if (!rp_in) s->next_pos++; }
    free(emb); if (!m->gx) free(streams); free(cur); free(blk); free(ffn); free(ple_emb);
    return ok;
}

bool lmq_forward(const lmq_model *m, lmq_session *s, uint32_t token, uint32_t n_layers, float *logits) {
    return forward_core(m, s, token, NULL, NULL, n_layers, logits);
}

uint32_t lmq_session_next_position(const lmq_session *s) { return s->next_pos; }
void lmq_session_skip_positions(lmq_session *s, uint32_t n) { s->next_pos += n; }

bool lmq_forward_embd(const lmq_model *m, lmq_session *s, const float *embd, uint32_t row, uint32_t col, uint32_t base, float *logits) {
    const uint32_t rp[3] = { base, base + row, base + col };
    return embd && forward_core(m, s, m->cfg.ple_image, embd, rp, m->run_layers, logits);
}

/* ---- GPU prefill block ---- */

static bool gpu_prefill_block(const lmq_model *m, lmq_session *s, const lmq_prefill_item *it, size_t nsz) {
    gpu_ctx *g = m->gx; const lmq_qwen4_config *c = &m->cfg;
    const uint32_t n = (uint32_t)nsz, E = c->n_embd, HC = c->hc_count, U = c->n_expert_used, NE = c->n_expert, NL = m->run_layers; const size_t HD = (size_t)E * HC, PD = (size_t)c->ple_layer_dim * LMQ_NGRAM_HEADS;
    float *ple = g->ple_lent ? g->ple_lent : malloc(n * PD * 4);
    uint32_t *toks = malloc((size_t)n * sizeof *toks), *rows_all = malloc((size_t)n * LMQ_NGRAM_HEADS * sizeof *rows_all);
    bool ok = ple && toks && rows_all;
    lmq_ngram_history h = s->hist; uint32_t np = s->next_pos; double tw = wall();
    for (uint32_t t = 0; ok && t < n; t++) {          /* the n-gram rows depend on the tokens before: in order, cheap */
        const uint32_t tok = it[t].embd ? c->ple_image : it[t].token;
        if (tok >= c->vocab) { ok = false; break; }
        toks[t] = tok;
        uint64_t rows64[LMQ_NGRAM_HEADS];
        ok = lmq_ngram_step(&m->ngram, &h, tok, rows64);
        for (int i = 0; ok && i < LMQ_NGRAM_HEADS; i++) { if (rows64[i] >= m->ple_table.rows) ok = false; else rows_all[(size_t)t * LMQ_NGRAM_HEADS + i] = (uint32_t)rows64[i]; }
        if (it[t].embd && it[t].has_rp) memcpy(g->rps_n + t * 3, it[t].rp, 12); else { g->rps_n[t * 3] = g->rps_n[t * 3 + 1] = g->rps_n[t * 3 + 2] = np; if (!it[t].embd) np++; }
    }
    if (ok) {                                         /* the table reads (one row each from two big tensors per token) wait on the disk: all cores at once */
        __block int bad = 0;
        dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
            if (bad) return;
            float *emb = malloc((size_t)E * 4); bool good = emb != NULL;
            if (good) { if (it[t].embd) memcpy(emb, it[t].embd, (size_t)E * 4); else good = lmq_gather_rows(m->nfd[m->tok_shard], m->tok_t, &toks[t], 1, emb); }
            if (good) lmq_hc_init(emb, E, HC, g->streams_n + t * HD);
            if (good) good = lmq_gather_rows(m->nfd[m->ple_shard], m->ple_t, rows_all + t * LMQ_NGRAM_HEADS, LMQ_NGRAM_HEADS, ple + t * PD);
            free(emb);
            if (!good) bad = 1;
        });
        ok = !bad;
    }
    g_pf_setup += wall() - tw;
    lmq_mtl_cmd *dense = NULL;
    /* A block of hundreds of tokens routes to nearly every expert of a layer, so the whole layer's experts are read from the SSD while the GPU runs that layer's dense half
     * (instead of after it): the reads are started first and awaited just before the expert step. The cache must hold two layers' slices at once so that the reads
     * cannot evict slices an earlier expert step is still using. */
    void *spec[32]; int nspec = 0;
    const bool speculate = n >= 256 && lmq_ecache_stats_get(m->ecache).slots >= 3u * NE * 3u && !getenv("LMQ_NO_SPEC_READ");
#define END_SPEC() do { for (int q_ = 0; q_ < nspec; q_++) if (!m->layer[0].moe.prefetch_end(spec[q_])) ok = false; nspec = 0; } while (0)
    for (uint32_t il = 0; ok && il < NL; il++) {
        const layer_t *L = &m->layer[il]; const double tl0 = wall();
        if (speculate) for (uint32_t c0 = 0; c0 < NE && nspec < 32; c0 += 16) {
            uint32_t ex[16]; for (uint32_t k = 0; k < 16; k++) ex[k] = c0 + k < NE ? c0 + k : c0;
            int jobs[3 * 16]; void *h = L->moe.prefetch_begin(L->moe.fetch_ctx, ex, c0 + 16 <= NE ? 16 : NE - c0, jobs);
            if (h) spec[nspec++] = h;
        }
        if (!dense) {
            if (il == c->ple_layer) { lmq_mtl_sync(); ok = lmq_ple_apply_block(&m->ple, ple, PD, n, s->ple_hist, g->streams_n, HD); if (!ok) break; }
            dense = lmq_mtl_begin();
            ok = dense != NULL;
        }
        if (ok && dense) {      /* dense half of layer il */
            lmq_mtl_set_tag(dense, L->recurrent ? 0 : 1);
            ok = lmq_mtl_enc_hc_mix_n(dense, &L->attn_mix, g->streams_n, g->cur_n, g->inj1_n, g->shc_n, n);
            const bool cpu_attn = !L->recurrent && !lmq_mtl_attn_gpu_ok(&L->attn, &s->acache[il], s->pos, n);     /* beyond the GPU kernel's range: attention blocks on the CPU, token by token (causal), rest on the GPU */
            if (ok && cpu_attn) {
                ok = lmq_mtl_commit(dense, true);
                for (uint32_t t = 0; ok && t < n; t++) ok = lmq_attn_forward_pos(&L->attn, &s->acache[il], s->pos + t, g->rps_n + (size_t)t * 3, g->cur_n + (size_t)t * E, g->blk_n + (size_t)t * E);
                dense = ok ? lmq_mtl_begin() : NULL; ok = ok && dense != NULL;
                if (!ok) break;
            }
            if (ok && !cpu_attn) ok = L->recurrent ? lmq_mtl_enc_gdn_n(dense, &L->gdn, s->gdn_state[il], g->cur_n, g->blk_n, g->sg_n, n)
                                      : lmq_mtl_enc_attn_n(dense, &L->attn, &s->acache[il], s->pos, g->rps_n, g->cur_n, g->blk_n, g->sa_n, n);
            if (ok) ok = lmq_mtl_enc_hc_combine_n(dense, g->streams_n, g->blk_n, g->inj1_n, E, HC, n) &&
                         lmq_mtl_enc_hc_mix_n(dense, &L->ffn_mix, g->streams_n, g->cur2_n, g->inj2_n, g->shc_n, n) &&
                         lmq_mtl_enc_moe_router_n(dense, &L->moe, g->cur2_n, g->logits_rn, n);
            if (!ok) { lmq_mtl_commit(dense, false); dense = NULL; break; }
            ok = lmq_mtl_commit(dense, true); dense = NULL;
            if (!ok) break;
        }
        const double tl1 = wall(); g_pf_dense += tl1 - tl0;
        /* host routing for every token, grouped by expert */
        uint32_t *cnt = calloc(NE, sizeof *cnt), *start = malloc((NE + 1) * sizeof *start), *fill = calloc(NE, sizeof *fill);
        size_t *ids = malloc((size_t)n * U * sizeof *ids); float *rw = malloc((size_t)n * U * sizeof *rw);
        if (!cnt || !start || !fill || !ids || !rw) { ok = false; free(cnt); free(start); free(fill); free(ids); free(rw); break; }
        for (uint32_t t = 0; ok && t < n; t++) {
            ok = lmq_qwen4_route(g->logits_rn + (size_t)t * NE, NE, U, 1.0f, ids + (size_t)t * U, rw + (size_t)t * U);
            for (uint32_t k = 0; ok && k < U; k++) { g->wts_n[t * U + k] = rw[(size_t)t * U + k]; cnt[ids[(size_t)t * U + k]]++; }
        }
        if (ok) {
            start[0] = 0; for (uint32_t e = 0; e < NE; e++) start[e + 1] = start[e] + cnt[e];
            for (uint32_t t = 0; t < n; t++) for (uint32_t k = 0; k < U; k++) { const uint32_t e = (uint32_t)ids[(size_t)t * U + k], i = start[e] + fill[e]++; g->tok_n[i] = t; g->dst_n[i] = t * U + k; }
        }
        const double tl2 = wall(); g_pf_route += tl2 - tl1;
        END_SPEC();
        /* make the chosen slices resident, 16 experts per batch of parallel reads. A layer touches 3 slices per expert; when the cache has fewer slots than that,
         * a later batch would evict an earlier batch's slots before the GPU used them, so each batch is then run and finished before the next is read. */
        uint32_t used[256], nused = 0; uint32_t slots[256][3]; uint32_t types[3] = { 0, 0, 0 };
        for (uint32_t e = 0; ok && e < NE; e++) if (cnt[e]) used[nused++] = e;
        const bool small = lmq_ecache_stats_get(m->ecache).slots < 3 * nused + 3;
        for (uint32_t b0 = 0; ok && b0 < nused; b0 += 16) {
            const uint32_t nb = nused - b0 < 16 ? nused - b0 : 16;
            int jobs[3 * 16]; void *pf = L->moe.prefetch_begin(L->moe.fetch_ctx, used + b0, nb, jobs);
            if (!pf) { ok = false; break; }
            for (uint32_t i = 0; i < nb && ok; i++) for (int k = 0; k < 3; k++) {
                lmq_weight w;
                if (!L->moe.fetch(L->moe.fetch_ctx, k, used[b0 + i], &w)) { ok = false; break; }
                slots[b0 + i][k] = (uint32_t)(((const uint8_t *)w.data - g->slab) / g->slot_bytes); types[k] = w.type;
            }
            if (!L->moe.prefetch_end(pf)) ok = false;
            if (ok && small) {
                lmq_mtl_moe_slab sl = { types[0], types[1], types[2], g->slab, g->slot_bytes };
                lmq_mtl_cmd *cb = lmq_mtl_begin(); lmq_mtl_set_tag(cb, 2);
                ok = cb != NULL;
                for (uint32_t i = b0; ok && i < b0 + nb; i++) ok = lmq_mtl_enc_moe_expert_n(cb, &L->moe, &sl, slots[i][0], slots[i][1], slots[i][2], g->cur2_n, g->tok_n + start[used[i]], g->dst_n + start[used[i]], cnt[used[i]], g->sm_n, n);
                if (!ok) { if (cb) lmq_mtl_commit(cb, false); } else { ok = lmq_mtl_commit(cb, true); }
            }
        }
        const double tl3 = wall(); g_pf_fetch += tl3 - tl2;
        if (ok) {
            lmq_mtl_moe_slab sl = { types[0], types[1], types[2], g->slab, g->slot_bytes };
            lmq_mtl_cmd *c2 = lmq_mtl_begin(); lmq_mtl_set_tag(c2, 2);
            ok = c2 != NULL;
            for (uint32_t i = 0; ok && !small && i < nused; i++) ok = lmq_mtl_enc_moe_expert_n(c2, &L->moe, &sl, slots[i][0], slots[i][1], slots[i][2], g->cur2_n, g->tok_n + start[used[i]], g->dst_n + start[used[i]], cnt[used[i]], g->sm_n, n);
            if (ok) ok = lmq_mtl_enc_moe_shared_n(c2, &L->moe, g->cur2_n, g->sm_n, n) && lmq_mtl_enc_moe_combine_n(c2, &L->moe, g->wts_n, g->streams_n, g->inj2_n, HC, g->sm_n, n);
            if (!ok) { if (c2) lmq_mtl_commit(c2, false); }
            else ok = lmq_mtl_commit(c2, false);
        }
        g_pf_expert += wall() - tl3;
        free(cnt); free(start); free(fill); free(ids); free(rw);
    }
    END_SPEC();
    lmq_mtl_sync();
    if (ok) { s->hist = h; s->pos += n; s->next_pos = np; memcpy(s->h_last, g->streams_n + (size_t)(n - 1) * HD, HD * sizeof(float)); }
    if (ple != g->ple_lent) free(ple);
    free(toks); free(rows_all);
    return ok;
}

/* Batched prefill: layer-major over a block of tokens so each expert is fetched once per block and applied
 * to every token that chose it. Results are bit-identical to feeding the tokens one by one (CPU path). */
#define PREFILL_BLOCK LMQ_PREFILL_BLOCK
bool lmq_prefill(const lmq_model *m, lmq_session *s, const lmq_prefill_item *it, size_t n) {
    const lmq_qwen4_config *c = &m->cfg;
    const uint32_t E = c->n_embd, HC = c->hc_count;
    const size_t HD = (size_t)E * HC, PD = (size_t)c->ple_layer_dim * LMQ_NGRAM_HEADS;
    if (HC > 16) return false;
    if (m->gx) lmq_mtl_sync();
    if (m->gx && !g_hook && !g_rhook && !lmq_debug_enabled()) {
        /* a long prompt streams nearly every expert through the cache: keep those reads on the cache's cold list (a quarter
         * of the slots, at least one layer's worth) so the slices decoding uses most survive it. LMQ_SCAN_PREFILL=0 turns it off. */
        static int scan_on = -1; if (scan_on < 0) { const char *e = getenv("LMQ_SCAN_PREFILL"); scan_on = !(e && *e == '0'); }
        /* a larger block (--prefill-block) for a prompt longer than the default one: its buffers live in expert-cache slots lent for this call */
        gpu_ctx *g = m->gx; uint8_t *lent = m->pb_n && n > LMQ_PREFILL_BLOCK ? lmq_ecache_lend(m->ecache, m->pb_slots) : NULL;
        const size_t NB = lent ? m->pb_n : LMQ_PREFILL_BLOCK;
        if (lent) {
            memset(lent, 0, m->pb_bytes); size_t off = 0;
            for (int i = 0; i < 15; i++) { g->pb_saved[i] = *pb_field(g, i); *pb_field(g, i) = lent + off; off += (m->pb_sz[i] + 255) / 256 * 256; }
            g->ple_lent = (float *)(lent + m->pb_ple_off);
        }
        const uint32_t slots = m->ecache ? lmq_ecache_stats_get(m->ecache).slots : 0, need = 3u * c->n_expert + 48u, cap = slots / 4 > need ? slots / 4 : need;
        const bool scan = scan_on && n >= 256 && slots >= 2 * cap;
        if (scan) lmq_ecache_set_scan(m->ecache, true, cap);
        bool ok = true;
        while (n && ok) {
            const size_t B = n < NB ? n : NB;
            if (s->pos + B > m->max_context) { ok = false; break; }
            if (!gpu_prefill_block(m, s, it, B)) { ok = false; break; }
            it += B; n -= B;
        }
        if (scan) lmq_ecache_set_scan(m->ecache, false, 0);
        if (lent) { lmq_mtl_sync(); for (int i = 0; i < 15; i++) *pb_field(g, i) = g->pb_saved[i]; g->ple_lent = NULL; lmq_ecache_unlend(m->ecache); }
        if (!ok) return false;
        if (!n) return true;
    }
    if (g_hook || g_rhook || lmq_debug_enabled()) {            /* observers expect one token at a time */
        for (size_t i = 0; i < n; i++) {
            bool ok = it[i].embd ? forward_core(m, s, c->ple_image, it[i].embd, it[i].has_rp ? it[i].rp : NULL, m->run_layers, NULL) : forward_core(m, s, it[i].token, NULL, NULL, m->run_layers, NULL);
            if (!ok) return false;
        }
        return true;
    }
    while (n) {
        const size_t B = n < PREFILL_BLOCK ? n : PREFILL_BLOCK;
        if (s->pos + B > m->max_context) return false;
        float *streams = malloc(B * HD * 4), *ple = malloc(B * PD * 4), *cur = malloc(B * E * 4), *ffn = malloc(B * E * 4), *blk = malloc(E * 4), *emb = malloc(E * 4), *inject = malloc(B * 16 * 4);
        uint32_t (*rps)[3] = malloc(B * sizeof *rps), np = s->next_pos;
        bool ok = streams && ple && cur && ffn && blk && emb && inject && rps;
        lmq_ngram_history h = s->hist;
        for (size_t t = 0; ok && t < B; t++) {
            const uint32_t tok = it[t].embd ? c->ple_image : it[t].token;
            if (tok >= c->vocab) { ok = false; break; }
            if (it[t].embd) memcpy(emb, it[t].embd, (size_t)E * 4); else ok = lmq_gather_rows(m->nfd[m->tok_shard], m->tok_t, &tok, 1, emb);
            if (!ok) break;
            lmq_hc_init(emb, E, HC, streams + t * HD);
            uint64_t rows64[LMQ_NGRAM_HEADS]; uint32_t rows[LMQ_NGRAM_HEADS];
            ok = lmq_ngram_step(&m->ngram, &h, tok, rows64);
            for (int i = 0; ok && i < LMQ_NGRAM_HEADS; i++) { if (rows64[i] >= m->ple_table.rows) ok = false; else rows[i] = (uint32_t)rows64[i]; }
            if (ok) ok = lmq_gather_rows(m->nfd[m->ple_shard], m->ple_t, rows, LMQ_NGRAM_HEADS, ple + t * PD);
            if (it[t].embd && it[t].has_rp) memcpy(rps[t], it[t].rp, sizeof rps[t]); else { rps[t][0] = rps[t][1] = rps[t][2] = np; if (!it[t].embd) np++; }
        }
        for (uint32_t il = 0; ok && il < m->run_layers; il++) {
            for (size_t t = 0; ok && t < B; t++) ok = layer_pre(m, s, il, s->pos + (uint32_t)t, rps[t], ple + t * PD, streams + t * HD, cur + t * E, blk, inject + t * 16);
            if (ok) ok = lmq_moe_forward_batch(&m->layer[il].moe, cur, B, ffn);
            if (ok) for (size_t t = 0; t < B; t++) layer_post(m, il, streams + t * HD, ffn + t * E, inject + t * 16);
        }
        if (ok) { s->hist = h; s->pos += (uint32_t)B; s->next_pos = np; memcpy(s->h_last, streams + (B - 1) * HD, HD * sizeof(float)); }
        free(streams); free(ple); free(cur); free(ffn); free(blk); free(emb); free(inject); free(rps);
        if (!ok) return false;
        it += B; n -= B;
    }
    return true;
}

lmq_model_stats lmq_model_get_stats(const lmq_model *m) {
    lmq_model_stats st; memset(&st, 0, sizeof st);
    st.ledger_reserved = m->ledger.reserved_bytes; st.ledger_high_water = m->ledger.high_water_bytes;
    st.ledger_usable = m->ledger.capacity_bytes - m->ledger.headroom_bytes; st.hot_weight_bytes = m->hot_bytes;
    if (m->ecache) { lmq_ecache_stats e = lmq_ecache_stats_get(m->ecache); st.cache_hits = e.hits; st.cache_misses = e.misses; st.cache_evictions = e.evictions; st.cache_bytes_read = e.bytes_read; st.cache_slots = e.slots; st.cache_used = e.used; }
    return st;
}

/* ---- layer-by-layer access (verification) ---- */

bool lmq_layerwise_begin(const lmq_model *m, lmq_session *s, uint32_t token, float *streams_out) {
    const lmq_qwen4_config *c = &m->cfg;
    if (token >= c->vocab || s->pos >= m->max_context) return false;
    float *emb = malloc((size_t)c->n_embd * 4);
    bool ok = emb && lmq_gather_rows(m->nfd[m->tok_shard], m->tok_t, &token, 1, emb);
    if (ok) {
        lmq_hc_init(emb, c->n_embd, c->hc_count, streams_out);
        uint64_t rows64[LMQ_NGRAM_HEADS]; uint32_t rows[LMQ_NGRAM_HEADS]; lmq_ngram_history h = s->hist;
        ok = lmq_ngram_step(&m->ngram, &h, token, rows64);
        for (int i = 0; ok && i < LMQ_NGRAM_HEADS; i++) { if (rows64[i] >= m->ple_table.rows) ok = false; else rows[i] = (uint32_t)rows64[i]; }
        if (ok) ok = lmq_gather_rows(m->nfd[m->ple_shard], m->ple_t, rows, LMQ_NGRAM_HEADS, s->ple_emb);
        if (ok) s->hist = h;
    }
    free(emb);
    return ok;
}

bool lmq_layerwise_run(const lmq_model *m, lmq_session *s, uint32_t layer, float *streams) {
    const lmq_qwen4_config *c = &m->cfg;
    if (layer >= m->run_layers || c->hc_count > 16) return false;
    if (m->gx) lmq_mtl_sync();
    const uint32_t E = c->n_embd;
    float *cur = malloc(E * 4), *blk = malloc(E * 4), *ffn = malloc(E * 4), inject[16];
    bool ok = cur && blk && ffn && layer_body(m, s, layer, s->pos, NULL, s->ple_emb, streams, cur, blk, ffn, inject);
    free(cur); free(blk); free(ffn);
    return ok;
}

void lmq_layerwise_end(lmq_session *s) { s->pos++; }

const float *lmq_session_last_h(const lmq_session *s) { return s->h_last; }

bool lmq_mtp_step(const lmq_model *m, lmq_session *s, uint32_t token, const float *h_in, uint32_t pos, float *logits, float *h_out) {
    if (!m->mtp || !logits || token >= m->cfg.vocab || pos >= m->max_context) return false;
    if (m->gx) lmq_mtl_sync();
    const lmq_qwen4_config *c = &m->cfg; const uint32_t E = c->n_embd, HC = c->hc_count; const size_t HD = (size_t)E * HC;
    float *emb = malloc(E * 4), *hn = malloc(HD * 4), *cat = malloc(2ull * E * 4), *res = malloc(HD * 4), *cur = malloc(E * 4), *blk = malloc(E * 4), *ffn = malloc(E * 4);
    float inject[16];
    bool ok = emb && hn && cat && res && cur && blk && ffn && HC <= 16 && lmq_gather_rows(m->nfd[m->tok_shard], m->tok_t, &token, 1, emb);
    if (ok) {
        lmq_grouped_norm(h_in, m->mtp_hnorm, E, 1 * HC, c->rms_eps, hn);        /* h: per-stream RMS norm with the 8192-wide gamma */
        double ss = 0; for (uint32_t i = 0; i < E; i++) ss += (double)emb[i] * emb[i];
        float inv = 1.0f / sqrtf((float)(ss / E) + c->rms_eps);
        for (uint32_t i = 0; i < E; i++) cat[i] = emb[i] * inv * m->mtp_enorm[i];   /* e: shared by every stream */
        for (uint32_t st = 0; st < HC && ok; st++) {
            memcpy(cat + E, hn + (size_t)st * E, E * 4);
            ok = lmq_matvec(&m->mtp_eh, cat, res + (size_t)st * E);            /* [e ; h_s] -> stream s */
        }
        LMQ_DBG("mtp_eh_proj", res, HD);
    }
    if (ok) { const uint32_t d = s->next_pos - s->pos, rp[3] = { pos + d, pos + d, pos + d }; ok = layer_body(m, s, m->run_layers, pos, rp, NULL, res, cur, blk, ffn, inject); }
    if (ok && h_out) memcpy(h_out, res, HD * 4);
    if (ok) { ok = lmq_hc_mix(&m->mtp_head, res, cur, NULL); if (ok) LMQ_DBG("mtp_result_norm", cur, E); ok = ok && lmq_matvec(&m->output, cur, logits); }
    free(emb); free(hn); free(cat); free(res); free(cur); free(blk); free(ffn);
    return ok;
}
