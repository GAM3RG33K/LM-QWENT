#include "gguf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAX_TENSORS 1000000ull
#define MAX_KVS 100000ull
#define MAX_STR 1048576ull
#define MAX_ARRAY 1ull << 32

typedef struct { int fd; uint64_t pos; uint64_t end; const char *err; } rd;

static bool rd_bytes(rd *r, void *dst, size_t n) {
    if (r->pos + n > r->end || r->pos + n < r->pos) { r->err = "header truncated"; return false; }
    size_t got = 0;
    while (got < n) {
        ssize_t k = pread(r->fd, (char *)dst + got, n - got, (off_t)(r->pos + got));
        if (k <= 0) { r->err = "read failed"; return false; }
        got += (size_t)k;
    }
    r->pos += n;
    return true;
}
static bool rd_u32(rd *r, uint32_t *v) { return rd_bytes(r, v, 4); }
static bool rd_u64(rd *r, uint64_t *v) { return rd_bytes(r, v, 8); }

static bool rd_skip(rd *r, uint64_t n) {
    if (r->pos + n > r->end || r->pos + n < r->pos) { r->err = "header truncated"; return false; }
    r->pos += n;
    return true;
}

static bool skip_string(rd *r) {
    uint64_t n;
    if (!rd_u64(r, &n)) return false;
    if (n > MAX_STR) { r->err = "string too long"; return false; }
    return rd_skip(r, n);
}

static int scalar_size(uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
    }
}

static bool skip_value(rd *r, uint32_t t, int depth) {
    if (t == 8) return skip_string(r);
    if (t == 9) {
        uint32_t et; uint64_t n;
        if (depth > 2 || !rd_u32(r, &et) || !rd_u64(r, &n)) { if (!r->err) r->err = "array nesting"; return false; }
        if (n > (MAX_ARRAY)) { r->err = "array too long"; return false; }
        int s = scalar_size(et);
        if (s) return rd_skip(r, n * (uint64_t)s);
        for (uint64_t i = 0; i < n; i++) if (!skip_value(r, et, depth + 1)) return false;
        return true;
    }
    int s = scalar_size(t);
    if (!s) { r->err = "bad kv type"; return false; }
    return rd_skip(r, (uint64_t)s);
}

static const struct { uint32_t type; uint32_t elems; size_t bytes; } codecs[] = {
    {0, 1, 4},     /* F32 */
    {1, 1, 2},     /* F16 */
    {30, 1, 2},    /* BF16 */
    {2, 32, 18},   /* Q4_0 */
    {3, 32, 20},   /* Q4_1 */
    {6, 32, 22},   /* Q5_0 */
    {7, 32, 24},   /* Q5_1 */
    {8, 32, 34},   /* Q8_0 */
    {10, 256, 84}, /* Q2_K */
    {11, 256, 110},/* Q3_K */
    {12, 256, 144},/* Q4_K */
    {13, 256, 176},/* Q5_K */
    {14, 256, 210},/* Q6_K */
    {16, 256, 66}, /* IQ2_XXS */
    {17, 256, 74}, /* IQ2_XS */
    {18, 256, 98}, /* IQ3_XXS */
    {19, 256, 50}, /* IQ1_S */
    {20, 32, 18},  /* IQ4_NL */
    {21, 256, 110},/* IQ3_S */
    {22, 256, 82}, /* IQ2_S */
    {23, 256, 136},/* IQ4_XS */
    {29, 256, 56}, /* IQ1_M */
    {39, 32, 17},  /* MXFP4 */
};

uint32_t lmq_gguf_block_elems(uint32_t type) {
    for (size_t i = 0; i < sizeof codecs / sizeof *codecs; i++)
        if (codecs[i].type == type) return codecs[i].elems;
    return 0;
}

static size_t block_bytes(uint32_t type) {
    for (size_t i = 0; i < sizeof codecs / sizeof *codecs; i++)
        if (codecs[i].type == type) return codecs[i].bytes;
    return 0;
}

size_t lmq_gguf_row_bytes(uint32_t type, uint64_t n) {
    uint32_t be = lmq_gguf_block_elems(type);
    size_t bb = block_bytes(type);
    if (!be || !bb || n % be) return 0;
    return (size_t)(n / be) * bb;
}

void lmq_gguf_free(lmq_gguf *g) {
    if (!g) return;
    free(g->tensors);
    free(g->kvs);
    free(g);
}

const lmq_gguf_tensor *lmq_gguf_find(const lmq_gguf *g, const char *name) {
    for (uint64_t i = 0; i < g->tensor_count; i++)
        if (!strcmp(g->tensors[i].name, name)) return &g->tensors[i];
    return NULL;
}

lmq_gguf *lmq_gguf_open_fd(int fd, const char **err) {
    static const char *dummy;
    if (!err) err = &dummy;
    *err = NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { *err = "stat failed"; return NULL; }
    rd r = { fd, 0, (uint64_t)st.st_size, NULL };
    char magic[4];
    uint32_t ver;
    uint64_t nt, nkv;
    if (!rd_bytes(&r, magic, 4) || memcmp(magic, "GGUF", 4)) { *err = r.err ? r.err : "bad magic"; return NULL; }
    if (!rd_u32(&r, &ver) || ver != 3) { *err = r.err ? r.err : "unsupported version"; return NULL; }
    if (!rd_u64(&r, &nt) || !rd_u64(&r, &nkv)) { *err = r.err; return NULL; }
    if (nt > MAX_TENSORS || nkv > MAX_KVS) { *err = "count too large"; return NULL; }

    lmq_gguf *g = calloc(1, sizeof *g);
    if (!g) { *err = "oom"; return NULL; }
    g->version = ver; g->tensor_count = nt; g->kv_count = nkv;
    g->alignment = 32; g->file_size = r.end;
    g->tensors = calloc(nt ? nt : 1, sizeof *g->tensors);
    if (!g->tensors) { *err = "oom"; lmq_gguf_free(g); return NULL; }

    g->kvs = calloc(nkv ? nkv : 1, sizeof *g->kvs);
    if (!g->kvs) { *err = "oom"; lmq_gguf_free(g); return NULL; }
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl; uint32_t t;
        if (!rd_u64(&r, &kl) || kl > MAX_STR) { *err = r.err ? r.err : "key too long"; goto fail; }
        lmq_gguf_kv tmp; memset(&tmp, 0, sizeof tmp);
        bool keep = kl > 0 && kl < LMQ_GGUF_NAME_MAX;
        if (keep) { if (!rd_bytes(&r, tmp.key, kl)) { *err = r.err; goto fail; } }
        else if (!rd_skip(&r, kl)) { *err = r.err; goto fail; }
        if (!rd_u32(&r, &t)) { *err = r.err; goto fail; }
        tmp.type = t;
        uint64_t vstart = r.pos;
        if (t == 8) {
            uint64_t n;
            if (!rd_u64(&r, &n) || n > MAX_STR) { *err = r.err ? r.err : "string too long"; goto fail; }
            tmp.count = n; tmp.data_offset = r.pos;
            if (!rd_skip(&r, n)) { *err = r.err; goto fail; }
        } else if (t == 9) {
            uint32_t et; uint64_t n;
            if (!rd_u32(&r, &et) || !rd_u64(&r, &n)) { *err = r.err; goto fail; }
            tmp.elem_type = et; tmp.count = n; tmp.data_offset = r.pos;
            r.pos = vstart;
            if (!skip_value(&r, t, 0)) { *err = r.err; goto fail; }
        } else {
            int sz = scalar_size(t);
            unsigned char raw[8] = {0};
            if (!sz || !rd_bytes(&r, raw, (size_t)sz)) { *err = r.err ? r.err : "bad kv type"; goto fail; }
            switch (t) {
            case 0: tmp.v.u = raw[0]; break;
            case 1: tmp.v.i = (int8_t)raw[0]; break;
            case 2: { uint16_t x; memcpy(&x, raw, 2); tmp.v.u = x; break; }
            case 3: { int16_t x; memcpy(&x, raw, 2); tmp.v.i = x; break; }
            case 4: { uint32_t x; memcpy(&x, raw, 4); tmp.v.u = x; break; }
            case 5: { int32_t x; memcpy(&x, raw, 4); tmp.v.i = x; break; }
            case 6: { float x; memcpy(&x, raw, 4); tmp.v.f = x; break; }
            case 7: tmp.v.u = raw[0] != 0; break;
            case 10: memcpy(&tmp.v.u, raw, 8); break;
            case 11: memcpy(&tmp.v.i, raw, 8); break;
            case 12: memcpy(&tmp.v.f, raw, 8); break;
            }
        }
        if (keep) {
            if (!strcmp(tmp.key, "general.alignment")) {
                if (t != 4 || tmp.v.u == 0 || (tmp.v.u & (tmp.v.u - 1))) { *err = "bad alignment"; goto fail; }
                g->alignment = tmp.v.u;
            }
            g->kvs[g->kv_stored++] = tmp;
        }
    }

    for (uint64_t i = 0; i < nt; i++) {
        lmq_gguf_tensor *T = &g->tensors[i];
        uint64_t nl;
        if (!rd_u64(&r, &nl)) { *err = r.err; goto fail; }
        if (nl == 0 || nl >= LMQ_GGUF_NAME_MAX) { *err = "bad tensor name length"; goto fail; }
        if (!rd_bytes(&r, T->name, nl)) { *err = r.err; goto fail; }
        T->name[nl] = 0;
        if (!rd_u32(&r, &T->n_dims) || T->n_dims == 0 || T->n_dims > LMQ_GGUF_MAX_DIMS) { *err = r.err ? r.err : "bad n_dims"; goto fail; }
        for (uint32_t d = 0; d < T->n_dims; d++) if (!rd_u64(&r, &T->dims[d]) || !T->dims[d]) { *err = r.err ? r.err : "zero dim"; goto fail; }
        if (!rd_u32(&r, &T->type) || !rd_u64(&r, &T->offset)) { *err = r.err; goto fail; }
        if (T->offset % g->alignment) { *err = "unaligned tensor offset"; goto fail; }
        size_t rb = lmq_gguf_row_bytes(T->type, T->dims[0]);
        if (rb) {
            uint64_t rows = 1;
            for (uint32_t d = 1; d < T->n_dims; d++) {
                if (T->dims[d] && rows > UINT64_MAX / T->dims[d]) { *err = "size overflow"; goto fail; }
                rows *= T->dims[d];
            }
            if (rows > UINT64_MAX / rb) { *err = "size overflow"; goto fail; }
            T->nbytes = rows * rb;
        }
    }

    g->data_offset = (r.pos + g->alignment - 1) / g->alignment * g->alignment;
    if (g->data_offset > g->file_size) { *err = "data section missing"; goto fail; }
    for (uint64_t i = 0; i < nt; i++) {
        lmq_gguf_tensor *T = &g->tensors[i];
        if (!T->nbytes) continue;
        if (T->offset > g->file_size - g->data_offset ||
            T->nbytes > g->file_size - g->data_offset - T->offset) { *err = "tensor outside file"; goto fail; }
        T->abs_offset = g->data_offset + T->offset;
    }
    return g;
fail:
    if (!*err) *err = "parse error";
    lmq_gguf_free(g);
    return NULL;
}

static void set_msg(char *msg, size_t size, const char *fmt, const char *name, unsigned v) {
    if (msg && size) snprintf(msg, size, fmt, name, v);
}
static void set_msg_name(char *msg, size_t size, const char *name) {
    if (msg && size) snprintf(msg, size, "required tensor %s missing", name);
}

bool lmq_gguf_check_codecs(const lmq_gguf *g, char *msg, size_t msg_size) {
    for (uint64_t i = 0; i < g->tensor_count; i++) {
        const lmq_gguf_tensor *t = &g->tensors[i];
        if (t->nbytes) continue;
        if (lmq_gguf_block_elems(t->type))
            set_msg(msg, msg_size, "tensor %s: row length %u is not a block multiple", t->name, (unsigned)t->dims[0]);
        else
            set_msg(msg, msg_size, "tensor %s: unsupported codec type %u", t->name, t->type);
        return false;
    }
    return true;
}

bool lmq_gguf_require(const lmq_gguf *g, const char *const *names, size_t n, char *msg, size_t msg_size) {
    for (size_t i = 0; i < n; i++) {
        if (!lmq_gguf_find(g, names[i])) {
            set_msg_name(msg, msg_size, names[i]);
            return false;
        }
    }
    return true;
}

bool lmq_gguf_expert_slice(const lmq_gguf_tensor *t, uint64_t expert, uint64_t *abs_offset, uint64_t *nbytes) {
    if (!t || t->n_dims != 3 || !t->nbytes || expert >= t->dims[2]) return false;
    uint64_t per = t->nbytes / t->dims[2];
    if (per * t->dims[2] != t->nbytes) return false;
    *abs_offset = t->abs_offset + expert * per;
    *nbytes = per;
    return true;
}

const lmq_gguf_kv *lmq_gguf_kv_find(const lmq_gguf *g, const char *key) {
    for (uint64_t i = 0; i < g->kv_stored; i++)
        if (!strcmp(g->kvs[i].key, key)) return &g->kvs[i];
    return NULL;
}

bool lmq_gguf_get_u64(const lmq_gguf *g, const char *key, uint64_t *out) {
    const lmq_gguf_kv *k = lmq_gguf_kv_find(g, key);
    if (!k) return false;
    switch (k->type) {
    case 0: case 2: case 4: case 10: *out = k->v.u; return true;
    case 1: case 3: case 5: case 11: if (k->v.i < 0) return false; *out = (uint64_t)k->v.i; return true;
    default: return false;
    }
}

bool lmq_gguf_get_f64(const lmq_gguf *g, const char *key, double *out) {
    const lmq_gguf_kv *k = lmq_gguf_kv_find(g, key);
    if (!k || (k->type != 6 && k->type != 12)) return false;
    *out = k->v.f;
    return true;
}

bool lmq_gguf_get_bool(const lmq_gguf *g, const char *key, bool *out) {
    const lmq_gguf_kv *k = lmq_gguf_kv_find(g, key);
    if (!k || k->type != 7) return false;
    *out = k->v.u != 0;
    return true;
}

bool lmq_gguf_get_string(const lmq_gguf *g, int fd, const char *key, char *buf, size_t size) {
    const lmq_gguf_kv *k = lmq_gguf_kv_find(g, key);
    if (!k || k->type != 8 || k->count >= size) return false;
    size_t got = 0;
    while (got < k->count) {
        ssize_t n = pread(fd, buf + got, k->count - got, (off_t)(k->data_offset + got));
        if (n <= 0) return false;
        got += (size_t)n;
    }
    buf[k->count] = 0;
    return true;
}

bool lmq_gguf_get_int_array(const lmq_gguf *g, int fd, const char *key, int64_t *out, size_t max, size_t *n) {
    const lmq_gguf_kv *k = lmq_gguf_kv_find(g, key);
    if (!k || k->type != 9 || k->count > max) return false;
    int sz = scalar_size(k->elem_type);
    if (!sz || k->elem_type == 6 || k->elem_type == 12) return false;
    for (uint64_t i = 0; i < k->count; i++) {
        unsigned char b[8] = {0};
        if (pread(fd, b, (size_t)sz, (off_t)(k->data_offset + i * (uint64_t)sz)) != sz) return false;
        int64_t v = 0;
        switch (k->elem_type) {
        case 0: case 7: v = b[0]; break;
        case 1: v = (int8_t)b[0]; break;
        case 2: { uint16_t x; memcpy(&x, b, 2); v = x; break; }
        case 3: { int16_t x; memcpy(&x, b, 2); v = x; break; }
        case 4: { uint32_t x; memcpy(&x, b, 4); v = x; break; }
        case 5: { int32_t x; memcpy(&x, b, 4); v = x; break; }
        default: { int64_t x; memcpy(&x, b, 8); v = x; break; }
        }
        out[i] = v;
    }
    *n = (size_t)k->count;
    return true;
}
