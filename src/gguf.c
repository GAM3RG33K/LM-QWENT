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

    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl; uint32_t t;
        if (!rd_u64(&r, &kl) || kl > MAX_STR) { *err = r.err ? r.err : "key too long"; goto fail; }
        char key[64] = {0};
        bool want = kl == 17; /* general.alignment */
        if (want) { if (!rd_bytes(&r, key, 17)) { *err = r.err; goto fail; } }
        else if (!rd_skip(&r, kl)) { *err = r.err; goto fail; }
        if (!rd_u32(&r, &t)) { *err = r.err; goto fail; }
        if (want && !memcmp(key, "general.alignment", 17)) {
            uint32_t a;
            if (t != 4 || !rd_u32(&r, &a) || a == 0 || (a & (a - 1))) { *err = "bad alignment"; goto fail; }
            g->alignment = a;
        } else if (!skip_value(&r, t, 0)) { *err = r.err; goto fail; }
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
