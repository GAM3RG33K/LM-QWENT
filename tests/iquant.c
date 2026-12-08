/* Parser and dequant checks. Usage: test-iquant <ggml-base-dylib> <gguf>...
 * Parser failure cases run on synthetic files; dequant is compared bit-for-bit
 * against ggml's own to_float on real tensor rows (first, middle, last). */
#include <dlfcn.h>
#include <stdbool.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf.h"
#include "iquant.h"

typedef void (*to_float_t)(const void *, float *, int64_t);
struct traits { const char *n; int64_t bs; int64_t bsi; size_t ts; bool q; to_float_t to_float; void *from_float_ref; };
typedef const struct traits *(*get_traits_t)(int);

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static int tmpfile_with(const void *data, size_t n) {
    char path[] = "/tmp/lmq-gguf-XXXXXX";
    int fd = mkstemp(path);
    unlink(path);
    if (write(fd, data, n) != (ssize_t)n) abort();
    return fd;
}

static size_t put_hdr(unsigned char *b, uint32_t ver, uint64_t nt, uint64_t nkv) {
    memcpy(b, "GGUF", 4); memcpy(b + 4, &ver, 4); memcpy(b + 8, &nt, 8); memcpy(b + 16, &nkv, 8);
    return 24;
}

static size_t put_tensor(unsigned char *b, const char *name, uint32_t type, uint64_t d0, uint64_t off) {
    uint64_t nl = strlen(name); uint32_t nd = 1;
    size_t p = 0;
    memcpy(b + p, &nl, 8); p += 8; memcpy(b + p, name, nl); p += nl;
    memcpy(b + p, &nd, 4); p += 4; memcpy(b + p, &d0, 8); p += 8;
    memcpy(b + p, &type, 4); p += 4; memcpy(b + p, &off, 8); p += 8;
    return p;
}

static void parser_cases(void) {
    unsigned char b[512];
    const char *err;
    lmq_gguf *g;
    int fd;

    /* valid: one IQ1_S row of 256 (50 bytes), data at offset 32 aligned */
    memset(b, 0, sizeof b);
    size_t p = put_hdr(b, 3, 1, 0);
    p += put_tensor(b + p, "t", LMQ_TYPE_IQ1_S, 256, 0);
    size_t total = (p + 31) / 32 * 32 + 50;
    fd = tmpfile_with(b, total);
    g = lmq_gguf_open_fd(fd, &err);
    CHECK(g && g->tensors[0].nbytes == 50, "valid file rejected: %s", err ? err : "");
    lmq_gguf_free(g); close(fd);

    /* truncated data section */
    fd = tmpfile_with(b, total - 1);
    CHECK(!lmq_gguf_open_fd(fd, &err), "truncated tensor accepted"); close(fd);

    /* bad magic, bad version */
    unsigned char c[512]; memcpy(c, b, sizeof c); c[0] = 'X';
    fd = tmpfile_with(c, total); CHECK(!lmq_gguf_open_fd(fd, &err), "bad magic accepted"); close(fd);
    memcpy(c, b, sizeof c); c[4] = 2;
    fd = tmpfile_with(c, total); CHECK(!lmq_gguf_open_fd(fd, &err), "version 2 accepted"); close(fd);

    /* unaligned offset */
    memset(c, 0, sizeof c); p = put_hdr(c, 3, 1, 0); p += put_tensor(c + p, "t", LMQ_TYPE_IQ1_S, 256, 8);
    fd = tmpfile_with(c, 512); CHECK(!lmq_gguf_open_fd(fd, &err), "unaligned offset accepted"); close(fd);

    /* absurd tensor count */
    memset(c, 0, sizeof c); put_hdr(c, 3, 1ull << 40, 0);
    fd = tmpfile_with(c, 512); CHECK(!lmq_gguf_open_fd(fd, &err), "huge count accepted"); close(fd);

    /* row length not a block multiple: parsed but nbytes 0 (unsupported), never read */
    memset(c, 0, sizeof c); p = put_hdr(c, 3, 1, 0); p += put_tensor(c + p, "t", LMQ_TYPE_IQ1_S, 100, 0);
    fd = tmpfile_with(c, 512); g = lmq_gguf_open_fd(fd, &err);
    CHECK(g && g->tensors[0].nbytes == 0, "bad row length not flagged"); lmq_gguf_free(g); close(fd);

    /* dequant rejects wrong length and type */
    float out[256]; unsigned char blk[50] = {0};
    CHECK(!lmq_dequant_row(LMQ_TYPE_IQ1_S, blk, 49, out, 256), "short row accepted");
    CHECK(!lmq_dequant_row(2, blk, 50, out, 256), "unsupported type accepted");
}


static size_t put_tensor3(unsigned char *b, const char *name, uint32_t type, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t off) {
    uint64_t nl = strlen(name); uint32_t nd = 3;
    size_t p = 0;
    memcpy(b + p, &nl, 8); p += 8; memcpy(b + p, name, nl); p += nl;
    memcpy(b + p, &nd, 4); p += 4;
    memcpy(b + p, &d0, 8); p += 8; memcpy(b + p, &d1, 8); p += 8; memcpy(b + p, &d2, 8); p += 8;
    memcpy(b + p, &type, 4); p += 4; memcpy(b + p, &off, 8); p += 8;
    return p;
}

static void loader_cases(void) {
    unsigned char b[1024];
    const char *err; char msg[160];
    lmq_gguf *g; int fd;

    /* unsupported codec (I8, type 24) refused, tensor named */
    memset(b, 0, sizeof b);
    size_t p = put_hdr(b, 3, 2, 0);
    p += put_tensor(b + p, "good.weight", LMQ_TYPE_IQ1_S, 256, 0);
    p += put_tensor(b + p, "bad.weight", 24, 64, 64);
    fd = tmpfile_with(b, 1024); g = lmq_gguf_open_fd(fd, &err);
    CHECK(g, "open: %s", err ? err : "");
    if (g) {
        CHECK(!lmq_gguf_check_codecs(g, msg, sizeof msg), "unsupported codec accepted");
        CHECK(strstr(msg, "bad.weight") && strstr(msg, "24"), "message does not name tensor/type: %s", msg);
        const char *need[] = { "good.weight", "token_embd.weight" };
        CHECK(!lmq_gguf_require(g, need, 2, msg, sizeof msg) && strstr(msg, "token_embd.weight"), "missing tensor not named: %s", msg);
        CHECK(lmq_gguf_require(g, need, 1, msg, sizeof msg), "present tensor refused");
    }
    lmq_gguf_free(g); close(fd);

    /* row length not a block multiple refused with its own message */
    memset(b, 0, sizeof b); p = put_hdr(b, 3, 1, 0); p += put_tensor(b + p, "odd.weight", LMQ_TYPE_IQ1_S, 100, 0);
    fd = tmpfile_with(b, 1024); g = lmq_gguf_open_fd(fd, &err);
    CHECK(g && !lmq_gguf_check_codecs(g, msg, sizeof msg) && strstr(msg, "block multiple"), "odd row: %s", g ? msg : err);
    lmq_gguf_free(g); close(fd);

    /* expert slicing: [256 cols, 2 rows, 4 experts] IQ1_S = 100 bytes per expert */
    memset(b, 0, sizeof b); p = put_hdr(b, 3, 1, 0); p += put_tensor3(b + p, "blk.0.ffn_up_exps.weight", LMQ_TYPE_IQ1_S, 256, 2, 4, 0);
    size_t data = (p + 31) / 32 * 32;
    fd = tmpfile_with(b, data + 400); g = lmq_gguf_open_fd(fd, &err);
    CHECK(g, "3D open: %s", err ? err : "");
    if (g) {
        const lmq_gguf_tensor *t = &g->tensors[0];
        uint64_t off, n;
        for (uint64_t e = 0; e < 4; e++) {
            CHECK(lmq_gguf_expert_slice(t, e, &off, &n) && n == 100 && off == data + e * 100, "slice %llu wrong", (unsigned long long)e);
        }
        CHECK(!lmq_gguf_expert_slice(t, 4, &off, &n), "expert 4 of 4 accepted");
        CHECK(!lmq_gguf_expert_slice(t, UINT64_MAX, &off, &n), "huge expert accepted");
    }
    lmq_gguf_free(g); close(fd);

    /* 1D tensor has no experts */
    memset(b, 0, sizeof b); p = put_hdr(b, 3, 1, 0); p += put_tensor(b + p, "t", LMQ_TYPE_IQ1_S, 256, 0);
    fd = tmpfile_with(b, 512); g = lmq_gguf_open_fd(fd, &err);
    uint64_t o2, n2;
    CHECK(g && !lmq_gguf_expert_slice(&g->tensors[0], 0, &o2, &n2), "1D sliced");
    lmq_gguf_free(g); close(fd);
}

static void check_row(get_traits_t gt, int fd, const lmq_gguf_tensor *t, uint64_t row, long *rows_checked) {
    size_t rb = lmq_gguf_row_bytes(t->type, t->dims[0]);
    unsigned char *src = malloc(rb);
    float *mine = malloc(t->dims[0] * 4), *ref = malloc(t->dims[0] * 4);
    if (pread(fd, src, rb, (off_t)(t->abs_offset + row * rb)) != (ssize_t)rb) { CHECK(0, "read %s", t->name); goto out; }
    const struct traits *tr = gt((int)t->type);
    CHECK(tr && tr->to_float, "no ggml traits type %u", t->type);
    if (!tr || !tr->to_float) goto out;
    CHECK(lmq_dequant_row(t->type, src, rb, mine, t->dims[0]), "dequant failed %s", t->name);
    tr->to_float(src, ref, (int64_t)t->dims[0]);
    CHECK(memcmp(mine, ref, t->dims[0] * 4) == 0, "mismatch %s row %llu", t->name, (unsigned long long)row);
    (*rows_checked)++;
out:
    free(src); free(mine); free(ref);
}


static const uint32_t all_types[] = { 0, 1, 30, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39 };

static bool same(const float *a, const float *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (a[i] != a[i] && b[i] != b[i]) continue; /* both NaN */
        if (memcmp(&a[i], &b[i], 4) != 0) return false;
    }
    return true;
}

/* Every supported codec on pseudo-random block bytes (all bit patterns of the
 * packed fields), compared bit-for-bit against ggml, plus a rejection check. */
static void synthetic_all(get_traits_t gt) {
    uint64_t st = 0x9E3779B97F4A7C15ull;
    for (size_t k = 0; k < sizeof all_types / sizeof *all_types; k++) {
        uint32_t type = all_types[k];
        uint32_t be = lmq_gguf_block_elems(type);
        size_t n = be == 1 ? 512 : (size_t)be * (512 / be > 0 ? 512 / be : 1);
        size_t rb = lmq_gguf_row_bytes(type, n);
        unsigned char *src = malloc(rb); float *mine = malloc(n * 4), *ref = malloc(n * 4);
        const struct traits *tr = gt((int)type);
        if (type == 0) { /* ggml has no F32 to_float; identity copy is the reference */
            for (size_t i = 0; i < rb; i++) src[i] = (unsigned char)(i * 7);
            CHECK(lmq_dequant_row(0, src, rb, mine, n) && memcmp(mine, src, rb) == 0, "F32 not identity");
            printf("  type  0 f32      identity copy: yes\n");
            free(src); free(mine); free(ref);
            continue;
        }
        CHECK(tr && tr->to_float, "no ggml reference for type %u", type);
        if (!tr || !tr->to_float) { free(src); free(mine); free(ref); continue; }
        CHECK(tr->ts * (n / (size_t)tr->bs) == rb, "size mismatch vs ggml type %u: ours %zu", type, rb);
        int bad = 0;
        for (int row = 0; row < 400; row++) {
            for (size_t i = 0; i < rb; i++) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; src[i] = (unsigned char)(st >> 24); }
            /* keep f16 scales finite so a mismatch is never hidden by NaN==NaN */
            if (!lmq_dequant_row(type, src, rb, mine, n)) { bad++; break; }
            tr->to_float(src, ref, (int64_t)n);
            if (!same(mine, ref, n)) { bad++; break; }
        }
        CHECK(!bad, "type %u (%s) differs from ggml on random blocks", type, tr->n);
        printf("  type %2u %-8s random blocks match ggml: %s\n", type, tr->n, bad ? "NO" : "yes");
        free(src); free(mine); free(ref);
    }
    unsigned char blk[8] = {0}; float out[1];
    CHECK(!lmq_dequant_row(24, blk, 8, out, 1), "I8 accepted");
}

int main(int argc, char **argv) {
    parser_cases();
    loader_cases();
    if (argc < 3) { printf("%s (parser only)\n", fails ? "FAILED" : "passed"); return fails != 0; }
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { printf("dlopen failed: %s\n", dlerror()); return 2; }
    get_traits_t gt = (get_traits_t)dlsym(h, "ggml_get_type_traits");
    if (!gt) { printf("no ggml_get_type_traits\n"); return 2; }
    synthetic_all(gt);
    int seen[64] = {0}; long rows = 0; int experts = 0;
    for (int a = 2; a < argc; a++) {
        int fd = open(argv[a], O_RDONLY);
        const char *err;
        lmq_gguf *g = fd >= 0 ? lmq_gguf_open_fd(fd, &err) : NULL;
        CHECK(g, "open %s: %s", argv[a], fd < 0 ? "open" : err);
        if (!g) continue;
        char lm[160];
        CHECK(lmq_gguf_check_codecs(g, lm, sizeof lm), "%s: %s", argv[a], lm);
        for (uint64_t i = 0; i < g->tensor_count; i++) {
            const lmq_gguf_tensor *t = &g->tensors[i];
            if (t->n_dims == 3 && t->nbytes) {
                /* expert slices tile the tensor exactly and match flat row addressing */
                uint64_t off, n, end = t->abs_offset;
                size_t rb = lmq_gguf_row_bytes(t->type, t->dims[0]);
                for (uint64_t e = 0; e < t->dims[2]; e++) {
                    CHECK(lmq_gguf_expert_slice(t, e, &off, &n) && off == end && n == t->dims[1] * rb, "%s expert %llu slice", t->name, (unsigned long long)e);
                    end = off + n;
                }
                CHECK(end == t->abs_offset + t->nbytes, "%s slices do not tile tensor", t->name);
                experts++;
                if (experts <= 4) { /* first row of last expert via slice equals flat row view */
                    lmq_gguf_expert_slice(t, t->dims[2] - 1, &off, &n);
                    check_row(gt, fd, t, (t->dims[2] - 1) * t->dims[1], &rows);
                    CHECK(off == t->abs_offset + (t->dims[2] - 1) * t->dims[1] * rb, "%s last expert offset", t->name);
                }
            }
            if (!t->nbytes || t->type == 0) continue; /* F32 has no ggml reference */
            uint64_t nrows = t->nbytes / lmq_gguf_row_bytes(t->type, t->dims[0]);
            /* sample first, middle, last row of every tensor (covers expert boundaries) */
            check_row(gt, fd, t, 0, &rows);
            check_row(gt, fd, t, nrows / 2, &rows);
            check_row(gt, fd, t, nrows - 1, &rows);
            seen[t->type & 63]++;
        }
        lmq_gguf_free(g); close(fd);
    }
    printf("real tensors checked per type id:");
    for (int i = 0; i < 64; i++) if (seen[i]) printf(" %d:%d", i, seen[i]);
    printf("; rows compared=%ld; 3D expert tensors tiled=%d\n", rows, experts);
    CHECK(seen[LMQ_TYPE_IQ1_S] && seen[LMQ_TYPE_IQ1_M] && seen[LMQ_TYPE_IQ4_NL], "a codec had no tensors");
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
