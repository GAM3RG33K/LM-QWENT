/* Byte-level BPE tokenizer for the Qwen4 vocabulary. A port of the reference
 * behaviour: special-token partitioning, the Qwen3.5 hand-written pre-tokenizer
 * (not a regex engine), ignore_merges, rank-ordered merging with leftmost
 * tie-break, and per-byte fallback. tests/tokenizer.c compares it with the
 * reference library token for token. */
#define _DARWIN_C_SOURCE 1
#include "tokenizer.h"

#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

#include "unicode_tables.h"

#define FAIL(...) do { if (msg && msg_size) snprintf(msg, msg_size, __VA_ARGS__); goto fail; } while (0)

enum { F_NUMBER = 0x0002, F_LETTER = 0x0004, F_MARK = 0x0010, F_WS = 0x0100 };

struct lmq_tokenizer {
    uint32_t n;
    char *arena;
    const char **text;
    uint32_t *len;
    uint8_t *type;
    uint32_t *tab; uint32_t tab_mask;           /* text -> id+1 */
    uint32_t n_merges;
    char *marena;
    uint32_t *m_off, *m_llen, *m_rlen;
    uint32_t *mtab; uint32_t mtab_mask;         /* merge string -> index+1 */
    int32_t *special; uint32_t n_special;       /* sorted by text length, longest first */
    uint16_t flags128[128];
    uint16_t byte_cp[256];                      /* byte -> mapped code point */
    int16_t cp_byte[512];                       /* mapped code point -> byte, or -1 */
    size_t bytes;
};

/* ---------- UTF-8 (strict, as the reference) ---------- */

/* Decodes one code point; returns its length or 0 when invalid. */
static int utf8_next(const unsigned char *s, size_t avail, uint32_t *cp) {
    unsigned char c = s[0];
    if (!(c & 0x80)) { *cp = c; return 1; }
    if (!(c & 0x40)) return 0;
    if (!(c & 0x20)) {
        if (avail < 2 || (s[1] & 0xc0) != 0x80) return 0;
        uint32_t r = ((c & 0x1fu) << 6) | (s[1] & 0x3fu);
        if (r < 0x80) return 0;
        *cp = r; return 2;
    }
    if (!(c & 0x10)) {
        if (avail < 3 || (s[1] & 0xc0) != 0x80 || (s[2] & 0xc0) != 0x80) return 0;
        uint32_t r = ((c & 0x0fu) << 12) | ((s[1] & 0x3fu) << 6) | (s[2] & 0x3fu);
        if (r < 0x800) return 0;
        *cp = r; return 3;
    }
    if (!(c & 0x08)) {
        if (avail < 4 || (s[1] & 0xc0) != 0x80 || (s[2] & 0xc0) != 0x80 || (s[3] & 0xc0) != 0x80) return 0;
        uint32_t r = ((c & 0x07u) << 18) | ((s[1] & 0x3fu) << 12) | ((s[2] & 0x3fu) << 6) | (s[3] & 0x3fu);
        if (r < 0x10000 || r > 0x10ffff) return 0;
        *cp = r; return 4;
    }
    return 0;
}

static int utf8_put(uint32_t cp, char *o) {
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = (char)(0xc0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3f)); return 2; }
    if (cp < 0x10000) { o[0] = (char)(0xe0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3f)); o[2] = (char)(0x80 | (cp & 0x3f)); return 3; }
    o[0] = (char)(0xf0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 0x3f)); o[2] = (char)(0x80 | ((cp >> 6) & 0x3f)); o[3] = (char)(0x80 | (cp & 0x3f)); return 4;
}

/* ---------- Unicode classes ---------- */

static uint16_t flags_slow(uint32_t cp) {
    if (cp >= 0x110000) return 1; /* undefined */
    size_t lo = 0, hi = LMQ_UNICODE_RANGES - 1; /* last range starts at 0x110000 */
    while (lo + 1 < hi + 1 && lo < hi) {
        size_t mid = (lo + hi + 1) / 2;
        if (lmq_unicode_ranges[mid].start <= cp) lo = mid; else hi = mid - 1;
    }
    uint16_t f = lmq_unicode_ranges[lo].flags;
    size_t a = 0, b = LMQ_UNICODE_WHITESPACE;
    while (a < b) {
        size_t m = (a + b) / 2;
        if (lmq_unicode_whitespace[m] < cp) a = m + 1; else b = m;
    }
    if (a < LMQ_UNICODE_WHITESPACE && lmq_unicode_whitespace[a] == cp) f |= F_WS;
    return f;
}

static inline uint16_t cpt_flags(const lmq_tokenizer *t, uint32_t cp) {
    return cp < 128 ? t->flags128[cp] : flags_slow(cp);
}

/* ---------- hashing ---------- */

static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const unsigned char *s = p;
    for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 1099511628211ull; }
    return h;
}
#define FNV0 14695981039346656037ull

static int32_t tok_lookup(const lmq_tokenizer *t, const char *s, size_t n) {
    uint32_t i = (uint32_t)fnv(FNV0, s, n) & t->tab_mask;
    while (t->tab[i]) {
        uint32_t id = t->tab[i] - 1;
        if (t->len[id] == n && memcmp(t->text[id], s, n) == 0) return (int32_t)id;
        i = (i + 1) & t->tab_mask;
    }
    return -1;
}

static int32_t merge_rank(const lmq_tokenizer *t, const char *l, size_t ln, const char *r, size_t rn) {
    uint64_t h = fnv(FNV0, l, ln);
    h = fnv(h, " ", 1);
    h = fnv(h, r, rn);
    uint32_t i = (uint32_t)h & t->mtab_mask;
    while (t->mtab[i]) {
        uint32_t m = t->mtab[i] - 1;
        const char *s = t->marena + t->m_off[m];
        if (t->m_llen[m] == ln && t->m_rlen[m] == rn && memcmp(s, l, ln) == 0 && memcmp(s + ln + 1, r, rn) == 0) return (int32_t)m;
        i = (i + 1) & t->mtab_mask;
    }
    return -1;
}

/* ---------- loading ---------- */

typedef struct { int fd; uint64_t pos; unsigned char buf[65536]; size_t have, at; } sreader;

static bool sr_get(sreader *r, void *dst, size_t n) {
    unsigned char *o = dst;
    while (n) {
        if (r->at == r->have) {
            ssize_t k = pread(r->fd, r->buf, sizeof r->buf, (off_t)r->pos);
            if (k <= 0) return false;
            r->have = (size_t)k; r->at = 0; r->pos += (uint64_t)k;
        }
        size_t c = r->have - r->at < n ? r->have - r->at : n;
        memcpy(o, r->buf + r->at, c);
        r->at += c; o += c; n -= c;
    }
    return true;
}

static uint32_t pow2_for(uint64_t n) { uint32_t p = 16; while (p < n * 2) p <<= 1; return p; }

void lmq_tokenizer_free(lmq_tokenizer *t) {
    if (!t) return;
    free(t->arena); free(t->text); free(t->len); free(t->type); free(t->tab);
    free(t->marena); free(t->m_off); free(t->m_llen); free(t->m_rlen); free(t->mtab); free(t->special);
    free(t);
}

uint32_t lmq_tokenizer_vocab_size(const lmq_tokenizer *t) { return t->n; }
size_t lmq_tokenizer_bytes(const lmq_tokenizer *t) { return t->bytes + sizeof *t; }
int lmq_tokenizer_type(const lmq_tokenizer *t, int32_t id) { return id < 0 || (uint32_t)id >= t->n ? 0 : t->type[id]; }

static const lmq_tokenizer *sort_ctx;
static int cmp_len(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    if (sort_ctx->len[x] != sort_ctx->len[y]) return sort_ctx->len[x] > sort_ctx->len[y] ? -1 : 1;
    return x < y ? -1 : x > y;
}

lmq_tokenizer *lmq_tokenizer_load(const lmq_gguf *g, int fd, char *msg, size_t msg_size) {
    char s[32];
    lmq_tokenizer *t = calloc(1, sizeof *t);
    sreader *rd = malloc(sizeof *rd);
    int64_t *types = NULL;
    if (!t || !rd) FAIL("out of memory");
    if (!lmq_gguf_get_string(g, fd, "tokenizer.ggml.model", s, sizeof s) || strcmp(s, "gpt2")) FAIL("tokenizer.ggml.model is not gpt2");
    if (!lmq_gguf_get_string(g, fd, "tokenizer.ggml.pre", s, sizeof s) || strcmp(s, "qwen4")) FAIL("tokenizer.ggml.pre is not qwen4");
    bool flag = false;
    if (lmq_gguf_get_bool(g, "tokenizer.ggml.add_bos_token", &flag) && flag) FAIL("add_bos_token is set; automatic BOS is unsupported");
    if (lmq_gguf_get_bool(g, "tokenizer.ggml.add_eos_token", &flag) && flag) FAIL("add_eos_token is set; automatic EOS is unsupported");
    if (lmq_gguf_get_bool(g, "tokenizer.ggml.clean_spaces", &flag) && flag) FAIL("clean_spaces is set; unsupported");

    const lmq_gguf_kv *tk = lmq_gguf_kv_find(g, "tokenizer.ggml.tokens");
    const lmq_gguf_kv *mk = lmq_gguf_kv_find(g, "tokenizer.ggml.merges");
    const lmq_gguf_kv *yk = lmq_gguf_kv_find(g, "tokenizer.ggml.token_type");
    if (!tk || tk->type != 9 || tk->elem_type != 8 || !tk->count || tk->count > (1u << 24)) FAIL("tokenizer.ggml.tokens missing");
    if (!mk || mk->type != 9 || mk->elem_type != 8 || mk->count > (1u << 26)) FAIL("tokenizer.ggml.merges missing");
    if (!yk || yk->count != tk->count) FAIL("token_type length differs from token count");
    t->n = (uint32_t)tk->count; t->n_merges = (uint32_t)mk->count;
    types = malloc(sizeof *types * t->n);
    size_t nt;
    if (!types || !lmq_gguf_get_int_array(g, fd, "tokenizer.ggml.token_type", types, t->n, &nt) || nt != t->n) FAIL("token_type unreadable");

    /* tokens */
    t->text = calloc(t->n, sizeof *t->text); t->len = calloc(t->n, 4); t->type = calloc(t->n, 1);
    if (!t->text || !t->len || !t->type) FAIL("out of memory");
    size_t cap = 1 << 22, used = 0;
    t->arena = malloc(cap);
    uint32_t *offs = malloc(sizeof *offs * t->n);
    if (!t->arena || !offs) { free(offs); FAIL("out of memory"); }
    memset(rd, 0, sizeof *rd); rd->fd = fd; rd->pos = tk->data_offset;
    for (uint32_t i = 0; i < t->n; i++) {
        uint64_t l;
        if (!sr_get(rd, &l, 8) || l > 4096) { free(offs); FAIL("token %u unreadable or too long", i); }
        if (used + l > cap) {
            while (used + l > cap) cap *= 2;
            char *na = realloc(t->arena, cap);
            if (!na) { free(offs); FAIL("out of memory"); }
            t->arena = na;
        }
        if (!sr_get(rd, t->arena + used, l)) { free(offs); FAIL("token %u truncated", i); }
        offs[i] = (uint32_t)used; t->len[i] = (uint32_t)l; used += l;
        if (types[i] < 1 || types[i] > 6) { free(offs); FAIL("token %u has invalid type %lld", i, (long long)types[i]); }
        t->type[i] = (uint8_t)types[i];
    }
    for (uint32_t i = 0; i < t->n; i++) t->text[i] = t->arena + offs[i];
    free(offs);
    t->tab_mask = pow2_for(t->n) - 1;
    t->tab = calloc((size_t)t->tab_mask + 1, 4);
    if (!t->tab) FAIL("out of memory");
    for (uint32_t i = 0; i < t->n; i++) {
        uint32_t h = (uint32_t)fnv(FNV0, t->text[i], t->len[i]) & t->tab_mask;
        while (t->tab[h]) {
            uint32_t o = t->tab[h] - 1;
            if (t->len[o] == t->len[i] && memcmp(t->text[o], t->text[i], t->len[i]) == 0) FAIL("duplicate token text at ids %u and %u", o, i);
            h = (h + 1) & t->tab_mask;
        }
        t->tab[h] = i + 1;
    }

    /* byte alphabet */
    int n = 0;
    for (int b = 0; b < 256; b++) t->byte_cp[b] = 0;
    for (int b = 0x21; b <= 0x7E; b++) t->byte_cp[b] = (uint16_t)b;
    for (int b = 0xA1; b <= 0xAC; b++) t->byte_cp[b] = (uint16_t)b;
    for (int b = 0xAE; b <= 0xFF; b++) t->byte_cp[b] = (uint16_t)b;
    for (int b = 0; b < 256; b++) if (!t->byte_cp[b]) t->byte_cp[b] = (uint16_t)(256 + n++);
    for (int i = 0; i < 512; i++) t->cp_byte[i] = -1;
    for (int b = 0; b < 256; b++) t->cp_byte[t->byte_cp[b]] = (int16_t)b;
    for (uint32_t i = 0; i < 128; i++) t->flags128[i] = flags_slow(i);

    /* NORMAL tokens must decode losslessly */
    for (uint32_t i = 0; i < t->n; i++) {
        if (t->type[i] != LMQ_TOK_NORMAL) continue;
        for (size_t p = 0; p < t->len[i];) {
            uint32_t cp; int k = utf8_next((const unsigned char *)t->text[i] + p, t->len[i] - p, &cp);
            if (!k || cp >= 512 || t->cp_byte[cp] < 0) FAIL("normal token %u holds a character outside the byte alphabet", i);
            p += (size_t)k;
        }
    }

    /* merges */
    t->m_off = malloc(4 * (size_t)t->n_merges + 4); t->m_llen = malloc(4 * (size_t)t->n_merges + 4); t->m_rlen = malloc(4 * (size_t)t->n_merges + 4);
    size_t mcap = 1 << 22, mused = 0;
    t->marena = malloc(mcap);
    if (!t->m_off || !t->m_llen || !t->m_rlen || !t->marena) FAIL("out of memory");
    memset(rd, 0, sizeof *rd); rd->fd = fd; rd->pos = mk->data_offset;
    char *line = malloc(8192);
    if (!line) FAIL("out of memory");
    for (uint32_t i = 0; i < t->n_merges; i++) {
        uint64_t l;
        if (!sr_get(rd, &l, 8) || l < 3 || l > 8000 || !sr_get(rd, line, l)) { free(line); FAIL("merge %u unreadable", i); }
        size_t sp = 0;
        for (size_t k = 1; k < l; k++) if (line[k] == ' ') { sp = k; break; } /* first space from index 1, as the reference */
        if (!sp || sp + 1 >= l) { free(line); FAIL("merge %u has no separator", i); }
        if (mused + l > mcap) {
            while (mused + l > mcap) mcap *= 2;
            char *na = realloc(t->marena, mcap);
            if (!na) { free(line); FAIL("out of memory"); }
            t->marena = na;
        }
        memcpy(t->marena + mused, line, l);
        t->m_off[i] = (uint32_t)mused; t->m_llen[i] = (uint32_t)sp; t->m_rlen[i] = (uint32_t)(l - sp - 1);
        mused += l;
    }
    free(line);
    t->mtab_mask = pow2_for(t->n_merges) - 1;
    t->mtab = calloc((size_t)t->mtab_mask + 1, 4);
    if (!t->mtab) FAIL("out of memory");
    for (uint32_t i = 0; i < t->n_merges; i++) {
        const char *ms = t->marena + t->m_off[i];
        uint64_t h = fnv(FNV0, ms, t->m_llen[i] + 1 + (uint64_t)t->m_rlen[i]);
        uint32_t k = (uint32_t)h & t->mtab_mask;
        bool dup = false;
        while (t->mtab[k]) {
            uint32_t o = t->mtab[k] - 1;
            if (t->m_llen[o] == t->m_llen[i] && t->m_rlen[o] == t->m_rlen[i] &&
                memcmp(t->marena + t->m_off[o], ms, t->m_llen[i] + 1 + t->m_rlen[i]) == 0) { dup = true; break; }
            k = (k + 1) & t->mtab_mask;
        }
        if (!dup) t->mtab[k] = i + 1; /* first occurrence keeps the lowest rank */
    }

    /* specials, longest text first */
    t->special = malloc(sizeof *t->special * (t->n ? t->n : 1));
    if (!t->special) FAIL("out of memory");
    for (uint32_t i = 0; i < t->n; i++)
        if (t->type[i] == LMQ_TOK_CONTROL || t->type[i] == LMQ_TOK_USER || t->type[i] == LMQ_TOK_UNKNOWN) t->special[t->n_special++] = (int32_t)i;
    sort_ctx = t;
    qsort(t->special, t->n_special, sizeof *t->special, cmp_len);

    t->bytes = cap + mcap + (size_t)(t->tab_mask + 1) * 4 + (size_t)(t->mtab_mask + 1) * 4 + (size_t)t->n * (sizeof(char *) + 5) +
               (size_t)t->n_merges * 12 + (size_t)t->n_special * 4;
    free(types); free(rd);
    return t;
fail:
    free(types); free(rd);
    lmq_tokenizer_free(t);
    return NULL;
}

/* ---------- pre-tokenizer: port of the reference Qwen3.5 splitter ---------- */

#define OOR 0xFFFFFFFFu

typedef struct { const uint32_t *cp; size_t n; const lmq_tokenizer *t; } cpv;
static inline uint32_t gc(const cpv *v, size_t p) { return p < v->n ? v->cp[p] : OOR; }
static inline uint16_t gf(const cpv *v, size_t p) { return p < v->n ? cpt_flags(v->t, v->cp[p]) : 0; }
static inline uint32_t lower_ascii(uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }

/* Appends word lengths (in code points) to lens; returns count. */
static size_t split_words(const cpv *v, size_t *lens) {
    size_t nw = 0, prev = 0, pos = 0;
#define ADD(end) do { size_t e_ = (end); if (e_ > prev) lens[nw++] = e_ - prev; prev = e_; } while (0)
    while (pos < v->n) {
        uint32_t cpt = gc(v, pos);
        uint16_t flags = gf(v, pos);
        if (cpt == '\'' && pos + 1 < v->n) {
            uint32_t nx = lower_ascii(gc(v, pos + 1));
            if (nx == 's' || nx == 't' || nx == 'm' || nx == 'd') { ADD(pos + 2); pos = prev; continue; }
            if (pos + 2 < v->n) {
                uint32_t n2 = lower_ascii(gc(v, pos + 2));
                if ((nx == 'r' && n2 == 'e') || (nx == 'v' && n2 == 'e') || (nx == 'l' && n2 == 'l')) { ADD(pos + 3); pos = prev; continue; }
            }
        }
        if (!(cpt == '\r' || cpt == '\n' || (flags & F_NUMBER))) {
            if ((flags & (F_LETTER | F_MARK)) || (gf(v, pos + 1) & (F_MARK | F_LETTER))) {
                pos++;
                while (gf(v, pos) & (F_LETTER | F_MARK)) pos++;
                ADD(pos); continue;
            }
        }
        if (flags & F_NUMBER) { pos++; ADD(pos); continue; }
        uint16_t f2 = cpt == ' ' ? gf(v, pos + 1) : flags;
        if (!(f2 & (F_WS | F_LETTER | F_MARK | F_NUMBER)) && flags) {
            pos += cpt == ' ';
            while (!(f2 & (F_WS | F_LETTER | F_MARK | F_NUMBER)) && f2) f2 = gf(v, ++pos);
            uint32_t c2 = gc(v, pos);
            while (c2 == '\r' || c2 == '\n') c2 = gc(v, ++pos);
            ADD(pos); continue;
        }
        size_t nws = 0, last_rn = 0;
        while (gf(v, pos + nws) & F_WS) {
            uint32_t c2 = gc(v, pos + nws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
            nws++;
        }
        if (last_rn > 0) { pos = last_rn; ADD(pos); continue; }
        if (nws > 1 && gc(v, pos + nws) != OOR) { pos += nws - 1; ADD(pos); continue; }
        if (nws > 0) { pos += nws; ADD(pos); continue; }
        pos++; ADD(pos);
    }
#undef ADD
    return nw;
}

/* ---------- BPE ---------- */

typedef struct { int32_t prev, next; uint32_t off, n; } sym;
typedef struct { int32_t rank; int32_t left, right; uint32_t size; } bigram;

typedef struct {
    sym *s; bigram *h; size_t hn;
    char *word;
} bpe_scratch;

static inline bool big_less(const bigram *a, const bigram *b) { return a->rank < b->rank || (a->rank == b->rank && a->left < b->left); }

static void heap_push(bpe_scratch *sc, bigram b) {
    size_t i = sc->hn++;
    sc->h[i] = b;
    while (i) {
        size_t p = (i - 1) / 2;
        if (!big_less(&sc->h[i], &sc->h[p])) break;
        bigram tmp = sc->h[i]; sc->h[i] = sc->h[p]; sc->h[p] = tmp; i = p;
    }
}
static bigram heap_pop(bpe_scratch *sc) {
    bigram top = sc->h[0];
    sc->h[0] = sc->h[--sc->hn];
    size_t i = 0;
    for (;;) {
        size_t l = 2 * i + 1, r = l + 1, m = i;
        if (l < sc->hn && big_less(&sc->h[l], &sc->h[m])) m = l;
        if (r < sc->hn && big_less(&sc->h[r], &sc->h[m])) m = r;
        if (m == i) break;
        bigram tmp = sc->h[i]; sc->h[i] = sc->h[m]; sc->h[m] = tmp; i = m;
    }
    return top;
}

static void add_bigram(const lmq_tokenizer *t, bpe_scratch *sc, int32_t l, int32_t r) {
    if (l < 0 || r < 0) return;
    int32_t rank = merge_rank(t, sc->word + sc->s[l].off, sc->s[l].n, sc->word + sc->s[r].off, sc->s[r].n);
    if (rank < 0) return;
    bigram b = { rank, l, r, sc->s[l].n + sc->s[r].n };
    heap_push(sc, b);
}

typedef struct { int32_t *out; size_t cap, n; bool overflow; } sink;
static void emit(sink *k, int32_t id) {
    if (k->n < k->cap) k->out[k->n] = id; else k->overflow = true;
    k->n++;
}

/* One mapped word (byte-alphabet UTF-8) to token ids. */
static void bpe_word(const lmq_tokenizer *t, bpe_scratch *sc, size_t wlen, sink *k) {
    int32_t whole = tok_lookup(t, sc->word, wlen);
    if (whole >= 0) { emit(k, whole); return; } /* ignore_merges */
    size_t ns = 0, off = 0;
    while (off < wlen) {
        unsigned hb = (unsigned char)sc->word[off] >> 4;
        static const unsigned char lk[16] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4 };
        size_t cl = lk[hb]; if (cl > wlen - off) cl = wlen - off;
        sc->s[ns] = (sym){ (int32_t)ns - 1, off + cl == wlen ? -1 : (int32_t)ns + 1, (uint32_t)off, (uint32_t)cl };
        off += cl; ns++;
    }
    sc->hn = 0;
    for (size_t i = 1; i < ns; i++) add_bigram(t, sc, (int32_t)i - 1, (int32_t)i);
    while (sc->hn) {
        bigram b = heap_pop(sc);
        sym *L = &sc->s[b.left], *R = &sc->s[b.right];
        if (!L->n || !R->n || L->n + R->n != b.size) continue;
        L->n += R->n; R->n = 0;
        L->next = R->next;
        if (R->next >= 0) sc->s[R->next].prev = b.left;
        add_bigram(t, sc, L->prev, b.left);
        add_bigram(t, sc, b.left, L->next);
    }
    for (size_t i = 0; i < ns; i++) {
        if (!sc->s[i].n) continue;
        const char *p = sc->word + sc->s[i].off;
        int32_t id = tok_lookup(t, p, sc->s[i].n);
        if (id >= 0) { emit(k, id); continue; }
        for (uint32_t j = 0; j < sc->s[i].n; j++) { /* per-byte fallback, as the reference */
            int32_t b = tok_lookup(t, p + j, 1);
            if (b >= 0) emit(k, b);
        }
    }
}

static int64_t encode_text(const lmq_tokenizer *t, const char *text, size_t len, sink *k) {
    if (!len) return 0;
    uint32_t *cps = malloc(sizeof *cps * len);
    uint32_t *cstart = malloc(sizeof *cstart * (len + 1));
    size_t *lens = malloc(sizeof *lens * len);
    bpe_scratch sc = { malloc(sizeof(sym) * (2 * len + 2)), malloc(sizeof(bigram) * (6 * len + 8)), 0, malloc(2 * len + 4) };
    int64_t rc = 0;
    if (!cps || !cstart || !lens || !sc.s || !sc.h || !sc.word) { rc = LMQ_TOK_ERR_NOMEM; goto done; }
    size_t n = 0;
    for (size_t p = 0; p < len;) {
        uint32_t cp; int l = utf8_next((const unsigned char *)text + p, len - p, &cp);
        if (!l) { rc = LMQ_TOK_ERR_UTF8; goto done; }
        cps[n] = cp; cstart[n] = (uint32_t)p; n++; p += (size_t)l;
    }
    cstart[n] = (uint32_t)len;
    cpv v = { cps, n, t };
    size_t nw = split_words(&v, lens), at = 0;
    for (size_t w = 0; w < nw; w++) {
        size_t b0 = cstart[at], b1 = cstart[at + lens[w]], wl = 0;
        for (size_t b = b0; b < b1; b++) wl += (size_t)utf8_put(t->byte_cp[(unsigned char)text[b]], sc.word + wl);
        bpe_word(t, &sc, wl, k);
        at += lens[w];
    }
done:
    free(cps); free(cstart); free(lens); free(sc.s); free(sc.h); free(sc.word);
    return rc;
}

typedef struct { size_t off, len; int32_t id; } frag; /* id < 0: raw text */
typedef struct { frag *v; size_t n, cap; } fvec;

static bool fpush(fvec *f, frag x) {
    if (f->n == f->cap) {
        size_t nc = f->cap ? f->cap * 2 : 16;
        frag *nv = realloc(f->v, nc * sizeof *nv);
        if (!nv) return false;
        f->v = nv; f->cap = nc;
    }
    f->v[f->n++] = x;
    return true;
}

static int64_t encode_all(const lmq_tokenizer *t, const char *text, size_t len, int mode, sink *k) {
    fvec cur = { NULL, 0, 0 }, nxt = { NULL, 0, 0 };
    int64_t rc = 0;
    if (!fpush(&cur, (frag){ 0, len, -1 })) return LMQ_TOK_ERR_NOMEM;
    for (uint32_t si = 0; si < t->n_special; si++) {
        int32_t id = t->special[si];
        if (mode == 0 || (mode == 1 && t->type[id] != LMQ_TOK_USER)) continue;
        const char *tx = t->text[id]; size_t tl = t->len[id];
        if (!tl) continue;
        bool any = false;
        for (size_t i = 0; i < cur.n && !any; i++)
            if (cur.v[i].id < 0 && cur.v[i].len >= tl && memmem(text + cur.v[i].off, cur.v[i].len, tx, tl)) any = true;
        if (!any) continue;
        nxt.n = 0;
        for (size_t i = 0; i < cur.n; i++) {
            if (cur.v[i].id >= 0) { if (!fpush(&nxt, cur.v[i])) { rc = LMQ_TOK_ERR_NOMEM; goto done; } continue; }
            size_t o = cur.v[i].off, l = cur.v[i].len;
            for (;;) {
                const char *m = l >= tl ? memmem(text + o, l, tx, tl) : NULL;
                if (!m) { if (l && !fpush(&nxt, (frag){ o, l, -1 })) { rc = LMQ_TOK_ERR_NOMEM; goto done; } break; }
                size_t at = (size_t)(m - text);
                if ((at > o && !fpush(&nxt, (frag){ o, at - o, -1 })) || !fpush(&nxt, (frag){ at, tl, id })) { rc = LMQ_TOK_ERR_NOMEM; goto done; }
                l -= (at - o) + tl; o = at + tl;
            }
        }
        fvec sw = cur; cur = nxt; nxt = sw;
    }
    for (size_t i = 0; i < cur.n && rc == 0; i++) {
        if (cur.v[i].id >= 0) emit(k, cur.v[i].id);
        else rc = encode_text(t, text + cur.v[i].off, cur.v[i].len, k);
    }
done:
    free(cur.v); free(nxt.v);
    return rc;
}

int64_t lmq_tokenizer_encode_count(const lmq_tokenizer *t, const char *text, size_t len, bool parse_special) {
    sink k = { NULL, 0, 0, false };
    int64_t rc = encode_all(t, text, len, parse_special ? 2 : 1, &k);
    return rc < 0 ? rc : (int64_t)k.n;
}

int64_t lmq_tokenizer_encode(const lmq_tokenizer *t, const char *text, size_t len, bool parse_special, int32_t *out, size_t cap) {
    sink k = { out, cap, 0, false };
    int64_t rc = encode_all(t, text, len, parse_special ? 2 : 1, &k);
    if (rc < 0) return rc;
    return k.overflow ? LMQ_TOK_ERR_SMALL : (int64_t)k.n;
}

int64_t lmq_tokenizer_encode_plain(const lmq_tokenizer *t, const char *text, size_t len, int32_t *out, size_t cap) {
    sink k = { out, cap, 0, false };
    int64_t rc = encode_all(t, text, len, 0, &k);
    if (rc < 0) return rc;
    return k.overflow ? LMQ_TOK_ERR_SMALL : (int64_t)k.n;
}

int32_t lmq_tokenizer_find(const lmq_tokenizer *t, const char *text, size_t len) { return tok_lookup(t, text, len); }

int64_t lmq_tokenizer_piece(const lmq_tokenizer *t, int32_t id, bool special, char *buf, size_t cap) {
    if (id < 0 || (uint32_t)id >= t->n) return LMQ_TOK_ERR_ID;
    int ty = t->type[id];
    if (!special && (ty == LMQ_TOK_UNKNOWN || ty == LMQ_TOK_CONTROL)) return 0;
    const char *s = t->text[id]; size_t l = t->len[id];
    if (ty == LMQ_TOK_UNKNOWN || ty == LMQ_TOK_CONTROL || ty == LMQ_TOK_USER) {
        if (l > cap) return LMQ_TOK_ERR_SMALL;
        memcpy(buf, s, l); return (int64_t)l;
    }
    if (ty == LMQ_TOK_NORMAL) {
        size_t o = 0;
        for (size_t p = 0; p < l;) {
            uint32_t cp; int k = utf8_next((const unsigned char *)s + p, l - p, &cp);
            if (!k) return LMQ_TOK_ERR_ID;
            if (o >= cap) return LMQ_TOK_ERR_SMALL;
            buf[o++] = (char)t->cp_byte[cp];
            p += (size_t)k;
        }
        return (int64_t)o;
    }
    return 0; /* byte/unused types: the loader of this vocabulary does not use them */
}
