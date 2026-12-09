/* Differential test of the C tokenizer against the llama.cpp reference library
 * (vocabulary-only load, no weights). Usage:
 *   test-tokenizer SHARD1.gguf [iterations] [bench_file]
 * Checks: every token's piece for both special modes, a fixed list of edge
 * cases, pseudo-random fuzz in both special modes, refusal of invalid UTF-8, and
 * throughput against the reference. Exit 0 only when all outputs are identical. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "gguf.h"
#include "llama.h"
#include "tokenizer.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { if (fails++ < 20) { printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static uint64_t rng = 0x243F6A8885A308D3ull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

static const struct llama_vocab *vocab;
static lmq_tokenizer *tok;

static int put(uint32_t cp, char *o) {
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = (char)(0xc0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3f)); return 2; }
    if (cp < 0x10000) { o[0] = (char)(0xe0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3f)); o[2] = (char)(0x80 | (cp & 0x3f)); return 3; }
    o[0] = (char)(0xf0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 0x3f)); o[2] = (char)(0x80 | ((cp >> 6) & 0x3f)); o[3] = (char)(0x80 | (cp & 0x3f)); return 4;
}

static size_t ref_encode(const char *s, size_t n, bool special, int32_t *out, size_t cap) {
    int r = llama_tokenize(vocab, s, (int32_t)n, out, (int32_t)cap, false, special);
    if (r < 0) { /* buffer too small: reference reports -needed */
        return (size_t)-r;
    }
    return (size_t)r;
}

static void compare(const char *s, size_t n, const char *label) {
    for (int sp = 0; sp < 2; sp++) {
        size_t cap = n * 2 + 64;
        int32_t *a = malloc(cap * 4), *b = malloc(cap * 4);
        size_t rn = ref_encode(s, n, sp, a, cap);
        int64_t on = lmq_tokenizer_encode(tok, s, n, sp, b, cap);
        int same = on >= 0 && (size_t)on == rn && memcmp(a, b, rn * 4) == 0;
        if (!same) {
            CHECK(0, "%s special=%d len=%zu ours=%lld ref=%zu", label, sp, n, (long long)on, rn);
            for (size_t i = 0; i < rn && i < 12; i++) printf("   ref[%zu]=%d ours=%d\n", i, a[i], on > (int64_t)i ? b[i] : -9);
        }
        if (on >= 0) { /* lossless: decoding the ids (special pieces included) returns the input bytes */
            char *back = malloc(n * 8 + 64); size_t bn = 0; int ok = 1;
            for (int64_t i = 0; i < on && ok; i++) {
                int64_t pn = lmq_tokenizer_piece(tok, b[i], true, back + bn, n * 8 + 64 - bn);
                if (pn < 0) ok = 0; else bn += (size_t)pn;
            }
            CHECK(ok && bn == n && memcmp(back, s, n) == 0, "%s special=%d round trip differs (len %zu, got %zu)", label, sp, n, bn);
            free(back);
        }
        int64_t cnt = lmq_tokenizer_encode_count(tok, s, n, sp);
        CHECK(cnt == on, "count %lld != encode %lld", (long long)cnt, (long long)on);
        free(a); free(b);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s shard1.gguf [iterations] [bench_file]\n", argv[0]); return 2; }
    setvbuf(stdout, NULL, _IOLBF, 0);
    int iters = argc > 2 ? atoi(argv[2]) : 20000;
    int fd = open(argv[1], O_RDONLY);
    const char *err = NULL;
    lmq_gguf *g = fd >= 0 ? lmq_gguf_open_fd(fd, &err) : NULL;
    if (!g) { printf("gguf open failed: %s\n", err ? err : "?"); return 2; }
    char msg[200];
    double t0 = now();
    tok = lmq_tokenizer_load(g, fd, msg, sizeof msg);
    if (!tok) { printf("tokenizer load failed: %s\n", msg); return 2; }
    printf("tokenizer loaded in %.0f ms, %u tokens, %.1f MB\n", (now() - t0) * 1e3, lmq_tokenizer_vocab_size(tok), (double)lmq_tokenizer_bytes(tok) / 1e6);

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { printf("reference vocab load failed\n"); return 2; }
    vocab = llama_model_get_vocab(model);
    CHECK((uint32_t)llama_vocab_n_tokens(vocab) == lmq_tokenizer_vocab_size(tok), "vocab size differs");

    /* 1. every token piece, both special modes */
    char a[1024], b[1024];
    long pieces = 0;
    for (int32_t id = 0; id < (int32_t)lmq_tokenizer_vocab_size(tok); id++) {
        for (int sp = 0; sp < 2; sp++) {
            int ra = llama_token_to_piece(vocab, id, a, sizeof a, 0, sp);
            int64_t rb = lmq_tokenizer_piece(tok, id, sp, b, sizeof b);
            if (ra < 0 || rb < 0) { CHECK(ra < 0 && rb < 0, "piece size error id %d", id); continue; }
            CHECK(ra == rb && memcmp(a, b, (size_t)ra) == 0, "piece differs id %d special %d", id, sp);
            pieces++;
        }
    }
    printf("pieces compared: %ld\n", pieces);

    /* special token list from the vocabulary, for fuzz material */
    char *specials[512]; size_t nsp = 0;
    for (int32_t id = 0; id < (int32_t)lmq_tokenizer_vocab_size(tok) && nsp < 512; id++) {
        int ty = lmq_tokenizer_type(tok, id);
        if (ty == LMQ_TOK_CONTROL || ty == LMQ_TOK_USER) {
            int64_t n = lmq_tokenizer_piece(tok, id, true, b, sizeof b);
            if (n > 0) { specials[nsp] = malloc((size_t)n + 1); memcpy(specials[nsp], b, (size_t)n); specials[nsp][n] = 0; nsp++; }
        }
    }
    printf("special/user tokens available as fuzz material: %zu\n", nsp);

    /* 2. fixed edge cases */
    const char *fixed[] = {
        "Hello, world!", " leading space", "trailing space ", "two  spaces", "   ", "\n", "\r\n", "\n\n\n", " \n ", "a\n\nb", "a \n b",
        "don't", "DON'T", "I'M", "it'll", "we've", "they're", "'s", "'", "''", "x's's", "ſ's", "İ's",
        "123456789", "3.14159", "1,000,000", "a1b2c3", "١٢٣", "²³", "Ⅷ", "½",
        "héllo", "e\xcc\x81", "e\xcc\x81\xcc\x82", "\xcc\x81", "a\xcc\x81 b", "日本語のテキスト", "한국어", "Привет мир", "مرحبا بالعالم", "שלום", "हिन्दी", "ไทย",
        "😀", "👨\xe2\x80\x8d👩\xe2\x80\x8d👧", "🇺🇸", "\xe2\x80\x8b", "\xc2\xa0", "\xe3\x80\x80", "\xe2\x80\xa8", "\xe2\x80\xa9", "\t\t", "\t x", "x\t",
        "!!!", "...", "a...", "...a", " ...", "$100", "(a)", "[b]", "{c}", "<tag>", "</tag>", "a_b", "a-b", "a/b", "a\\b", "a\"b",
        "<|im_start|>", "<|im_end|>", "<|im_start|>user\nhi<|im_end|>\n", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "x<|im_start|>y<|im_end|>z",
        "<|im_start", "im_start|>", "<<|im_start|>>", "<|im_start|><|im_start|>", "<|IM_START|>",
        "\0", "a\0b",
    };
    for (size_t i = 0; i < sizeof fixed / sizeof *fixed; i++) {
        size_t n = strlen(fixed[i]);
        if (i == sizeof fixed / sizeof *fixed - 2) n = 1; else if (i == sizeof fixed / sizeof *fixed - 1) n = 3;
        compare(fixed[i], n, "fixed");
    }
    compare("", 0, "empty");
    printf("fixed cases compared: %zu\n", sizeof fixed / sizeof *fixed + 1);

    /* 3. fuzz */
    static const char *words[] = { "the", "The", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "function", "return", "int", "main", "printf",
        "model", "token", "attention", "layer", "expert", "gate", "x", "y", "z", "0", "1", "42", "2024", "0x1F", "http://example.com/a?b=c", "foo.bar()", "snake_case", "CamelCase" };
    static const char *puncts[] = { ",", ".", "!", "?", ";", ":", "(", ")", "[", "]", "{", "}", "-", "--", "_", "/", "\\", "'", "\"", "`", "*", "#", "@", "&", "%", "=", "+", "~", "|", "<", ">", "$", "^" };
    static const char *wsp[] = { " ", "  ", "   ", "\n", "\r\n", "\n\n", "\t", " \n", "\n ", "\r", "\xc2\xa0", "\xe3\x80\x80", "\xe2\x80\xa8", " \t " };
    static const char *tails[] = { "'s", "'S", "'re", "'RE", "'ve", "'m", "'ll", "'LL", "'d", "'D", "'t", "'T", "'x" };
    static const uint32_t ranges[][2] = { {0xA0, 0x24F}, {0x300, 0x36F}, {0x370, 0x3FF}, {0x400, 0x4FF}, {0x590, 0x6FF}, {0x900, 0xDFF}, {0xE00, 0xE7F},
        {0x2000, 0x206F}, {0x2100, 0x23FF}, {0x2600, 0x27BF}, {0x3000, 0x30FF}, {0x3400, 0x4DBF}, {0x4E00, 0x9FFF}, {0xAC00, 0xD7A3}, {0xFE00, 0xFE0F},
        {0xFF00, 0xFFEF}, {0x1F300, 0x1FAFF}, {0x20000, 0x2A6DF}, {0xE0000, 0xE007F}, {0x10000, 0x1007F}, {0xD800, 0xDFFF}, {0x1, 0x1F}, {0x7F, 0x9F} };
    char *buf = malloc(1 << 16);
    for (int it = 0; it < iters; it++) {
        size_t n = 0, parts = 1 + rnd() % 24;
        for (size_t p = 0; p < parts && n < (1 << 16) - 64; p++) {
            uint32_t k = rnd() % 100;
            const char *piece = NULL;
            if (k < 25) piece = words[rnd() % (sizeof words / sizeof *words)];
            else if (k < 35) piece = puncts[rnd() % (sizeof puncts / sizeof *puncts)];
            else if (k < 50) piece = wsp[rnd() % (sizeof wsp / sizeof *wsp)];
            else if (k < 56) piece = tails[rnd() % (sizeof tails / sizeof *tails)];
            else if (k < 64 && nsp) piece = specials[rnd() % nsp];
            if (piece) { size_t l = strlen(piece); memcpy(buf + n, piece, l); n += l; continue; }
            uint32_t cnt = 1 + rnd() % 6;
            for (uint32_t c = 0; c < cnt; c++) {
                uint32_t cp;
                if (rnd() % 8 == 0) { do cp = rnd() % 0x110000; while (cp == 0); }
                else { size_t ri = rnd() % (sizeof ranges / sizeof *ranges); cp = ranges[ri][0] + rnd() % (ranges[ri][1] - ranges[ri][0] + 1); }
                n += (size_t)put(cp, buf + n);
            }
        }
        compare(buf, n, "fuzz");
        if (fails > 20) break;
    }
    printf("fuzz inputs compared: %d (x2 special modes)\n", iters);

    /* plain mode: special strings in the text are ordinary text, never a special id */
    {
        int bad = 0; long checked = 0;
        for (size_t i = 0; i < nsp; i++) {
            size_t l = strlen(specials[i]);
            char buf2[512]; size_t n2 = 0;
            memcpy(buf2, "x ", 2); n2 = 2; memcpy(buf2 + n2, specials[i], l); n2 += l; memcpy(buf2 + n2, " y", 2); n2 += 2;
            int32_t o[256];
            int64_t r = lmq_tokenizer_encode_plain(tok, buf2, n2, o, 256);
            CHECK(r > 0, "plain encode failed for special %zu", i);
            for (int64_t k = 0; k < r; k++) { int ty = lmq_tokenizer_type(tok, o[k]); if (ty == LMQ_TOK_CONTROL || ty == LMQ_TOK_USER) bad++; }
            /* round trip is still exact */
            char back[1024]; size_t bn = 0;
            for (int64_t k = 0; k < r; k++) { int64_t pn = lmq_tokenizer_piece(tok, o[k], true, back + bn, sizeof back - bn); if (pn > 0) bn += (size_t)pn; }
            CHECK(bn == n2 && memcmp(back, buf2, n2) == 0, "plain round trip differs for special %zu", i);
            checked++;
        }
        CHECK(bad == 0, "plain mode produced %d special/user token ids", bad);
        /* on text without any special string, plain and reference-mode encoding agree with the reference */
        for (int it = 0; it < 2000; it++) {
            size_t n3 = 0; size_t parts = 1 + rnd() % 12;
            for (size_t p = 0; p < parts && n3 < 4000; p++) { const char *w = words[rnd() % (sizeof words / sizeof *words)]; size_t l = strlen(w); memcpy(buf + n3, w, l); n3 += l; if (rnd() % 2) buf[n3++] = ' '; if (rnd() % 5 == 0) n3 += (size_t)put(0x4E00 + rnd() % 200, buf + n3); }
            int32_t *r1 = malloc(n3 * 4 + 64), *r2 = malloc(n3 * 4 + 64);
            int64_t a1 = lmq_tokenizer_encode_plain(tok, buf, n3, r1, n3 + 16);
            size_t a2 = ref_encode(buf, n3, 0, r2, n3 + 16);
            CHECK(a1 >= 0 && (size_t)a1 == a2 && memcmp(r1, r2, a2 * 4) == 0, "plain differs from reference on special-free text");
            free(r1); free(r2);
        }
        printf("plain mode: %ld special strings stay ordinary text; 2000 special-free inputs match the reference\n", checked);
    }

    /* 4. invalid UTF-8 is refused, never altered */
    static const char *bad[] = { "\xff", "a\x80z", "\xc0\x80", "\xe0\x80\x80", "\xf0\x80\x80\x80", "\xf4\x90\x80\x80", "abc\xe2\x82", "\xc3" };
    int32_t tmp[64];
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        int64_t r = lmq_tokenizer_encode(tok, bad[i], strlen(bad[i]), true, tmp, 64);
        CHECK(r == LMQ_TOK_ERR_UTF8, "invalid utf-8 case %zu returned %lld", i, (long long)r);
    }
    CHECK(lmq_tokenizer_encode(tok, "hello world", 11, false, tmp, 1) == LMQ_TOK_ERR_SMALL, "small buffer not reported");
    CHECK(lmq_tokenizer_piece(tok, -1, true, b, sizeof b) == LMQ_TOK_ERR_ID, "negative id accepted");
    CHECK(lmq_tokenizer_piece(tok, (int32_t)lmq_tokenizer_vocab_size(tok), true, b, sizeof b) == LMQ_TOK_ERR_ID, "id past end accepted");

    /* 5. throughput */
    if (argc > 3) {
        FILE *f = fopen(argv[3], "rb");
        if (f) {
            fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
            char *txt = malloc((size_t)sz); if (fread(txt, 1, (size_t)sz, f) != (size_t)sz) return 2; fclose(f);
            size_t cap = (size_t)sz + 16;
            int32_t *o1 = malloc(cap * 4), *o2 = malloc(cap * 4);
            double ta = now(); int64_t na = lmq_tokenizer_encode(tok, txt, (size_t)sz, false, o1, cap); ta = now() - ta;
            double tb = now(); int nb = llama_tokenize(vocab, txt, (int32_t)sz, o2, (int32_t)cap, false, false); tb = now() - tb;
            CHECK(na == nb && memcmp(o1, o2, (size_t)nb * 4) == 0, "benchmark text differs: %lld vs %d", (long long)na, nb);
            printf("throughput on %ld bytes (%lld tokens): ours %.1f ms, reference %.1f ms (%.2fx)\n", sz, (long long)na, ta * 1e3, tb * 1e3, tb / ta);
        }
    }
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
