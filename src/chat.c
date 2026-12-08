#include "chat.h"

#include <stdlib.h>
#include <string.h>

typedef struct { char *s; size_t n, cap; bool oom; } buf;
static void put(buf *b, const char *p, size_t n) {
    if (b->oom) return;
    if (b->n + n + 1 > b->cap) {
        size_t nc = b->cap ? b->cap : 256;
        while (b->n + n + 1 > nc) nc *= 2;
        char *x = realloc(b->s, nc);
        if (!x) { b->oom = true; return; }
        b->s = x; b->cap = nc;
    }
    memcpy(b->s + b->n, p, n); b->n += n; b->s[b->n] = 0;
}

/* Python str.strip(): White_Space plus the four ASCII separators U+001C-U+001F. */
static size_t space_len_at(const unsigned char *s, size_t i, size_t n, bool backwards) {
    (void)backwards;
    unsigned char c = s[i];
    if ((c >= 9 && c <= 13) || c == 32 || (c >= 0x1c && c <= 0x1f)) return 1;
    if (c == 0xc2 && i + 1 < n && (s[i + 1] == 0x85 || s[i + 1] == 0xa0)) return 2;
    if (c == 0xe1 && i + 2 < n && s[i + 1] == 0x9a && s[i + 2] == 0x80) return 3;                 /* U+1680 */
    if (c == 0xe2 && i + 2 < n && s[i + 1] == 0x80 && ((s[i + 2] >= 0x80 && s[i + 2] <= 0x8a) || s[i + 2] == 0xa8 || s[i + 2] == 0xa9 || s[i + 2] == 0xaf)) return 3; /* 2000-200A 2028 2029 202F */
    if (c == 0xe2 && i + 2 < n && s[i + 1] == 0x81 && s[i + 2] == 0x9f) return 3;                 /* U+205F */
    if (c == 0xe3 && i + 2 < n && s[i + 1] == 0x80 && s[i + 2] == 0x80) return 3;                 /* U+3000 */
    return 0;
}

/* Trims in place semantics: returns the [start, end) byte range after strip. */
static void trim_range(const char *s, size_t n, size_t *a, size_t *b) {
    size_t i = 0, j = n;
    const unsigned char *u = (const unsigned char *)s;
    for (;;) { size_t l = i < j ? space_len_at(u, i, j, false) : 0; if (!l) break; i += l; }
    for (;;) {
        size_t k = 0; /* try each trailing whitespace encoding that ends exactly at j */
        for (size_t w = 1; w <= 3 && w <= j - i && !k; w++) if (space_len_at(u, j - w, j, true) == w) k = w;
        if (!k) break;
        j -= k;
    }
    *a = i; *b = j;
}

typedef enum { P_TEXT, P_MARK } kind;
typedef struct { kind k; size_t off, len; } part;
typedef struct { part *v; size_t n, cap; buf text; bool oom; } plan;

static void add_text(plan *p, const char *s, size_t n) {
    if (!n) return;
    if (p->n && p->v[p->n - 1].k == P_TEXT) { put(&p->text, s, n); p->v[p->n - 1].len += n; return; }
    if (p->n == p->cap) { size_t nc = p->cap ? p->cap * 2 : 32; part *x = realloc(p->v, nc * sizeof *x); if (!x) { p->oom = true; return; } p->v = x; p->cap = nc; }
    p->v[p->n++] = (part){ P_TEXT, p->text.n, n };
    put(&p->text, s, n);
}
static void add_mark(plan *p, const char *s) {
    if (p->n == p->cap) { size_t nc = p->cap ? p->cap * 2 : 32; part *x = realloc(p->v, nc * sizeof *x); if (!x) { p->oom = true; return; } p->v = x; p->cap = nc; }
    p->v[p->n++] = (part){ P_MARK, p->text.n, strlen(s) };
    put(&p->text, s, strlen(s));
}

lmq_chat_opts lmq_chat_default_opts(void) { return (lmq_chat_opts){ -1, NULL, true, true }; }

static int build_plan(const lmq_chat_msg *msgs, size_t n, const lmq_chat_opts *o, plan *p) {
    const char *effort;
    const char *re = o->reasoning_effort;
    if (re && strcmp(re, "xhigh") && strcmp(re, "high") && strcmp(re, "low") && strcmp(re, "off")) return LMQ_CHAT_ERR_THINKING;
    if (o->enable_thinking < 0) effort = re ? re : "high";
    else if (o->enable_thinking) { if (re && !strcmp(re, "off")) return LMQ_CHAT_ERR_THINKING; effort = re ? re : "high"; }
    else { if (re && strcmp(re, "off")) return LMQ_CHAT_ERR_THINKING; effort = "off"; }

    add_mark(p, "<|im_start|>");
    add_text(p, "system\nReasoning effort is set to ", strlen("system\nReasoning effort is set to "));
    add_text(p, effort, strlen(effort));
    add_text(p, ".", strlen("."));
    add_mark(p, "<|im_end|>");
    add_text(p, "\n", strlen("\n"));

    long last_user = -1;
    if (!o->preserve_thinking) for (size_t i = 0; i < n; i++) if (msgs[i].role && !strcmp(msgs[i].role, "user")) last_user = (long)i;
    for (size_t i = 0; i < n; i++) {
        const char *role = msgs[i].role ? msgs[i].role : "";
        const char *content = msgs[i].content ? msgs[i].content : "";
        if (!strcmp(role, "developer")) role = "system";
        if (!strcmp(role, "system") || !strcmp(role, "user")) {
            add_mark(p, "<|im_start|>");
            add_text(p, role, strlen(role)); add_text(p, "\n", strlen("\n")); add_text(p, content, strlen(content));
            add_mark(p, "<|im_end|>");
            add_text(p, "\n", strlen("\n"));
        } else if (!strcmp(role, "assistant")) {
            const char *rs = "";
            if (o->preserve_thinking || (long)i >= last_user) rs = msgs[i].reasoning ? msgs[i].reasoning : "";
            size_t ra, rb, ca, cb;
            trim_range(rs, strlen(rs), &ra, &rb); trim_range(content, strlen(content), &ca, &cb);
            add_mark(p, "<|im_start|>");
            add_text(p, "assistant\n", strlen("assistant\n"));
            add_mark(p, "<think>");
            add_text(p, rs + ra, rb - ra);
            add_mark(p, "</think>");
            add_text(p, content + ca, cb - ca);
            add_mark(p, "<|im_end|>");
            add_text(p, "\n", strlen("\n"));
        } else if (!strcmp(role, "tool")) return LMQ_CHAT_ERR_UNSUPPORTED;
        else return LMQ_CHAT_ERR_ROLE;
    }
    if (o->add_generation_prompt) {
        add_mark(p, "<|im_start|>");
        add_text(p, "assistant\n", strlen("assistant\n"));
        add_mark(p, "<think>");
        if (!strcmp(effort, "off")) add_mark(p, "</think>");
    }
    return p->oom || p->text.oom ? LMQ_TOK_ERR_NOMEM : 0;
}

int64_t lmq_chat_render_text(const lmq_chat_msg *msgs, size_t n, const lmq_chat_opts *opts, char *out, size_t cap) {
    plan p; memset(&p, 0, sizeof p);
    int r = build_plan(msgs, n, opts, &p);
    int64_t res = r;
    if (r == 0) {
        res = (int64_t)p.text.n;
        if (cap) { size_t c = p.text.n < cap - 1 ? p.text.n : cap - 1; memcpy(out, p.text.s ? p.text.s : "", c); out[c] = 0; }
    }
    free(p.v); free(p.text.s);
    return res;
}

int64_t lmq_chat_render(const lmq_tokenizer *tok, const lmq_chat_msg *msgs, size_t n, const lmq_chat_opts *opts, int32_t *out, size_t cap) {
    plan p; memset(&p, 0, sizeof p);
    int64_t rc = build_plan(msgs, n, opts, &p);
    size_t cnt = 0; bool small = false;
    for (size_t i = 0; i < p.n && rc == 0; i++) {
        const part *q = &p.v[i];
        if (q->k == P_MARK) {
            /* template-owned markers must be dedicated control/user tokens in this vocabulary */
            int32_t id = lmq_tokenizer_find(tok, p.text.s + q->off, q->len);
            int ty = id >= 0 ? lmq_tokenizer_type(tok, id) : 0;
            if (id < 0 || (ty != LMQ_TOK_CONTROL && ty != LMQ_TOK_USER)) { rc = LMQ_CHAT_ERR_VOCAB; break; }
            if (cnt < cap) out[cnt] = id; else small = true;
            cnt++;
            continue;
        }
        int32_t *tmp = malloc((q->len + 16) * sizeof *tmp);
        if (!tmp) { rc = LMQ_TOK_ERR_NOMEM; break; }
        int64_t k = lmq_tokenizer_encode_plain(tok, p.text.s + q->off, q->len, tmp, q->len + 16);
        if (k < 0) rc = k;
        else {
            for (int64_t j = 0; j < k; j++) { if (cnt + (size_t)j < cap) out[cnt + (size_t)j] = tmp[j]; else small = true; }
            cnt += (size_t)k;
        }
        free(tmp);
    }
    free(p.v); free(p.text.s);
    if (rc != 0) return rc;
    return small ? LMQ_TOK_ERR_SMALL : (int64_t)cnt;
}
