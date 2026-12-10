#include "chat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"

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


/* template-owned text that may contain the <tool_call> and </tool_call> control tokens */
static void add_template_text(plan *p, const char *t) {
    while (*t) {
        const char *a = strstr(t, "<tool_call>"), *b = strstr(t, "</tool_call>");
        const char *nx = a && (!b || a < b) ? a : b;
        if (!nx) { add_text(p, t, strlen(t)); return; }
        add_text(p, t, (size_t)(nx - t));
        if (nx == a) { add_mark(p, "<tool_call>"); t = nx + 11; } else { add_mark(p, "</tool_call>"); t = nx + 12; }
    }
}

/* tojson of one tool as the template builds it */
static char *tool_json(const char *text, char *err, size_t en) {
    lmq_json *j = lmq_json_parse(text, strlen(text), err, en);
    if (!j) return NULL;
    if (lmq_json_get_type(j) != LMQ_JSON_OBJECT) { lmq_json_free(j); snprintf(err, en, "a tool must be a JSON object"); return NULL; }
    char *out = NULL;
    const lmq_json *type = lmq_json_get(j, "type"), *fn = lmq_json_get(j, "function");
    size_t tl; bool is_fn = type && lmq_json_get_type(type) == LMQ_JSON_STRING && !strcmp(lmq_json_string(type, &tl), "function");
    if (is_fn && fn) out = lmq_json_dump(j, NULL);
    else {
        char *inner = lmq_json_dump(fn ? fn : j, NULL);
        if (inner) { size_t n = strlen(inner) + 40; out = malloc(n); if (out) snprintf(out, n, "{\"type\": \"function\", \"function\": %s}", inner); free(inner); }
    }
    lmq_json_free(j);
    return out;
}

static int render_tool_calls(plan *p, const lmq_chat_tool_call *calls, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const char *name = calls[i].name ? calls[i].name : "";
        add_mark(p, "<tool_call>");
        add_text(p, "\n<function=", 11); add_text(p, name, strlen(name)); add_text(p, ">\n", 2);
        const char *args = calls[i].arguments;
        if (args && *args) {
            char err[160]; lmq_json *j = lmq_json_parse(args, strlen(args), err, sizeof err);
            if (!j) return LMQ_CHAT_ERR_TOOLS;
            if (lmq_json_get_type(j) == LMQ_JSON_NULL) { lmq_json_free(j); }
            else if (lmq_json_get_type(j) != LMQ_JSON_OBJECT) { lmq_json_free(j); return LMQ_CHAT_ERR_TOOLS; }
            else {
                for (size_t k = 0; k < lmq_json_size(j); k++) {
                    const char *key = lmq_json_key_at(j, k); const lmq_json *v = lmq_json_value_at(j, k);
                    add_text(p, "<parameter=", 11); add_text(p, key, strlen(key)); add_text(p, ">\n", 2);
                    if (lmq_json_get_type(v) == LMQ_JSON_STRING) { size_t vl; const char *vs = lmq_json_string(v, &vl); add_text(p, vs, vl); }
                    else { char *d = lmq_json_dump(v, NULL); if (!d) { lmq_json_free(j); return LMQ_TOK_ERR_NOMEM; } add_text(p, d, strlen(d)); free(d); }
                    add_text(p, "\n</parameter>\n", 14);
                }
                lmq_json_free(j);
            }
        }
        add_text(p, "</function>\n", 12);
        add_mark(p, "</tool_call>");
    }
    return 0;
}

/* The template sorts a run of tool results into call order when every result names a call of the
 * preceding assistant turn. Returns the message order in idx. */
static void reorder(const lmq_chat_msg *msgs, size_t n, size_t *idx) {
    size_t out = 0; const lmq_chat_tool_call *calls = NULL; size_t ncalls = 0;
    size_t pend[256]; long pos[256]; size_t np = 0; bool unresolved = false;
    for (size_t i = 0; i <= n; i++) {
        const char *role = i < n && msgs[i].role ? msgs[i].role : "";
        if (i == n || strcmp(role, "tool")) {
            if (!unresolved) for (size_t a = 1; a < np; a++) { size_t pi = pend[a]; long pp = pos[a]; size_t b = a; while (b > 0 && pos[b - 1] > pp) { pend[b] = pend[b - 1]; pos[b] = pos[b - 1]; b--; } pend[b] = pi; pos[b] = pp; } /* stable insertion sort */
            for (size_t a = 0; a < np; a++) idx[out++] = pend[a];
            np = 0; unresolved = false;
            if (i < n) { if (!strcmp(role, "assistant")) { calls = msgs[i].tool_calls; ncalls = msgs[i].n_tool_calls; } idx[out++] = i; }
        } else if (np < 256) {
            long m = -1;
            if (msgs[i].tool_call_id) for (size_t c = 0; c < ncalls && m < 0; c++) if (calls[c].id && !strcmp(calls[c].id, msgs[i].tool_call_id)) m = (long)c;
            if (m < 0) unresolved = true;
            pend[np] = i; pos[np] = m; np++;
        } else idx[out++] = i;   /* absurdly long run: keep input order */
    }
}

lmq_chat_opts lmq_chat_default_opts(void) { return (lmq_chat_opts){ -1, NULL, true, true, NULL, 0 }; }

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
    if (o->n_tools) {
        add_text(p, "\n\n", 2);
        add_template_text(p, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (size_t t = 0; t < o->n_tools; t++) {
            char err[160]; char *tj = tool_json(o->tools[t], err, sizeof err);
            if (!tj) return LMQ_CHAT_ERR_TOOLS;
            add_text(p, tj, strlen(tj)); free(tj); add_text(p, "\n", 1);
        }
        add_template_text(p, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    add_mark(p, "<|im_end|>");
    add_text(p, "\n", strlen("\n"));

    size_t *order = malloc((n + 1) * sizeof *order);
    if (!order) return LMQ_TOK_ERR_NOMEM;
    reorder(msgs, n, order);
    long last_user = -1;
    if (!o->preserve_thinking) for (size_t i = 0; i < n; i++) if (msgs[order[i]].role && !strcmp(msgs[order[i]].role, "user")) last_user = (long)i;
    for (size_t oi = 0; oi < n; oi++) {
        const size_t i = order[oi];
        const char *role = msgs[i].role ? msgs[i].role : "";
        const char *content = msgs[i].content ? msgs[i].content : "";
        if (!strcmp(role, "developer")) role = "system";
        if (!strcmp(role, "system") || !strcmp(role, "user")) {
            add_mark(p, "<|im_start|>");
            add_text(p, role, strlen(role)); add_text(p, "\n", strlen("\n"));
            for (size_t k = 0; k < msgs[i].n_images; k++) { if (msgs[i].image_labels && msgs[i].image_labels[k]) add_text(p, msgs[i].image_labels[k], strlen(msgs[i].image_labels[k])); add_mark(p, "<|vision_start|>"); add_mark(p, "<|image_pad|>"); add_mark(p, "<|vision_end|>"); }
            add_text(p, content, strlen(content));
            add_mark(p, "<|im_end|>");
            add_text(p, "\n", strlen("\n"));
        } else if (!strcmp(role, "assistant")) {
            const char *rs = "";
            if (o->preserve_thinking || (long)oi >= last_user) rs = msgs[i].reasoning ? msgs[i].reasoning : "";
            size_t ra, rb, ca, cb;
            trim_range(rs, strlen(rs), &ra, &rb); trim_range(content, strlen(content), &ca, &cb);
            add_mark(p, "<|im_start|>");
            add_text(p, "assistant\n", strlen("assistant\n"));
            add_mark(p, "<think>");
            add_text(p, rs + ra, rb - ra);
            add_mark(p, "</think>");
            add_text(p, content + ca, cb - ca);
            if (msgs[i].n_tool_calls) { int r = render_tool_calls(p, msgs[i].tool_calls, msgs[i].n_tool_calls); if (r) { free(order); return r; } }
            add_mark(p, "<|im_end|>");
            add_text(p, "\n", strlen("\n"));
        } else if (!strcmp(role, "tool")) {
            add_mark(p, "<|im_start|>");
            add_text(p, "tool\n", 5); add_text(p, content, strlen(content)); add_text(p, "\n", 1);
            add_mark(p, "<|im_end|>");
            add_text(p, "\n", 1);
        } else { free(order); return LMQ_CHAT_ERR_ROLE; }
    }
    free(order);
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

/* ---------------- reading tool calls out of a reply ---------------- */

const char *lmq_chat_schema_type(const char *const *tools, size_t nt, const char *fname, const char *key) {
    static char buf[32];
    for (size_t t = 0; t < nt; t++) {
        lmq_json *j = lmq_json_parse(tools[t], strlen(tools[t]), NULL, 0); if (!j) continue;
        const lmq_json *fn = lmq_json_get(j, "function"); if (!fn) fn = j;
        const lmq_json *nm = lmq_json_get(fn, "name"); size_t l;
        if (nm && lmq_json_get_type(nm) == LMQ_JSON_STRING && !strcmp(lmq_json_string(nm, &l), fname)) {
            const lmq_json *pr = lmq_json_get(lmq_json_get(fn, "parameters"), "properties"), *pp = pr ? lmq_json_get(pr, key) : NULL, *ty = pp ? lmq_json_get(pp, "type") : NULL;
            const char *r = NULL;
            if (ty && lmq_json_get_type(ty) == LMQ_JSON_STRING) { snprintf(buf, sizeof buf, "%s", lmq_json_string(ty, &l)); r = buf; }
            lmq_json_free(j); return r ? r : "?";
        }
        lmq_json_free(j);
    }
    return NULL;   /* unknown tool */
}

void lmq_chat_free_calls(lmq_parsed_call *calls, int n, char *content) {
    for (int i = 0; i < n; i++) { free(calls[i].name); free(calls[i].arguments); }
    free(calls); free(content);
}

int lmq_chat_parse_tool_calls(const char *text, size_t len, const char *const *tools, size_t nt, lmq_parsed_call **out, char **content, char *err, size_t en) {
    *out = NULL; *content = NULL;
#define PFAIL(...) do { if (err && en) snprintf(err, en, __VA_ARGS__); lmq_chat_free_calls(calls, n, NULL); free(*content); *content = NULL; *out = NULL; return -1; } while (0)
    lmq_parsed_call *calls = NULL; int n = 0;
    char *copy = malloc(len + 1); if (!copy) return -1; memcpy(copy, text, len); copy[len] = 0;
    char *first = strstr(copy, "<tool_call>");
    size_t clen = first ? (size_t)(first - copy) : len;
    *content = malloc(clen + 1); if (!*content) { free(copy); return -1; }
    memcpy(*content, copy, clen); (*content)[clen] = 0;
    const char *cur = first;
    while (cur) {
        const char *end = strstr(cur, "</tool_call>");
        if (!end) { free(copy); PFAIL("unclosed <tool_call>"); }
        const char *f = strstr(cur + 11, "<function=");
        if (!f || f > end) { free(copy); PFAIL("tool call without <function=NAME>"); }
        const char *ns = f + 10, *ne = strchr(ns, '>');
        if (!ne || ne > end) { free(copy); PFAIL("unterminated function name"); }
        char *name = strndup(ns, (size_t)(ne - ns));
        const char *fend = strstr(ne, "</function>");
        if (!fend || fend > end) { free(name); free(copy); PFAIL("tool call without </function>"); }
        lmq_json *args = lmq_json_new_object();
        const char *q = ne + 1;
        for (;;) {
            const char *ps = strstr(q, "<parameter="); if (!ps || ps >= fend) break;
            const char *ks = ps + 11, *ke = strchr(ks, '>'); if (!ke || ke >= fend) { free(name); lmq_json_free(args); free(copy); PFAIL("unterminated parameter name"); }
            const char *pe = strstr(ke, "</parameter>"); if (!pe || pe > fend) { free(name); lmq_json_free(args); free(copy); PFAIL("parameter without </parameter>"); }
            char *key = strndup(ks, (size_t)(ke - ks));
            const char *vs = ke + 1, *ve = pe;
            if (vs < ve && *vs == '\n') vs++;
            if (ve > vs && ve[-1] == '\n') ve--;
            const char *ty = lmq_chat_schema_type(tools, nt, name, key);
            lmq_json *val = NULL; char je[100];
            if (ty && !strcmp(ty, "string")) val = lmq_json_new_string(vs, (size_t)(ve - vs));
            else { val = lmq_json_parse(vs, (size_t)(ve - vs), je, sizeof je);
                   if (!val && ty && strcmp(ty, "?")) { free(key); free(name); lmq_json_free(args); free(copy); PFAIL("parameter %s is not valid %s JSON", ps + 11, ty); }
                   if (!val) val = lmq_json_new_string(vs, (size_t)(ve - vs)); }
            if (!val || !lmq_json_object_set(args, key, val)) { lmq_json_free(val); free(key); free(name); lmq_json_free(args); free(copy); PFAIL("out of memory"); }
            free(key); q = pe + 12;
        }
        lmq_parsed_call *nc = realloc(calls, (size_t)(n + 1) * sizeof *nc); if (!nc) { free(name); lmq_json_free(args); free(copy); PFAIL("out of memory"); }
        calls = nc; calls[n].name = name; calls[n].arguments = lmq_json_dump(args, NULL); lmq_json_free(args); n++;
        cur = strstr(end + 12, "<tool_call>");
    }
    free(copy); *out = calls; return n;
#undef PFAIL
}
