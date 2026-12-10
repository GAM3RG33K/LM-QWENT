/* Incremental tool-call reader (see toolstream.h). */
#include "toolstream.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat.h"
#include "json.h"

enum { ST_OUT, ST_FUNC, ST_PARAMS, ST_VALUE, ST_AFTER };

struct lmq_toolstream {
    const char *const *tools; size_t nt;
    lmq_ts_events ev; void *ctx;
    int state, ncalls, nparams;
    size_t pos;                 /* consumed up to here */
    char name[256], key[256];
    char vtype[32];             /* type of the current parameter */
    bool vstring;               /* the current value is streamed */
    size_t vstart, vemit;       /* value text start, and how much of it is already written */
};

lmq_toolstream *lmq_ts_new(const char *const *tools, size_t n_tools, const lmq_ts_events *ev, void *ctx) {
    lmq_toolstream *t = calloc(1, sizeof *t); if (!t) return NULL;
    t->tools = tools; t->nt = n_tools; t->ev = *ev; t->ctx = ctx; t->state = ST_OUT; t->ncalls = 0;
    return t;
}
void lmq_ts_free(lmq_toolstream *t) { free(t); }
int lmq_ts_calls(const lmq_toolstream *t) { return t ? t->ncalls : 0; }

static void put(lmq_toolstream *t, const char *s, size_t n) { if (n) t->ev.arguments(t->ctx, t->ncalls - 1, s, n); }
static void puts_(lmq_toolstream *t, const char *s) { put(t, s, strlen(s)); }

/* JSON-escapes b[0..n) into the call's arguments (no surrounding quotes) */
static void put_escaped(lmq_toolstream *t, const char *b, size_t n) {
    char out[512]; size_t o = 0;
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)b[i];
        if (o + 8 > sizeof out) { put(t, out, o); o = 0; }
        switch (c) {
            case '"': out[o++] = '\\'; out[o++] = '"'; break;
            case '\\': out[o++] = '\\'; out[o++] = '\\'; break;
            case '\n': out[o++] = '\\'; out[o++] = 'n'; break;
            case '\r': out[o++] = '\\'; out[o++] = 'r'; break;
            case '\t': out[o++] = '\\'; out[o++] = 't'; break;
            default:
                if (c < 0x20) o += (size_t)snprintf(out + o, 8, "\\u%04x", c);
                else out[o++] = (char)c;
        }
    }
    put(t, out, o);
}

static size_t partial_tag_len(const char *b, size_t from, size_t len, const char *tag) {
    const size_t tl = strlen(tag); size_t k = tl - 1 < len - from ? tl - 1 : len - from;
    for (; k > 0; k--) if (!memcmp(b + len - k, tag, k)) return k;
    return 0;
}
static size_t utf8_safe(const char *b, size_t from, size_t e) {
    for (size_t k = 1; k <= 3 && k <= e - from; k++) {
        const unsigned char c = (unsigned char)b[e - k];
        if ((c & 0xc0) == 0x80) continue;
        const size_t need = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
        if (need > k) return e - k;
        break;
    }
    return e;
}
static const char *find(const char *b, size_t from, size_t len, const char *tag) { return from < len ? memmem(b + from, len - from, tag, strlen(tag)) : NULL; }

static void end_call(lmq_toolstream *t) {
    if (t->nparams == 0) puts_(t, "{");
    puts_(t, "}");
    t->ev.call_end(t->ctx, t->ncalls - 1);
}

/* writes the opening of the parameter in the arguments object */
static void open_param(lmq_toolstream *t) {
    puts_(t, t->nparams == 0 ? "{\"" : ",\""); put_escaped(t, t->key, strlen(t->key)); puts_(t, "\":");
}

void lmq_ts_feed(lmq_toolstream *t, const char *b, size_t len, bool final) {
    for (;;) {
        switch (t->state) {
        case ST_OUT: case ST_AFTER: {
            const char *e = find(b, t->pos, len, "<tool_call>");
            if (!e) { return; }
            t->pos = (size_t)(e - b) + 11; t->state = ST_FUNC; continue;
        }
        case ST_FUNC: {
            const char *f = find(b, t->pos, len, "<function="); if (!f) return;
            const size_t ns = (size_t)(f - b) + 10; const char *ne = find(b, ns, len, ">"); if (!ne) return;
            size_t nl = (size_t)(ne - b) - ns; if (nl >= sizeof t->name) nl = sizeof t->name - 1;
            memcpy(t->name, b + ns, nl); t->name[nl] = 0;
            t->pos = (size_t)(ne - b) + 1; t->ncalls++; t->nparams = 0; t->state = ST_PARAMS;
            t->ev.call_start(t->ctx, t->ncalls - 1, t->name); continue;
        }
        case ST_PARAMS: {
            const char *pp = find(b, t->pos, len, "<parameter="), *fp = find(b, t->pos, len, "</function>");
            if (fp && (!pp || fp < pp)) { end_call(t); t->pos = (size_t)(fp - b) + 11; t->state = ST_AFTER; continue; }
            if (!pp) { if (final) { end_call(t); t->state = ST_AFTER; } return; }
            const size_t ks = (size_t)(pp - b) + 11; const char *ke = find(b, ks, len, ">"); if (!ke) { if (final) { end_call(t); t->state = ST_AFTER; } return; }
            size_t kl = (size_t)(ke - b) - ks; if (kl >= sizeof t->key) kl = sizeof t->key - 1;
            memcpy(t->key, b + ks, kl); t->key[kl] = 0;
            size_t vs = (size_t)(ke - b) + 1;
            if (vs >= len && !final) return;                      /* is a leading newline coming? */
            if (vs < len && b[vs] == '\n') vs++;
            const char *ty = lmq_chat_schema_type(t->tools, t->nt, t->name, t->key);
            snprintf(t->vtype, sizeof t->vtype, "%s", ty ? ty : "");
            t->vstring = ty && !strcmp(ty, "string");
            t->vstart = t->vemit = vs; t->pos = vs; t->state = ST_VALUE;
            if (t->vstring) { open_param(t); puts_(t, "\""); }
            continue;
        }
        case ST_VALUE: {
            const char *pe = find(b, t->vstart, len, "</parameter>");
            if (pe) {
                size_t ve = (size_t)(pe - b);
                if (ve > t->vstart && b[ve - 1] == '\n') ve--;
                if (t->vstring) { if (ve > t->vemit) put_escaped(t, b + t->vemit, ve - t->vemit); puts_(t, "\""); }
                else {
                    open_param(t);
                    char je[100]; lmq_json *v = lmq_json_parse(b + t->vstart, ve - t->vstart, je, sizeof je);
                    if (!v) v = lmq_json_new_string(b + t->vstart, ve - t->vstart);
                    char *d = v ? lmq_json_dump_compact(v, NULL) : NULL; if (v) lmq_json_free(v);
                    if (d) { puts_(t, d); free(d); } else puts_(t, "null");
                }
                t->nparams++; t->pos = (size_t)(pe - b) + 12; t->state = ST_PARAMS; continue;
            }
            if (t->vstring) {
                size_t e = len - partial_tag_len(b, t->vstart, len, "</parameter>");
                if (e > t->vemit && b[e - 1] == '\n') e--;               /* the newline before the closing tag is not part of the value */
                if (e > t->vemit) e = utf8_safe(b, t->vemit, e);
                if (final) e = len;
                if (e > t->vemit) { put_escaped(t, b + t->vemit, e - t->vemit); t->vemit = e; }
            }
            if (final) { if (t->vstring) puts_(t, "\""); else { open_param(t); puts_(t, "null"); } t->nparams++; end_call(t); t->state = ST_AFTER; }
            return;
        }
        }
    }
}
