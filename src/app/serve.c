/* lmq serve: OpenAI-compatible chat completions over HTTP (see serve.h). */
#include "serve.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "agent.h"
#include "chat.h"
#include "json.h"
#include "snapshots.h"
#include "toolstream.h"
#include "warmup.h"

#define MAX_BODY (64u << 20)
#define MAX_STOPS 8
#define CHECKPOINT_MIN_TOKENS 512
#define GRID_TOKENS 4096                  /* a session snapshot is kept every this many prompt tokens (*.lmqgrid), so a long prompt or a resumed chat restarts from the nearest one */
#define GRID_MIN_FREE (4ull << 30)       /* no grid snapshots when the disk has less free space than this */

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

/* ---- server state ---- */
typedef struct {
    lmq_model *m; const lmq_tokenizer *tok; const lmq_serve_config *cfg;
    uint32_t window, full, vocab;
    int32_t stop_id, eos_id;
    lmq_session *s;                 /* the live session */
    int32_t *fed; size_t nfed;      /* tokens the live session has processed */
    size_t gen_a;                   /* fed[gen_a..nfed) is the last reply, as the model emitted it */
    int32_t *ids;                   /* scratch: the rendered prompt */
    int32_t *ck_ids; size_t ck_n;   /* tokens covered by the checkpoint file */
    char ck_path[1500];
    float *logits, *scratch; uint32_t *idx;
    char sdir[1100]; bool have_sdir;
    unsigned long n_requests;
    bool panel; char who[170];       /* live prompt screen on a terminal; who sent the request being read */
    bool warm; char warm_tag[130];   /* LMQ_WARM=1 (lmq warm): replies are cut to one token; LMQ_TAG names the tool whose prompt is being warmed */
    char progress_path[1100]; unsigned long snap_events; char snap_action[12]; size_t snap_tokens; double pf_t0; size_t pf_from; char model_dir[1100];   /* system-prompt snapshots saved or restored, for lmq warm */
    bool loopback;                  /* bound to this machine only: refuse requests whose Host header is not a loopback name (DNS rebinding) */
    const char *model_name;
} server;

/* ---- HTTP plumbing ---- */
typedef struct {
    char method[16], path[300], auth[600], host[200], ua[200];
    char *body; size_t body_len;
} request;

static bool send_all(int fd, const char *p, size_t n) {
    while (n) { ssize_t w = send(fd, p, n, 0); if (w < 0) { if (errno == EINTR) continue; return false; } p += w; n -= (size_t)w; }
    return true;
}

static const char *status_text(int s) {
    switch (s) { case 200: return "OK"; case 204: return "No Content"; case 400: return "Bad Request"; case 401: return "Unauthorized"; case 403: return "Forbidden"; case 404: return "Not Found";
                 case 405: return "Method Not Allowed"; case 411: return "Length Required"; case 413: return "Payload Too Large"; case 500: return "Internal Server Error"; default: return "Error"; }
}

/* No CORS headers on purpose: command-line agents do not need them, and without them a web page in the browser cannot read answers from this server. */
static const char *CORS = "";

static void send_response(int fd, int status, const char *ctype, const char *body, size_t n) {
    char head[512];
    int k = snprintf(head, sizeof head, "HTTP/1.1 %d %s\r\n%sContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", status, status_text(status), CORS, ctype, n);
    if (send_all(fd, head, (size_t)k) && n) send_all(fd, body, n);
}

static int cur_api = 0;      /* 0 OpenAI format, 1 Anthropic Messages format (errors and bodies differ) */

static void send_error(int fd, int status, const char *type, const char *code, const char *message) {
    if (cur_api == 1) {
        lmq_json *e = lmq_json_new_object(), *o = lmq_json_new_object();
        lmq_json_object_set(e, "type", lmq_json_new_string("error", 5));
        lmq_json_object_set(o, "type", lmq_json_new_string(type, strlen(type)));
        lmq_json_object_set(o, "message", lmq_json_new_string(message, strlen(message)));
        lmq_json_object_set(e, "error", o);
        size_t n; char *s = lmq_json_dump_compact(e, &n);
        if (s) send_response(fd, status, "application/json", s, n);
        free(s); lmq_json_free(e); return;
    }
    lmq_json *e = lmq_json_new_object(), *o = lmq_json_new_object();
    lmq_json_object_set(o, "message", lmq_json_new_string(message, strlen(message)));
    lmq_json_object_set(o, "type", lmq_json_new_string(type, strlen(type)));
    lmq_json_object_set(o, "code", code ? lmq_json_new_string(code, strlen(code)) : lmq_json_new_null());
    lmq_json_object_set(e, "error", o);
    size_t n; char *s = lmq_json_dump_compact(e, &n);
    if (s) send_response(fd, status, "application/json", s, n);
    free(s); lmq_json_free(e);
}

static void send_json_obj(int fd, int status, lmq_json *o) {
    size_t n; char *s = lmq_json_dump_compact(o, &n);
    if (s) send_response(fd, status, "application/json", s, n); else send_error(fd, 500, "server_error", NULL, "out of memory");
    free(s); lmq_json_free(o);
}

/* Reads one HTTP/1.1 request (headers and a Content-Length body). Returns 0 ok, otherwise the HTTP status to answer with (0 after a dead connection is -1). */
static int read_request(int fd, request *rq) {
    memset(rq, 0, sizeof *rq);
    size_t cap = 1 << 16, len = 0, hend = 0, clen = 0; char *buf = malloc(cap + 1); bool sent100 = false;
    if (!buf) return 500;
    for (;;) {
        if (len == cap) { if (cap >= MAX_BODY + (1 << 16)) { free(buf); return 413; } cap *= 2; char *nb = realloc(buf, cap + 1); if (!nb) { free(buf); return 500; } buf = nb; }
        ssize_t r = recv(fd, buf + len, cap - len, 0);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { free(buf); return -1; }
        len += (size_t)r; buf[len] = 0;
        if (!hend) {
            char *p = strstr(buf, "\r\n\r\n");
            if (!p) { if (len > 65536) { free(buf); return 400; } continue; }
            hend = (size_t)(p - buf) + 4;
            char *line = buf; char *eol = strstr(line, "\r\n");
            if (!eol || sscanf(line, "%15s %299s", rq->method, rq->path) != 2) { free(buf); return 400; }
            bool chunked = false, expect = false;
            for (line = eol + 2; line < buf + hend - 2; line = eol + 2) {
                eol = strstr(line, "\r\n"); if (!eol) break;
                if (!strncasecmp(line, "content-length:", 15)) { clen = (size_t)strtoull(line + 15, NULL, 10); }
                else if (!strncasecmp(line, "authorization:", 14)) { const char *v = line + 14; while (*v == ' ') v++; size_t vl = (size_t)(eol - v); if (vl >= sizeof rq->auth) vl = sizeof rq->auth - 1; memcpy(rq->auth, v, vl); rq->auth[vl] = 0; }
                else if (!strncasecmp(line, "host:", 5)) { const char *v = line + 5; while (*v == ' ') v++; size_t vl = (size_t)(eol - v); if (vl >= sizeof rq->host) vl = sizeof rq->host - 1; memcpy(rq->host, v, vl); rq->host[vl] = 0; }
                else if (!strncasecmp(line, "user-agent:", 11)) { const char *v = line + 11; while (*v == ' ') v++; size_t vl = (size_t)(eol - v); if (vl >= sizeof rq->ua) vl = sizeof rq->ua - 1; memcpy(rq->ua, v, vl); rq->ua[vl] = 0; }
                else if (!strncasecmp(line, "x-api-key:", 10)) { const char *v = line + 10; while (*v == ' ') v++; size_t vl = (size_t)(eol - v); if (vl > sizeof rq->auth - 8) vl = sizeof rq->auth - 8; memcpy(rq->auth, "Bearer ", 7); memcpy(rq->auth + 7, v, vl); rq->auth[7 + vl] = 0; }
                else if (!strncasecmp(line, "transfer-encoding:", 18) && strcasestr(line, "chunked") && strcasestr(line, "chunked") < eol) chunked = true;
                else if (!strncasecmp(line, "expect:", 7) && strcasestr(line, "100-continue") && strcasestr(line, "100-continue") < eol) expect = true;
            }
            if (chunked) { free(buf); return 411; }
            if (clen > MAX_BODY) { free(buf); return 413; }
            if (expect && !sent100 && len < hend + clen) { send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25); sent100 = true; }
        }
        if (hend && len >= hend + clen) break;
    }
    rq->body = malloc(clen + 1); if (!rq->body) { free(buf); return 500; }
    memcpy(rq->body, buf + hend, clen); rq->body[clen] = 0; rq->body_len = clen;
    free(buf); return 0;
}

/* ---- reply splitting: reasoning, answer, tool-call block ---- */
typedef void (*emit_fn)(void *ctx, int kind /* 0 reasoning, 1 content */, const char *p, size_t n);
typedef struct { int phase; size_t rs; bool started; } splitter;   /* phase 0 reasoning (until </think>), 1 answer (until <tool_call>), 2 tool-call block */

static size_t partial_tag(const char *b, size_t from, size_t len, const char *tag) {
    const size_t tl = strlen(tag); size_t k = tl - 1 < len - from ? tl - 1 : len - from;
    for (; k > 0; k--) if (!memcmp(b + len - k, tag, k)) return k;
    return 0;
}
static size_t utf8_safe_end(const char *b, size_t from, size_t e) {
    for (size_t k = 1; k <= 3 && k <= e - from; k++) {
        const unsigned char c = (unsigned char)b[e - k];
        if ((c & 0xc0) == 0x80) continue;
        const size_t need = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
        if (need > k) return e - k;
        break;
    }
    return e;
}

/* Emits whatever part of buf[0..len) is certain: nothing that could still turn out to be the start of a tag, no trailing space, no half UTF-8 character. */
static void split_poll(splitter *st, const char *buf, size_t len, bool final, emit_fn fn, void *ctx) {
    for (;;) {
        if (st->phase == 2) return;
        const char *tag = st->phase == 0 ? "</think>" : "<tool_call>"; const size_t tl = strlen(tag);
        if (st->phase == 1 && !st->started) {
            while (st->rs < len && isspace((unsigned char)buf[st->rs])) st->rs++;
            if (st->rs >= len) return;
            st->started = true;
        }
        const char *hit = memmem(buf + st->rs, len - st->rs, tag, tl);
        size_t end = hit ? (size_t)(hit - buf) : len;
        if (!hit && !final) end -= partial_tag(buf, st->rs, len, tag);
        size_t e = end; while (e > st->rs && isspace((unsigned char)buf[e - 1])) e--;
        if (!hit && !final) e = utf8_safe_end(buf, st->rs, e);
        if (e > st->rs) fn(ctx, st->phase, buf + st->rs, e - st->rs);
        st->rs = e;
        if (!hit) return;
        if (st->phase == 0) { st->rs = (size_t)(hit - buf) + tl; st->phase = 1; st->started = false; continue; }
        st->rs = (size_t)(hit - buf); st->phase = 2; return;
    }
}

/* ---- OpenAI messages -> conversation ---- */
static char *dup_range(const char *s, size_t n) { char *r = malloc(n + 1); if (r) { memcpy(r, s, n); r[n] = 0; } return r; }

/* A message's content as text: a string, or the text parts of an array (other parts become a short note). */
static char *flatten_content(const lmq_json *c) {
    if (!c || lmq_json_get_type(c) == LMQ_JSON_NULL) return dup_range("", 0);
    if (lmq_json_get_type(c) == LMQ_JSON_STRING) { size_t n; const char *s = lmq_json_string(c, &n); return dup_range(s, n); }
    if (lmq_json_get_type(c) != LMQ_JSON_ARRAY) return dup_range("", 0);
    size_t cap = 256, len = 0; char *out = malloc(cap); if (!out) return NULL; out[0] = 0;
    for (size_t i = 0; i < lmq_json_size(c); i++) {
        const lmq_json *p = lmq_json_at(c, i), *t = lmq_json_get(p, "text"), *ty = lmq_json_get(p, "type");
        const char *txt = "[non-text content omitted]"; size_t tn = strlen(txt);
        if (t && lmq_json_get_type(t) == LMQ_JSON_STRING) txt = lmq_json_string(t, &tn);
        else if (ty && lmq_json_get_type(ty) == LMQ_JSON_STRING && !strcmp(lmq_json_string(ty, NULL), "image_url")) { txt = "[image omitted: this server runs text only]"; tn = strlen(txt); }
        while (len + tn + 2 > cap) { cap *= 2; char *nb = realloc(out, cap); if (!nb) { free(out); return NULL; } out = nb; }
        if (len) out[len++] = '\n';
        memcpy(out + len, txt, tn); len += tn; out[len] = 0;
    }
    return out;
}

static bool build_conv(const lmq_json *msgs, lmq_conv *conv, char *err, size_t en) {
    const size_t n = lmq_json_size(msgs);
    size_t i = 0;
    /* the template wants one system message first: merge the leading system/developer messages */
    char *sys = NULL; size_t sl = 0;
    for (; i < n; i++) {
        const lmq_json *m = lmq_json_at(msgs, i), *r = lmq_json_get(m, "role");
        if (!r || lmq_json_get_type(r) != LMQ_JSON_STRING) break;
        const char *role = lmq_json_string(r, NULL);
        if (strcmp(role, "system") && strcmp(role, "developer")) break;
        char *t = flatten_content(lmq_json_get(m, "content")); if (!t) goto oom;
        const size_t tn = strlen(t); char *nb = realloc(sys, sl + tn + 3); if (!nb) { free(t); goto oom; } sys = nb;
        if (sl) { memcpy(sys + sl, "\n\n", 2); sl += 2; }
        memcpy(sys + sl, t, tn); sl += tn; sys[sl] = 0; free(t);
    }
    if (sys) { lmq_conv_add(conv, "system", sys); free(sys); sys = NULL; }
    for (; i < n; i++) {
        const lmq_json *m = lmq_json_at(msgs, i), *r = lmq_json_get(m, "role");
        if (!m || lmq_json_get_type(m) != LMQ_JSON_OBJECT || !r || lmq_json_get_type(r) != LMQ_JSON_STRING) { snprintf(err, en, "messages[%zu] needs a role", i); return false; }
        const char *role = lmq_json_string(r, NULL);
        char *content = flatten_content(lmq_json_get(m, "content")); if (!content) goto oom;
        if (!strcmp(role, "system") || !strcmp(role, "developer")) role = "user";      /* a late system message cannot use the template's system slot */
        if (!strcmp(role, "user")) { lmq_conv_add(conv, "user", content); free(content); continue; }
        if (!strcmp(role, "tool")) {
            const lmq_json *id = lmq_json_get(m, "tool_call_id");
            lmq_chat_msg cm = LMQ_MSG("tool", content);
            if (id && lmq_json_get_type(id) == LMQ_JSON_STRING) cm.tool_call_id = lmq_json_string(id, NULL);
            lmq_conv_add_msg(conv, &cm); free(content); continue;
        }
        if (strcmp(role, "assistant")) { free(content); snprintf(err, en, "messages[%zu]: unsupported role '%s'", i, role); return false; }
        lmq_chat_msg cm = LMQ_MSG("assistant", content);
        const lmq_json *rc = lmq_json_get(m, "reasoning_content"); if (!rc) rc = lmq_json_get(m, "reasoning");
        if (rc && lmq_json_get_type(rc) == LMQ_JSON_STRING) cm.reasoning = lmq_json_string(rc, NULL);
        const lmq_json *tcs = lmq_json_get(m, "tool_calls");
        const size_t nt = tcs && lmq_json_get_type(tcs) == LMQ_JSON_ARRAY ? lmq_json_size(tcs) : 0;
        lmq_chat_tool_call *calls = nt ? calloc(nt, sizeof *calls) : NULL; char **own = nt ? calloc(nt, sizeof *own) : NULL;
        if (nt && (!calls || !own)) { free(calls); free(own); free(content); goto oom; }
        for (size_t k = 0; k < nt; k++) {
            const lmq_json *tc = lmq_json_at(tcs, k), *fn = lmq_json_get(tc, "function"), *id = lmq_json_get(tc, "id"), *nm = fn ? lmq_json_get(fn, "name") : NULL, *ar = fn ? lmq_json_get(fn, "arguments") : NULL;
            calls[k].id = id && lmq_json_get_type(id) == LMQ_JSON_STRING ? lmq_json_string(id, NULL) : NULL;
            calls[k].name = nm && lmq_json_get_type(nm) == LMQ_JSON_STRING ? lmq_json_string(nm, NULL) : "";
            calls[k].arguments = "{}";
            if (ar && lmq_json_get_type(ar) == LMQ_JSON_STRING) { const char *a = lmq_json_string(ar, NULL); while (*a == ' ' || *a == '\n') a++; if (*a) calls[k].arguments = lmq_json_string(ar, NULL); }
            else if (ar && lmq_json_get_type(ar) == LMQ_JSON_OBJECT) { own[k] = lmq_json_dump_compact(ar, NULL); if (own[k]) calls[k].arguments = own[k]; }
        }
        cm.tool_calls = calls; cm.n_tool_calls = nt;
        lmq_conv_add_msg(conv, &cm);
        for (size_t k = 0; k < nt; k++) free(own[k]);
        free(own); free(calls); free(content);
    }
    return true;
oom:
    free(sys); snprintf(err, en, "out of memory"); return false;
}

/* ---- response writers ---- */
static lmq_json *jstr(const char *s) { return lmq_json_new_string(s, strlen(s)); }

static char *make_chunk(const char *id, long created, const char *model, const char *role, const char *field, const char *text, size_t n, lmq_json *tool_calls, const char *finish, size_t *len) {
    lmq_json *chunk = lmq_json_new_object(), *choices = lmq_json_new_array(), *choice = lmq_json_new_object(), *delta = lmq_json_new_object();
    if (role) lmq_json_object_set(delta, "role", jstr(role));
    if (field) lmq_json_object_set(delta, field, lmq_json_new_string(text, n));
    if (tool_calls) lmq_json_object_set(delta, "tool_calls", tool_calls);
    lmq_json_object_set(choice, "index", lmq_json_new_int(0));
    lmq_json_object_set(choice, "delta", delta);
    lmq_json_object_set(choice, "finish_reason", finish ? jstr(finish) : lmq_json_new_null());
    lmq_json_array_push(choices, choice);
    lmq_json_object_set(chunk, "id", jstr(id));
    lmq_json_object_set(chunk, "object", jstr("chat.completion.chunk"));
    lmq_json_object_set(chunk, "created", lmq_json_new_int(created));
    lmq_json_object_set(chunk, "model", jstr(model));
    lmq_json_object_set(chunk, "choices", choices);
    char *s = lmq_json_dump_compact(chunk, len); lmq_json_free(chunk); return s;
}

static lmq_json *usage_json(size_t prompt, size_t completion, size_t cached) {
    lmq_json *u = lmq_json_new_object(), *d = lmq_json_new_object();
    lmq_json_object_set(u, "prompt_tokens", lmq_json_new_int((int64_t)prompt));
    lmq_json_object_set(u, "completion_tokens", lmq_json_new_int((int64_t)completion));
    lmq_json_object_set(u, "total_tokens", lmq_json_new_int((int64_t)(prompt + completion)));
    lmq_json_object_set(d, "cached_tokens", lmq_json_new_int((int64_t)cached));
    lmq_json_object_set(u, "prompt_tokens_details", d);
    return u;
}

/* streaming state of one request */
typedef struct {
    int fd; bool stream, alive; const char *id, *model; long created; bool sent_role;
    size_t reasoning_bytes;
    int api;                 /* 0 OpenAI, 1 Anthropic */
    int blk, blk_kind;       /* Anthropic and Responses: index of the open block (-1 none) and its kind (0 thinking/reasoning, 1 text; 2 tool call) */
    /* Responses API */
    lmq_json *items;         /* finished output items */
    int seq; char bid[48]; char *btxt; size_t bl, bcap;
} out_ctx;

/* Anthropic server-sent event */
static bool aevent(out_ctx *o, const char *event, lmq_json *data) {
    size_t n; char *d = lmq_json_dump_compact(data, &n); lmq_json_free(data);
    if (!d || !o->alive) { free(d); return false; }
    char head[64]; const int k = snprintf(head, sizeof head, "event: %s\ndata: ", event);
    if (!send_all(o->fd, head, (size_t)k) || !send_all(o->fd, d, n) || !send_all(o->fd, "\n\n", 2)) o->alive = false;
    free(d); return o->alive;
}
static lmq_json *jobj_type(const char *type) { lmq_json *j = lmq_json_new_object(); lmq_json_object_set(j, "type", lmq_json_new_string(type, strlen(type))); return j; }
static void a_close_block(out_ctx *o) {
    if (o->blk < 0 || o->blk_kind < 0) return;
    lmq_json *j = jobj_type("content_block_stop"); lmq_json_object_set(j, "index", lmq_json_new_int(o->blk)); aevent(o, "content_block_stop", j); o->blk_kind = -1;
}
static void a_open_block(out_ctx *o, lmq_json *block) {     /* takes the content_block object */
    lmq_json *j = jobj_type("content_block_start"); lmq_json_object_set(j, "index", lmq_json_new_int(++o->blk)); lmq_json_object_set(j, "content_block", block); aevent(o, "content_block_start", j);
}
static void a_delta(out_ctx *o, const char *dtype, const char *field, const char *text, size_t n) {
    lmq_json *j = jobj_type("content_block_delta"), *d = jobj_type(dtype);
    lmq_json_object_set(d, field, lmq_json_new_string(text, n)); lmq_json_object_set(j, "index", lmq_json_new_int(o->blk)); lmq_json_object_set(j, "delta", d); aevent(o, "content_block_delta", j);
}

static bool sse(out_ctx *o, const char *data, size_t n) {
    if (!o->alive) return false;
    if (!send_all(o->fd, "data: ", 6) || !send_all(o->fd, data, n) || !send_all(o->fd, "\n\n", 2)) o->alive = false;
    return o->alive;
}
static void r_text(out_ctx *o, int kind, const char *p, size_t n);
static void emit_delta(void *ctx, int kind, const char *p, size_t n) {
    out_ctx *o = ctx; if (!o->stream || !o->alive) return;
    if (o->api == 2) { r_text(o, kind, p, n); if (kind == 0) o->reasoning_bytes += n; return; }
    if (o->api == 1) {
        if (o->blk_kind != kind) {
            a_close_block(o);
            lmq_json *b = jobj_type(kind == 0 ? "thinking" : "text");
            lmq_json_object_set(b, kind == 0 ? "thinking" : "text", lmq_json_new_string("", 0));
            if (kind == 0) lmq_json_object_set(b, "signature", lmq_json_new_string("", 0));
            a_open_block(o, b); o->blk_kind = kind;
        }
        if (kind == 0) { a_delta(o, "thinking_delta", "thinking", p, n); o->reasoning_bytes += n; } else a_delta(o, "text_delta", "text", p, n);
        return;
    }
    size_t len; char *c = make_chunk(o->id, o->created, o->model, NULL, kind == 0 ? "reasoning_content" : "content", p, n, NULL, NULL, &len);
    if (c) { sse(o, c, len); free(c); }
    if (kind == 0) o->reasoning_bytes += n;
}

/* ---- the request ---- */
static size_t common_prefix(const int32_t *a, size_t na, const int32_t *b, size_t nb) { size_t i = 0; while (i < na && i < nb && a[i] == b[i]) i++; return i; }

/* true when the peer has closed its end (a read would return 0) */
static bool peer_closed(int fd) {
    struct pollfd pf = { fd, POLLIN, 0 };
    if (poll(&pf, 1, 0) <= 0) return false;
    char c; const ssize_t r = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return r == 0 || (r < 0 && errno != EAGAIN && errno != EINTR);
}

static void drop_session(server *S) { lmq_session_free(S->s); S->s = NULL; S->nfed = 0; S->gen_a = 0; }

static double wall_epoch(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
/* progress for lmq warm-up: one small JSON file, replaced atomically (LMQ_PROGRESS names it) */
static void write_progress(const server *S, const char *stage, size_t done, size_t total) {
    if (!S->progress_path[0]) return;
    char tmp[1120]; snprintf(tmp, sizeof tmp, "%s.tmp", S->progress_path);
    FILE *f = fopen(tmp, "w"); if (!f) return;
    fprintf(f, "{\"stage\":\"%s\",\"done\":%zu,\"total\":%zu,\"from\":%zu,\"t0\":%.3f,\"t\":%.3f,\"snapshot_events\":%lu,\"snapshot_action\":\"%s\",\"snapshot_tokens\":%zu}\n",
            stage, done, total, S->pf_from, S->pf_t0, wall_epoch(), S->snap_events, S->snap_action, S->snap_tokens);
    fclose(f); rename(tmp, S->progress_path);
}

/* "name@version" of the calling tool: set by lmq warm, otherwise from the User-Agent ("claude-cli/2.1.341 (...)", "opencode/latest/2.4.6/cli", "codex_cli_rs/0.174.0"). Empty when it says nothing useful. */
static void tool_tag(const server *S, const char *ua, char *out, size_t cap) {
    out[0] = 0;
    if (S->warm_tag[0]) { snprintf(out, cap, "%s", S->warm_tag); return; }
    char name[64] = "", ver[64] = ""; size_t k = 0;
    while (*ua && *ua != '/' && *ua != ' ' && k + 1 < sizeof name) { const char c = *ua++; name[k++] = (char)((c >= 'A' && c <= 'Z') ? c + 32 : c); }
    name[k] = 0;
    if (!name[0] || !strncmp(name, "mozilla", 7) || !strncmp(name, "python", 6) || !strncmp(name, "curl", 4) || !strncmp(name, "node", 4) || !strncmp(name, "undici", 6)) return;
    while (*ua && *ua != ' ') {                                  /* the first path component that starts with a digit is the version */
        if (*ua == '/') { ua++; if (*ua >= '0' && *ua <= '9') { size_t j = 0; while (*ua && *ua != '/' && *ua != ' ' && j + 1 < sizeof ver) ver[j++] = *ua++; ver[j] = 0; break; } continue; }
        ua++;
    }
    snprintf(out, cap, ver[0] ? "%s@%s" : "%s", name, ver[0] ? ver : "");
    if (!ver[0]) snprintf(out, cap, "%s", name);
}

/* The next request rebuilds the last reply from text, and the model's own tokens for that text are not always the
 * tokens the tokenizer would pick (a long reply nearly always has a few such spots). When the text is the same, the
 * live session is still right: put the tokens the session holds into the prompt in place of the retokenized ones, so
 * the reply is not read again. Returns true when the prompt was changed. */
static bool adopt_generated(server *S, size_t *npr) {
    const size_t a = S->gen_a, n = *npr;
    if (!S->s || a == 0 || S->nfed <= a || n <= a) return false;
    const size_t cp = common_prefix(S->fed, S->nfed, S->ids, n);
    if (cp >= S->nfed || cp < a) return false;                      /* identical (nothing to do) or the history changed before the reply */
    size_t gi = a, j = a; char gp[256], np[256];           /* walk both token lists by their bytes */
    int64_t gl = 0, nl = 0; size_t go = 0, no = 0;
    while (gi < S->nfed || go < (size_t)gl) {
        if (go == (size_t)gl) { gl = lmq_tokenizer_piece(S->tok, S->fed[gi++], true, gp, sizeof gp); go = 0; if (gl < 0) return false; if (gl == 0) continue; }
        if (no == (size_t)nl) { if (j >= n) return false; nl = lmq_tokenizer_piece(S->tok, S->ids[j++], true, np, sizeof np); no = 0; if (nl < 0) return false; if (nl == 0) continue; }
        const size_t m = (size_t)(gl - (int64_t)go) < (size_t)(nl - (int64_t)no) ? (size_t)(gl - (int64_t)go) : (size_t)(nl - (int64_t)no);
        if (memcmp(gp + go, np + no, m)) { fprintf(stderr, "  reuse: the history text differs from the last reply (token %zu); reading it again\n", cp); return false; }
        go += m; no += m;
    }
    if (no != (size_t)nl) return false;                              /* the prompt token ends inside the reply's last token */
    const size_t tail = n - j;
    if (S->nfed + tail >= S->window) return false;
    memmove(S->ids + S->nfed, S->ids + j, tail * sizeof *S->ids);
    memcpy(S->ids + a, S->fed + a, (S->nfed - a) * sizeof *S->ids);
    fprintf(stderr, "  reuse: the last reply (%zu tokens) is kept as the model wrote it; the prompt tokenizes it differently from token %zu on\n", S->nfed - a, cp);
    *npr = S->nfed + tail; return true;
}

static void progress_note(out_ctx *o, const char *what, size_t done, size_t total) {
    if (o->stream && o->alive && o->api == 1) { aevent(o, "ping", jobj_type("ping")); return; }
    if (o->stream && o->alive) { char b[96]; int k = snprintf(b, sizeof b, ": %s %zu/%zu\n\n", what, done, total); if (!send_all(o->fd, b, (size_t)k)) o->alive = false; }
}

static uint64_t prefix_hash(const lmq_model *m, const int32_t *ids, size_t n);
static unsigned long long grid_cap_bytes(void) { const char *e = getenv("LMQ_GRID_CAP_MB"); long long mb = e ? atoll(e) : 3072; return mb > 0 ? (unsigned long long)mb << 20 : 0; }
static void grid_path(const server *S, uint64_t h, size_t n, char *out, size_t cap) { snprintf(out, cap, "%s/%016llx-%zu.lmqgrid", S->sdir, (unsigned long long)h, n); }
static bool grid_on(const server *S) { return S->cfg->checkpoints && S->have_sdir && grid_cap_bytes() > 0; }
/* the longest snapshot on disk for a prefix of ids that is longer than `above` and at most `limit` tokens; 0 when none */

/* Prompt-tail snapshots (*.lmqtail): the session as it stood at the end of the last prompt, named by a hash of the tokens and their count. A restarted
 * server, or a chat resumed the next day, finds the newest one whose tokens are a prefix of the new prompt. */
static void tail_path(const server *S, uint64_t h, size_t n, char *out, size_t cap) { snprintf(out, cap, "%s/%016llx-%zu.lmqtail", S->sdir, (unsigned long long)h, n); }
static size_t tail_find(const server *S, const int32_t *ids, size_t limit, size_t above, char *path, size_t pcap) {
    DIR *d = opendir(S->sdir); if (!d) return 0;
    size_t best = 0; struct dirent *de;
    while ((de = readdir(d))) {
        unsigned long long h = 0; size_t n = 0; char tail[16] = "";
        if (sscanf(de->d_name, "%16llx-%zu.%15s", &h, &n, tail) != 3 || strcmp(tail, "lmqtail") || n <= above || n > limit || n <= best) continue;
        if ((unsigned long long)prefix_hash(S->m, ids, n) != h) continue;
        best = n; snprintf(path, pcap, "%s/%s", S->sdir, de->d_name);
    }
    closedir(d); return best;
}
static size_t grid_find(const server *S, const int32_t *ids, size_t limit, size_t above) {
    uint64_t hh = 1469598103934665603ull ^ lmq_model_snapshot_id(S->m); size_t best = 0; char path[1500];
    for (size_t q = 0; q < limit; q++) {
        hh ^= (uint32_t)ids[q]; hh *= 1099511628211ull;
        if ((q + 1) % GRID_TOKENS == 0 && q + 1 > above) { grid_path(S, hh, q + 1, path, sizeof path); if (access(path, R_OK) == 0) best = q + 1; }
    }
    return best;
}


/* The screen of one prompt being read: redrawn four times a second by its own thread (a block of 1024 tokens takes seconds, so the numbers between blocks are filled in). */
typedef struct { const server *S; pthread_mutex_t mu; size_t total, from, done; double t_start, t_sample; volatile bool stop; int lines; } panel_t;
static void panel_draw(panel_t *p) {
    pthread_mutex_lock(&p->mu);
    const size_t total = p->total, from = p->from; size_t done = p->done; const double t0 = p->t_start, ts = p->t_sample;
    pthread_mutex_unlock(&p->mu);
    const double n = now(); double rate = done > from && ts > t0 ? (double)(done - from) / (ts - t0) : 0;
    if (rate > 0) { double ex = rate * (n - ts); if (ex > 1024) ex = 1024; done += (size_t)ex; if (done > total) done = total; }
    int w = 80; { struct winsize ws; if (ioctl(2, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) w = ws.ws_col; }
    char *buf = malloc(8192); if (!buf) return;
    const int lines = wu_request_frame(buf, 8192, w - 1, !getenv("NO_COLOR"), "serve", p->S->who, total, from, done, rate, n - t0, NULL);
    wu_draw(stderr, buf, lines, &p->lines); free(buf);
}
static void *panel_thread(void *arg) { panel_t *p = arg; while (!p->stop) { panel_draw(p); usleep(250000); } return NULL; }

enum { PF_OK = 0, PF_ABORT = 1, PF_FAIL = 2 };     /* PF_ABORT: the client left or the server is stopping; the session still matches `fed` */
/* Processes ids[nfed..target) into the live session in blocks. */
static int prefill_to(server *S, const int32_t *ids, size_t target, out_ctx *o, double t0, size_t total_new) {
    const size_t first = S->nfed; S->pf_from = first; S->pf_t0 = wall_epoch(); write_progress(S, "prefill", first, target);
    panel_t pan; pthread_t th; bool pan_on = false; memset(&pan, 0, sizeof pan);
    if (S->panel && total_new > LMQ_PREFILL_BLOCK) {
        pan.S = S; pan.total = target; pan.from = first; pan.done = first; pan.t_start = pan.t_sample = now(); pthread_mutex_init(&pan.mu, NULL);
        pan_on = pthread_create(&th, NULL, panel_thread, &pan) == 0;
    }
    while (S->nfed < target) {
        if (g_stop || !o->alive || peer_closed(o->fd)) { o->alive = false; if (pan_on) { pan.stop = true; pthread_join(th, NULL); wu_clear(stderr, &pan.lines); } return PF_ABORT; }
        const size_t pblock = lmq_model_prefill_block(S->m);
        size_t run = target - S->nfed; if (run > pblock) run = pblock;
        const bool grid = grid_on(S); if (grid) { const size_t to_edge = GRID_TOKENS - S->nfed % GRID_TOKENS; if (run > to_edge) run = to_edge; }
        static lmq_prefill_item items[LMQ_PREFILL_BLOCK_MAX];     /* one session at a time; too big for a thread's stack */
        for (size_t b = 0; b < run; b++) items[b] = (lmq_prefill_item){ (uint32_t)ids[S->nfed + b], NULL, false, { 0, 0, 0 } };
        if (!lmq_prefill(S->m, S->s, items, run)) { if (pan_on) { pan.stop = true; pthread_join(th, NULL); wu_clear(stderr, &pan.lines); } return PF_FAIL; }
        memcpy(S->fed + S->nfed, ids + S->nfed, run * sizeof *ids); S->nfed += run;
        if (grid && S->nfed % GRID_TOKENS == 0 && lmq_snap_free_bytes(S->sdir) > GRID_MIN_FREE) {
            char path[1500]; grid_path(S, prefix_hash(S->m, ids, S->nfed), S->nfed, path, sizeof path);
            if (access(path, R_OK) != 0) { const double ts = now(); if (lmq_session_save(S->s, path)) { lmq_snap_prune_bytes(S->sdir, ".lmqgrid", grid_cap_bytes()); if (S->nfed >= 8192 && !pan_on) fprintf(stderr, "\n  snapshot at %zu tokens (%.2f s)\n", S->nfed, now() - ts); } else remove(path); }
        }
        write_progress(S, "prefill", S->nfed, target);
        if (pan_on) { pthread_mutex_lock(&pan.mu); pan.done = S->nfed; pan.t_sample = now(); pthread_mutex_unlock(&pan.mu); }
        if (total_new > LMQ_PREFILL_BLOCK) {
            const double dt = now() - t0, done = (double)(S->nfed - first);
            if (!pan_on) fprintf(stderr, "\r  prompt %zu/%zu tokens  %.0f tok/s   ", S->nfed, target, dt > 0 ? done / dt : 0.0);
            progress_note(o, "prefill", S->nfed, target);
        }
    }
    if (pan_on) { pan.stop = true; pthread_join(th, NULL); wu_clear(stderr, &pan.lines); }
    return PF_OK;
}

static uint64_t prefix_hash(const lmq_model *m, const int32_t *ids, size_t n) {
    uint64_t hh = 1469598103934665603ull ^ lmq_model_snapshot_id(m);
    for (size_t q = 0; q < n; q++) { hh ^= (uint32_t)ids[q]; hh *= 1099511628211ull; }
    return hh;
}

static void gen_id(char *out, size_t cap, const char *prefix, unsigned long n) { snprintf(out, cap, "%s%08lx%08lx", prefix, (unsigned long)time(NULL), n * 2654435761ul); }


/* ---- OpenAI Responses API (Codex): events and request translation ---- */
static lmq_json *json_clone(const lmq_json *j) { char *d = lmq_json_dump_compact(j, NULL); lmq_json *c = d ? lmq_json_parse(d, strlen(d), NULL, 0) : NULL; free(d); return c; }
static void jset_s(lmq_json *o, const char *k, const char *v) { lmq_json_object_set(o, k, lmq_json_new_string(v, strlen(v))); }
static void jset_i(lmq_json *o, const char *k, int64_t v) { lmq_json_object_set(o, k, lmq_json_new_int(v)); }

static bool revent(out_ctx *o, const char *type, lmq_json *data) {
    jset_s(data, "type", type); jset_i(data, "sequence_number", o->seq++);
    return aevent(o, type, data);
}
static lmq_json *r_response(out_ctx *o, const char *status, lmq_json *output, lmq_json *usage) {
    lmq_json *r = lmq_json_new_object();
    jset_s(r, "id", o->id); jset_s(r, "object", "response"); jset_i(r, "created_at", o->created); jset_s(r, "status", status); jset_s(r, "model", o->model);
    lmq_json_object_set(r, "output", output ? output : lmq_json_new_array());
    if (usage) lmq_json_object_set(r, "usage", usage);
    return r;
}
static lmq_json *r_usage(size_t in, size_t out, size_t cached) {
    lmq_json *u = lmq_json_new_object(), *d = lmq_json_new_object(), *od = lmq_json_new_object();
    jset_i(u, "input_tokens", (int64_t)in); jset_i(d, "cached_tokens", (int64_t)cached); lmq_json_object_set(u, "input_tokens_details", d);
    jset_i(u, "output_tokens", (int64_t)out); jset_i(od, "reasoning_tokens", 0); lmq_json_object_set(u, "output_tokens_details", od); jset_i(u, "total_tokens", (int64_t)(in + out));
    return u;
}
static lmq_json *r_item_text(const char *kind, const char *id, const char *text, size_t n, bool done) {
    lmq_json *it = lmq_json_new_object(), *arr = lmq_json_new_array();
    jset_s(it, "id", id);
    if (!strcmp(kind, "message")) {
        jset_s(it, "type", "message"); jset_s(it, "status", done ? "completed" : "in_progress"); jset_s(it, "role", "assistant");
        if (done) { lmq_json *p = lmq_json_new_object(); jset_s(p, "type", "output_text"); lmq_json_object_set(p, "text", lmq_json_new_string(text, n)); lmq_json_object_set(p, "annotations", lmq_json_new_array()); lmq_json_array_push(arr, p); }
        lmq_json_object_set(it, "content", arr);
    } else {
        jset_s(it, "type", "reasoning"); lmq_json_object_set(it, "summary", arr);
        if (done) { lmq_json *c = lmq_json_new_array(), *p = lmq_json_new_object(); jset_s(p, "type", "reasoning_text"); lmq_json_object_set(p, "text", lmq_json_new_string(text, n)); lmq_json_array_push(c, p); lmq_json_object_set(it, "content", c); }
    }
    return it;
}
static lmq_json *r_item_call(const char *id, const char *call_id, const char *name, const char *args, bool done) {
    lmq_json *it = lmq_json_new_object();
    jset_s(it, "type", "function_call"); jset_s(it, "id", id); jset_s(it, "call_id", call_id); jset_s(it, "name", name); jset_s(it, "arguments", args); jset_s(it, "status", done ? "completed" : "in_progress");
    return it;
}
static void r_open(out_ctx *o, int kind) {
    o->bl = 0; o->blk++; o->blk_kind = kind;
    snprintf(o->bid, sizeof o->bid, "%s_%s%d", kind == 0 ? "rs" : "msg", o->id + (strlen(o->id) > 6 ? strlen(o->id) - 6 : 0), o->blk);
    lmq_json *e = lmq_json_new_object(); jset_i(e, "output_index", o->blk); lmq_json_object_set(e, "item", r_item_text(kind == 0 ? "reasoning" : "message", o->bid, "", 0, false));
    revent(o, "response.output_item.added", e);
    if (kind == 1) {
        lmq_json *c = lmq_json_new_object(), *p = lmq_json_new_object(); jset_s(c, "item_id", o->bid); jset_i(c, "output_index", o->blk); jset_i(c, "content_index", 0);
        jset_s(p, "type", "output_text"); jset_s(p, "text", ""); lmq_json_object_set(p, "annotations", lmq_json_new_array()); lmq_json_object_set(c, "part", p);
        revent(o, "response.content_part.added", c);
    }
}
static void r_close(out_ctx *o) {
    if (o->blk_kind != 0 && o->blk_kind != 1) return;
    const int kind = o->blk_kind; const char *txt = o->btxt ? o->btxt : "";
    lmq_json *e = lmq_json_new_object(); jset_s(e, "item_id", o->bid); jset_i(e, "output_index", o->blk); jset_i(e, "content_index", 0); lmq_json_object_set(e, "text", lmq_json_new_string(txt, o->bl));
    revent(o, kind == 1 ? "response.output_text.done" : "response.reasoning_text.done", e);
    if (kind == 1) {
        lmq_json *c = lmq_json_new_object(), *p = lmq_json_new_object(); jset_s(c, "item_id", o->bid); jset_i(c, "output_index", o->blk); jset_i(c, "content_index", 0);
        jset_s(p, "type", "output_text"); lmq_json_object_set(p, "text", lmq_json_new_string(txt, o->bl)); lmq_json_object_set(p, "annotations", lmq_json_new_array()); lmq_json_object_set(c, "part", p);
        revent(o, "response.content_part.done", c);
    }
    lmq_json *item = r_item_text(kind == 1 ? "message" : "reasoning", o->bid, txt, o->bl, true);
    if (!o->items) o->items = lmq_json_new_array();
    lmq_json_array_push(o->items, json_clone(item));
    lmq_json *d = lmq_json_new_object(); jset_i(d, "output_index", o->blk); lmq_json_object_set(d, "item", item); revent(o, "response.output_item.done", d);
    o->blk_kind = -1; o->bl = 0;
}
static void r_text(out_ctx *o, int kind, const char *p, size_t n) {
    if (o->blk_kind != kind) { r_close(o); r_open(o, kind); }
    if (o->bl + n + 1 > o->bcap) { o->bcap = (o->bl + n + 1) * 2; o->btxt = realloc(o->btxt, o->bcap); }
    memcpy(o->btxt + o->bl, p, n); o->bl += n; o->btxt[o->bl] = 0;
    lmq_json *e = lmq_json_new_object(); jset_s(e, "item_id", o->bid); jset_i(e, "output_index", o->blk); jset_i(e, "content_index", 0); lmq_json_object_set(e, "delta", lmq_json_new_string(p, n));
    revent(o, kind == 1 ? "response.output_text.delta" : "response.reasoning_text.delta", e);
}
static void r_call(out_ctx *o, const char *id, const char *call_id, const char *name, const char *args) {
    r_close(o); o->blk++;
    lmq_json *e = lmq_json_new_object(); jset_i(e, "output_index", o->blk); lmq_json_object_set(e, "item", r_item_call(id, call_id, name, "", false)); revent(o, "response.output_item.added", e);
    e = lmq_json_new_object(); jset_s(e, "item_id", id); jset_i(e, "output_index", o->blk); jset_s(e, "delta", args); revent(o, "response.function_call_arguments.delta", e);
    e = lmq_json_new_object(); jset_s(e, "item_id", id); jset_i(e, "output_index", o->blk); jset_s(e, "name", name); jset_s(e, "arguments", args); revent(o, "response.function_call_arguments.done", e);
    lmq_json *item = r_item_call(id, call_id, name, args, true);
    if (!o->items) o->items = lmq_json_new_array();
    lmq_json_array_push(o->items, json_clone(item));
    e = lmq_json_new_object(); jset_i(e, "output_index", o->blk); lmq_json_object_set(e, "item", item); revent(o, "response.output_item.done", e);
}

/* ---- tool calls streamed while the model writes them (toolstream.c) ---- */
typedef struct { out_ctx *o; server *S; char cid[8][40]; char fid[8][48]; char name[8][64]; } ts_ctx;

static void tsx_start(void *c, int i, const char *name) {
    ts_ctx *t = c; out_ctx *o = t->o; const int k = i & 7; snprintf(t->name[k], sizeof t->name[k], "%s", name);
    if (o->api == 1) {
        a_close_block(o);
        gen_id(t->cid[k], sizeof t->cid[k], "toolu_", t->S->n_requests * 64 + (unsigned long)i);
        lmq_json *b = jobj_type("tool_use"); lmq_json_object_set(b, "id", jstr(t->cid[k])); lmq_json_object_set(b, "name", jstr(name)); lmq_json_object_set(b, "input", lmq_json_new_object());
        a_open_block(o, b); o->blk_kind = 2;
    } else if (o->api == 2) {
        r_close(o);
        gen_id(t->cid[k], sizeof t->cid[k], "call_", t->S->n_requests * 64 + (unsigned long)i); snprintf(t->fid[k], sizeof t->fid[k], "fc_%s", t->cid[k] + 5);
        o->blk++; o->blk_kind = 2; o->bl = 0;
        lmq_json *e = lmq_json_new_object(); jset_i(e, "output_index", o->blk); lmq_json_object_set(e, "item", r_item_call(t->fid[k], t->cid[k], name, "", false)); revent(o, "response.output_item.added", e);
    } else {
        gen_id(t->cid[k], sizeof t->cid[k], "call_", t->S->n_requests * 64 + (unsigned long)i);
        lmq_json *arr = lmq_json_new_array(), *tc = lmq_json_new_object(), *fn = lmq_json_new_object();
        lmq_json_object_set(tc, "index", lmq_json_new_int(i)); lmq_json_object_set(tc, "id", jstr(t->cid[k])); lmq_json_object_set(tc, "type", jstr("function"));
        lmq_json_object_set(fn, "name", jstr(name)); lmq_json_object_set(fn, "arguments", jstr("")); lmq_json_object_set(tc, "function", fn); lmq_json_array_push(arr, tc);
        size_t len; char *ch = make_chunk(o->id, o->created, o->model, NULL, NULL, NULL, 0, arr, NULL, &len); if (ch) { sse(o, ch, len); free(ch); }
    }
}
static void tsx_args(void *c, int i, const char *f, size_t n) {
    ts_ctx *t = c; out_ctx *o = t->o; const int k = i & 7;
    if (o->api == 1) { a_delta(o, "input_json_delta", "partial_json", f, n); return; }
    if (o->api == 2) {
        if (o->bl + n + 1 > o->bcap) { o->bcap = (o->bl + n + 1) * 2; o->btxt = realloc(o->btxt, o->bcap); }
        if (!o->btxt) { o->bl = 0; o->bcap = 0; return; }
        memcpy(o->btxt + o->bl, f, n); o->bl += n; o->btxt[o->bl] = 0;
        lmq_json *e = lmq_json_new_object(); jset_s(e, "item_id", t->fid[k]); jset_i(e, "output_index", o->blk); lmq_json_object_set(e, "delta", lmq_json_new_string(f, n)); revent(o, "response.function_call_arguments.delta", e);
        return;
    }
    lmq_json *arr = lmq_json_new_array(), *tc = lmq_json_new_object(), *fn = lmq_json_new_object();
    lmq_json_object_set(tc, "index", lmq_json_new_int(i)); lmq_json_object_set(fn, "arguments", lmq_json_new_string(f, n)); lmq_json_object_set(tc, "function", fn); lmq_json_array_push(arr, tc);
    size_t len; char *ch = make_chunk(o->id, o->created, o->model, NULL, NULL, NULL, 0, arr, NULL, &len); if (ch) { sse(o, ch, len); free(ch); }
}
static void tsx_end(void *c, int i) {
    ts_ctx *t = c; out_ctx *o = t->o; const int k = i & 7;
    if (o->api == 1) { a_close_block(o); return; }
    if (o->api != 2) return;
    const char *args = o->btxt ? o->btxt : "{}"; lmq_json *e;
    e = lmq_json_new_object(); jset_s(e, "item_id", t->fid[k]); jset_i(e, "output_index", o->blk); jset_s(e, "arguments", args); revent(o, "response.function_call_arguments.done", e);
    lmq_json *item = r_item_call(t->fid[k], t->cid[k], t->name[k], args, true);
    if (!o->items) o->items = lmq_json_new_array();
    lmq_json_array_push(o->items, json_clone(item));
    e = lmq_json_new_object(); jset_i(e, "output_index", o->blk); lmq_json_object_set(e, "item", item); revent(o, "response.output_item.done", e);
    o->blk_kind = -1; o->bl = 0;
}

/* Responses request -> OpenAI-format request */
static void msg_push(lmq_json *msgs, const char *role, const char *content, size_t n) {
    lmq_json *m = lmq_json_new_object(); jset_s(m, "role", role); lmq_json_object_set(m, "content", lmq_json_new_string(content, n)); lmq_json_array_push(msgs, m);
}
static lmq_json *responses_to_openai(const lmq_json *a, char *err, size_t en) {
    lmq_json *o = lmq_json_new_object(), *msgs = lmq_json_new_array(); const lmq_json *v;
    if ((v = lmq_json_get(a, "instructions")) && lmq_json_get_type(v) == LMQ_JSON_STRING) { size_t n; const char *t = lmq_json_string(v, &n); if (n) msg_push(msgs, "system", t, n); }
    const lmq_json *in = lmq_json_get(a, "input"); char *pending_reasoning = NULL;
    if (in && lmq_json_get_type(in) == LMQ_JSON_STRING) { size_t n; const char *t = lmq_json_string(in, &n); msg_push(msgs, "user", t, n); }
    else if (in && lmq_json_get_type(in) == LMQ_JSON_ARRAY) {
        for (size_t i = 0; i < lmq_json_size(in); i++) {
            const lmq_json *it = lmq_json_at(in, i), *ty = lmq_json_get(it, "type"), *ro = lmq_json_get(it, "role");
            const char *t = ty && lmq_json_get_type(ty) == LMQ_JSON_STRING ? lmq_json_string(ty, NULL) : (ro ? "message" : "");
            lmq_json *last = lmq_json_size(msgs) ? (lmq_json *)lmq_json_at(msgs, lmq_json_size(msgs) - 1) : NULL;
            const lmq_json *lrole = last ? lmq_json_get(last, "role") : NULL; const bool last_asst = lrole && !strcmp(lmq_json_string(lrole, NULL), "assistant");
            if (!strcmp(t, "message")) {
                const char *role = ro && lmq_json_get_type(ro) == LMQ_JSON_STRING ? lmq_json_string(ro, NULL) : "user";
                char *txt = flatten_content(lmq_json_get(it, "content")); if (!txt) continue;
                lmq_json *m = lmq_json_new_object(); jset_s(m, "role", role); lmq_json_object_set(m, "content", lmq_json_new_string(txt, strlen(txt))); free(txt);
                if (!strcmp(role, "assistant") && pending_reasoning) { jset_s(m, "reasoning_content", pending_reasoning); free(pending_reasoning); pending_reasoning = NULL; }
                lmq_json_array_push(msgs, m);
            } else if (!strcmp(t, "reasoning")) {
                const lmq_json *c = lmq_json_get(it, "content"); if (!c || lmq_json_get_type(c) != LMQ_JSON_ARRAY) c = lmq_json_get(it, "summary");
                char *txt = c ? flatten_content(c) : NULL; if (txt && txt[0]) { free(pending_reasoning); pending_reasoning = txt; } else free(txt);
            } else if (!strcmp(t, "function_call")) {
                const lmq_json *id = lmq_json_get(it, "call_id"), *nm = lmq_json_get(it, "name"), *ar = lmq_json_get(it, "arguments");
                lmq_json *tc = lmq_json_new_object(), *fn = lmq_json_new_object();
                if (id && lmq_json_get_type(id) == LMQ_JSON_STRING) jset_s(tc, "id", lmq_json_string(id, NULL));
                jset_s(tc, "type", "function");
                jset_s(fn, "name", nm && lmq_json_get_type(nm) == LMQ_JSON_STRING ? lmq_json_string(nm, NULL) : "");
                jset_s(fn, "arguments", ar && lmq_json_get_type(ar) == LMQ_JSON_STRING ? lmq_json_string(ar, NULL) : "{}");
                lmq_json_object_set(tc, "function", fn);
                lmq_json *m;
                if (last_asst) m = last;                                  /* parallel calls and a reply's text and calls form one assistant message */
                else { m = lmq_json_new_object(); jset_s(m, "role", "assistant"); lmq_json_object_set(m, "content", lmq_json_new_string("", 0)); if (pending_reasoning) { jset_s(m, "reasoning_content", pending_reasoning); free(pending_reasoning); pending_reasoning = NULL; } lmq_json_array_push(msgs, m); m = (lmq_json *)lmq_json_at(msgs, lmq_json_size(msgs) - 1); }
                lmq_json *calls = (lmq_json *)lmq_json_get(m, "tool_calls");
                if (!calls) { lmq_json_object_set(m, "tool_calls", lmq_json_new_array()); calls = (lmq_json *)lmq_json_get(m, "tool_calls"); }
                lmq_json_array_push(calls, tc);
            } else if (!strcmp(t, "function_call_output")) {
                const lmq_json *id = lmq_json_get(it, "call_id"), *out = lmq_json_get(it, "output");
                char *txt = NULL;
                if (out && lmq_json_get_type(out) == LMQ_JSON_STRING) txt = strdup(lmq_json_string(out, NULL));
                else if (out && lmq_json_get_type(out) == LMQ_JSON_ARRAY) txt = flatten_content(out);
                else if (out) { const lmq_json *c = lmq_json_get(out, "content"); txt = c && lmq_json_get_type(c) == LMQ_JSON_STRING ? strdup(lmq_json_string(c, NULL)) : lmq_json_dump_compact(out, NULL); }
                lmq_json *m = lmq_json_new_object(); jset_s(m, "role", "tool");
                if (id && lmq_json_get_type(id) == LMQ_JSON_STRING) jset_s(m, "tool_call_id", lmq_json_string(id, NULL));
                lmq_json_object_set(m, "content", lmq_json_new_string(txt ? txt : "", txt ? strlen(txt) : 0)); free(txt); lmq_json_array_push(msgs, m);
            }
        }
    } else { snprintf(err, en, "input must be a string or an array"); lmq_json_free(o); lmq_json_free(msgs); free(pending_reasoning); return NULL; }
    free(pending_reasoning);
    lmq_json_object_set(o, "messages", msgs);
    const lmq_json *at = lmq_json_get(a, "tools");
    if (at && lmq_json_get_type(at) == LMQ_JSON_ARRAY) {
        lmq_json *ts = lmq_json_new_array();
        for (size_t i = 0; i < lmq_json_size(at); i++) {
            const lmq_json *t = lmq_json_at(at, i), *ty = lmq_json_get(t, "type"), *nm = lmq_json_get(t, "name"), *ds = lmq_json_get(t, "description"), *pa = lmq_json_get(t, "parameters");
            if (!ty || strcmp(lmq_json_string(ty, NULL), "function") || !nm || lmq_json_get_type(nm) != LMQ_JSON_STRING) continue;
            lmq_json *w = lmq_json_new_object(), *fn = lmq_json_new_object();
            jset_s(fn, "name", lmq_json_string(nm, NULL)); jset_s(fn, "description", ds && lmq_json_get_type(ds) == LMQ_JSON_STRING ? lmq_json_string(ds, NULL) : "");
            if (pa) { lmq_json *cp = json_clone(pa); if (cp) lmq_json_object_set(fn, "parameters", cp); }
            jset_s(w, "type", "function"); lmq_json_object_set(w, "function", fn); lmq_json_array_push(ts, w);
        }
        if (lmq_json_size(ts)) lmq_json_object_set(o, "tools", ts); else lmq_json_free(ts);
    }
    if ((v = lmq_json_get(a, "tool_choice")) && lmq_json_get_type(v) == LMQ_JSON_STRING && !strcmp(lmq_json_string(v, NULL), "none")) jset_s(o, "tool_choice", "none");
    if ((v = lmq_json_get(a, "max_output_tokens")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) jset_i(o, "max_tokens", (int64_t)lmq_json_number(v));
    static const char *copy[] = { "stream", "temperature", "top_p" };
    for (size_t i = 0; i < sizeof copy / sizeof *copy; i++) if ((v = lmq_json_get(a, copy[i]))) { lmq_json *cp = json_clone(v); if (cp) lmq_json_object_set(o, copy[i], cp); }
    if ((v = lmq_json_get(a, "reasoning")) && lmq_json_get_type(v) == LMQ_JSON_OBJECT && (v = lmq_json_get(v, "effort")) && lmq_json_get_type(v) == LMQ_JSON_STRING) jset_s(o, "reasoning_effort", lmq_json_string(v, NULL));
    return o;
}

/* ---- Anthropic Messages request -> the OpenAI-format request the rest of the server handles ---- */
static char *blocks_text(const lmq_json *c) {      /* tool_result content: a string or text blocks */
    return flatten_content(c);
}
static lmq_json *jstr_n(const char *s, size_t n) { return lmq_json_new_string(s, n); }

static lmq_json *anthropic_to_openai(const lmq_json *a, char *err, size_t en) {
    lmq_json *o = lmq_json_new_object(), *msgs = lmq_json_new_array(); const lmq_json *v;
    if ((v = lmq_json_get(a, "system")) && lmq_json_get_type(v) != LMQ_JSON_NULL) {
        char *t = flatten_content(v);
        if (t && t[0]) { lmq_json *m = lmq_json_new_object(); lmq_json_object_set(m, "role", jstr_n("system", 6)); lmq_json_object_set(m, "content", jstr_n(t, strlen(t))); lmq_json_array_push(msgs, m); }
        free(t);
    }
    const lmq_json *am = lmq_json_get(a, "messages");
    if (!am || lmq_json_get_type(am) != LMQ_JSON_ARRAY || !lmq_json_size(am)) { snprintf(err, en, "messages must be a non-empty array"); lmq_json_free(o); lmq_json_free(msgs); return NULL; }
    for (size_t i = 0; i < lmq_json_size(am); i++) {
        const lmq_json *m = lmq_json_at(am, i), *r = lmq_json_get(m, "role"), *c = lmq_json_get(m, "content");
        if (!r || lmq_json_get_type(r) != LMQ_JSON_STRING) { snprintf(err, en, "messages[%zu] needs a role", i); lmq_json_free(o); lmq_json_free(msgs); return NULL; }
        const char *role = lmq_json_string(r, NULL);
        if (c && lmq_json_get_type(c) == LMQ_JSON_STRING) { lmq_json *x = lmq_json_new_object(); lmq_json_object_set(x, "role", jstr_n(role, strlen(role))); size_t l; const char *t = lmq_json_string(c, &l); lmq_json_object_set(x, "content", jstr_n(t, l)); lmq_json_array_push(msgs, x); continue; }
        if (!c || lmq_json_get_type(c) != LMQ_JSON_ARRAY) continue;
        /* blocks: tool results become tool messages (first), text and images the user message; for the assistant, thinking, text and tool_use */
        char *text = NULL; size_t tl = 0; char *reasoning = NULL; size_t rl = 0; lmq_json *calls = NULL;
        for (size_t k = 0; k < lmq_json_size(c); k++) {
            const lmq_json *b = lmq_json_at(c, k), *ty = lmq_json_get(b, "type"); const char *t = ty && lmq_json_get_type(ty) == LMQ_JSON_STRING ? lmq_json_string(ty, NULL) : "";
            if (!strcmp(t, "tool_result")) {
                const lmq_json *id = lmq_json_get(b, "tool_use_id"); char *rt = blocks_text(lmq_json_get(b, "content"));
                lmq_json *x = lmq_json_new_object(); lmq_json_object_set(x, "role", jstr_n("tool", 4));
                if (id && lmq_json_get_type(id) == LMQ_JSON_STRING) lmq_json_object_set(x, "tool_call_id", jstr_n(lmq_json_string(id, NULL), strlen(lmq_json_string(id, NULL))));
                const lmq_json *ie = lmq_json_get(b, "is_error"); const bool bad = ie && lmq_json_get_type(ie) == LMQ_JSON_BOOL && lmq_json_bool(ie);
                if (bad) { char *w = malloc(strlen(rt ? rt : "") + 16); sprintf(w, "Error: %s", rt ? rt : ""); free(rt); rt = w; }
                lmq_json_object_set(x, "content", jstr_n(rt ? rt : "", rt ? strlen(rt) : 0)); free(rt); lmq_json_array_push(msgs, x);
            } else if (!strcmp(t, "text") || !strcmp(t, "image") || !strcmp(t, "document")) {
                const lmq_json *tx = lmq_json_get(b, "text"); const char *piece = "[image omitted: this server runs text only]"; size_t pl = strlen(piece);
                if (tx && lmq_json_get_type(tx) == LMQ_JSON_STRING) piece = lmq_json_string(tx, &pl); else if (strcmp(t, "text")) { piece = "[non-text content omitted]"; pl = strlen(piece); }
                char *nb = realloc(text, tl + pl + 2); if (!nb) continue; text = nb; if (tl) text[tl++] = '\n'; memcpy(text + tl, piece, pl); tl += pl; text[tl] = 0;
            } else if (!strcmp(t, "thinking")) {
                const lmq_json *tx = lmq_json_get(b, "thinking"); if (tx && lmq_json_get_type(tx) == LMQ_JSON_STRING) { size_t pl; const char *piece = lmq_json_string(tx, &pl); char *nb = realloc(reasoning, rl + pl + 1); if (nb) { reasoning = nb; memcpy(reasoning + rl, piece, pl); rl += pl; reasoning[rl] = 0; } }
            } else if (!strcmp(t, "tool_use")) {
                const lmq_json *id = lmq_json_get(b, "id"), *nm = lmq_json_get(b, "name"), *in = lmq_json_get(b, "input");
                if (!calls) calls = lmq_json_new_array();
                lmq_json *tc = lmq_json_new_object(), *fn = lmq_json_new_object(); char *args = in ? lmq_json_dump_compact(in, NULL) : NULL;
                if (id && lmq_json_get_type(id) == LMQ_JSON_STRING) lmq_json_object_set(tc, "id", jstr_n(lmq_json_string(id, NULL), strlen(lmq_json_string(id, NULL))));
                lmq_json_object_set(tc, "type", jstr_n("function", 8));
                if (nm && lmq_json_get_type(nm) == LMQ_JSON_STRING) lmq_json_object_set(fn, "name", jstr_n(lmq_json_string(nm, NULL), strlen(lmq_json_string(nm, NULL))));
                lmq_json_object_set(fn, "arguments", jstr_n(args ? args : "{}", args ? strlen(args) : 2)); free(args);
                lmq_json_object_set(tc, "function", fn); lmq_json_array_push(calls, tc);
            }
        }
        if (text || reasoning || calls) {
            lmq_json *x = lmq_json_new_object(); lmq_json_object_set(x, "role", jstr_n(role, strlen(role)));
            lmq_json_object_set(x, "content", jstr_n(text ? text : "", text ? strlen(text) : 0));
            if (reasoning) lmq_json_object_set(x, "reasoning_content", jstr_n(reasoning, rl));
            if (calls) { lmq_json_object_set(x, "tool_calls", calls); calls = NULL; }
            lmq_json_array_push(msgs, x);
        }
        free(text); free(reasoning); lmq_json_free(calls);
    }
    lmq_json_object_set(o, "messages", msgs);
    const lmq_json *at = lmq_json_get(a, "tools");
    if (at && lmq_json_get_type(at) == LMQ_JSON_ARRAY && lmq_json_size(at)) {
        lmq_json *ts = lmq_json_new_array();
        for (size_t i = 0; i < lmq_json_size(at); i++) {
            const lmq_json *t = lmq_json_at(at, i), *nm = lmq_json_get(t, "name"), *ds = lmq_json_get(t, "description"), *sc = lmq_json_get(t, "input_schema");
            if (!nm || lmq_json_get_type(nm) != LMQ_JSON_STRING) continue;
            lmq_json *w = lmq_json_new_object(), *fn = lmq_json_new_object();
            lmq_json_object_set(fn, "name", jstr_n(lmq_json_string(nm, NULL), strlen(lmq_json_string(nm, NULL))));
            lmq_json_object_set(fn, "description", ds && lmq_json_get_type(ds) == LMQ_JSON_STRING ? jstr_n(lmq_json_string(ds, NULL), strlen(lmq_json_string(ds, NULL))) : jstr_n("", 0));
            if (sc) { char *d = lmq_json_dump_compact(sc, NULL); lmq_json *cp = d ? lmq_json_parse(d, strlen(d), NULL, 0) : NULL; free(d); if (cp) lmq_json_object_set(fn, "parameters", cp); }
            lmq_json_object_set(w, "type", jstr_n("function", 8)); lmq_json_object_set(w, "function", fn); lmq_json_array_push(ts, w);
        }
        lmq_json_object_set(o, "tools", ts);
    }
    if ((v = lmq_json_get(a, "tool_choice")) && lmq_json_get_type(v) == LMQ_JSON_OBJECT) { const lmq_json *ty = lmq_json_get(v, "type"); if (ty && lmq_json_get_type(ty) == LMQ_JSON_STRING && !strcmp(lmq_json_string(ty, NULL), "none")) lmq_json_object_set(o, "tool_choice", jstr_n("none", 4)); }
    static const char *copy[] = { "stream", "temperature", "top_p", "top_k", "max_tokens" };
    for (size_t i = 0; i < sizeof copy / sizeof *copy; i++) if ((v = lmq_json_get(a, copy[i]))) { char *d = lmq_json_dump_compact(v, NULL); lmq_json *cp = d ? lmq_json_parse(d, strlen(d), NULL, 0) : NULL; free(d); if (cp) lmq_json_object_set(o, copy[i], cp); }
    if ((v = lmq_json_get(a, "stop_sequences")) && lmq_json_get_type(v) == LMQ_JSON_ARRAY) { char *d = lmq_json_dump_compact(v, NULL); lmq_json *cp = d ? lmq_json_parse(d, strlen(d), NULL, 0) : NULL; free(d); if (cp) lmq_json_object_set(o, "stop", cp); }
    if ((v = lmq_json_get(a, "thinking")) && lmq_json_get_type(v) == LMQ_JSON_OBJECT) { const lmq_json *ty = lmq_json_get(v, "type"); if (ty && lmq_json_get_type(ty) == LMQ_JSON_STRING && !strcmp(lmq_json_string(ty, NULL), "disabled")) lmq_json_object_set(o, "reasoning_effort", jstr_n("none", 4)); else if (ty && lmq_json_get_type(ty) == LMQ_JSON_STRING && !strcmp(lmq_json_string(ty, NULL), "enabled")) {   /* budget_tokens picks the effort */
            const lmq_json *bt = lmq_json_get(v, "budget_tokens"); const double b = bt && lmq_json_get_type(bt) == LMQ_JSON_NUMBER ? lmq_json_number(bt) : 0;
            lmq_json_object_set(o, "reasoning_effort", jstr(b <= 0 ? "high" : b <= 4096 ? "low" : b <= 24000 ? "high" : "xhigh")); if (b > 0) jset_i(o, "thinking_budget", (int64_t)b); } }
    if ((v = lmq_json_get(a, "output_config")) && lmq_json_get_type(v) == LMQ_JSON_OBJECT && (v = lmq_json_get(v, "effort")) && lmq_json_get_type(v) == LMQ_JSON_STRING && !lmq_json_get(o, "reasoning_effort")) lmq_json_object_set(o, "reasoning_effort", jstr(lmq_json_string(v, NULL)));
    return o;
}

static void handle_chat(server *S, int fd, const request *rq, int api, bool count_only) {
    char err[400] = "";
    lmq_json *req = lmq_json_parse(rq->body, rq->body_len, err, sizeof err);
    if (req && api == 2 && lmq_json_get_type(req) == LMQ_JSON_OBJECT) { lmq_json *oa = responses_to_openai(req, err, sizeof err); lmq_json_free(req); req = oa; if (!req) { send_error(fd, 400, "invalid_request_error", NULL, err); return; } }
    if (req && api == 1 && lmq_json_get_type(req) == LMQ_JSON_OBJECT) { lmq_json *oa = anthropic_to_openai(req, err, sizeof err); lmq_json_free(req); req = oa; if (!req) { send_error(fd, 400, "invalid_request_error", NULL, err); return; } }
    if (!req || lmq_json_get_type(req) != LMQ_JSON_OBJECT) { send_error(fd, 400, "invalid_request_error", NULL, req ? "the body must be a JSON object" : err); lmq_json_free(req); return; }
    const lmq_json *msgs = lmq_json_get(req, "messages");
    if (!msgs || lmq_json_get_type(msgs) != LMQ_JSON_ARRAY || lmq_json_size(msgs) == 0) { send_error(fd, 400, "invalid_request_error", NULL, "messages must be a non-empty array"); lmq_json_free(req); return; }

    /* options */
    const lmq_serve_config *cfg = S->cfg;
    lmq_sampler smp = cfg->sampler; int max_tokens = cfg->max_tokens; int think = cfg->think; const char *effort = cfg->effort ? cfg->effort : "low";
    bool stream = false, include_usage = false; const lmq_json *v;
    if ((v = lmq_json_get(req, "stream")) && lmq_json_get_type(v) == LMQ_JSON_BOOL) stream = lmq_json_bool(v);
    if ((v = lmq_json_get(req, "stream_options")) && (v = lmq_json_get(v, "include_usage")) && lmq_json_get_type(v) == LMQ_JSON_BOOL) include_usage = lmq_json_bool(v);
    if ((v = lmq_json_get(req, "temperature")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) smp.temp = (float)lmq_json_number(v);
    if ((v = lmq_json_get(req, "top_p")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) smp.top_p = (float)lmq_json_number(v);
    if ((v = lmq_json_get(req, "top_k")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) smp.top_k = (int)lmq_json_number(v);
    if (smp.top_k > 1024) smp.top_k = 1024;
    if ((v = lmq_json_get(req, "max_completion_tokens")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) max_tokens = (int)lmq_json_number(v);
    else if ((v = lmq_json_get(req, "max_tokens")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) max_tokens = (int)lmq_json_number(v);
    if (max_tokens < 1) max_tokens = 1;
    if (S->warm) max_tokens = 1;                              /* lmq warm-up only wants the prompt read and the snapshot saved; thinking and effort stay as they are, they are part of the prompt */
    if ((v = lmq_json_get(req, "seed")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) lmq_rng_seed((uint64_t)lmq_json_number(v));
    if ((v = lmq_json_get(req, "reasoning_effort")) && lmq_json_get_type(v) == LMQ_JSON_STRING) {
        const char *e = lmq_json_string(v, NULL);
        if (!strcmp(e, "none") || !strcmp(e, "off")) think = 0;
        else if (!strcmp(e, "minimal") || !strcmp(e, "low")) { think = 1; effort = "low"; }
        else if (!strcmp(e, "medium") || !strcmp(e, "high")) { think = 1; effort = "high"; }
        else if (!strcmp(e, "xhigh") || !strcmp(e, "max")) { think = 1; effort = "xhigh"; }
    }
    if ((v = lmq_json_get(req, "reasoning")) && lmq_json_get_type(v) == LMQ_JSON_OBJECT) {          /* OpenRouter style: reasoning { effort | enabled } */
        const lmq_json *ef = lmq_json_get(v, "effort"), *en = lmq_json_get(v, "enabled");
        if (en && lmq_json_get_type(en) == LMQ_JSON_BOOL && !lmq_json_bool(en)) think = 0;
        else if (ef && lmq_json_get_type(ef) == LMQ_JSON_STRING) { const char *e = lmq_json_string(ef, NULL); if (!strcmp(e, "none") || !strcmp(e, "off")) think = 0; else if (!strcmp(e, "minimal") || !strcmp(e, "low")) { think = 1; effort = "low"; } else if (!strcmp(e, "medium") || !strcmp(e, "high")) { think = 1; effort = "high"; } else if (!strcmp(e, "xhigh") || !strcmp(e, "max")) { think = 1; effort = "xhigh"; } }
    }
    if ((v = lmq_json_get(req, "thinking"))) {                                                         /* z.ai / DeepSeek style: thinking { type } or a bare string */
        const lmq_json *ty = lmq_json_get_type(v) == LMQ_JSON_OBJECT ? lmq_json_get(v, "type") : v;
        if (ty && lmq_json_get_type(ty) == LMQ_JSON_STRING) { const char *t = lmq_json_string(ty, NULL); if (!strcmp(t, "disabled") || !strcmp(t, "none") || !strcmp(t, "off")) think = 0; else if (!strcmp(t, "enabled")) think = 1; }
    }
    if ((v = lmq_json_get(req, "enable_thinking")) && lmq_json_get_type(v) == LMQ_JSON_BOOL) think = lmq_json_bool(v) ? 1 : 0;   /* top-level form (pi thinkingFormat "qwen", vLLM-style clients) */
    if ((v = lmq_json_get(req, "chat_template_kwargs")) && (v = lmq_json_get(v, "enable_thinking")) && lmq_json_get_type(v) == LMQ_JSON_BOOL) think = lmq_json_bool(v) ? 1 : 0;
    /* repetition control: a request's own penalties apply to the whole reply; without them a mild default applies while the model thinks */
    float rep_pen = 1.0f, pres_pen = 0, freq_pen = 0; bool rep_set = false; int think_budget = -1;
    if ((v = lmq_json_get(req, "repeat_penalty")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) { rep_pen = (float)lmq_json_number(v); rep_set = true; }
    if ((v = lmq_json_get(req, "repetition_penalty")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) { rep_pen = (float)lmq_json_number(v); rep_set = true; }
    if ((v = lmq_json_get(req, "presence_penalty")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) { pres_pen = (float)lmq_json_number(v); rep_set = true; }
    if ((v = lmq_json_get(req, "frequency_penalty")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) { freq_pen = (float)lmq_json_number(v); rep_set = true; }
    if (rep_pen < 0.5f || rep_pen > 2.0f) rep_pen = 1.0f;
    if (pres_pen < -2 || pres_pen > 2) pres_pen = 0;
    if (freq_pen < -2 || freq_pen > 2) freq_pen = 0;
    static const char *const tb_keys[] = { "thinking_budget", "thinking_token_budget", "max_thinking_tokens", "reasoning_max_tokens" };
    for (size_t i = 0; i < sizeof tb_keys / sizeof *tb_keys; i++) if ((v = lmq_json_get(req, tb_keys[i])) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) think_budget = (int)lmq_json_number(v);
    if ((v = lmq_json_get(req, "reasoning")) && lmq_json_get_type(v) == LMQ_JSON_OBJECT && (v = lmq_json_get(v, "max_tokens")) && lmq_json_get_type(v) == LMQ_JSON_NUMBER) think_budget = (int)lmq_json_number(v);
    if (think_budget == 0) think = 0;                                     /* a budget of zero means no thinking at all */
    char *stops[MAX_STOPS]; size_t n_stops = 0;
    if ((v = lmq_json_get(req, "stop"))) {
        if (lmq_json_get_type(v) == LMQ_JSON_STRING) { size_t l; const char *s = lmq_json_string(v, &l); if (l) stops[n_stops++] = dup_range(s, l); }
        else if (lmq_json_get_type(v) == LMQ_JSON_ARRAY) for (size_t i = 0; i < lmq_json_size(v) && n_stops < MAX_STOPS; i++) { const lmq_json *e = lmq_json_at(v, i); if (lmq_json_get_type(e) == LMQ_JSON_STRING) { size_t l; const char *s = lmq_json_string(e, &l); if (l) stops[n_stops++] = dup_range(s, l); } }
    }

    /* tools */
    char **schemas = NULL; size_t ns = 0;
    const lmq_json *tools = lmq_json_get(req, "tools"), *tc = lmq_json_get(req, "tool_choice");
    const bool tools_off = tc && lmq_json_get_type(tc) == LMQ_JSON_STRING && !strcmp(lmq_json_string(tc, NULL), "none");
    if (tools && lmq_json_get_type(tools) == LMQ_JSON_ARRAY && lmq_json_size(tools) && !tools_off) {
        schemas = calloc(lmq_json_size(tools), sizeof *schemas);
        for (size_t i = 0; schemas && i < lmq_json_size(tools); i++) { char *d = lmq_json_dump(lmq_json_at(tools, i), NULL); if (d) schemas[ns++] = d; }
    }

    /* conversation -> prompt tokens */
    lmq_conv *conv = lmq_conv_new();
    bool ok = conv && build_conv(msgs, conv, err, sizeof err);
    lmq_chat_opts opts = lmq_chat_default_opts();
    opts.enable_thinking = think ? 1 : 0; opts.reasoning_effort = think ? effort : NULL;
    opts.tools = (const char *const *)schemas; opts.n_tools = ns;
    int64_t np = -1;
    if (ok) { size_t nm; const lmq_chat_msg *mm = lmq_conv_messages(conv, &nm); np = lmq_chat_render(S->tok, mm, nm, &opts, S->ids, S->window); }
    if (!ok || np < 0 || np >= (int64_t)S->window - 1) {
        char msg[600];
        if (!ok) snprintf(msg, sizeof msg, "%s", err);
        else if (np == LMQ_TOK_ERR_SMALL || np >= (int64_t)S->window - 1) snprintf(msg, sizeof msg, "This conversation is longer than the %u-token context window.", S->window);
        else snprintf(msg, sizeof msg, "The conversation cannot be rendered (error %lld).", (long long)np);
        if (api == 1 && ok && (np == LMQ_TOK_ERR_SMALL || np >= (int64_t)S->window - 1)) snprintf(msg, sizeof msg, "prompt is too long: more than %u tokens > %u maximum", S->window, S->window);
        send_error(fd, 400, "invalid_request_error", ok && (np == LMQ_TOK_ERR_SMALL || np >= (int64_t)S->window - 1) ? "context_length_exceeded" : NULL, msg);
        goto cleanup;
    }
    size_t npr = (size_t)np;
    if (count_only) { lmq_json *r = lmq_json_new_object(); lmq_json_object_set(r, "input_tokens", lmq_json_new_int((int64_t)npr)); send_json_obj(fd, 200, r); goto cleanup; }
    adopt_generated(S, &npr);
    int budget = max_tokens; if ((size_t)budget > S->window - npr) budget = (int)(S->window - npr);

    char id[64]; gen_id(id, sizeof id, api == 1 ? "msg_" : api == 2 ? "resp_" : "chatcmpl-", ++S->n_requests);
    out_ctx o = { fd, stream, true, id, S->model_name, (long)time(NULL), false, 0, api, -1, -1, NULL, 0, "", NULL, 0, 0 };
    if (stream) {
        char head[400]; int k = snprintf(head, sizeof head, "HTTP/1.1 200 OK\r\n%sContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n", CORS);
        if (!send_all(fd, head, (size_t)k)) goto cleanup;
        if (api == 2) {
            lmq_json *e = lmq_json_new_object(); lmq_json_object_set(e, "response", r_response(&o, "in_progress", NULL, NULL)); revent(&o, "response.created", e);
            e = lmq_json_new_object(); lmq_json_object_set(e, "response", r_response(&o, "in_progress", NULL, NULL)); revent(&o, "response.in_progress", e);
        } else if (api == 1) {
            lmq_json *j = jobj_type("message_start"), *m = lmq_json_new_object(), *u = lmq_json_new_object();
            lmq_json_object_set(m, "id", jstr(id)); lmq_json_object_set(m, "type", jstr("message")); lmq_json_object_set(m, "role", jstr("assistant")); lmq_json_object_set(m, "model", jstr(o.model));
            lmq_json_object_set(m, "content", lmq_json_new_array()); lmq_json_object_set(m, "stop_reason", lmq_json_new_null()); lmq_json_object_set(m, "stop_sequence", lmq_json_new_null());
            lmq_json_object_set(u, "input_tokens", lmq_json_new_int((int64_t)npr)); lmq_json_object_set(u, "output_tokens", lmq_json_new_int(1)); lmq_json_object_set(m, "usage", u);
            lmq_json_object_set(j, "message", m); aevent(&o, "message_start", j);
        } else {
            size_t len; char *c = make_chunk(id, o.created, o.model, "assistant", "content", "", 0, NULL, NULL, &len);
            if (c) { sse(&o, c, len); free(c); }
        }
    }

    /* ---- prompt: continue the live session, or restore a checkpoint / snapshot and read the rest ---- */
    { char tg[130]; tool_tag(S, rq->ua, tg, sizeof tg); for (char *q = tg; *q; q++) if (*q == '@') *q = ' '; snprintf(S->who, sizeof S->who, "request from %s", tg[0] ? tg : "a client"); }
    const double tp = now(); write_progress(S, "read", 0, 0);
    size_t cp = common_prefix(S->fed, S->nfed, S->ids, npr);
    const bool live = S->s && cp == S->nfed && S->nfed < npr;
    const char *how = "continued";
    if (!live) {
        drop_session(S);
        S->s = lmq_session_new(S->m);
        if (!S->s) { if (stream) { /* headers are out already */ } else send_error(fd, 500, "server_error", NULL, "out of memory"); goto cleanup; }
        how = "fresh";
        const size_t ckn = cfg->checkpoints && S->ck_n >= 1 && S->ck_n < npr && !memcmp(S->ck_ids, S->ids, S->ck_n * sizeof *S->ids) ? S->ck_n : 0;
        const size_t gn = grid_on(S) ? grid_find(S, S->ids, npr - 1, ckn) : 0;
        if (gn > ckn) {
            char path[1500]; grid_path(S, prefix_hash(S->m, S->ids, gn), gn, path, sizeof path); const double ts = now();
            if (lmq_session_load(S->s, path)) { memcpy(S->fed, S->ids, gn * sizeof *S->fed); S->nfed = gn; how = "snapshot"; utimes(path, NULL); if (gn >= 8192) fprintf(stderr, "  session restored from a snapshot (%zu tokens, %.2f s)\n", gn, now() - ts); }
            else { lmq_session_free(S->s); S->s = lmq_session_new(S->m); if (!S->s) goto cleanup; remove(path); }
        }
        char tpath[1500]; const size_t tn = cfg->checkpoints && S->have_sdir ? tail_find(S, S->ids, npr - 1, gn > ckn ? gn : ckn, tpath, sizeof tpath) : 0;
        if (tn > 0 && S->nfed < tn) {
            const double ts = now();
            if (S->nfed > 0) { lmq_session_free(S->s); S->s = lmq_session_new(S->m); S->nfed = 0; if (!S->s) goto cleanup; }
            if (lmq_session_load(S->s, tpath)) { memcpy(S->fed, S->ids, tn * sizeof *S->fed); S->nfed = tn; how = "tail"; utimes(tpath, NULL); fprintf(stderr, "  session restored from the end of an earlier prompt (%zu tokens, %.2f s)\n", tn, now() - ts); }
            else { lmq_session_free(S->s); S->s = lmq_session_new(S->m); S->nfed = 0; if (!S->s) goto cleanup; remove(tpath); }
        }
        if (S->nfed == 0 && ckn && access(S->ck_path, R_OK) == 0) {
            if (lmq_session_load(S->s, S->ck_path)) { memcpy(S->fed, S->ids, S->ck_n * sizeof *S->fed); S->nfed = S->ck_n; how = "checkpoint"; }
            else { lmq_session_free(S->s); S->s = lmq_session_new(S->m); if (!S->s) goto cleanup; }
        }
    }
    size_t reused = S->nfed;
    int failed = PF_OK;
    /* system prompt and tools snapshot (everything before the first user turn) */
    if (strcmp(how, "continued") && cfg->snapshots && S->have_sdir && lmq_model_snapshot_id(S->m)) {      /* also after a grid or checkpoint restore: the snapshot may reach further */
        const int32_t im_start = lmq_tokenizer_find(S->tok, "<|im_start|>", 12); int32_t uid[4]; const int64_t un = lmq_tokenizer_encode_plain(S->tok, "user", 4, uid, 4);
        size_t pfx = 0;
        for (size_t q = 1; q + 1 < npr && un > 0; q++) if (S->ids[q] == im_start && S->ids[q + 1] == uid[0]) { pfx = q; break; }
        if (pfx >= 32 && pfx < npr - 1 && pfx > S->nfed) {
            char path[1500]; snprintf(path, sizeof path, "%s/%016llx.lmqsnap", S->sdir, (unsigned long long)prefix_hash(S->m, S->ids, pfx));
            FILE *f = fopen(path, "rb"); const double ts = now();
            if (f) { fclose(f);
                if (S->nfed > 0) { lmq_session_free(S->s); S->s = lmq_session_new(S->m); S->nfed = 0; if (!S->s) goto cleanup; }      /* a snapshot loads into an empty session */
                if (lmq_session_load(S->s, path)) { memcpy(S->fed, S->ids, pfx * sizeof *S->fed); S->nfed = pfx; reused = pfx; how = "snapshot"; if (pfx >= 1500) { S->snap_events++; snprintf(S->snap_action, sizeof S->snap_action, "restored"); S->snap_tokens = pfx; } utimes(path, NULL); { char tag[130]; tool_tag(S, rq->ua, tag, sizeof tag); if (tag[0]) { char *at = strchr(tag, '@'); if (at) *at = 0; lmq_snap_register(S->sdir, S->model_dir, tag, at ? at + 1 : "", (unsigned long long)prefix_hash(S->m, S->ids, pfx), pfx); } } fprintf(stderr, "  system prompt and tools restored from a snapshot (%zu tokens, %.2f s)\n", pfx, now() - ts); }
                else { lmq_session_free(S->s); S->s = lmq_session_new(S->m); if (!S->s) goto cleanup; S->nfed = 0; reused = 0; how = "fresh"; }
            } else {
                failed = prefill_to(S, S->ids, pfx, &o, tp, npr);
                if (failed == PF_OK) { if (lmq_session_save(S->s, path)) { char tag[130]; tool_tag(S, rq->ua, tag, sizeof tag); lmq_snap_prune(S->sdir, 16); if (pfx >= 1500) { S->snap_events++; snprintf(S->snap_action, sizeof S->snap_action, "saved"); S->snap_tokens = pfx; }
                    if (tag[0]) { char *at = strchr(tag, '@'); if (at) *at = 0; lmq_snap_register(S->sdir, S->model_dir, tag, at ? at + 1 : "", (unsigned long long)prefix_hash(S->m, S->ids, pfx), pfx); }
                    fprintf(stderr, "\n  snapshot of the first %zu tokens saved%s%s\n", pfx, tag[0] ? " for " : "", tag[0] ? tag : ""); } }
            }
        }
    }
    const size_t from = S->nfed;
    if (failed == PF_OK) failed = prefill_to(S, S->ids, npr - 1, &o, tp, npr - from);
    if (failed == PF_OK && cfg->checkpoints && npr - 1 >= CHECKPOINT_MIN_TOKENS && !(S->ck_n == npr - 1 && !memcmp(S->ck_ids, S->ids, S->ck_n * sizeof *S->ids))) {
        const double ts = now();
        char tp[1500]; tail_path(S, prefix_hash(S->m, S->ids, npr - 1), npr - 1, tp, sizeof tp);
        if (lmq_session_save(S->s, tp)) { snprintf(S->ck_path, sizeof S->ck_path, "%s", tp); lmq_snap_prune_ext(S->sdir, ".lmqtail", 3); memcpy(S->ck_ids, S->ids, (npr - 1) * sizeof *S->ids); S->ck_n = npr - 1; if (npr - 1 > 4096) fprintf(stderr, "\n  checkpoint at %zu tokens (%.2f s)\n", npr - 1, now() - ts); }
        else { remove(tp); S->ck_n = 0; }
    }
    if (failed == PF_OK) {
        if (lmq_forward(S->m, S->s, (uint32_t)S->ids[npr - 1], S->full, S->logits)) S->fed[S->nfed++] = S->ids[npr - 1]; else failed = PF_FAIL;
    }
    if (failed == PF_ABORT) { fprintf(stderr, "\n  %s: client left during the prompt (%zu of %zu tokens kept for the retry)\n", id, S->nfed, npr); goto cleanup; }
    if (failed) {
        drop_session(S);
        if (!stream) send_error(fd, 500, "server_error", NULL, "the model failed while reading the prompt");
        goto cleanup;
    }
    const double prefill_s = now() - tp;

    /* ---- generate ---- */
    size_t rcap = 1 << 16, rl = 0; char *reply = malloc(rcap); splitter sp = { think ? 0 : 1, 0, false };
    if (!reply) { drop_session(S); goto cleanup; }
    int gen = 0; bool hit_stop = false, hit_eos = false, gone = false;
    ts_ctx tsc; memset(&tsc, 0, sizeof tsc); const lmq_ts_events tsev = { tsx_start, tsx_args, tsx_end }; lmq_toolstream *ts = NULL; size_t tstart = 0;
    const double tg = now();
    S->gen_a = S->nfed;
    /* thinking limit: a request's budget, else by effort; never more than half of the reply budget. Past it, or when the thinking goes round in circles, the block is closed for the model. */
    int tcap = think_budget >= 0 ? think_budget : !strcmp(effort, "xhigh") ? 24576 : !strcmp(effort, "high") ? 8192 : 2048;
    if (budget < 256) tcap = 1 << 30; else if (tcap > budget / 2) tcap = budget / 2;          /* a tiny reply budget is left alone */
    int32_t forced[48]; int nforced = 0, fi = 0, think_tokens = 0; bool think_cut = false, loop_cut = false; int boost_until = 0;
    const int32_t keep_ids[2] = { S->stop_id, S->eos_id };
    for (; gen < budget; gen++) {
        if ((gen & 7) == 0 && o.alive && peer_closed(fd)) o.alive = false;      /* the client left: stop writing a reply nobody reads */
        if (g_stop || !o.alive) { gone = true; break; }
        const bool thinking_now = think && sp.phase == 0 && !memmem(reply, rl, "</think>", 8);
        uint32_t next;
        if (fi < nforced) next = (uint32_t)forced[fi++];
        else {
            const size_t ng = S->nfed - S->gen_a, win = ng > 512 ? 512 : ng;
            if (rep_set) lmq_penalize(S->logits, S->vocab, S->fed + S->nfed - win, win, rep_pen, pres_pen, freq_pen, keep_ids, 2);
            else if (thinking_now) lmq_penalize(S->logits, S->vocab, S->fed + S->nfed - win, win, 1.08f, 0, 0, keep_ids, 2);
            else if (sp.phase == 1) {                                                                                       /* answer text: light, code repeats legitimately; hard for a while after the text began to circle */
                if ((gen & 15) == 15 && gen >= boost_until) { const size_t b2 = lmq_is_looping(S->fed + S->gen_a, ng, 2); if (b2 >= 12) boost_until = gen + 192; }
                if (gen < boost_until) lmq_penalize(S->logits, S->vocab, S->fed + S->nfed - win, win, 1.25f, 0.5f, 0.05f, keep_ids, 2);
                else lmq_penalize(S->logits, S->vocab, S->fed + S->nfed - win, win, 1.04f, 0, 0, keep_ids, 2);
            }
            next = lmq_sample(&smp, S->logits, S->vocab, S->scratch, S->idx);
            if (thinking_now) {
                think_tokens++;
                const size_t g = S->nfed - S->gen_a;
                if (!think_cut && (think_tokens >= tcap || ((think_tokens & 15) == 0 && lmq_find_loop(S->fed + S->gen_a, g, 1, NULL, NULL)))) {
                    static const char close_txt[] = "\n\nThat is enough thinking; I will answer now.\n</think>\n\n";
                    const int64_t nf = lmq_tokenizer_encode(S->tok, close_txt, sizeof close_txt - 1, true, forced, sizeof forced / sizeof *forced);
                    if (nf > 0) { nforced = (int)nf; fi = 1; next = (uint32_t)forced[0]; think_cut = true; fprintf(stderr, "\n  %s: thinking cut after %d tokens (%s)\n", id, think_tokens, think_tokens >= tcap ? "limit" : "repeating itself"); }
                }
            }
        }
        if ((int32_t)next == S->stop_id || (int32_t)next == S->eos_id) { hit_eos = true; break; }
        if (!thinking_now && fi >= nforced && (gen & 15) == 15 && !loop_cut) {          /* the answer or a tool call going round in circles: end it */
            const size_t g = S->nfed - S->gen_a; size_t blk = 0, times = 0;
            const int lp = lmq_find_loop(S->fed + S->gen_a, g, sp.phase != 2, &blk, &times);
            if (lp) {
                if (lp == 1 && !stream) {                       /* keep one copy of the block; a streamed reply has gone out already and is left as it is */
                    char tb[256]; size_t drop = 0;
                    for (size_t k = 0; k < (times - 1) * blk; k++) { const int64_t pl = lmq_tokenizer_piece(S->tok, S->fed[S->nfed - 1 - k], true, tb, sizeof tb); if (pl > 0) drop += (size_t)pl; }
                    if (drop < rl) { rl -= drop; reply[rl] = 0; }
                }
                fprintf(stderr, "\n  %s: reply cut after %d tokens (%s)\n", id, gen, lp == 1 ? "the same block repeated" : "the text kept repeating itself"); loop_cut = true; hit_eos = true; break;          /* a deliberate end is a normal stop: clients such as pi print nothing for a reply that ends with "length" */
            }
        }
        char piece[256]; const int64_t pn = lmq_tokenizer_piece(S->tok, (int32_t)next, true, piece, sizeof piece);
        if (pn > 0) {
            if (rl + (size_t)pn + 1 > rcap) { rcap *= 2; char *nb = realloc(reply, rcap); if (!nb) { gone = true; break; } reply = nb; }
            memcpy(reply + rl, piece, (size_t)pn); rl += (size_t)pn; reply[rl] = 0;
            for (size_t k = 0; k < n_stops && !hit_stop; k++) { const size_t sl = strlen(stops[k]); if (rl >= sl && !memcmp(reply + rl - sl, stops[k], sl)) { rl -= sl; reply[rl] = 0; hit_stop = true; } }
            if (stream) split_poll(&sp, reply, rl, false, emit_delta, &o);
            if (stream && sp.phase == 2) {          /* a tool call is being written: pass it on as it comes */
                if (!ts) { tsc.o = &o; tsc.S = S; ts = lmq_ts_new((const char *const *)schemas, ns, &tsev, &tsc); tstart = sp.rs; }
                if (ts) lmq_ts_feed(ts, reply + tstart, rl - tstart, false);
            }
            if (hit_stop) break;
        }
        if (!lmq_forward(S->m, S->s, next, S->full, S->logits)) { fprintf(stderr, "\nforward failed while generating\n"); drop_session(S); gone = true; break; }
        S->fed[S->nfed++] = (int32_t)next;
    }
    const double gen_s = now() - tg;
    if (ts && !gone) lmq_ts_feed(ts, reply + tstart, rl - tstart, true);
    const bool streamed_calls = ts && lmq_ts_calls(ts) > 0;
    const bool length = !hit_stop && !hit_eos && !gone && gen >= budget;

    /* ---- the finished reply: reasoning, answer, tool calls ---- */
    if (!gone) {
        const char *te = memmem(reply, rl, "</think>", 8);
        char *reasoning = NULL, *answer;
        if (te) { size_t a = 0, b = (size_t)(te - reply); while (a < b && isspace((unsigned char)reply[a])) a++; while (b > a && isspace((unsigned char)reply[b - 1])) b--; reasoning = dup_range(reply + a, b - a); answer = dup_range(te + 8, rl - (size_t)(te + 8 - reply)); }
        else if (think) { reasoning = dup_range(reply, rl); answer = dup_range("", 0); }          /* cut off while still thinking */
        else answer = dup_range(reply, rl);
        lmq_parsed_call *calls = NULL; char *before = NULL; char perr[300] = "";
        int nc = answer ? lmq_chat_parse_tool_calls(answer, strlen(answer), (const char *const *)schemas, ns, &calls, &before, perr, sizeof perr) : 0;
        if (nc < 0) { fprintf(stderr, "  malformed tool call (%s); returned as text\n", perr); nc = 0; before = NULL; calls = NULL; }
        const char *content_src = nc > 0 && before ? before : answer ? answer : "";
        size_t ca = 0, cb = strlen(content_src); while (ca < cb && isspace((unsigned char)content_src[ca])) ca++; while (cb > ca && isspace((unsigned char)content_src[cb - 1])) cb--;
        const char *finish = nc > 0 || streamed_calls ? "tool_calls" : length ? "length" : "stop";

        lmq_json *tcj = nc > 0 ? lmq_json_new_array() : NULL;
        for (int i = 0; i < nc; i++) {
            char cid[40]; gen_id(cid, sizeof cid, "call_", S->n_requests * 64 + (unsigned long)i);
            lmq_json *t = lmq_json_new_object(), *f = lmq_json_new_object();
            lmq_json_object_set(t, "index", lmq_json_new_int(i)); lmq_json_object_set(t, "id", jstr(cid)); lmq_json_object_set(t, "type", jstr("function"));
            lmq_json_object_set(f, "name", jstr(calls[i].name)); lmq_json_object_set(f, "arguments", jstr(calls[i].arguments));
            lmq_json_object_set(t, "function", f); lmq_json_array_push(tcj, t);
        }
        if (api == 2) {
            char (*cids)[40] = nc > 0 ? calloc((size_t)nc, sizeof *cids) : NULL;
            for (int i = 0; i < nc; i++) gen_id(cids[i], sizeof cids[i], "call_", S->n_requests * 64 + (unsigned long)i);
            if (stream) {
                split_poll(&sp, reply, rl, true, emit_delta, &o);
                r_close(&o);
                for (int i = 0; i < nc && !streamed_calls; i++) { char fid[48]; snprintf(fid, sizeof fid, "fc_%s", cids[i] + 5); r_call(&o, fid, cids[i], calls[i].name, calls[i].arguments); }
                lmq_json *e = lmq_json_new_object(); lmq_json_object_set(e, "response", r_response(&o, "completed", o.items ? o.items : NULL, r_usage(npr, (size_t)gen, reused))); o.items = NULL;
                revent(&o, "response.completed", e);
            } else {
                lmq_json *out = lmq_json_new_array();
                if (reasoning && reasoning[0]) lmq_json_array_push(out, r_item_text("reasoning", "rs_0", reasoning, strlen(reasoning), true));
                if (cb > ca) lmq_json_array_push(out, r_item_text("message", "msg_0", content_src + ca, cb - ca, true));
                for (int i = 0; i < nc; i++) { char fid[48]; snprintf(fid, sizeof fid, "fc_%s", cids[i] + 5); lmq_json_array_push(out, r_item_call(fid, cids[i], calls[i].name, calls[i].arguments, true)); }
                send_json_obj(fd, 200, r_response(&o, "completed", out, r_usage(npr, (size_t)gen, reused)));
            }
            free(cids);
        } else if (api == 1) {
            const char *stop_reason = nc > 0 || streamed_calls ? "tool_use" : length ? "max_tokens" : hit_stop ? "stop_sequence" : "end_turn";
            char (*tids)[40] = nc > 0 ? calloc((size_t)nc, sizeof *tids) : NULL;
            for (int i = 0; i < nc; i++) gen_id(tids[i], sizeof tids[i], "toolu_", S->n_requests * 64 + (unsigned long)i);
            lmq_json *usage = lmq_json_new_object();
            if (stream) {
                split_poll(&sp, reply, rl, true, emit_delta, &o);
                a_close_block(&o);
                for (int i = 0; i < nc && !streamed_calls; i++) {
                    lmq_json *b = jobj_type("tool_use"); lmq_json_object_set(b, "id", jstr(tids[i])); lmq_json_object_set(b, "name", jstr(calls[i].name)); lmq_json_object_set(b, "input", lmq_json_new_object());
                    a_open_block(&o, b); o.blk_kind = 2;
                    a_delta(&o, "input_json_delta", "partial_json", calls[i].arguments, strlen(calls[i].arguments));
                    a_close_block(&o);
                }
                lmq_json *md = jobj_type("message_delta"), *d = lmq_json_new_object();
                lmq_json_object_set(d, "stop_reason", jstr(stop_reason)); lmq_json_object_set(d, "stop_sequence", lmq_json_new_null()); lmq_json_object_set(md, "delta", d);
                lmq_json_object_set(usage, "input_tokens", lmq_json_new_int((int64_t)npr)); lmq_json_object_set(usage, "output_tokens", lmq_json_new_int(gen)); lmq_json_object_set(usage, "cache_read_input_tokens", lmq_json_new_int((int64_t)reused));
                lmq_json_object_set(md, "usage", usage); aevent(&o, "message_delta", md);
                aevent(&o, "message_stop", jobj_type("message_stop"));
            } else {
                lmq_json *resp = lmq_json_new_object(), *content = lmq_json_new_array();
                if (reasoning && reasoning[0]) { lmq_json *b = jobj_type("thinking"); lmq_json_object_set(b, "thinking", jstr(reasoning)); lmq_json_object_set(b, "signature", jstr("")); lmq_json_array_push(content, b); }
                if (cb > ca) { lmq_json *b = jobj_type("text"); lmq_json_object_set(b, "text", lmq_json_new_string(content_src + ca, cb - ca)); lmq_json_array_push(content, b); }
                for (int i = 0; i < nc; i++) {
                    lmq_json *b = jobj_type("tool_use"); lmq_json *in = lmq_json_parse(calls[i].arguments, strlen(calls[i].arguments), NULL, 0);
                    lmq_json_object_set(b, "id", jstr(tids[i])); lmq_json_object_set(b, "name", jstr(calls[i].name)); lmq_json_object_set(b, "input", in ? in : lmq_json_new_object()); lmq_json_array_push(content, b);
                }
                lmq_json_object_set(resp, "id", jstr(id)); lmq_json_object_set(resp, "type", jstr("message")); lmq_json_object_set(resp, "role", jstr("assistant")); lmq_json_object_set(resp, "model", jstr(o.model));
                lmq_json_object_set(resp, "content", content); lmq_json_object_set(resp, "stop_reason", jstr(stop_reason)); lmq_json_object_set(resp, "stop_sequence", lmq_json_new_null());
                lmq_json_object_set(usage, "input_tokens", lmq_json_new_int((int64_t)npr)); lmq_json_object_set(usage, "output_tokens", lmq_json_new_int(gen)); lmq_json_object_set(usage, "cache_read_input_tokens", lmq_json_new_int((int64_t)reused));
                lmq_json_object_set(resp, "usage", usage); send_json_obj(fd, 200, resp);
            }
            free(tids);
        } else if (stream) {
            split_poll(&sp, reply, rl, true, emit_delta, &o);
            size_t len; char *c;
            if (tcj && !streamed_calls) { c = make_chunk(id, o.created, o.model, NULL, NULL, NULL, 0, tcj, NULL, &len); tcj = NULL; if (c) { sse(&o, c, len); free(c); } }
            c = make_chunk(id, o.created, o.model, NULL, NULL, NULL, 0, NULL, finish, &len); if (c) { sse(&o, c, len); free(c); }
            if (include_usage) {
                lmq_json *u = lmq_json_new_object(); lmq_json_object_set(u, "id", jstr(id)); lmq_json_object_set(u, "object", jstr("chat.completion.chunk")); lmq_json_object_set(u, "created", lmq_json_new_int(o.created)); lmq_json_object_set(u, "model", jstr(o.model));
                lmq_json_object_set(u, "choices", lmq_json_new_array()); lmq_json_object_set(u, "usage", usage_json(npr, (size_t)gen, reused));
                char *s = lmq_json_dump_compact(u, &len); if (s) { sse(&o, s, len); free(s); } lmq_json_free(u);
            }
            sse(&o, "[DONE]", 6);
        } else {
            lmq_json *resp = lmq_json_new_object(), *choices = lmq_json_new_array(), *choice = lmq_json_new_object(), *msg = lmq_json_new_object();
            lmq_json_object_set(msg, "role", jstr("assistant"));
            lmq_json_object_set(msg, "content", nc > 0 && cb == ca ? lmq_json_new_null() : lmq_json_new_string(content_src + ca, cb - ca));
            if (reasoning && reasoning[0]) lmq_json_object_set(msg, "reasoning_content", jstr(reasoning));
            if (tcj) { lmq_json_object_set(msg, "tool_calls", tcj); tcj = NULL; }
            lmq_json_object_set(choice, "index", lmq_json_new_int(0)); lmq_json_object_set(choice, "message", msg); lmq_json_object_set(choice, "finish_reason", jstr(finish));
            lmq_json_array_push(choices, choice);
            lmq_json_object_set(resp, "id", jstr(id)); lmq_json_object_set(resp, "object", jstr("chat.completion")); lmq_json_object_set(resp, "created", lmq_json_new_int(o.created));
            lmq_json_object_set(resp, "model", jstr(o.model)); lmq_json_object_set(resp, "choices", choices); lmq_json_object_set(resp, "usage", usage_json(npr, (size_t)gen, reused));
            send_json_obj(fd, 200, resp);
        }
        lmq_json_free(tcj);
        if (nc > 0) lmq_chat_free_calls(calls, nc, before); else free(before);
        free(reasoning); free(answer);
    }
    fprintf(stderr, "\r  %s %s: prompt %zu tokens (%zu reused, %s), read %zu in %.1f s; reply %d tokens in %.1f s (%.1f tok/s)%s\n",
            id, stream ? "stream" : "json", npr, reused, how, npr - reused, prefill_s, gen, gen_s, gen_s > 0 ? gen / gen_s : 0.0, gone ? " [client gone or stopped]" : "");
    lmq_ts_free(ts); free(reply); free(o.btxt); lmq_json_free(o.items);
cleanup:
    write_progress(S, "idle", S->nfed, S->nfed);
    for (size_t i = 0; i < n_stops; i++) free(stops[i]);
    if (schemas) { for (size_t i = 0; i < ns; i++) free(schemas[i]); free(schemas); }
    lmq_conv_free(conv); lmq_json_free(req);
}

static void handle_connection(server *S, int fd) {
    request rq; const int rc = read_request(fd, &rq);
    if (rc < 0) return;
    if (rc > 0) { send_error(fd, rc, "invalid_request_error", NULL, rc == 411 ? "chunked request bodies are not supported; send Content-Length" : rc == 413 ? "request body too large" : "bad request"); return; }
    if (S->loopback && rq.host[0]) {
        char h[200]; snprintf(h, sizeof h, "%s", rq.host); char *colon = h[0] == '[' ? strchr(h, ']') : strrchr(h, ':'); if (colon) { if (*colon == ']') colon[1] = 0; else *colon = 0; }
        if (strcmp(h, "127.0.0.1") && strcmp(h, "localhost") && strcmp(h, "[::1]")) { send_error(fd, 403, "invalid_request_error", NULL, "this server only answers requests addressed to localhost or 127.0.0.1"); free(rq.body); return; }
    }
    const char *path = rq.path; char *q = strchr(rq.path, '?'); if (q) *q = 0;
    if (!strcmp(rq.method, "OPTIONS")) { send_response(fd, 204, "text/plain", "", 0); goto done; }
    if (!strcmp(path, "/health") || !strcmp(path, "/")) {
        lmq_json *o = lmq_json_new_object(); lmq_json_object_set(o, "status", jstr("ok")); lmq_json_object_set(o, "model", jstr(S->model_name));
        lmq_json_object_set(o, "context", lmq_json_new_int((int64_t)S->window)); lmq_json_object_set(o, "session_tokens", lmq_json_new_int((int64_t)S->nfed)); lmq_json_object_set(o, "requests", lmq_json_new_int((int64_t)S->n_requests)); lmq_json_object_set(o, "snapshot_events", lmq_json_new_int((int64_t)S->snap_events)); lmq_json_object_set(o, "snapshot_action", jstr(S->snap_action)); lmq_json_object_set(o, "snapshot_tokens", lmq_json_new_int((int64_t)S->snap_tokens));
        send_json_obj(fd, 200, o); goto done;
    }
    if (S->cfg->api_key) {
        char want[300]; snprintf(want, sizeof want, "Bearer %s", S->cfg->api_key);
        if (strcmp(rq.auth, want)) { send_error(fd, 401, "authentication_error", "invalid_api_key", "missing or wrong API key"); goto done; }
    }
    if (!strcmp(path, "/v1/models") || !strcmp(path, "/models")) {
        lmq_json *o = lmq_json_new_object(), *a = lmq_json_new_array(), *m = lmq_json_new_object();
        lmq_json_object_set(m, "id", jstr(S->model_name)); lmq_json_object_set(m, "object", jstr("model")); lmq_json_object_set(m, "created", lmq_json_new_int((int64_t)time(NULL))); lmq_json_object_set(m, "owned_by", jstr("lm-qwent"));
        lmq_json_object_set(m, "context_length", lmq_json_new_int((int64_t)S->window));
        lmq_json_array_push(a, m); lmq_json_object_set(o, "object", jstr("list")); lmq_json_object_set(o, "data", a);
        {   /* the same model in Codex's catalog format (Codex reads "models") */
            char buf[4096]; const char *lit = "{\"slug\":\"@SLUG@\",\"display_name\":\"@SLUG@ (LM-QWENT)\",\"description\":\"Local model served by lmq.\",\"default_reasoning_level\":\"low\",\"supported_reasoning_levels\":[{\"effort\":\"low\",\"description\":\"Short reasoning\"},{\"effort\":\"high\",\"description\":\"Longer reasoning\"},{\"effort\":\"xhigh\",\"description\":\"Longest reasoning\"}],\"shell_type\":\"shell_command\",\"visibility\":\"list\",\"supported_in_api\":true,\"priority\":1,\"additional_speed_tiers\":[],\"service_tiers\":[],\"default_service_tier\":null,\"availability_nux\":null,\"upgrade\":null,\"model_messages\":null,\"include_skills_usage_instructions\":false,\"include_plugin_usage_instructions\":false,\"include_apps_usage_instructions\":false,\"default_reasoning_summary\":\"none\",\"support_verbosity\":false,\"default_verbosity\":null,\"apply_patch_tool_type\":null,\"web_search_tool_type\":\"text\",\"truncation_policy\":{\"mode\":\"tokens\",\"limit\":10000},\"supports_image_detail_original\":false,\"context_window\":131072,\"max_context_window\":131072,\"comp_hash\":\"lmq\",\"effective_context_window_percent\":95,\"experimental_supported_tools\":[],\"input_modalities\":[\"text\"],\"supports_search_tool\":false,\"supports_experimental_context\":false,\"use_responses_lite\":false,\"supports_reasoning_effort_updates\":false,\"node_repl_auto_review_required\":false,\"node_repl_disabled\":false,\"tool_mode\":null,\"multi_agent_version\":null,\"base_instructions\":\"You are a coding agent running in the Codex CLI on the user's computer. Work in the current directory. Use the provided tools to read files, run commands and edit files, and keep answers short and exact. Ask before anything destructive.\"}";
            size_t k = 0; const char *at;
            while ((at = strstr(lit, "@SLUG@")) != NULL && k < sizeof buf - 200) { memcpy(buf + k, lit, (size_t)(at - lit)); k += (size_t)(at - lit); const size_t nl = strlen(S->model_name); memcpy(buf + k, S->model_name, nl); k += nl; lit = at + 6; }
            const size_t rest = strlen(lit); if (k + rest + 1 < sizeof buf) { memcpy(buf + k, lit, rest); k += rest; buf[k] = 0; }
            lmq_json *cm = lmq_json_parse(buf, k, NULL, 0), *arr = lmq_json_new_array();
            if (cm) { lmq_json_array_push(arr, cm); lmq_json_object_set(o, "models", arr); } else lmq_json_free(arr);
        }
        send_json_obj(fd, 200, o); goto done;
    }
    if (!strcmp(path, "/v1/chat/completions") || !strcmp(path, "/chat/completions")) {
        if (strcmp(rq.method, "POST")) { send_error(fd, 405, "invalid_request_error", NULL, "use POST"); goto done; }
        handle_chat(S, fd, &rq, 0, false); goto done;
    }
    if (!strcmp(path, "/v1/responses") || !strcmp(path, "/responses")) {
        if (strcmp(rq.method, "POST")) send_error(fd, 405, "invalid_request_error", NULL, "use POST");
        else handle_chat(S, fd, &rq, 2, false);
        goto done;
    }
    if (!strcmp(path, "/v1/messages") || !strcmp(path, "/v1/messages/count_tokens")) {
        cur_api = 1;
        if (strcmp(rq.method, "POST")) send_error(fd, 405, "invalid_request_error", NULL, "use POST");
        else handle_chat(S, fd, &rq, 1, !strcmp(path, "/v1/messages/count_tokens"));
        cur_api = 0; goto done;
    }
    send_error(fd, 404, "invalid_request_error", NULL, "unknown endpoint; this server offers /v1/chat/completions, /v1/messages, /v1/responses, /v1/models and /health");
done:
    free(rq.body);
}

int lmq_serve(lmq_model *m, const lmq_serve_config *cfg) {
    const char *host = cfg->host ? cfg->host : "127.0.0.1";
    const bool loopback = !strcmp(host, "127.0.0.1") || !strcmp(host, "localhost") || !strcmp(host, "::1");
    if (!loopback && !cfg->api_key) { fprintf(stderr, "serve: binding to %s exposes the model to the network; pass --api-key KEY\n", host); return 2; }
    server S; memset(&S, 0, sizeof S);
    S.m = m; S.cfg = cfg; S.loopback = loopback; S.tok = lmq_model_tokenizer(m); S.window = lmq_model_window(m); S.full = lmq_model_layers(m); S.vocab = lmq_model_vocab(m);
    S.stop_id = lmq_tokenizer_find(S.tok, "<|im_end|>", 10); S.eos_id = lmq_tokenizer_find(S.tok, "<|endoftext|>", 13); S.model_name = lmq_model_name(m);
    if (!S.model_name || !S.model_name[0]) S.model_name = "qwen4";
    S.fed = malloc(S.window * sizeof *S.fed); S.ids = malloc(S.window * sizeof *S.ids); S.ck_ids = malloc(S.window * sizeof *S.ck_ids);
    S.logits = malloc((size_t)S.vocab * sizeof *S.logits); S.scratch = malloc(4096 * sizeof *S.scratch); S.idx = malloc(4096 * sizeof *S.idx);
    if (!S.fed || !S.ids || !S.ck_ids || !S.logits || !S.scratch || !S.idx) { fprintf(stderr, "serve: out of memory\n"); return 1; }
    S.have_sdir = lmq_snap_dir_path(cfg->snap_dir, S.sdir, sizeof S.sdir);
    if (!S.have_sdir) fprintf(stderr, "serve: no snapshot directory; snapshots and checkpoints are off\n");
    snprintf(S.ck_path, sizeof S.ck_path, "%s/serve-%d.lmqckpt", S.have_sdir ? S.sdir : "/tmp", (int)getpid());
    if (cfg->model_dir) snprintf(S.model_dir, sizeof S.model_dir, "%s", cfg->model_dir);
    S.panel = isatty(2) && !getenv("NO_PANEL");
    { const char *pp = getenv("LMQ_PROGRESS"); if (pp) snprintf(S.progress_path, sizeof S.progress_path, "%s", pp); }
    { const char *w = getenv("LMQ_WARM"), *tg = getenv("LMQ_TAG"); S.warm = w && *w == '1'; if (tg) snprintf(S.warm_tag, sizeof S.warm_tag, "%s", tg); if (S.warm) fprintf(stderr, "serve: warm mode (replies are cut to one token)\n"); }
    if (!S.warm && S.have_sdir && cfg->model_dir) {
        size_t nt = 0; long newest = 0;
        if (!lmq_warmup_status(S.sdir, S.model_dir, &nt, &newest)) fprintf(stderr, "\nserve: no warm-up on record for this model. The first request of each coding tool reads its whole system prompt (12,000 to 19,000 tokens: about 2 to 3 minutes);\n       run `lmq warm-up` once to prepare pi, opencode, claude and codex. You can also go on without it.\n\n");
    }
    lmq_serve_config c2 = *cfg; if (!S.have_sdir) { c2.snapshots = false; c2.checkpoints = false; } S.cfg = &c2;

    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = on_signal; sigemptyset(&sa.sa_mask); sigaction(SIGINT, &sa, NULL); sigaction(SIGTERM, &sa, NULL);

    const int ls = socket(AF_INET, SOCK_STREAM, 0); int one = 1;
    if (ls < 0) { perror("socket"); return 1; }
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in addr; memset(&addr, 0, sizeof addr); addr.sin_family = AF_INET; addr.sin_port = htons((uint16_t)(cfg->port ? cfg->port : 8080));
    if (!strcmp(host, "localhost")) host = "127.0.0.1";
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) { fprintf(stderr, "serve: --host must be an IPv4 address\n"); close(ls); return 2; }
    if (bind(ls, (struct sockaddr *)&addr, sizeof addr) < 0) { fprintf(stderr, "serve: cannot bind %s:%d: %s\n", host, ntohs(addr.sin_port), strerror(errno)); close(ls); return 1; }
    if (listen(ls, 16) < 0) { perror("listen"); close(ls); return 1; }
    fprintf(stderr, "lmq serve: %s on http://%s:%d/v1  (context %u tokens, thinking %s%s%s)\n", S.model_name, host, ntohs(addr.sin_port), S.window,
            cfg->think ? "on, effort " : "off", cfg->think ? (cfg->effort ? cfg->effort : "low") : "", cfg->api_key ? ", API key required" : "");
    fprintf(stderr, "  one request at a time; Ctrl-C stops the server\n");

    while (!g_stop) {
        struct pollfd pf = { ls, POLLIN, 0 };
        const int pr = poll(&pf, 1, 500);
        if (pr <= 0) continue;
        const int fd = accept(ls, NULL, NULL);
        if (fd < 0) continue;
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
        struct timeval tv = { 30, 0 }; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        handle_connection(&S, fd);
        close(fd);
    }
    fprintf(stderr, "\nlmq serve: stopping\n");
    close(ls); lmq_session_free(S.s);
    free(S.fed); free(S.ids); free(S.ck_ids); free(S.logits); free(S.scratch); free(S.idx);
    return 0;
}
