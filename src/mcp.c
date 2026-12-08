/* Model Context Protocol client: JSON-RPC 2.0 over a child process's stdio (newline-delimited) or over
 * HTTP (Streamable HTTP: POST, JSON or text/event-stream replies, Mcp-Session-Id). Each server's tools
 * become entries of a toolset named mcp_<server>_<tool>. Failures and timeouts become tool errors. */
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "http.h"
#include "tools_internal.h"

extern char **environ;

#define MAX_LINE (4u << 20)

typedef struct {
    char *name;
    bool http;
    pid_t pid; int to, from;        /* stdio */
    char *rbuf; size_t rlen, rcap;
    char *url; char **headers; size_t n_headers; char session[160];   /* http */
    long next_id; int timeout;
    char *version;
} server;

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

static void server_close(void *p) {
    server *s = p; if (!s) return;
    if (!s->http && s->pid > 0) {
        close(s->to); close(s->from); kill(s->pid, SIGTERM);
        for (int i = 0; i < 20; i++) { int st; if (waitpid(s->pid, &st, WNOHANG) == s->pid) { s->pid = 0; break; } usleep(50000); }
        if (s->pid > 0) { kill(s->pid, SIGKILL); waitpid(s->pid, NULL, 0); }
    }
    for (size_t i = 0; i < s->n_headers; i++) free(s->headers[i]);
    free(s->headers); free(s->rbuf); free(s->url); free(s->name); free(s->version); free(s);
}

/* ---- stdio transport ---- */

static bool spawn_server(server *s, const char *cmd, char *const *argv, const lmq_json *env, char *err, size_t en) {
    int in[2], out[2];
    if (pipe(in) || pipe(out)) { snprintf(err, en, "pipe failed"); return false; }
    posix_spawn_file_actions_t fa; posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, in[0], 0); posix_spawn_file_actions_adddup2(&fa, out[1], 1);
    posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addclose(&fa, in[1]); posix_spawn_file_actions_addclose(&fa, out[0]);
    char **envp = NULL; size_t ne = 0; while (environ[ne]) ne++;
    envp = calloc(ne + (env ? lmq_json_size(env) : 0) + 1, sizeof *envp); size_t k = 0;
    for (size_t i = 0; i < ne; i++) envp[k++] = environ[i];
    char **extra = calloc((env ? lmq_json_size(env) : 0) + 1, sizeof *extra); size_t xe = 0;
    for (size_t i = 0; env && i < lmq_json_size(env); i++) {
        const lmq_json *v = lmq_json_value_at(env, i); size_t l; if (lmq_json_get_type(v) != LMQ_JSON_STRING) continue;
        const char *key = lmq_json_key_at(env, i), *val = lmq_json_string(v, &l); size_t n = strlen(key) + l + 2; char *e = malloc(n); snprintf(e, n, "%s=%s", key, val);
        extra[xe++] = e; envp[k++] = e;
    }
    pid_t pid; int rc = posix_spawnp(&pid, cmd, &fa, NULL, argv, envp);
    posix_spawn_file_actions_destroy(&fa); for (size_t i = 0; i < xe; i++) free(extra[i]); free(extra); free(envp);
    close(in[0]); close(out[1]);
    if (rc != 0) { close(in[1]); close(out[0]); snprintf(err, en, "cannot start '%s': %s", cmd, strerror(rc)); return false; }
    s->pid = pid; s->to = in[1]; s->from = out[0];
    return true;
}

/* read one line from the server within the deadline; returns malloc'd line without the newline, or NULL */
static char *read_line(server *s, double deadline, char *err, size_t en) {
    for (;;) {
        char *nl = memchr(s->rbuf, '\n', s->rlen);
        if (nl) { size_t n = (size_t)(nl - s->rbuf); char *line = strndup(s->rbuf, n); memmove(s->rbuf, nl + 1, s->rlen - n - 1); s->rlen -= n + 1; return line; }
        if (s->rlen > MAX_LINE) { snprintf(err, en, "server line too long"); return NULL; }
        double left = deadline - now_s(); if (left <= 0) { snprintf(err, en, "timed out waiting for the server"); return NULL; }
        struct pollfd p = { s->from, POLLIN, 0 }; int pr = poll(&p, 1, (int)(left * 1000) + 1);
        if (pr == 0) { snprintf(err, en, "timed out waiting for the server"); return NULL; }
        if (pr < 0) { if (errno == EINTR) continue; snprintf(err, en, "poll failed"); return NULL; }
        if (s->rlen + 65536 > s->rcap) { s->rcap = s->rcap ? s->rcap * 2 : 131072; s->rbuf = realloc(s->rbuf, s->rcap); }
        ssize_t r = read(s->from, s->rbuf + s->rlen, s->rcap - s->rlen);
        if (r <= 0) { snprintf(err, en, "server closed the connection"); return NULL; }
        s->rlen += (size_t)r;
    }
}

static bool write_all(int fd, const char *p, size_t n) { while (n) { ssize_t w = write(fd, p, n); if (w <= 0) return false; p += w; n -= (size_t)w; } return true; }

/* ---- one JSON-RPC exchange; returns the "result" member (caller frees) or NULL with err ---- */

static lmq_json *match_response(lmq_json *msg, long id, char *err, size_t en, bool *matched) {
    *matched = false;
    const lmq_json *mid = lmq_json_get(msg, "id");
    if (!mid || lmq_json_get_type(mid) != LMQ_JSON_NUMBER || (long)lmq_json_number(mid) != id || lmq_json_get(msg, "method")) return NULL;   /* notification, server request or other id */
    *matched = true;
    const lmq_json *e = lmq_json_get(msg, "error");
    if (e) { const lmq_json *m = lmq_json_get(e, "message"); size_t l; snprintf(err, en, "server error: %s", m && lmq_json_get_type(m) == LMQ_JSON_STRING ? lmq_json_string(m, &l) : "unknown"); return NULL; }
    const lmq_json *r = lmq_json_get(msg, "result");
    if (!r) { snprintf(err, en, "response without result"); return NULL; }
    char *d = lmq_json_dump_compact(r, NULL); lmq_json *copy = d ? lmq_json_parse(d, strlen(d), NULL, 0) : NULL; free(d);
    if (!copy) snprintf(err, en, "out of memory");
    return copy;
}

static lmq_json *rpc(server *s, const char *method, lmq_json *params, bool notification, char *err, size_t en) {
    long id = notification ? 0 : ++s->next_id;
    lmq_json *req = lmq_json_new_object();
    lmq_json_object_set(req, "jsonrpc", lmq_json_new_string("2.0", 3));
    if (!notification) lmq_json_object_set(req, "id", lmq_json_new_int(id));
    lmq_json_object_set(req, "method", lmq_json_new_string(method, strlen(method)));
    if (params) lmq_json_object_set(req, "params", params);
    size_t bl; char *body = lmq_json_dump_compact(req, &bl); lmq_json_free(req);
    if (!body) { snprintf(err, en, "out of memory"); return NULL; }
    double deadline = now_s() + s->timeout; lmq_json *result = NULL;
    if (!s->http) {
        char *line = malloc(bl + 2); memcpy(line, body, bl); line[bl] = '\n';
        bool w = write_all(s->to, line, bl + 1); free(line);
        if (!w) { snprintf(err, en, "cannot write to the server"); free(body); return NULL; }
        if (notification) { free(body); return lmq_json_new_null(); }
        for (;;) {
            char *l = read_line(s, deadline, err, en); if (!l) break;
            lmq_json *msg = lmq_json_parse(l, strlen(l), NULL, 0); free(l);
            if (!msg) continue;                       /* not JSON: ignore stray output */
            bool matched; char perr[200] = ""; result = match_response(msg, id, perr, sizeof perr, &matched); lmq_json_free(msg);
            if (matched) { if (!result) snprintf(err, en, "%s", perr); break; }
        }
    } else {
        char *hdr[16]; size_t nh = 0;
        hdr[nh++] = strdup("Content-Type: application/json"); hdr[nh++] = strdup("Accept: application/json, text/event-stream");
        char ver[64]; snprintf(ver, sizeof ver, "MCP-Protocol-Version: %s", s->version ? s->version : "2025-03-26"); hdr[nh++] = strdup(ver);
        if (s->session[0]) { char sh[200]; snprintf(sh, sizeof sh, "Mcp-Session-Id: %s", s->session); hdr[nh++] = strdup(sh); }
        for (size_t i = 0; i < s->n_headers && nh < 14; i++) hdr[nh++] = strdup(s->headers[i]);
        hdr[nh] = NULL;
        lmq_http_response r; bool ok = lmq_http_request("POST", s->url, (const char *const *)hdr, body, bl, s->timeout, MAX_LINE, true, &r, err, en);
        for (size_t i = 0; i < nh; i++) free(hdr[i]);
        if (ok) {
            if (r.session_id[0]) snprintf(s->session, sizeof s->session, "%s", r.session_id);
            if (notification) { free(body); bool good = r.status == 200 || r.status == 202 || r.status == 204; if (!good) snprintf(err, en, "notification answered HTTP %d", r.status); lmq_http_free(&r); return good ? lmq_json_new_null() : NULL; }
            if (r.status < 200 || r.status >= 300) snprintf(err, en, "server answered HTTP %d", r.status);
            else if (strstr(r.content_type, "text/event-stream")) {
                char *p = r.body; bool matched = false; char perr[200] = "";
                while (*p && !matched) {   /* events end at a blank line; data lines are joined */
                    char *ev_end = strstr(p, "\n\n"); size_t evl = ev_end ? (size_t)(ev_end - p) : strlen(p);
                    char *ev = strndup(p, evl), *data = calloc(evl + 1, 1); size_t dl = 0;
                    for (char *ln = strtok(ev, "\n"); ln; ln = strtok(NULL, "\n")) if (!strncmp(ln, "data:", 5)) { const char *v = ln + 5; if (*v == ' ') v++; if (dl) data[dl++] = '\n'; size_t vl = strlen(v); if (vl && v[vl - 1] == '\r') vl--; memcpy(data + dl, v, vl); dl += vl; }
                    if (dl) { lmq_json *msg = lmq_json_parse(data, dl, NULL, 0); if (msg) { result = match_response(msg, id, perr, sizeof perr, &matched); lmq_json_free(msg); } }
                    free(ev); free(data); p += evl; while (*p == '\n') p++;
                }
                if (!matched) snprintf(err, en, "no response in the event stream"); else if (!result) snprintf(err, en, "%s", perr);
            } else {
                lmq_json *msg = lmq_json_parse(r.body, r.body_len, NULL, 0); bool matched = false; char perr[200] = "";
                if (!msg) snprintf(err, en, "reply is not JSON");
                else { result = match_response(msg, id, perr, sizeof perr, &matched); lmq_json_free(msg); if (!matched) snprintf(err, en, "reply does not answer the request"); else if (!result) snprintf(err, en, "%s", perr); }
            }
            lmq_http_free(&r);
        }
    }
    free(body);
    return result;
}

/* ---- handshake and tools ---- */

typedef struct { server *srv; char *tool; } mcp_ctx;
static void free_mcp_ctx(void *p) { mcp_ctx *c = p; free(c->tool); free(c); }

static int mcp_call(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    mcp_ctx *c = ctx; lmq_json *p = lmq_json_new_object();
    lmq_json_object_set(p, "name", lmq_json_new_string(c->tool, strlen(c->tool)));
    char *ad = lmq_json_dump_compact(args, NULL); lmq_json *a = ad ? lmq_json_parse(ad, strlen(ad), NULL, 0) : NULL; free(ad);
    lmq_json_object_set(p, "arguments", a ? a : lmq_json_new_object());
    lmq_json *r = rpc(c->srv, "tools/call", p, false, err, en); if (!r) return 1;
    const lmq_json *content = lmq_json_get(r, "content"), *isErr = lmq_json_get(r, "isError");
    size_t cap = 1024, n = 0; char *out = malloc(cap); out[0] = 0;
    for (size_t i = 0; content && lmq_json_get_type(content) == LMQ_JSON_ARRAY && i < lmq_json_size(content); i++) {
        const lmq_json *part = lmq_json_at(content, i), *ty = lmq_json_get(part, "type"), *tx = lmq_json_get(part, "text"); size_t l;
        const char *txt = tx && lmq_json_get_type(tx) == LMQ_JSON_STRING ? lmq_json_string(tx, &l) : NULL; if (txt) l = strlen(txt);
        const char *add = txt ? txt : "[non-text content omitted]"; size_t al = txt ? l : strlen(add);
        if (ty && lmq_json_get_type(ty) == LMQ_JSON_STRING && !txt) { /* images, audio, resources */ }
        if (n + al + 2 > cap) { while (n + al + 2 > cap) cap *= 2; out = realloc(out, cap); }
        if (n) out[n++] = '\n'; memcpy(out + n, add, al); n += al; out[n] = 0;
    }
    if (!n) { const lmq_json *sc = lmq_json_get(r, "structuredContent"); free(out); out = sc ? lmq_json_dump(sc, NULL) : strdup("(no output)"); }
    bool bad = isErr && lmq_json_get_type(isErr) == LMQ_JSON_BOOL && lmq_json_bool(isErr);
    lmq_json_free(r);
    if (bad) { snprintf(err, en, "%s", out); free(out); return 1; }
    *res = out; return 0;
}

static void sanitize(const char *in, char *out, size_t cap) { size_t k = 0; for (; *in && k + 1 < cap; in++) out[k++] = (isalnum((unsigned char)*in) || *in == '_' || *in == '-') ? *in : '_'; out[k] = 0; }

bool lmq_tools_add_mcp_server(lmq_toolset *t, const lmq_json *cfg, char *err, size_t en) {
    size_t l; const lmq_json *nm = lmq_json_get(cfg, "name"), *cmd = lmq_json_get(cfg, "command"), *url = lmq_json_get(cfg, "url");
    if (!nm || lmq_json_get_type(nm) != LMQ_JSON_STRING) { snprintf(err, en, "an MCP server entry needs a name"); return false; }
    server *s = calloc(1, sizeof *s); s->name = strdup(lmq_json_string(nm, &l)); s->timeout = lmq_toolset_config(t)->timeout_seconds; s->to = s->from = -1; s->version = strdup("2025-03-26");
    const lmq_json *to = lmq_json_get(cfg, "timeout_seconds"); if (to && lmq_json_get_type(to) == LMQ_JSON_NUMBER && lmq_json_number(to) >= 1) s->timeout = (int)lmq_json_number(to);
    if (cmd && lmq_json_get_type(cmd) == LMQ_JSON_STRING) {
        const lmq_json *args = lmq_json_get(cfg, "args"); size_t na = args ? lmq_json_size(args) : 0;
        char **argv = calloc(na + 2, sizeof *argv); argv[0] = (char *)lmq_json_string(cmd, &l);
        for (size_t i = 0; i < na; i++) argv[i + 1] = (char *)lmq_json_string(lmq_json_at(args, i), &l);
        bool ok = spawn_server(s, argv[0], argv, lmq_json_get(cfg, "env"), err, en); free(argv);
        if (!ok) { server_close(s); return false; }
    } else if (url && lmq_json_get_type(url) == LMQ_JSON_STRING) {
        s->http = true; s->url = strdup(lmq_json_string(url, &l));
        const lmq_json *hd = lmq_json_get(cfg, "headers"); size_t nh = hd ? lmq_json_size(hd) : 0; s->headers = calloc(nh + 1, sizeof *s->headers);
        for (size_t i = 0; i < nh; i++) { const lmq_json *v = lmq_json_value_at(hd, i); if (lmq_json_get_type(v) != LMQ_JSON_STRING) continue; size_t n = strlen(lmq_json_key_at(hd, i)) + strlen(lmq_json_string(v, &l)) + 3; s->headers[s->n_headers] = malloc(n); snprintf(s->headers[s->n_headers++], n, "%s: %s", lmq_json_key_at(hd, i), lmq_json_string(v, &l)); }
    } else { server_close(s); snprintf(err, en, "MCP server '%s' needs a command or a url", lmq_json_string(nm, &l)); return false; }

    lmq_json *ip = lmq_json_new_object(), *ci = lmq_json_new_object();
    lmq_json_object_set(ip, "protocolVersion", lmq_json_new_string("2025-03-26", 10)); lmq_json_object_set(ip, "capabilities", lmq_json_new_object());
    lmq_json_object_set(ci, "name", lmq_json_new_string("lmq", 3)); lmq_json_object_set(ci, "version", lmq_json_new_string("1", 1)); lmq_json_object_set(ip, "clientInfo", ci);
    char e2[250]; lmq_json *init = rpc(s, "initialize", ip, false, e2, sizeof e2);
    if (!init) { snprintf(err, en, "MCP server '%s' initialize failed: %s", s->name, e2); server_close(s); return false; }
    const lmq_json *pv = lmq_json_get(init, "protocolVersion"); if (pv && lmq_json_get_type(pv) == LMQ_JSON_STRING) { free(s->version); s->version = strdup(lmq_json_string(pv, &l)); }
    lmq_json_free(init);
    lmq_json *n = rpc(s, "notifications/initialized", NULL, true, e2, sizeof e2); lmq_json_free(n);

    char *cursor = NULL; int added = 0;
    for (int page = 0; page < 20; page++) {
        lmq_json *lp = NULL; if (cursor) { lp = lmq_json_new_object(); lmq_json_object_set(lp, "cursor", lmq_json_new_string(cursor, strlen(cursor))); }
        lmq_json *lst = rpc(s, "tools/list", lp, false, e2, sizeof e2); free(cursor); cursor = NULL;
        if (!lst) { snprintf(err, en, "MCP server '%s' tools/list failed: %s", s->name, e2); server_close(s); return false; }
        const lmq_json *tools = lmq_json_get(lst, "tools");
        for (size_t i = 0; tools && lmq_json_get_type(tools) == LMQ_JSON_ARRAY && i < lmq_json_size(tools); i++) {
            const lmq_json *tj = lmq_json_at(tools, i), *tn = lmq_json_get(tj, "name"), *td = lmq_json_get(tj, "description"), *is = lmq_json_get(tj, "inputSchema");
            if (!tn || lmq_json_get_type(tn) != LMQ_JSON_STRING) continue;
            char full[160], a[80], b[80]; sanitize(s->name, a, sizeof a); sanitize(lmq_json_string(tn, &l), b, sizeof b); snprintf(full, sizeof full, "mcp_%s_%s", a, b); full[64] = 0;
            char desc[600]; snprintf(desc, sizeof desc, "%s (MCP server %s)", td && lmq_json_get_type(td) == LMQ_JSON_STRING ? lmq_json_string(td, &l) : "", s->name);
            char *schema = is && lmq_json_get_type(is) == LMQ_JSON_OBJECT ? lmq_json_dump_compact(is, NULL) : strdup("{\"type\":\"object\"}");
            mcp_ctx *c = malloc(sizeof *c); c->srv = s; c->tool = strdup(lmq_json_string(tn, &l));
            if (lmq_toolset_add(t, full, desc, schema, mcp_call, c, free_mcp_ctx)) added++; else free_mcp_ctx(c);
            free(schema);
        }
        const lmq_json *nc = lmq_json_get(lst, "nextCursor"); if (nc && lmq_json_get_type(nc) == LMQ_JSON_STRING) cursor = strdup(lmq_json_string(nc, &l));
        lmq_json_free(lst); if (!cursor) break;
    }
    free(cursor);
    lmq_toolset_on_free(t, server_close, s);
    if (!added) { snprintf(err, en, "MCP server '%s' offers no usable tools", s->name); return false; }
    return true;
}
