/* lmq launch: run a coding-agent CLI against a local lmq serve (see launch.h). */
#include "launch.h"

#include <arpa/inet.h>
#include <errno.h>
#include <mach-o/dyld.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <limits.h>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/ioctl.h>

#include "json.h"
#include "modelfile.h"
#include "snapshots.h"
#include "warmup.h"

#define MODEL_ID "Qwen4-35B-A3B"
#define OPENCODE_ID "qwen4"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

static bool mkdirs(const char *path) {
    char tmp[PATH_MAX]; snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) if (*p == '/') { *p = 0; mkdir(tmp, 0755); *p = '/'; }
    return mkdir(tmp, 0755) == 0 || errno == EEXIST;
}

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = n >= 0 ? malloc((size_t)n + 1) : NULL;
    if (b && fread(b, 1, (size_t)n, f) != (size_t)n) { free(b); b = NULL; }
    if (b) b[n] = 0;
    fclose(f); return b;
}

static bool write_file(const char *path, const char *data, size_t n) {
    char tmp[PATH_MAX + 8]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb"); if (!f) return false;
    const bool ok = fwrite(data, 1, n, f) == n; fclose(f);
    if (!ok) { remove(tmp); return false; }
    return rename(tmp, path) == 0;
}

/* GET http://127.0.0.1:port/path; returns the response text or NULL when nothing answers. */
static char *local_get(int port, const char *path) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0); if (fd < 0) return NULL;
    struct sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    struct timeval tv = { 3, 0 }; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    if (connect(fd, (struct sockaddr *)&a, sizeof a) < 0) { close(fd); return NULL; }
    char req[256]; const int k = snprintf(req, sizeof req, "GET %s HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n", path);
    if (send(fd, req, (size_t)k, 0) != k) { close(fd); return NULL; }
    char *buf = malloc(65536); size_t len = 0;
    for (;;) { ssize_t r = recv(fd, buf + len, 65535 - len, 0); if (r <= 0) break; len += (size_t)r; if (len >= 65535) break; }
    close(fd); buf[len] = 0;
    if (!len) { free(buf); return NULL; }
    return buf;
}

/* number of requests the server has handled so far, -1 when unknown */
static long health_requests(int port) { char *r = local_get(port, "/health"); const char *p = r ? strstr(r, "\"requests\":") : NULL; const long v = p ? atol(p + 11) : -1; free(r); return v; }
static bool server_up(int port) { char *r = local_get(port, "/health"); const bool ok = r && strstr(r, "\"status\":\"ok\""); free(r); return ok; }

static bool on_path(const char *prog) {
    const char *p = getenv("PATH"); if (!p) return false;
    char *copy = strdup(p), *save = NULL;
    for (char *d = strtok_r(copy, ":", &save); d; d = strtok_r(NULL, ":", &save)) { char full[PATH_MAX]; snprintf(full, sizeof full, "%s/%s", d, prog); if (!access(full, X_OK)) { free(copy); return true; } }
    free(copy); return false;
}

static char *home_path(const char *rel) { const char *h = getenv("HOME"); if (!h) return NULL; size_t n = strlen(h) + strlen(rel) + 2; char *r = malloc(n); snprintf(r, n, "%s/%s", h, rel); return r; }

/* ---- model folder and port: taken from the lmq-modelfile ---- */
static bool load_modelfile(const char *explicit_path, lmq_modelfile *mf, char *path, size_t cap) {
    bool exists = false; char err[200];
    lmq_modelfile_defaults(mf); lmq_modelfile_find(explicit_path, path, cap, &exists);
    return exists && lmq_modelfile_load(path, mf, err, sizeof err);
}
/* the first launch with --model remembers the folder in the modelfile (only when none exists yet) */
static void remember_model(const char *explicit_path, const char *dir) {
    lmq_modelfile mf; char path[1100], err[200];
    if (load_modelfile(explicit_path, &mf, path, sizeof path)) return;
    snprintf(mf.model_dir, sizeof mf.model_dir, "%s", dir); lmq_modelfile_save(path, &mf, err, sizeof err);
}

/* ---- client set-up ---- */
typedef struct { const char *name; const char *bin; const char *needs; } client_info;
static const client_info CLIENTS[] = {
    { "pi", "pi", NULL },
    { "opencode", "opencode", NULL },
    { "claude", "claude", NULL },
    { "codex", "codex", NULL },
};

/* pi reads providers from ~/.pi/agent/models.json: add or refresh the lmq entry, keeping everything else and a one-time backup. */
static bool setup_pi(int port, char *err, size_t en) {
    char *path = home_path(".pi/agent/models.json"); if (!path) { snprintf(err, en, "HOME is not set"); return false; }
    char dir[PATH_MAX]; snprintf(dir, sizeof dir, "%s", path); char *sl = strrchr(dir, '/'); if (sl) *sl = 0; mkdirs(dir);
    char *text = read_file(path); char jerr[200]; lmq_json *root = NULL;
    if (text) { root = lmq_json_parse(text, strlen(text), jerr, sizeof jerr); if (!root || lmq_json_get_type(root) != LMQ_JSON_OBJECT) { snprintf(err, en, "%s is not valid JSON (%s); fix it or move it away", path, root ? "not an object" : jerr); free(text); free(path); lmq_json_free(root); return false; } }
    else root = lmq_json_new_object();
    char url[100]; snprintf(url, sizeof url, "http://127.0.0.1:%d/v1", port);
    char entry[1200]; snprintf(entry, sizeof entry,
        "{\"baseUrl\":\"%s\",\"api\":\"openai-completions\",\"apiKey\":\"none\",\"compat\":{\"supportsDeveloperRole\":false,\"supportsReasoningEffort\":true,\"thinkingFormat\":\"qwen\"},"
        "\"models\":[{\"id\":\"%s\",\"name\":\"%s (lmq)\",\"reasoning\":true,\"input\":[\"text\"],\"contextWindow\":131072,\"maxTokens\":8192,\"cost\":{\"input\":0,\"output\":0,\"cacheRead\":0,\"cacheWrite\":0}}]}", url, MODEL_ID, MODEL_ID);
    lmq_json *ev = lmq_json_parse(entry, strlen(entry), jerr, sizeof jerr);
    lmq_json *provs = (lmq_json *)lmq_json_get(root, "providers");
    if (!provs) { lmq_json_object_set(root, "providers", lmq_json_new_object()); provs = (lmq_json *)lmq_json_get(root, "providers"); }
    const lmq_json *old = lmq_json_get(provs, "lmq"); bool same = false;
    if (old) { char *a = lmq_json_dump_compact(old, NULL), *b = lmq_json_dump_compact(ev, NULL); same = a && b && !strcmp(a, b); free(a); free(b); }
    if (!same) {
        char bak[PATH_MAX + 16]; snprintf(bak, sizeof bak, "%s.bak-lmq", path);
        if (text && access(bak, F_OK)) write_file(bak, text, strlen(text));
        lmq_json_object_set(provs, "lmq", ev); ev = NULL;
        size_t n; char *out = lmq_json_dump(root, &n);
        if (!out || !write_file(path, out, n)) { snprintf(err, en, "cannot write %s", path); free(out); lmq_json_free(ev); lmq_json_free(root); free(text); free(path); return false; }
        free(out); fprintf(stderr, "launch: added the lmq provider to %s\n", path);
    }
    lmq_json_free(ev); lmq_json_free(root); free(text); free(path); return true;
}

/* opencode: a config file of our own, selected through OPENCODE_CONFIG; the user's config is not touched. */
static bool setup_opencode(int port, char *cfg_path, size_t cap, char *err, size_t en) {
    char *d = home_path(".config/lmq"); char *p = home_path(".config/lmq/opencode.json"); if (!d || !p) { snprintf(err, en, "HOME is not set"); free(d); free(p); return false; }
    mkdirs(d);
    char buf[1800]; const int k = snprintf(buf, sizeof buf,
        "{\n  \"$schema\": \"https://opencode.ai/config.json\",\n  \"model\": \"lmq/%s\",\n  \"small_model\": \"lmq/%s\",\n  \"enabled_providers\": [\"lmq\"],\n  \"provider\": {\n    \"lmq\": {\n      \"npm\": \"@ai-sdk/openai-compatible\",\n      \"name\": \"LM-QWENT\",\n"
        "      \"options\": { \"baseURL\": \"http://127.0.0.1:%d/v1\", \"apiKey\": \"none\" },\n      \"models\": {\n        \"%s\": { \"name\": \"%s\", \"tool_call\": true, \"reasoning\": true, \"limit\": { \"context\": 131072, \"output\": 8192 } }\n      }\n    }\n  }\n}\n",
        OPENCODE_ID, OPENCODE_ID, port, OPENCODE_ID, MODEL_ID);
    const bool ok = write_file(p, buf, (size_t)k);
    if (!ok) snprintf(err, en, "cannot write %s", p); else snprintf(cfg_path, cap, "%s", p);
    free(d); free(p); return ok;
}

/* Codex lists models from its own catalog: write one holding our model (taken from the server's /v1/models "models" field). */
static bool setup_codex_catalog(int port, char *path, size_t cap, char *err, size_t en) {
    char *resp = local_get(port, "/v1/models"); const char *body = resp ? strstr(resp, "\r\n\r\n") : NULL;
    lmq_json *j = body ? lmq_json_parse(body + 4, strlen(body + 4), NULL, 0) : NULL; const lmq_json *models = j ? lmq_json_get(j, "models") : NULL;
    if (!models) { snprintf(err, en, "the server's /v1/models has no Codex catalog (is it an older lmq?)"); free(resp); lmq_json_free(j); return false; }
    lmq_json *out = lmq_json_new_object(); char *mc = lmq_json_dump_compact(models, NULL); lmq_json *copy = mc ? lmq_json_parse(mc, strlen(mc), NULL, 0) : NULL; free(mc);
    if (copy) lmq_json_object_set(out, "models", copy);
    char *d = home_path(".config/lmq"); char *p = home_path(".config/lmq/codex-models.json"); bool ok = false;
    if (d && p && copy) { mkdirs(d); size_t n; char *text = lmq_json_dump_compact(out, &n); ok = text && write_file(p, text, n); free(text); }
    if (ok) snprintf(path, cap, "%s", p); else snprintf(err, en, "cannot write the Codex model catalog");
    free(d); free(p); free(resp); lmq_json_free(j); lmq_json_free(out); return ok;
}

static void usage(void) {
    fprintf(stderr, "usage: lmq launch CLIENT [--model DIR] [--port N] [--modelfile FILE] [--serve-arg ARG]... [-- CLIENT ARGS...]\n"
                    "       lmq launch --list\n"
                    "CLIENT is pi, opencode, claude or codex. --model DIR is the folder with the GGUF shards (remembered after the first use; LMQ_MODEL_DIR also works).\n"
                    "--serve-arg passes one option on to `lmq serve` (repeat for a value, e.g. --serve-arg --context --serve-arg 65536).\n");
}


/* ---- warm-up screen state (lmq warm-up) ---- */
static wu_state G_wu; static int G_lines = 0; static bool G_tty = false, G_color = false; static char G_progress[PATH_MAX];
static int term_width(void) { struct winsize w; if (ioctl(2, TIOCGWINSZ, &w) == 0 && w.ws_col > 0) return w.ws_col; return 80; }
static void state_write(void);
static void ui_draw(void) {
    state_write();
    char *buf = malloc(32768); if (!buf) return;
    const int lines = wu_frame(&G_wu, now(), term_width() - 1, G_color, buf, 32768);
    if (G_tty) {
        if (G_lines) fprintf(stderr, "\033[%dA\r", G_lines);
        for (char *p = buf, *e; *p; p = e + 1) { e = strchr(p, '\n'); if (!e) { fputs(p, stderr); break; } fwrite(p, 1, (size_t)(e - p), stderr); fputs("\033[K\n", stderr); }
        fputs("\033[J", stderr); fflush(stderr); G_lines = lines;
    }
    free(buf);
}
static void ui_phase(const char *fmt, const char *arg) {
    char ph[80]; snprintf(ph, sizeof ph, fmt, arg ? arg : "");
    const bool changed = strcmp(ph, G_wu.phase) != 0; snprintf(G_wu.phase, sizeof G_wu.phase, "%s", ph);
    if (!G_tty && changed && G_wu.cur >= 0) fprintf(stderr, "warm-up: %s: %s\n", G_wu.tools[G_wu.cur].name, ph);
}
static double json_num(const char *j, const char *key) { char k[48]; snprintf(k, sizeof k, "\"%s\":", key); const char *p = strstr(j, k); return p ? atof(p + strlen(k)) : 0; }
static bool json_str(const char *j, const char *key, char *out, size_t cap) {
    char k[48]; snprintf(k, sizeof k, "\"%s\":\"", key); const char *p = strstr(j, k); if (!p) return false;
    p += strlen(k); size_t n = 0; while (*p && *p != '"' && n + 1 < cap) out[n++] = *p++; out[n] = 0; return true;
}
typedef struct { char stage[16], action[16]; size_t done, total, from, events, tokens; double rate; } progress_t;
/* reads the server's progress file; false when there is none yet */
static bool progress_read(progress_t *pr) {
    char *j = read_file(G_progress); if (!j) return false;
    memset(pr, 0, sizeof *pr);
    json_str(j, "stage", pr->stage, sizeof pr->stage); json_str(j, "snapshot_action", pr->action, sizeof pr->action);
    pr->done = (size_t)json_num(j, "done"); pr->total = (size_t)json_num(j, "total"); pr->from = (size_t)json_num(j, "from"); pr->events = (size_t)json_num(j, "snapshot_events"); pr->tokens = (size_t)json_num(j, "snapshot_tokens");
    const double t0 = json_num(j, "t0"), t = json_num(j, "t");
    if (t > t0 && pr->done > pr->from) pr->rate = (double)(pr->done - pr->from) / (t - t0);
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); const double wall = (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
    if (pr->rate > 0 && !strcmp(pr->stage, "prefill") && wall > t) { double ex = pr->rate * (wall - t); if (ex > 1024) ex = 1024; pr->done += (size_t)ex; if (pr->done > pr->total) pr->done = pr->total; }   /* the file changes once per block of 1024 tokens: fill in between */
    free(j); return true;
}
static void ui_apply(const progress_t *pr, const char *tool) {
    if (!strcmp(pr->stage, "prefill") && pr->total > 0) {
        G_wu.total = pr->total; G_wu.done = pr->done; G_wu.from = pr->from; G_wu.rate = pr->rate;
        ui_phase("%s", pr->done >= pr->total ? "Saving the snapshot" : "Reading the system prompt and tool list");
    } else if (!strcmp(pr->stage, "read")) ui_phase("Receiving %s's first request", tool);
    else if (pr->events > 0) ui_phase("%s", "Snapshot ready");
}


/* ---- shared warm-up state: the running warm-up writes it, a second `lmq warm-up` shows it ---- */
static bool G_owner = false; static bool G_done = false; static char G_state[PATH_MAX];
static double wall_now(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static double to_wall(double mono) { return wall_now() - (now() - mono); }
static double to_mono(double wall) { return now() - (wall_now() - wall); }
static void state_write(void) {
    if (!G_owner || !G_state[0]) return;
    char tmp[PATH_MAX + 8]; snprintf(tmp, sizeof tmp, "%s.tmp", G_state); FILE *f = fopen(tmp, "w"); if (!f) return;
    const wu_state *w = &G_wu;
    fprintf(f, "state %s\nmodel %s\ntodo %d\nfinished %d\ncur %d\nupdate %d\nt_start %.3f\nt_cur %.3f\nprefill %zu %zu %zu %.3f\nphase %s\n", G_done ? "done" : "running", w->model, w->todo, w->finished, w->cur, w->update ? 1 : 0,
            to_wall(w->t_start), to_wall(w->t_cur_start), w->total, w->done, w->from, w->rate, w->phase);
    for (int i = 0; i < w->ntools; i++) fprintf(f, "tool %s %s %d %d\n", w->tools[i].name, w->tools[i].version[0] ? w->tools[i].version : "-", w->tools[i].installed ? 1 : 0, w->tools[i].todo ? 1 : 0);
    for (int i = 0; i < w->nres; i++) fprintf(f, "res %s %s %zu %.1f %d %s\n", w->res[i].name, w->res[i].version[0] ? w->res[i].version : "-", w->res[i].tokens, w->res[i].secs, w->res[i].ok ? 1 : 0, w->res[i].kind);
    fclose(f); rename(tmp, G_state);
}
/* false when there is no state; done is set when the warm-up has ended */
static bool state_read(wu_state *w, bool *done) {
    char *txt = read_file(G_state); if (!txt) return false;
    memset(w, 0, sizeof *w); w->cur = -1; *done = false;
    for (char *line = strtok(txt, "\n"); line; line = strtok(NULL, "\n")) {
        char a[64], b[64], c[64]; unsigned long long x, y, z; double d, e; int i1, i2;
        if (!strncmp(line, "state ", 6)) *done = !strcmp(line + 6, "done");
        else if (!strncmp(line, "model ", 6)) snprintf(w->model, sizeof w->model, "%s", line + 6);
        else if (sscanf(line, "todo %d", &i1) == 1) w->todo = i1;
        else if (sscanf(line, "finished %d", &i1) == 1) w->finished = i1;
        else if (sscanf(line, "cur %d", &i1) == 1) w->cur = i1;
        else if (sscanf(line, "update %d", &i1) == 1) w->update = i1 != 0;
        else if (sscanf(line, "t_start %lf", &d) == 1) w->t_start = to_mono(d);
        else if (sscanf(line, "t_cur %lf", &d) == 1) w->t_cur_start = to_mono(d);
        else if (sscanf(line, "prefill %llu %llu %llu %lf", &x, &y, &z, &e) == 4) { w->total = (size_t)x; w->done = (size_t)y; w->from = (size_t)z; w->rate = e; }
        else if (!strncmp(line, "phase ", 6)) snprintf(w->phase, sizeof w->phase, "%s", line + 6);
        else if (sscanf(line, "tool %63s %63s %d %d", a, b, &i1, &i2) == 4 && w->ntools < 8) { wu_tool *t = &w->tools[w->ntools++]; snprintf(t->name, sizeof t->name, "%s", a); snprintf(t->version, sizeof t->version, "%s", strcmp(b, "-") ? b : ""); t->installed = i1 != 0; t->todo = i2 != 0; }
        else if (sscanf(line, "res %63s %63s %llu %lf %d %63[^\n]", a, b, &x, &d, &i1, c) >= 5 && w->nres < 8) { wu_result *r = &w->res[w->nres++]; snprintf(r->name, sizeof r->name, "%s", a); snprintf(r->version, sizeof r->version, "%s", strcmp(b, "-") ? b : ""); r->tokens = (size_t)x; r->secs = d; r->ok = i1 != 0; snprintf(r->kind, sizeof r->kind, "%s", c); }
    }
    free(txt); return true;
}
/* a second `lmq warm-up`: show the running one's screen until it ends */
static int warm_view(int pid) {
    fprintf(stderr, "\n  Another warm-up is already running (pid %d): showing its progress. Ctrl-C closes this view; the warm-up keeps going.\n", pid);
    if (G_tty) fputs("\033[?25l", stderr);
    wu_state view; bool done = false; int stale = 0;
    for (;;) {
        if (state_read(&view, &done)) { G_wu = view; ui_draw(); stale = 0; } else if (++stale > 40) break;
        if (done) break;
        if (kill(pid, 0) != 0 && errno == ESRCH) { fprintf(stderr, "\n  The warm-up stopped without finishing.\n\n"); break; }
        usleep(250000);
    }
    if (G_tty) fputs("\033[?25h", stderr);
    return 0;
}

typedef struct { const char *model_dir, *mf_arg; int port; const char **serve_args; int nsa; int cargc; char **cargv; bool warm; const char *warm_tag; } launch_opts;

/* the first number-like word of `bin --version` ("2.1.341 (Claude Code)", "codex-cli 0.174.0", "v2.4.6", "1.8.0") */
static void tool_version(const char *bin, char *out, size_t cap) {
    out[0] = 0; char cmd[200]; snprintf(cmd, sizeof cmd, "%s --version 2>/dev/null", bin);
    FILE *p = popen(cmd, "r"); if (!p) return;
    char line[200]; if (fgets(line, sizeof line, p)) {
        for (char *t = strtok(line, " \t\r\n"); t; t = strtok(NULL, " \t\r\n")) { const char *v = t; if (*v == 'v') v++; if (*v >= '0' && *v <= '9') { snprintf(out, cap, "%s", v); break; } }
    }
    pclose(p);
}


/* before a tool starts: say whether its system prompt is already prepared */
static void launch_hint(const char *tool, const char *bin, const char *model_dir) {
    if (!model_dir) return;
    char sd[1100], canon[1100]; if (!lmq_snap_dir_path(NULL, sd, sizeof sd)) return; lmq_snap_canon(model_dir, canon, sizeof canon);
    lmq_snap_tool t[16]; const size_t n = lmq_snap_tools(sd, canon, t, 16);
    char ver[64]; tool_version(bin, ver, sizeof ver);
    if (!n) { fprintf(stderr, "launch: no warm-up on record. The first request reads %s's system prompt in full (about 2 to 4 minutes); `lmq warm-up` prepares every installed tool once. Going on without it.\n", tool); return; }
    for (size_t i = 0; i < n; i++) if (!strcmp(t[i].name, tool)) {
        if (ver[0] && t[i].version[0] && strcmp(ver, t[i].version)) fprintf(stderr, "launch: %s is %s now; its warm-up was made with %s. If the prompt changed, the first request reads it again; `lmq warm-up %s` refreshes it.\n", tool, ver, t[i].version, tool);
        else if (!lmq_snap_exists(sd, t[i].hash)) fprintf(stderr, "launch: the warm-up snapshot of %s is gone (cleared or replaced); `lmq warm-up %s` rebuilds it.\n", tool, tool);
        return;
    }
    fprintf(stderr, "launch: %s has not been warmed up yet: `lmq warm-up %s` reads its system prompt ahead of time.\n", tool, tool);
}

static int launch_core(const char *client, const launch_opts *o) {
    const int port = o->port; const char *model_dir = o->model_dir, *mf_arg = o->mf_arg; const char **serve_args = o->serve_args; const int nsa = o->nsa; int cargc = o->cargc; char **cargv = o->cargv;
    const client_info *ci = NULL; for (size_t i = 0; i < sizeof CLIENTS / sizeof *CLIENTS; i++) if (!strcmp(client, CLIENTS[i].name)) ci = &CLIENTS[i];
    if (!ci) { fprintf(stderr, "launch: unknown client '%s' (pi, opencode, claude, codex)\n", client); return 2; }
    if (ci->needs) { fprintf(stderr, "launch: %s is not available yet: %s\n", ci->name, ci->needs); return 1; }
    if (!on_path(ci->bin)) { fprintf(stderr, "launch: '%s' is not installed or not on PATH\n", ci->bin); return 1; }

    char err[400] = ""; char occfg[PATH_MAX] = "";
    if (!strcmp(ci->name, "pi") ? !setup_pi(port, err, sizeof err) : !setup_opencode(port, occfg, sizeof occfg, err, sizeof err)) { fprintf(stderr, "launch: %s\n", err); return 1; }

    pid_t server = 0;
    if (o->warm && server_up(port)) { fprintf(stderr, "warm: a server is already running on port %d; stop it first (warm starts its own, with replies cut to one token)\n", port); return 1; }
    if (server_up(port)) fprintf(stderr, "launch: using the server already running on port %d\n", port);
    else {
        char *remembered = NULL; if (!model_dir) { lmq_modelfile mf; char mp[1100]; if (load_modelfile(mf_arg, &mf, mp, sizeof mp) && mf.model_dir[0]) { remembered = strdup(mf.model_dir); model_dir = remembered; } }
        if (!model_dir) { fprintf(stderr, "launch: no model folder known: run `lmq setup` once, or pass --model DIR\n"); return 2; }
        char self[PATH_MAX]; uint32_t sz = sizeof self; if (_NSGetExecutablePath(self, &sz)) { fprintf(stderr, "launch: cannot find my own path\n"); return 1; }
        char *logp = home_path(".cache/lmq/serve.log"), *logd = home_path(".cache/lmq"); if (logd) mkdirs(logd);
        char pstr[16]; snprintf(pstr, sizeof pstr, "%d", port);
        char *args[52]; int n = 0; args[n++] = self; args[n++] = "serve"; args[n++] = (char *)model_dir; args[n++] = "--port"; args[n++] = pstr;
        if (mf_arg) { args[n++] = "--modelfile"; args[n++] = (char *)mf_arg; }
        for (int i = 0; i < nsa; i++) args[n++] = (char *)serve_args[i];
        args[n] = NULL;
        if (o->warm) { setenv("LMQ_WARM", "1", 1); if (o->warm_tag) setenv("LMQ_TAG", o->warm_tag, 1); setenv("LMQ_PROGRESS", G_progress, 1); remove(G_progress); }
        server = fork();
        if (o->warm && server != 0) { unsetenv("LMQ_WARM"); unsetenv("LMQ_TAG"); unsetenv("LMQ_PROGRESS"); }
        if (server < 0) { perror("fork"); return 1; }
        if (!server) {
            if (logp) { FILE *f = freopen(logp, "w", stderr); (void)f; freopen("/dev/null", "w", stdout); }
            freopen("/dev/null", "r", stdin);
            execv(self, args); _exit(127);
        }
        if (!o->warm) fprintf(stderr, "launch: starting the server (log: %s); loading takes a few seconds\n", logp ? logp : "none"); else ui_phase("%s", "Loading the model (a few seconds)");
        const double t0 = now(); bool up = false;
        while (now() - t0 < 180) {
            int st; if (waitpid(server, &st, WNOHANG) == server) { fprintf(stderr, "launch: the server exited; see %s\n", logp ? logp : "its log"); free(logp); free(logd); free(remembered); return 1; }
            if (server_up(port)) { up = true; break; }
            if (o->warm) ui_draw();
            usleep(500000);
        }
        free(logp); free(logd);
        if (!up) { fprintf(stderr, "launch: the server did not come up in 180 s\n"); kill(server, SIGINT); waitpid(server, NULL, 0); free(remembered); return 1; }
        if (!remembered) remember_model(mf_arg, model_dir);
        if (!o->warm) fprintf(stderr, "launch: server ready in %.0f s\n", now() - t0);
        free(remembered);
    }

    /* the client */
    char *args[64]; int n = 0; args[n++] = (char *)ci->bin;
    char codex_provider[400], codex_url[64], codex_catalog_path[PATH_MAX], codex_catalog_arg[PATH_MAX + 32];
    if (!strcmp(ci->name, "pi")) { args[n++] = "--provider"; args[n++] = "lmq"; args[n++] = "--model"; args[n++] = MODEL_ID; }
    if (!strcmp(ci->name, "codex")) {
        snprintf(codex_provider, sizeof codex_provider, "model_providers.lmq={ name = \"LM-QWENT\", base_url = \"http://127.0.0.1:%d/v1\", wire_api = \"responses\", requires_openai_auth = false }", port);
        snprintf(codex_url, sizeof codex_url, "model=\"%s\"", MODEL_ID);
        args[n++] = "-c"; args[n++] = codex_provider; args[n++] = "-c"; args[n++] = "model_provider=\"lmq\""; args[n++] = "-c"; args[n++] = codex_url;
        args[n++] = "-c"; args[n++] = "model_context_window=131072";
        char cerr[300] = "";
        if (setup_codex_catalog(port, codex_catalog_path, sizeof codex_catalog_path, cerr, sizeof cerr)) {
            snprintf(codex_catalog_arg, sizeof codex_catalog_arg, "model_catalog_json=\"%s\"", codex_catalog_path);
            args[n++] = "-c"; args[n++] = codex_catalog_arg;
        } else fprintf(stderr, "launch: %s; Codex will not list the model\n", cerr);
    }
    if (!strcmp(ci->name, "claude")) {
        char base[64]; snprintf(base, sizeof base, "http://127.0.0.1:%d", port);
        setenv("ANTHROPIC_BASE_URL", base, 1); setenv("ANTHROPIC_AUTH_TOKEN", "lmq", 1); unsetenv("ANTHROPIC_API_KEY");
        setenv("ANTHROPIC_MODEL", MODEL_ID, 1); setenv("ANTHROPIC_SMALL_FAST_MODEL", MODEL_ID, 1);
        setenv("ANTHROPIC_DEFAULT_OPUS_MODEL", MODEL_ID, 1); setenv("ANTHROPIC_DEFAULT_SONNET_MODEL", MODEL_ID, 1); setenv("ANTHROPIC_DEFAULT_HAIKU_MODEL", MODEL_ID, 1);
        setenv("API_TIMEOUT_MS", "3600000", 1);                  /* the first request reads a prompt of about 20,000 tokens */
        setenv("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1", 1); setenv("DISABLE_TELEMETRY", "1", 1);
    }
    char oc_model[64] = "";
    if (!strcmp(ci->name, "opencode")) {                                 /* opencode remembers the last model you chose and would use it over the config: name ours on the command line */
        bool own = false; for (int i = 0; i < cargc; i++) if (!strcmp(cargv[i], "-m") || !strcmp(cargv[i], "--model")) own = true;
        snprintf(oc_model, sizeof oc_model, "lmq/%s", OPENCODE_ID);
        args[n++] = "--standalone";                                       /* opencode 2.x serves clients from a background service that never sees our config: use a private one */
        if (!own) {
            int i0 = 0;
            if (cargc > 0 && cargv[0][0] != '-') { args[n++] = cargv[0]; i0 = 1; }          /* a subcommand such as run comes first */
            args[n++] = "--model"; args[n++] = oc_model;
            for (int i = i0; i < cargc && n < 62; i++) args[n++] = cargv[i];
            cargc = 0;
        }
    }
    for (int i = 0; i < cargc && n < 62; i++) args[n++] = cargv[i];
    args[n] = NULL;
    if (occfg[0]) setenv("OPENCODE_CONFIG", occfg, 1);
    if (!o->warm) {
        char *md_alloc = NULL; const char *md = o->model_dir;          /* not the local model_dir: it may point at a string freed after the server started */
        if (!md) { lmq_modelfile mf; char mp[1100]; if (load_modelfile(mf_arg, &mf, mp, sizeof mp) && mf.model_dir[0]) { md_alloc = strdup(mf.model_dir); md = md_alloc; } }
        launch_hint(ci->name, ci->bin, md); free(md_alloc);
    }
    if (!o->warm) fprintf(stderr, "launch: %s -> lmq serve on port %d\n", ci->name, port);
    int status = 0; const long req0 = health_requests(port);
    const pid_t child = fork();
    if (child < 0) { perror("fork"); status = 1; }
    else if (!child) {
        if (o->warm) { char lp[PATH_MAX]; char *d = home_path(".cache/lmq"); snprintf(lp, sizeof lp, "%s/warm-%s.log", d ? d : "/tmp", ci->name); free(d); freopen(lp, "w", stdout); freopen(lp, "a", stderr); freopen("/dev/null", "r", stdin); }
        execvp(ci->bin, args); perror(ci->bin); _exit(127);
    }
    else {
        signal(SIGINT, SIG_IGN); signal(SIGQUIT, SIG_IGN);       /* Ctrl-C belongs to the client while it runs */
        if (!o->warm) { int ws; while (waitpid(child, &ws, 0) < 0 && errno == EINTR) {} status = WIFEXITED(ws) ? WEXITSTATUS(ws) : 1; }
        else {                                                   /* warm-up: wait until the server has read the system prompt (saved or restored a snapshot), then stop the tool */
            const double t0 = now(); bool exited = false; int ws = 0; status = 1; progress_t pr; memset(&pr, 0, sizeof pr);
            G_wu.t_cur_start = t0; ui_phase("Waiting for %s to send its first request", client);
            while (now() - t0 < 1800) {
                if (!exited && waitpid(child, &ws, WNOHANG) == child) exited = true;
                const bool have = progress_read(&pr);
                if (have) ui_apply(&pr, client);
                ui_draw();
                if (have && pr.events >= 1 && !strcmp(pr.stage, "idle")) { status = 0; break; }
                if (exited && !have) break;
                if (exited) { usleep(300000); if (progress_read(&pr) && pr.events >= 1) { status = 0; break; } if (now() - t0 > 5 && !strcmp(pr.stage, "idle")) break; }
                usleep(250000);
            }
            if (!exited) { kill(child, SIGTERM); usleep(300000); kill(child, SIGKILL); waitpid(child, &ws, 0); }
            if (status == 0) { G_wu.total = pr.tokens; G_wu.done = pr.tokens; snprintf(G_wu.phase, sizeof G_wu.phase, "%s", strcmp(pr.action, "restored") ? "Snapshot saved" : "Snapshot already there"); G_wu.rate = 0;
                               strncpy(G_wu.res[G_wu.nres].kind, !strcmp(pr.action, "restored") ? "already up to date" : G_wu.update ? "updated" : "new", 23); G_wu.res[G_wu.nres].tokens = pr.tokens; }
        }
            }
    if (!o->warm && req0 >= 0 && health_requests(port) == req0) fprintf(stderr, "launch: warning: %s sent no request to lmq. The answers came from another model it has selected (not LM-QWENT); pick the lmq model inside %s.\n", client, client);
    if (server) { if (!o->warm) fprintf(stderr, "launch: stopping the server\n"); kill(server, SIGINT); waitpid(server, NULL, 0); }
    return status;
}

int lmq_launch(int argc, char **argv) {
    const char *client = NULL, *model_dir = getenv("LMQ_MODEL_DIR"), *mf_arg = NULL; int port = 8080; bool list = false, port_given = false;
    const char *serve_args[32]; int nsa = 0; int cargc = 0; char **cargv = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--")) { cargv = argv + i + 1; cargc = argc - i - 1; break; }
        else if (!strcmp(argv[i], "--list")) list = true;
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) { port = atoi(argv[++i]); port_given = true; }
        else if (!strcmp(argv[i], "--modelfile") && i + 1 < argc) mf_arg = argv[++i];
        else if (!strcmp(argv[i], "--serve-arg") && i + 1 < argc && nsa < 32) serve_args[nsa++] = argv[++i];
        else if (argv[i][0] != '-' && !client) client = argv[i];
        else { usage(); return 2; }
    }
    { lmq_modelfile mf; char mp[1100]; if (!port_given && load_modelfile(mf_arg, &mf, mp, sizeof mp)) port = mf.port; }
    if (list) {
        printf("server on port %d: %s\n", port, server_up(port) ? "running" : "not running");
        for (size_t i = 0; i < sizeof CLIENTS / sizeof *CLIENTS; i++) printf("  %-9s %s%s%s\n", CLIENTS[i].name, on_path(CLIENTS[i].bin) ? "installed" : "not installed", CLIENTS[i].needs ? "; " : "", CLIENTS[i].needs ? CLIENTS[i].needs : "");
        return 0;
    }
    const client_info *ci0 = NULL; (void)ci0;
    launch_opts o = { model_dir, mf_arg, port, serve_args, nsa, cargc, cargv, false, NULL };
    return launch_core(client, &o);
}

/* lmq warm-up [TOOL...]: for each installed tool, start the server in warm mode, let the tool send its first request (non-interactive), save the snapshot of its system prompt and tool list */
int lmq_warm(int argc, char **argv) {
    const char *model_dir = getenv("LMQ_MODEL_DIR"), *mf_arg = NULL; int port = 8080; bool port_given = false;
    const char *serve_args[32]; int nsa = 0; const char *want[8]; int nw = 0; bool force = false;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) { port = atoi(argv[++i]); port_given = true; }
        else if (!strcmp(argv[i], "--modelfile") && i + 1 < argc) mf_arg = argv[++i];
        else if (!strcmp(argv[i], "--serve-arg") && i + 1 < argc && nsa < 32) serve_args[nsa++] = argv[++i];
        else if (!strcmp(argv[i], "--force")) force = true;
        else if (argv[i][0] != '-' && nw < 8) want[nw++] = argv[i];
        else { fprintf(stderr, "usage: lmq warm-up [pi|opencode|claude|codex]... [--force] [--model DIR] [--port N] [--modelfile FILE] [--serve-arg ARG]...\n"); return 2; }
    }
    char *remembered = NULL;
    { lmq_modelfile mf; char mp[1100]; if (load_modelfile(mf_arg, &mf, mp, sizeof mp)) { if (!port_given) port = mf.port; if (!model_dir && mf.model_dir[0]) { remembered = strdup(mf.model_dir); model_dir = remembered; } } }
    if (!model_dir) { fprintf(stderr, "warm-up: no model folder known: run `lmq setup` once, or pass --model DIR\n"); return 2; }
    char canon[1100]; lmq_snap_canon(model_dir, canon, sizeof canon);
    char sd[1100]; lmq_snap_dir_path(NULL, sd, sizeof sd);
    snprintf(G_progress, sizeof G_progress, "%s/warm-progress.json", sd);
    G_tty = isatty(2) != 0; G_color = G_tty && !getenv("NO_COLOR");
    snprintf(G_state, sizeof G_state, "%s/warm-state.txt", sd);
    char lockp[PATH_MAX]; snprintf(lockp, sizeof lockp, "%s/warm-up.lock", sd);
    const int lockfd = open(lockp, O_CREAT | O_RDWR, 0644);
    if (lockfd >= 0) fcntl(lockfd, F_SETFD, FD_CLOEXEC);                   /* the server and the tool must not inherit the lock */
    if (lockfd >= 0 && flock(lockfd, LOCK_EX | LOCK_NB) != 0) {              /* a warm-up is running: show it */
        char pb[32] = ""; const ssize_t rn = read(lockfd, pb, sizeof pb - 1); if (rn > 0) pb[rn] = 0;
        free(remembered); return warm_view(atoi(pb));
    }
    if (lockfd >= 0) { char pb[32]; const int k = snprintf(pb, sizeof pb, "%d\n", (int)getpid()); if (ftruncate(lockfd, 0) == 0 && write(lockfd, pb, (size_t)k) < 0) {} }
    G_owner = true;

    memset(&G_wu, 0, sizeof G_wu); G_wu.cur = -1; snprintf(G_wu.model, sizeof G_wu.model, "%s", MODEL_ID);
    for (size_t i = 0; i < sizeof CLIENTS / sizeof *CLIENTS && G_wu.ntools < 8; i++) {
        const client_info *ci = &CLIENTS[i]; if (ci->needs) continue;
        wu_tool *t = &G_wu.tools[G_wu.ntools++]; snprintf(t->name, sizeof t->name, "%s", ci->name);
        t->installed = on_path(ci->bin); if (t->installed) tool_version(ci->bin, t->version, sizeof t->version);
        if (!t->version[0] && t->installed) snprintf(t->version, sizeof t->version, "?");
        bool wanted = !nw; for (int k = 0; k < nw; k++) if (!strcmp(want[k], ci->name)) wanted = true;
        t->todo = t->installed && wanted; if (t->todo) G_wu.todo++;
    }
    for (int k = 0; k < nw; k++) { bool known = false; for (int i = 0; i < G_wu.ntools; i++) if (!strcmp(want[k], G_wu.tools[i].name)) known = true; if (!known) { fprintf(stderr, "warm-up: unknown tool '%s' (pi, opencode, claude, codex)\n", want[k]); free(remembered); return 2; } }
    if (!G_wu.todo) { ui_draw(); fprintf(stderr, "\n warm-up: nothing to do: none of the requested tools is installed.\n\n"); free(remembered); return 1; }
    { lmq_snap_tool have[16]; const size_t nh = lmq_snap_tools(sd, canon, have, 16);       /* tools whose version and snapshot are unchanged need nothing */
      for (int i = 0; i < G_wu.ntools && !force; i++) {
        wu_tool *t = &G_wu.tools[i]; if (!t->todo) continue;
        for (size_t k = 0; k < nh; k++) if (!strcmp(have[k].name, t->name) && !strcmp(have[k].version, t->version) && lmq_snap_exists(sd, have[k].hash)) {
            t->todo = false; G_wu.todo--;
            wu_result *r = &G_wu.res[G_wu.nres++]; memset(r, 0, sizeof *r); snprintf(r->name, sizeof r->name, "%s", t->name); snprintf(r->version, sizeof r->version, "%s", t->version);
            snprintf(r->kind, sizeof r->kind, "up to date"); r->tokens = have[k].tokens; r->ok = true; break;
        }
      } }
    if (!G_wu.todo) { G_wu.t_start = now(); ui_draw(); fprintf(stderr, "\n Nothing to do: the system prompts of the installed tools are already prepared (same tool versions). `lmq warm-up --force` reads them again.\n\n"); free(remembered); return 0; }

    { lmq_snap_tool before[16]; const size_t nb = lmq_snap_tools(sd, canon, before, 16);
      if (G_tty) fputs("\033[?25l", stderr);                  /* hide the cursor while the screen redraws */
      G_wu.t_start = now();
      int failed = 0;
      for (int i = 0; i < G_wu.ntools; i++) {
        wu_tool *t = &G_wu.tools[i]; if (!t->todo) continue;
        char tag[140]; snprintf(tag, sizeof tag, "%s@%s", t->name, t->version);
        G_wu.cur = i; G_wu.total = G_wu.done = G_wu.from = 0; G_wu.rate = 0; G_wu.update = false; G_wu.t_cur_start = now();
        for (size_t k = 0; k < nb; k++) if (!strcmp(before[k].name, t->name)) G_wu.update = true;
        snprintf(G_wu.phase, sizeof G_wu.phase, "Starting");
        char *cargv[8]; int c = 0;
        if (!strcmp(t->name, "pi")) { cargv[c++] = "-p"; cargv[c++] = "hi"; }
        else if (!strcmp(t->name, "opencode")) { cargv[c++] = "run"; cargv[c++] = "hi"; }
        else if (!strcmp(t->name, "claude")) { cargv[c++] = "-p"; cargv[c++] = "hi"; }
        else if (!strcmp(t->name, "codex")) { cargv[c++] = "exec"; cargv[c++] = "--skip-git-repo-check"; cargv[c++] = "hi"; }
        launch_opts o = { model_dir, mf_arg, port, serve_args, nsa, c, cargv, true, tag };
        const double t_start = now();
        wu_result *r = &G_wu.res[G_wu.nres]; memset(r, 0, sizeof *r); snprintf(r->name, sizeof r->name, "%s", t->name); snprintf(r->version, sizeof r->version, "%s", t->version);
        const int rc = launch_core(t->name, &o);
        r->secs = now() - t_start; r->ok = rc == 0;
        if (rc != 0) { snprintf(r->kind, sizeof r->kind, "no prompt seen"); failed++; }
        G_wu.nres++; G_wu.finished++; G_wu.cur = -1; ui_draw();
      }
      G_done = true; ui_draw();
      if (G_tty) fputs("\033[?25h", stderr);
      free(remembered);
      if (failed) fprintf(stderr, "\n %d tool%s could not be warmed up; the log of each is in %s/warm-<tool>.log\n\n", failed, failed == 1 ? "" : "s", sd);
      else if (!G_tty) fprintf(stderr, "warm-up: %d tools ready\n", G_wu.finished);
      return failed ? 1 : 0; }
}
