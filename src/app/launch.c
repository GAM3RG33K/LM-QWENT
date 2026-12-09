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

#include "json.h"
#include "modelfile.h"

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
        "{\"baseUrl\":\"%s\",\"api\":\"openai-completions\",\"apiKey\":\"none\",\"compat\":{\"supportsDeveloperRole\":false,\"supportsReasoningEffort\":false},"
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
    char buf[1500]; const int k = snprintf(buf, sizeof buf,
        "{\n  \"$schema\": \"https://opencode.ai/config.json\",\n  \"model\": \"lmq/%s\",\n  \"provider\": {\n    \"lmq\": {\n      \"npm\": \"@ai-sdk/openai-compatible\",\n      \"name\": \"LM-QWENT\",\n"
        "      \"options\": { \"baseURL\": \"http://127.0.0.1:%d/v1\", \"apiKey\": \"none\" },\n      \"models\": {\n        \"%s\": { \"name\": \"%s\", \"tool_call\": true, \"reasoning\": true, \"limit\": { \"context\": 131072, \"output\": 8192 } }\n      }\n    }\n  }\n}\n",
        OPENCODE_ID, port, OPENCODE_ID, MODEL_ID);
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
    if (!client) { usage(); return 2; }
    const client_info *ci = NULL; for (size_t i = 0; i < sizeof CLIENTS / sizeof *CLIENTS; i++) if (!strcmp(client, CLIENTS[i].name)) ci = &CLIENTS[i];
    if (!ci) { fprintf(stderr, "launch: unknown client '%s' (pi, opencode, claude, codex)\n", client); return 2; }
    if (ci->needs) { fprintf(stderr, "launch: %s is not available yet: %s\n", ci->name, ci->needs); return 1; }
    if (!on_path(ci->bin)) { fprintf(stderr, "launch: '%s' is not installed or not on PATH\n", ci->bin); return 1; }

    char err[400] = ""; char occfg[PATH_MAX] = "";
    if (!strcmp(ci->name, "pi") ? !setup_pi(port, err, sizeof err) : !setup_opencode(port, occfg, sizeof occfg, err, sizeof err)) { fprintf(stderr, "launch: %s\n", err); return 1; }

    pid_t server = 0;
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
        server = fork();
        if (server < 0) { perror("fork"); return 1; }
        if (!server) {
            if (logp) { FILE *f = freopen(logp, "w", stderr); (void)f; freopen("/dev/null", "w", stdout); }
            freopen("/dev/null", "r", stdin);
            execv(self, args); _exit(127);
        }
        fprintf(stderr, "launch: starting the server (log: %s); loading takes a few seconds\n", logp ? logp : "none");
        const double t0 = now(); bool up = false;
        while (now() - t0 < 180) {
            int st; if (waitpid(server, &st, WNOHANG) == server) { fprintf(stderr, "launch: the server exited; see %s\n", logp ? logp : "its log"); free(logp); free(logd); free(remembered); return 1; }
            if (server_up(port)) { up = true; break; }
            usleep(500000);
        }
        free(logp); free(logd);
        if (!up) { fprintf(stderr, "launch: the server did not come up in 180 s\n"); kill(server, SIGINT); waitpid(server, NULL, 0); free(remembered); return 1; }
        if (!remembered) remember_model(mf_arg, model_dir);
        fprintf(stderr, "launch: server ready in %.0f s\n", now() - t0); free(remembered);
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
    for (int i = 0; i < cargc && n < 62; i++) args[n++] = cargv[i];
    args[n] = NULL;
    if (occfg[0]) setenv("OPENCODE_CONFIG", occfg, 1);
    fprintf(stderr, "launch: %s -> lmq serve on port %d\n", ci->name, port);
    int status = 0;
    const pid_t child = fork();
    if (child < 0) { perror("fork"); status = 1; }
    else if (!child) { execvp(ci->bin, args); perror(ci->bin); _exit(127); }
    else {
        signal(SIGINT, SIG_IGN); signal(SIGQUIT, SIG_IGN);       /* Ctrl-C belongs to the client while it runs */
        int ws; while (waitpid(child, &ws, 0) < 0 && errno == EINTR) {}
        status = WIFEXITED(ws) ? WEXITSTATUS(ws) : 1;
    }
    if (server) { fprintf(stderr, "launch: stopping the server\n"); kill(server, SIGINT); waitpid(server, NULL, 0); }
    return status;
}
