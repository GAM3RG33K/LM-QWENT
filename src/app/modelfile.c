#include "modelfile.h"

#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

void lmq_modelfile_defaults(lmq_modelfile *m) {
    memset(m, 0, sizeof *m);
    m->context = 131072; m->kv_bits = 8; m->ram_gb = 0; m->think = 1; snprintf(m->effort, sizeof m->effort, "low");
    m->temp = 0.7f; m->top_k = 20; m->top_p = 0.95f; m->max_tokens = 32768; m->tools = 1; snprintf(m->permissions, sizeof m->permissions, "ask");
    snprintf(m->host, sizeof m->host, "127.0.0.1"); m->port = 8080;
    snprintf(m->cache_route, sizeof m->cache_route, "off"); m->prefill_block = 1024;
}

static bool is_file(const char *p) { struct stat st; return !stat(p, &st) && S_ISREG(st.st_mode); }

void lmq_modelfile_find(const char *explicit_path, char *out, size_t cap, bool *exists) {
    if (explicit_path) { snprintf(out, cap, "%s", explicit_path); *exists = is_file(out); return; }
    if (is_file("lmq-modelfile")) { snprintf(out, cap, "lmq-modelfile"); *exists = true; return; }
    const char *h = getenv("HOME");
    snprintf(out, cap, "%s/.config/lmq/lmq-modelfile", h ? h : ".");
    *exists = is_file(out);
}

static void trim(char *s) {
    size_t n = strlen(s); while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ' || s[n - 1] == '\t')) s[--n] = 0;
}

bool lmq_modelfile_load(const char *path, lmq_modelfile *m, char *err, size_t en) {
    FILE *f = fopen(path, "r"); if (!f) { snprintf(err, en, "cannot read %s: %s", path, strerror(errno)); return false; }
    char line[4096];
    while (fgets(line, sizeof line, f)) {
        char *p = line; while (*p == ' ' || *p == '\t') p++;
        if (!*p || *p == '#' || *p == '\n') continue;
        char *val = p; while (*val && *val != ' ' && *val != '\t' && *val != '\n') val++;
        if (*val) *val++ = 0;
        while (*val == ' ' || *val == '\t') val++;
        trim(val);
        const char *k = p;
        if (!strcmp(k, "model_dir")) snprintf(m->model_dir, sizeof m->model_dir, "%s", val);
        else if (!strcmp(k, "context")) m->context = (unsigned)strtoul(val, NULL, 10);
        else if (!strcmp(k, "kv_bits")) m->kv_bits = atoi(val) == 16 ? 16 : 8;
        else if (!strcmp(k, "ram_gb")) m->ram_gb = strtod(val, NULL);
        else if (!strcmp(k, "thinking")) m->think = strcmp(val, "off") && strcmp(val, "0") && strcmp(val, "false");
        else if (!strcmp(k, "effort")) snprintf(m->effort, sizeof m->effort, "%s", val);
        else if (!strcmp(k, "temperature")) m->temp = (float)atof(val);
        else if (!strcmp(k, "top_k")) m->top_k = atoi(val);
        else if (!strcmp(k, "top_p")) m->top_p = (float)atof(val);
        else if (!strcmp(k, "max_tokens")) m->max_tokens = atoi(val) > 0 ? atoi(val) : m->max_tokens;
        else if (!strcmp(k, "tools")) m->tools = strcmp(val, "off") && strcmp(val, "0") && strcmp(val, "false");
        else if (!strcmp(k, "permissions")) snprintf(m->permissions, sizeof m->permissions, "%s", val);
        else if (!strcmp(k, "vision")) snprintf(m->mmproj, sizeof m->mmproj, "%s", !strcmp(val, "off") ? "" : val);
        else if (!strcmp(k, "system")) snprintf(m->system, sizeof m->system, "%s", !strcmp(val, "default") ? "" : val);
        else if (!strcmp(k, "host")) snprintf(m->host, sizeof m->host, "%s", val);
        else if (!strcmp(k, "port")) m->port = atoi(val) > 0 ? atoi(val) : m->port;
        else if (!strcmp(k, "cache_route")) snprintf(m->cache_route, sizeof m->cache_route, "%s", val);
        else if (!strcmp(k, "prefill_block")) m->prefill_block = (unsigned)strtoul(val, NULL, 10);
    }
    fclose(f); return true;
}

bool lmq_modelfile_save(const char *path, const lmq_modelfile *m, char *err, size_t en) {
    char dir[1100]; snprintf(dir, sizeof dir, "%s", path);
    char *sl = strrchr(dir, '/');
    if (sl && sl != dir) { *sl = 0; for (char *p = dir + 1; *p; p++) if (*p == '/') { *p = 0; mkdir(dir, 0755); *p = '/'; } mkdir(dir, 0755); }
    char tmp[1200]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w"); if (!f) { snprintf(err, en, "cannot write %s: %s", path, strerror(errno)); return false; }
    fprintf(f,
        "# lmq-modelfile: remembered by `lmq chat` and `lmq serve` so the next run needs no arguments.\n"
        "# Edit freely. Command-line flags override these values. Run `lmq setup` to answer the questions again.\n\n"
        "# folder with the GGUF shards (directly, or in a UD-IQ1_S or UD-IQ4_XS sub-folder)\n"
        "model_dir %s\n\n"
        "# context window in tokens, and KV cache precision (8 or 16 bits)\n"
        "context %u\nkv_bits %d\n\n"
        "# engine memory budget in GB; 0 = default (about 46%% of RAM). Raise it for very long contexts.\n"
        "ram_gb %g\n\n"
        "# generation\n"
        "thinking %s\neffort %s\ntemperature %g\ntop_k %d\ntop_p %g\nmax_tokens %d\n\n"
        "# chat: built-in tools (on/off), approval level (ask, dangerous, yolo), vision projector file (off = none),\n"
        "# system prompt (default, none, or one line of text)\n"
        "tools %s\npermissions %s\nvision %s\nsystem %s\n\n"
        "# serve\n"
        "host %s\nport %d\n\n"
        "# speed options (both off by default)\n"
        "# cache_route: on lets a token use a near-equal expert already in memory instead of a low-weight one that must be read\n"
        "#   from the SSD (about 2x faster generation on the 4-bit file, perplexity +6%%); off, on, or SKIP,MARGIN such as 0.10,1.0\n"
        "# prefill_block: 2048 reads long prompts in bigger blocks (about a quarter faster); the extra memory is borrowed\n"
        "#   from the expert cache only while a long prompt is read. 1024 = off\n"
        "cache_route %s\nprefill_block %u\n",
        m->model_dir, m->context, m->kv_bits, m->ram_gb, m->think ? "on" : "off", m->effort, (double)m->temp, m->top_k, (double)m->top_p, m->max_tokens,
        m->tools ? "on" : "off", m->permissions, m->mmproj[0] ? m->mmproj : "off", m->system[0] ? m->system : "default", m->host, m->port, m->cache_route, m->prefill_block);
    const bool ok = fclose(f) == 0;
    if (!ok || rename(tmp, path)) { snprintf(err, en, "cannot write %s", path); remove(tmp); return false; }
    return true;
}

static bool has_gguf(const char *dir) {
    DIR *d = opendir(dir); if (!d) return false;
    struct dirent *e; bool found = false;
    while ((e = readdir(d))) { size_t l = strlen(e->d_name); if (l > 5 && !strcmp(e->d_name + l - 5, ".gguf") && strncmp(e->d_name, "mmproj", 6)) { found = true; break; } }
    closedir(d); return found;
}

bool lmq_modelfile_dir_ok(const char *dir) {
    char sub[1100]; snprintf(sub, sizeof sub, "%s/UD-IQ1_S", dir);
    if (has_gguf(sub)) return true;
    snprintf(sub, sizeof sub, "%s/UD-IQ4_XS", dir);
    return has_gguf(sub) || has_gguf(dir);
}

/* ---- the form ---- */
static bool ask(const char *label, const char *def, char *out, size_t cap) {
    if (def && def[0]) fprintf(stderr, "  %s [%s]: ", label, def); else fprintf(stderr, "  %s: ", label);
    fflush(stderr);
    char line[2200];
    if (!fgets(line, sizeof line, stdin)) return false;
    trim(line);
    char *p = line; while (*p == ' ') p++;
    snprintf(out, cap, "%s", *p ? p : (def ? def : ""));
    return true;
}

static void expand_home(char *s, size_t cap) {
    if (s[0] == '~' && (s[1] == '/' || !s[1])) { const char *h = getenv("HOME"); if (h) { char t[1100]; snprintf(t, sizeof t, "%s%s", h, s + 1); snprintf(s, cap, "%s", t); } }
}

bool lmq_modelfile_form(lmq_modelfile *m, const char *save_path, bool for_serve) {
    fprintf(stderr, "\n  LM-QWENT setup. Your answers are saved to\n    %s\n  and reused: next time just run `lmq chat` or `lmq serve`. Enter keeps the value in [brackets].\n\n", save_path);
    char v[2200], def[64];
    for (;;) {
        if (!ask("model folder (the folder with the .gguf files)", m->model_dir, v, sizeof v)) return false;
        expand_home(v, sizeof v);
        if (!v[0]) { fprintf(stderr, "  a model folder is needed\n"); continue; }
        if (lmq_modelfile_dir_ok(v)) { snprintf(m->model_dir, sizeof m->model_dir, "%s", v); break; }
        fprintf(stderr, "  no model .gguf files found in %s (or its UD-IQ1_S or UD-IQ4_XS folder); try the sub-folder that holds them\n", v);
    }
    snprintf(def, sizeof def, "%u", m->context ? m->context : 131072);
    if (!ask("context window in tokens (more uses more memory)", def, v, sizeof v)) return false;
    if (strtoul(v, NULL, 10) >= 512) m->context = (unsigned)strtoul(v, NULL, 10);
    snprintf(def, sizeof def, "%d", m->kv_bits);
    if (!ask("KV cache bits, 8 or 16 (8 halves the cache memory)", def, v, sizeof v)) return false;
    m->kv_bits = atoi(v) == 16 ? 16 : 8;
    if (m->ram_gb > 0) snprintf(def, sizeof def, "%g", m->ram_gb); else def[0] = 0;
    if (!ask("memory budget in GB, empty = default (about 46% of RAM)", def, v, sizeof v)) return false;
    m->ram_gb = v[0] ? strtod(v, NULL) : 0;
    if (!ask("thinking before answers, on or off", m->think ? "on" : "off", v, sizeof v)) return false;
    m->think = strcmp(v, "off") != 0;
    if (m->think) {
        if (!ask("thinking effort: xhigh, high, low or default", m->effort[0] && strcmp(m->effort, "off") ? m->effort : "low", v, sizeof v)) return false;
        snprintf(m->effort, sizeof m->effort, "%s", v);
    }
    snprintf(def, sizeof def, "%g", (double)m->temp);
    if (!ask("temperature (0 = always the most likely token)", def, v, sizeof v)) return false;
    m->temp = (float)atof(v);
    snprintf(def, sizeof def, "%d", m->max_tokens);
    if (!ask("longest reply in tokens", def, v, sizeof v)) return false;
    if (atoi(v) > 0) m->max_tokens = atoi(v);
    if (!ask("faster generation from a near-equal expert already in memory (cache route), off, on or SKIP,MARGIN: about 2x on the 4-bit file, perplexity +6%", m->cache_route[0] ? m->cache_route : "off", v, sizeof v)) return false;
    { float a1 = 0, b1 = 0; if (!strcmp(v, "off") || !strcmp(v, "on") || (sscanf(v, "%f,%f", &a1, &b1) >= 1 && a1 >= 0 && a1 <= 1 && b1 >= 0)) snprintf(m->cache_route, sizeof m->cache_route, "%s", v); else fprintf(stderr, "  not understood, cache route stays %s\n", m->cache_route); }
    snprintf(def, sizeof def, "%u", m->prefill_block ? m->prefill_block : 1024);
    if (!ask("prompt block size, 1024 or 2048 (2048 reads long prompts about a quarter faster)", def, v, sizeof v)) return false;
    if (atoi(v) == 1024 || atoi(v) == 2048) m->prefill_block = (unsigned)atoi(v);
    if (!for_serve) {
        if (!ask("tools for the chat (files, shell, web search), on or off", m->tools ? "on" : "off", v, sizeof v)) return false;
        m->tools = strcmp(v, "off") != 0;
        if (m->tools) {
            if (!ask("ask before tools run: ask (every call), dangerous (only shell, writes, network) or yolo (never)", m->permissions, v, sizeof v)) return false;
            if (!strcmp(v, "ask") || !strcmp(v, "dangerous") || !strcmp(v, "yolo")) snprintf(m->permissions, sizeof m->permissions, "%s", v);
        }
        if (!ask("vision projector file (mmproj .gguf), empty = no image input", m->mmproj, v, sizeof v)) return false;
        expand_home(v, sizeof v); snprintf(m->mmproj, sizeof m->mmproj, "%s", !strcmp(v, "off") ? "" : v);
        if (!ask("system prompt: default, none, or one line of text", m->system[0] ? m->system : "default", v, sizeof v)) return false;
        snprintf(m->system, sizeof m->system, "%s", !strcmp(v, "default") ? "" : v);
    } else {
        if (!ask("server address (127.0.0.1 keeps it on this machine)", m->host, v, sizeof v)) return false;
        snprintf(m->host, sizeof m->host, "%s", v);
        snprintf(def, sizeof def, "%d", m->port);
        if (!ask("server port", def, v, sizeof v)) return false;
        if (atoi(v) > 0) m->port = atoi(v);
    }
    fprintf(stderr, "\n");
    return true;
}
