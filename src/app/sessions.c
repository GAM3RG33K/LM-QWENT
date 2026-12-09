#include "sessions.h"

#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "json.h"

static bool sessions_dir(char *out, size_t cap) {
    const char *env = getenv("LMQ_SESSIONS_DIR"), *home = getenv("HOME");
    if (env && *env) snprintf(out, cap, "%s", env);
    else if (home) snprintf(out, cap, "%s/.local/share/lmq/sessions", home);
    else return false;
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s", out);
    for (char *p = tmp + 1; *p; p++) if (*p == '/') { *p = 0; mkdir(tmp, 0700); *p = '/'; }
    return mkdir(tmp, 0700) == 0 || errno == EEXIST;
}

static bool valid_id(const char *id) {
    if (!id || !*id || strlen(id) > 39) return false;
    for (const char *c = id; *c; c++) if (!((*c >= '0' && *c <= '9') || (*c >= 'a' && *c <= 'f') || *c == '-')) return false;
    return true;
}

void lmq_sessions_new_id(char *out, size_t cap) {
    time_t t = time(NULL); struct tm tm; localtime_r(&t, &tm);
    char d[32]; strftime(d, sizeof d, "%Y%m%d-%H%M%S", &tm);
    snprintf(out, cap, "%s-%04x", d, (unsigned)(arc4random() & 0xffff));
}

static lmq_json *str(const char *s) { return lmq_json_new_string(s ? s : "", s ? strlen(s) : 0); }

bool lmq_sessions_save(const char *id, const lmq_conv *conv, const char *model, const char *workspace) {
    char dir[1024]; if (!valid_id(id) || !sessions_dir(dir, sizeof dir)) return false;
    size_t n; const lmq_chat_msg *m = lmq_conv_messages(conv, &n);
    lmq_json *root = lmq_json_new_object(), *msgs = lmq_json_new_array();
    if (!root || !msgs) { lmq_json_free(root); lmq_json_free(msgs); return false; }
    char title[120] = "";
    for (size_t i = 0; i < n; i++) {
        if (!m[i].role || !strcmp(m[i].role, "system")) continue;
        if (!title[0] && !strcmp(m[i].role, "user") && m[i].content) {
            snprintf(title, sizeof title, "%s", m[i].content);
            for (char *c = title; *c; c++) if (*c == '\n' || *c == '\t') *c = ' ';
            if (strlen(m[i].content) > 100) strcpy(title + 97, "...");
        }
        lmq_json *o = lmq_json_new_object();
        lmq_json_object_set(o, "role", str(m[i].role));
        lmq_json_object_set(o, "content", str(m[i].content));
        if (m[i].reasoning) lmq_json_object_set(o, "reasoning", str(m[i].reasoning));
        if (m[i].tool_call_id) lmq_json_object_set(o, "tool_call_id", str(m[i].tool_call_id));
        if (m[i].n_tool_calls) {
            lmq_json *calls = lmq_json_new_array();
            for (size_t k = 0; k < m[i].n_tool_calls; k++) {
                lmq_json *c = lmq_json_new_object();
                lmq_json_object_set(c, "id", str(m[i].tool_calls[k].id)); lmq_json_object_set(c, "name", str(m[i].tool_calls[k].name)); lmq_json_object_set(c, "arguments", str(m[i].tool_calls[k].arguments));
                lmq_json_array_push(calls, c);
            }
            lmq_json_object_set(o, "tool_calls", calls);
        }
        if (m[i].n_images) lmq_json_object_set(o, "images", lmq_json_new_int((int64_t)m[i].n_images));
        lmq_json_array_push(msgs, o);
    }
    time_t t = time(NULL); struct tm tm; localtime_r(&t, &tm); char upd[32]; strftime(upd, sizeof upd, "%Y-%m-%d %H:%M", &tm);
    lmq_json_object_set(root, "id", str(id)); lmq_json_object_set(root, "title", str(title)); lmq_json_object_set(root, "model", str(model));
    lmq_json_object_set(root, "workspace", str(workspace)); lmq_json_object_set(root, "updated", str(upd)); lmq_json_object_set(root, "updated_t", lmq_json_new_int((int64_t)t));
    lmq_json_object_set(root, "messages", msgs);
    size_t len; char *text = lmq_json_dump(root, &len); lmq_json_free(root);
    if (!text) return false;
    char path[1200], tmp[1300]; snprintf(path, sizeof path, "%s/%s.json", dir, id); snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb"); bool ok = f && fwrite(text, 1, len, f) == len; if (f) ok = (fclose(f) == 0) && ok;
    free(text);
    if (ok) ok = rename(tmp, path) == 0;
    if (!ok) remove(tmp);
    return ok;
}

static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long l = ftell(f); fseek(f, 0, SEEK_SET);
    if (l < 0 || l > (256l << 20)) { fclose(f); return NULL; }
    char *b = malloc((size_t)l + 1); if (!b || fread(b, 1, (size_t)l, f) != (size_t)l) { fclose(f); free(b); return NULL; }
    fclose(f); b[l] = 0; *n = (size_t)l; return b;
}

static const char *jstr(const lmq_json *o, const char *k) { const lmq_json *v = lmq_json_get(o, k); size_t l; return v && lmq_json_get_type(v) == LMQ_JSON_STRING ? lmq_json_string(v, &l) : NULL; }

static void fill_info(const lmq_json *j, lmq_session_info *in) {
    memset(in, 0, sizeof *in);
    const char *s;
    if ((s = jstr(j, "id"))) snprintf(in->id, sizeof in->id, "%s", s);
    if ((s = jstr(j, "title"))) snprintf(in->title, sizeof in->title, "%s", s);
    if ((s = jstr(j, "workspace"))) snprintf(in->workspace, sizeof in->workspace, "%s", s);
    if ((s = jstr(j, "model"))) snprintf(in->model, sizeof in->model, "%s", s);
    if ((s = jstr(j, "updated"))) snprintf(in->updated, sizeof in->updated, "%s", s);
    const lmq_json *t = lmq_json_get(j, "updated_t"); if (t && lmq_json_get_type(t) == LMQ_JSON_NUMBER) in->updated_t = (long)lmq_json_number(t);
    const lmq_json *m = lmq_json_get(j, "messages"); if (m && lmq_json_get_type(m) == LMQ_JSON_ARRAY) in->n_messages = (int)lmq_json_size(m);
}

int lmq_sessions_list(lmq_session_info *out, int max, const char *workspace) {
    char dir[1024]; if (!sessions_dir(dir, sizeof dir)) return 0;
    DIR *d = opendir(dir); if (!d) return 0;
    int n = 0; struct dirent *e;
    lmq_session_info *all = calloc(512, sizeof *all); if (!all) { closedir(d); return 0; }
    while ((e = readdir(d)) && n < 512) {
        size_t l = strlen(e->d_name); if (l < 6 || strcmp(e->d_name + l - 5, ".json")) continue;
        char p[1300]; snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        size_t len; char *b = slurp(p, &len); if (!b) continue;
        char err[64]; lmq_json *j = lmq_json_parse(b, len, err, sizeof err); free(b);
        if (!j) continue;
        fill_info(j, &all[n]); lmq_json_free(j);
        if (!all[n].id[0]) continue;
        if (workspace && strcmp(all[n].workspace, workspace)) continue;
        n++;
    }
    closedir(d);
    for (int i = 0; i < n; i++) for (int k = i + 1; k < n; k++) if (all[k].updated_t > all[i].updated_t) { lmq_session_info x = all[i]; all[i] = all[k]; all[k] = x; }
    if (n > max) n = max;
    memcpy(out, all, (size_t)n * sizeof *out); free(all);
    return n;
}

bool lmq_sessions_load(const char *id, lmq_conv *conv, lmq_session_info *info, char *id_out, size_t id_cap, char *err, size_t en) {
    char dir[1024]; if (!sessions_dir(dir, sizeof dir)) { snprintf(err, en, "no session folder"); return false; }
    if (!valid_id(id)) { snprintf(err, en, "not a session id: %s", id ? id : ""); return false; }
    /* an exact id, or a unique prefix of one */
    char found[64] = ""; int matches = 0;
    DIR *d = opendir(dir); struct dirent *e;
    while (d && (e = readdir(d))) {
        size_t l = strlen(e->d_name); if (l < 6 || strcmp(e->d_name + l - 5, ".json")) continue;
        if (!strncmp(e->d_name, id, strlen(id))) { snprintf(found, sizeof found, "%.*s", (int)(l - 5), e->d_name); matches++; if (l - 5 == strlen(id)) { matches = 1; break; } }
    }
    if (d) closedir(d);
    if (matches != 1) { snprintf(err, en, matches ? "%s matches %d sessions; give more of the id" : "no session %s", id, matches); return false; }
    char p[1300]; snprintf(p, sizeof p, "%s/%s.json", dir, found);
    size_t len; char *b = slurp(p, &len); if (!b) { snprintf(err, en, "cannot read %s", p); return false; }
    lmq_json *j = lmq_json_parse(b, len, err, en); free(b);
    if (!j) return false;
    if (info) fill_info(j, info);
    const lmq_json *msgs = lmq_json_get(j, "messages");
    bool ok = msgs && lmq_json_get_type(msgs) == LMQ_JSON_ARRAY;
    for (size_t i = 0; ok && i < lmq_json_size(msgs); i++) {
        const lmq_json *o = lmq_json_at(msgs, i);
        lmq_chat_msg m; memset(&m, 0, sizeof m);
        m.role = jstr(o, "role"); m.content = jstr(o, "content"); m.reasoning = jstr(o, "reasoning"); m.tool_call_id = jstr(o, "tool_call_id");
        lmq_chat_tool_call calls[64]; size_t nc = 0;
        const lmq_json *tc = lmq_json_get(o, "tool_calls");
        if (tc && lmq_json_get_type(tc) == LMQ_JSON_ARRAY) for (size_t k = 0; k < lmq_json_size(tc) && nc < 64; k++) { const lmq_json *c = lmq_json_at(tc, k); calls[nc++] = (lmq_chat_tool_call){ jstr(c, "id"), jstr(c, "name"), jstr(c, "arguments") }; }
        m.tool_calls = nc ? calls : NULL; m.n_tool_calls = nc;
        if (!m.role) continue;
        ok = lmq_conv_add_msg(conv, &m);
    }
    lmq_json_free(j);
    if (!ok) { snprintf(err, en, "the session file is damaged"); return false; }
    snprintf(id_out, id_cap, "%s", found);
    return true;
}
