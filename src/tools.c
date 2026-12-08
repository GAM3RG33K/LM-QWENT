#include "tools.h"

#include <ctype.h>
#include <dirent.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "tools_internal.h"

typedef struct {
    char *name, *description, *schema_json;
    lmq_json *schema;
    lmq_tool_fn fn; void *ctx; void (*free_ctx)(void *);
} tool;

struct lmq_toolset {
    lmq_tools_config cfg;
    char **roots; char *searxng;      /* owned copies of the configuration strings */
    tool *tools; size_t n, cap;
    struct { void (*fn)(void *); void *ctx; } closers[16]; size_t n_closers;
};

const lmq_tools_config *lmq_toolset_config(const lmq_toolset *t) { return &t->cfg; }
size_t lmq_toolset_max_result(const lmq_toolset *t) { return t->cfg.max_result_bytes; }

lmq_toolset *lmq_toolset_new(const lmq_tools_config *cfg) {
    lmq_toolset *t = calloc(1, sizeof *t); if (!t) return NULL;
    if (cfg) t->cfg = *cfg;
    if (!t->cfg.max_result_bytes) t->cfg.max_result_bytes = 16384;
    if (!t->cfg.timeout_seconds) t->cfg.timeout_seconds = 20;
    t->roots = calloc(t->cfg.n_roots ? t->cfg.n_roots : 1, sizeof *t->roots);
    if (!t->roots) { free(t); return NULL; }
    for (size_t i = 0; i < t->cfg.n_roots; i++) {
        char rp[PATH_MAX];
        t->roots[i] = strdup(realpath(t->cfg.allowed_roots[i], rp) ? rp : t->cfg.allowed_roots[i]);
    }
    t->cfg.allowed_roots = (const char *const *)t->roots;
    if (t->cfg.searxng_url) { t->searxng = strdup(t->cfg.searxng_url); t->cfg.searxng_url = t->searxng; }
    return t;
}

void lmq_toolset_on_free(lmq_toolset *t, void (*fn)(void *), void *ctx) { if (t->n_closers < 16) { t->closers[t->n_closers].fn = fn; t->closers[t->n_closers].ctx = ctx; t->n_closers++; } else fn(ctx); }

void lmq_toolset_free(lmq_toolset *t) {
    if (!t) return;
    for (size_t i = t->n_closers; i > 0; i--) t->closers[i - 1].fn(t->closers[i - 1].ctx);
    for (size_t i = 0; i < t->n; i++) { free(t->tools[i].name); free(t->tools[i].description); free(t->tools[i].schema_json); lmq_json_free(t->tools[i].schema); if (t->tools[i].free_ctx) t->tools[i].free_ctx(t->tools[i].ctx); }
    free(t->tools);
    for (size_t i = 0; i < t->cfg.n_roots; i++) free(t->roots[i]);
    free(t->roots); free(t->searxng); free(t);
}

size_t lmq_toolset_count(const lmq_toolset *t) { return t->n; }
const char *lmq_toolset_name(const lmq_toolset *t, size_t i) { return i < t->n ? t->tools[i].name : NULL; }

static bool valid_name(const char *n) {
    size_t l = strlen(n); if (l < 1 || l > 64) return false;
    for (size_t i = 0; i < l; i++) if (!isalnum((unsigned char)n[i]) && n[i] != '_' && n[i] != '-') return false;
    return true;
}

bool lmq_toolset_add(lmq_toolset *t, const char *name, const char *description, const char *schema_json, lmq_tool_fn fn, void *ctx, void (*free_ctx)(void *)) {
    if (!valid_name(name) || !fn) return false;
    for (size_t i = 0; i < t->n; i++) if (!strcmp(t->tools[i].name, name)) return false;
    char err[100]; lmq_json *schema = lmq_json_parse(schema_json, strlen(schema_json), err, sizeof err);
    if (!schema || lmq_json_get_type(schema) != LMQ_JSON_OBJECT) { lmq_json_free(schema); return false; }
    if (t->n == t->cap) { size_t nc = t->cap ? t->cap * 2 : 16; tool *nt = realloc(t->tools, nc * sizeof *nt); if (!nt) { lmq_json_free(schema); return false; } t->tools = nt; t->cap = nc; }
    tool *x = &t->tools[t->n++]; memset(x, 0, sizeof *x);
    x->name = strdup(name); x->description = strdup(description ? description : ""); x->schema_json = strdup(schema_json); x->schema = schema; x->fn = fn; x->ctx = ctx; x->free_ctx = free_ctx;
    return true;
}

char **lmq_toolset_schemas(const lmq_toolset *t, size_t *n) {
    char **out = calloc(t->n ? t->n : 1, sizeof *out); if (!out) return NULL;
    for (size_t i = 0; i < t->n; i++) {
        lmq_json *fn = lmq_json_new_object(), *wrap = lmq_json_new_object();
        lmq_json_object_set(fn, "name", lmq_json_new_string(t->tools[i].name, strlen(t->tools[i].name)));
        lmq_json_object_set(fn, "description", lmq_json_new_string(t->tools[i].description, strlen(t->tools[i].description)));
        lmq_json *params = lmq_json_parse(t->tools[i].schema_json, strlen(t->tools[i].schema_json), NULL, 0);
        lmq_json_object_set(fn, "parameters", params ? params : lmq_json_new_object());
        lmq_json_object_set(wrap, "type", lmq_json_new_string("function", 8)); lmq_json_object_set(wrap, "function", fn);
        out[i] = lmq_json_dump(wrap, NULL); lmq_json_free(wrap);
    }
    *n = t->n; return out;
}
void lmq_toolset_free_schemas(char **s, size_t n) { for (size_t i = 0; i < n; i++) free(s[i]); free(s); }

/* ---------------- validation ---------------- */

static bool type_ok(const lmq_json *v, const char *ty) {
    lmq_json_type t = lmq_json_get_type(v);
    if (!strcmp(ty, "string")) return t == LMQ_JSON_STRING;
    if (!strcmp(ty, "integer")) return t == LMQ_JSON_NUMBER && (lmq_json_is_integer(v) || floor(lmq_json_number(v)) == lmq_json_number(v));
    if (!strcmp(ty, "number")) return t == LMQ_JSON_NUMBER;
    if (!strcmp(ty, "boolean")) return t == LMQ_JSON_BOOL;
    if (!strcmp(ty, "array")) return t == LMQ_JSON_ARRAY;
    if (!strcmp(ty, "object")) return t == LMQ_JSON_OBJECT;
    if (!strcmp(ty, "null")) return t == LMQ_JSON_NULL;
    return true;   /* unknown type words are not enforced */
}

bool lmq_tools_validate(const lmq_json *schema, const lmq_json *args, char *err, size_t en) {
#define VF(...) do { if (err && en) snprintf(err, en, __VA_ARGS__); return false; } while (0)
    if (!args || lmq_json_get_type(args) != LMQ_JSON_OBJECT) VF("arguments must be a JSON object");
    const lmq_json *props = lmq_json_get(schema, "properties"), *req = lmq_json_get(schema, "required");
    if (req && lmq_json_get_type(req) == LMQ_JSON_ARRAY)
        for (size_t i = 0; i < lmq_json_size(req); i++) { size_t l; const lmq_json *r = lmq_json_at(req, i); if (lmq_json_get_type(r) == LMQ_JSON_STRING && !lmq_json_get(args, lmq_json_string(r, &l))) VF("missing required argument '%s'", lmq_json_string(r, &l)); }
    for (size_t i = 0; i < lmq_json_size(args); i++) {
        const char *k = lmq_json_key_at(args, i); const lmq_json *spec = props ? lmq_json_get(props, k) : NULL;
        if (props && !spec) VF("unknown argument '%s'", k);
        const lmq_json *ty = spec ? lmq_json_get(spec, "type") : NULL; size_t l;
        if (ty && lmq_json_get_type(ty) == LMQ_JSON_STRING && !type_ok(lmq_json_value_at(args, i), lmq_json_string(ty, &l))) VF("argument '%s' must be of type %s", k, lmq_json_string(ty, &l));
        const lmq_json *en_ = spec ? lmq_json_get(spec, "enum") : NULL;
        if (en_ && lmq_json_get_type(en_) == LMQ_JSON_ARRAY) {
            bool found = false; char *want = lmq_json_dump(lmq_json_value_at(args, i), NULL);
            for (size_t e = 0; e < lmq_json_size(en_) && !found; e++) { char *c = lmq_json_dump(lmq_json_at(en_, e), NULL); found = c && want && !strcmp(c, want); free(c); }
            free(want); if (!found) VF("argument '%s' is not one of the allowed values", k);
        }
    }
    return true;
#undef VF
}

char *lmq_toolset_call(lmq_toolset *t, const char *name, const char *arguments_json, bool *is_error) {
    char err[300]; char *res = NULL; bool bad = true;
    tool *x = NULL; for (size_t i = 0; i < t->n; i++) if (!strcmp(t->tools[i].name, name)) x = &t->tools[i];
    lmq_json *args = NULL;
    if (!x) snprintf(err, sizeof err, "unknown tool '%s'", name);
    else {
        args = lmq_json_parse(arguments_json && *arguments_json ? arguments_json : "{}", arguments_json && *arguments_json ? strlen(arguments_json) : 2, err, sizeof err);
        if (args && lmq_tools_validate(x->schema, args, err, sizeof err)) {
            if (x->fn(x->ctx, args, &res, err, sizeof err) == 0 && res) bad = false;
            else { free(res); res = NULL; if (!err[0]) snprintf(err, sizeof err, "tool failed"); }
        }
    }
    lmq_json_free(args);
    if (is_error) *is_error = bad;
    if (bad) { char *o = malloc(strlen(err) + 16); if (o) snprintf(o, strlen(err) + 16, "Error: %s", err); return o; }
    size_t l = strlen(res), cap = t->cfg.max_result_bytes;
    if (l > cap) {   /* truncate at a UTF-8 boundary and say so */
        size_t k = cap; while (k > 0 && ((unsigned char)res[k] & 0xc0) == 0x80) k--;
        char *o = malloc(k + 64); if (o) { memcpy(o, res, k); snprintf(o + k, 64, "\n[truncated: %zu of %zu bytes shown]", k, l); } free(res); return o;
    }
    return res;
}

/* ---------------- built-ins: calculator ---------------- */

typedef struct { const char *s; int depth; bool bad; const char *why; } calc;
#define CBAD(m) do { if (!c->bad) { c->bad = true; c->why = (m); } } while (0)
static void cws(calc *c) { while (*c->s == ' ' || *c->s == '\t') c->s++; }
static double cexpr(calc *c);
static double cprim(calc *c) {
    cws(c);
    if (++c->depth > 64) { CBAD("expression nested too deeply"); return 0; }
    double v = 0;
    if (*c->s == '(') { c->s++; v = cexpr(c); cws(c); if (*c->s != ')') { CBAD("missing ')'"); } else c->s++; }
    else if (isdigit((unsigned char)*c->s) || *c->s == '.') { char *e; v = strtod(c->s, &e); if (e == c->s) { CBAD("bad number"); } c->s = e; }
    else if (isalpha((unsigned char)*c->s)) {
        char id[16]; size_t k = 0; while (isalnum((unsigned char)*c->s) || *c->s == '_') { if (k < 15) id[k++] = *c->s; c->s++; } id[k] = 0;
        cws(c);
        if (*c->s == '(') {
            c->s++; double a = cexpr(c); cws(c); double b = 0; bool two = false;
            if (*c->s == ',') { c->s++; b = cexpr(c); two = true; cws(c); }
            if (*c->s != ')') { CBAD("missing ')'"); } else c->s++;
            if (!strcmp(id, "sqrt")) { if (a < 0) { CBAD("sqrt of a negative number"); } v = sqrt(a); }
            else if (!strcmp(id, "abs")) v = fabs(a); else if (!strcmp(id, "sin")) v = sin(a); else if (!strcmp(id, "cos")) v = cos(a); else if (!strcmp(id, "tan")) v = tan(a);
            else if (!strcmp(id, "ln")) { if (a <= 0) { CBAD("ln of a non-positive number"); } v = log(a); }
            else if (!strcmp(id, "log10")) { if (a <= 0) { CBAD("log10 of a non-positive number"); } v = log10(a); }
            else if (!strcmp(id, "exp")) v = exp(a); else if (!strcmp(id, "floor")) v = floor(a); else if (!strcmp(id, "ceil")) v = ceil(a); else if (!strcmp(id, "round")) v = round(a);
            else if (!strcmp(id, "min") && two) v = fmin(a, b); else if (!strcmp(id, "max") && two) v = fmax(a, b); else if (!strcmp(id, "pow") && two) v = pow(a, b);
            else { CBAD("unknown function"); }
        } else if (!strcmp(id, "pi")) v = M_PI; else if (!strcmp(id, "e")) v = M_E; else { CBAD("unknown name"); }
    } else { CBAD("unexpected character"); }
    c->depth--; return v;
}
static double cpow_(calc *c) { double b = cprim(c); cws(c); if (*c->s == '^') { c->s++; double e = cpow_(c); return pow(b, e); } return b; }
static double cunary(calc *c) { cws(c); if (*c->s == '-') { c->s++; return -cunary(c); } if (*c->s == '+') { c->s++; return cunary(c); } return cpow_(c); }
static double cterm(calc *c) {
    double v = cunary(c);
    for (;;) { cws(c); char o = *c->s; if (o != '*' && o != '/' && o != '%') return v; c->s++; double r = cunary(c);
        if (o == '*') v *= r; else if (r == 0) { CBAD("division by zero"); return 0; } else if (o == '/') v /= r; else v = fmod(v, r); }
}
static double cexpr(calc *c) { double v = cterm(c); for (;;) { cws(c); char o = *c->s; if (o != '+' && o != '-') return v; c->s++; double r = cterm(c); v = o == '+' ? v + r : v - r; } }

static int tool_calculator(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    (void)ctx; size_t l; const char *e = lmq_json_string(lmq_json_get(args, "expression"), &l);
    if (l > 500) { snprintf(err, en, "expression too long"); return 1; }
    calc c = { e, 0, false, NULL }; double v = cexpr(&c); cws(&c);
    if (!c.bad && *c.s) { c.bad = true; c.why = "unexpected trailing text"; }
    if (c.bad || !isfinite(v)) { snprintf(err, en, "%s", c.bad ? c.why : "result is not finite"); return 1; }
    char b[64]; snprintf(b, sizeof b, "%.15g", v); *res = strdup(b); return 0;
}

static int tool_time(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    (void)ctx; const lmq_json *z = lmq_json_get(args, "timezone"); size_t l; bool local = z && !strcmp(lmq_json_string(z, &l), "local");
    time_t now = time(NULL); struct tm tm; char b[64];
    if (local) { localtime_r(&now, &tm); strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%S%z", &tm); } else { gmtime_r(&now, &tm); strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &tm); }
    (void)err; (void)en; *res = strdup(b); return 0;
}

/* ---------------- built-ins: bounded file access ---------------- */

static bool within_roots(const lmq_toolset *t, const char *real) {
    for (size_t i = 0; i < t->cfg.n_roots; i++) {
        size_t rl = strlen(t->roots[i]);
        if (!strncmp(real, t->roots[i], rl) && (real[rl] == '/' || real[rl] == 0 || rl == 1)) return true;
    }
    return false;
}

static bool resolve(lmq_toolset *t, const char *path, char out[PATH_MAX], char *err, size_t en) {
    char joined[PATH_MAX];
    if (path[0] == '/') snprintf(joined, sizeof joined, "%s", path);
    else snprintf(joined, sizeof joined, "%s/%s", t->roots[0], path);   /* relative paths are relative to the first root */
    if (!realpath(joined, out)) { snprintf(err, en, "no such file or directory"); return false; }
    if (!within_roots(t, out)) { snprintf(err, en, "path is outside the allowed directories"); return false; }
    return true;
}

static int tool_read_file(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    lmq_toolset *t = ctx; size_t l; char real[PATH_MAX];
    if (!resolve(t, lmq_json_string(lmq_json_get(args, "path"), &l), real, err, en)) return 1;
    struct stat st; if (stat(real, &st) != 0 || !S_ISREG(st.st_mode)) { snprintf(err, en, "not a regular file"); return 1; }
    const lmq_json *mb = lmq_json_get(args, "max_bytes"); size_t cap = mb ? (size_t)lmq_json_number(mb) : 32768;
    if (cap < 1) cap = 1; if (cap > 262144) cap = 262144;
    FILE *f = fopen(real, "rb"); if (!f) { snprintf(err, en, "cannot open file"); return 1; }
    char *buf = malloc(cap + 1); size_t n = buf ? fread(buf, 1, cap, f) : 0; fclose(f);
    if (!buf) { snprintf(err, en, "out of memory"); return 1; }
    for (size_t i = 0; i < n; i++) if (buf[i] == 0) { free(buf); snprintf(err, en, "file looks binary"); return 1; }
    buf[n] = 0; if ((off_t)n < st.st_size) { size_t k = n; while (k > 0 && ((unsigned char)buf[k] & 0xc0) == 0x80) k--; buf[k] = 0; }
    if ((off_t)n < st.st_size) { char *o = malloc(strlen(buf) + 80); snprintf(o, strlen(buf) + 80, "%s\n[truncated: first %zu of %lld bytes]", buf, n, (long long)st.st_size); free(buf); buf = o; }
    *res = buf; return 0;
}

static int tool_list_dir(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    lmq_toolset *t = ctx; size_t l; char real[PATH_MAX]; const lmq_json *p = lmq_json_get(args, "path");
    if (!resolve(t, p ? lmq_json_string(p, &l) : ".", real, err, en)) return 1;
    DIR *d = opendir(real); if (!d) { snprintf(err, en, "not a directory"); return 1; }
    size_t cap = 4096, n = 0; char *out = malloc(cap); int count = 0; struct dirent *e;
    while (out && (e = readdir(d)) && count < 200) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        size_t k = strlen(e->d_name) + 3; if (n + k + 1 > cap) { cap *= 2; char *x = realloc(out, cap); if (!x) break; out = x; }
        n += (size_t)snprintf(out + n, cap - n, "%s%s\n", e->d_name, e->d_type == DT_DIR ? "/" : ""); count++;
    }
    closedir(d); if (!out) { snprintf(err, en, "out of memory"); return 1; }
    if (!n) { strcpy(out, "(empty)"); } else if (count >= 200) { n += (size_t)snprintf(out + n, cap - n, "[listing stops at 200 entries]"); }
    *res = out; return 0;
}

bool lmq_toolset_add_builtins(lmq_toolset *t) {
    bool ok = true;
    ok = ok && lmq_toolset_add(t, "calculator", "Evaluate an arithmetic expression. Supports + - * / % ^, parentheses, pi, e and the functions sqrt, abs, sin, cos, tan, ln, log10, exp, floor, ceil, round, min, max, pow.",
        "{\"type\":\"object\",\"properties\":{\"expression\":{\"type\":\"string\",\"description\":\"The expression, for example (17 * 23) + sqrt(144)\"}},\"required\":[\"expression\"]}", tool_calculator, NULL, NULL);
    ok = ok && lmq_toolset_add(t, "current_time", "Get the current date and time in ISO 8601 format.",
        "{\"type\":\"object\",\"properties\":{\"timezone\":{\"type\":\"string\",\"enum\":[\"utc\",\"local\"],\"description\":\"utc (default) or local\"}}}", tool_time, NULL, NULL);
    if (t->cfg.n_roots) {
        ok = ok && lmq_toolset_add(t, "read_file", "Read a text file from the allowed directories.",
            "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File path; relative paths start at the first allowed directory\"},\"max_bytes\":{\"type\":\"integer\",\"description\":\"At most this many bytes (default 32768, maximum 262144)\"}},\"required\":[\"path\"]}", tool_read_file, t, NULL);
        ok = ok && lmq_toolset_add(t, "list_dir", "List the entries of a directory inside the allowed directories (directories end with /).",
            "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Directory path (default: the first allowed directory)\"}}}", tool_list_dir, t, NULL);
    }
    return ok && lmq_tools_add_net(t);
}
