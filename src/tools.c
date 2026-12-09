#include "tools.h"

#include <ctype.h>
#include <stdarg.h>
#include <dirent.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <regex.h>
#include <signal.h>
#include <sys/wait.h>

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


/* a path that may not exist yet: its directory must resolve inside the roots (missing directories are created inside the root) */
static bool resolve_new(lmq_toolset *t, const char *path, char out[PATH_MAX], char *err, size_t en) {
    char joined[PATH_MAX];
    if (path[0] == '/') snprintf(joined, sizeof joined, "%s", path); else snprintf(joined, sizeof joined, "%s/%s", t->roots[0], path);
    if (realpath(joined, out)) { if (!within_roots(t, out)) { snprintf(err, en, "path is outside the allowed directories"); return false; } return true; }
    char dir[PATH_MAX]; snprintf(dir, sizeof dir, "%s", joined); char *sl = strrchr(dir, '/'); if (!sl || !sl[1]) { snprintf(err, en, "bad path"); return false; }
    *sl = 0; const char *base = sl + 1;
    if (!strcmp(base, "..") || !strcmp(base, ".")) { snprintf(err, en, "bad file name"); return false; }
    /* walk up to the deepest existing ancestor, check it, then create the missing directories */
    char anc[PATH_MAX]; snprintf(anc, sizeof anc, "%s", dir[0] ? dir : "/");
    char real[PATH_MAX];
    while (!realpath(anc, real)) { char *p = strrchr(anc, '/'); if (!p || p == anc) { snprintf(anc, sizeof anc, "/"); if (!realpath(anc, real)) { snprintf(err, en, "bad path"); return false; } break; } *p = 0; }
    if (!within_roots(t, real)) { snprintf(err, en, "path is outside the allowed directories"); return false; }
    if (strstr(dir + strlen(anc), "/..")) { snprintf(err, en, "path may not contain .."); return false; }
    for (char *p = dir + strlen(anc) + 1; p && *p; ) { char *q = strchr(p, '/'); if (q) *q = 0; if (mkdir(dir, 0755) != 0 && errno != EEXIST) { snprintf(err, en, "cannot create directory %s", dir); return false; } if (q) { *q = '/'; p = q + 1; } else break; }
    if (!realpath(dir, real) || !within_roots(t, real)) { snprintf(err, en, "path is outside the allowed directories"); return false; }
    snprintf(out, PATH_MAX, "%s/%s", real, base);
    return true;
}

static char *slurp(const char *path, size_t *len, char *err, size_t en) {
    FILE *f = fopen(path, "rb"); if (!f) { snprintf(err, en, "cannot open file"); return NULL; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n < 0 || n > (64l << 20)) { fclose(f); snprintf(err, en, "file too large"); return NULL; }
    char *b = malloc((size_t)n + 1); if (!b || fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(b); snprintf(err, en, "cannot read file"); return NULL; }
    fclose(f); b[n] = 0; *len = (size_t)n; return b;
}

/* growing output buffer */
typedef struct { char *s; size_t n, cap; bool full; size_t limit; } obuf;
static void ob_add(obuf *o, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void ob_add(obuf *o, const char *fmt, ...) {
    if (o->full) return;
    va_list ap; va_start(ap, fmt); char tmp[4096]; int k = vsnprintf(tmp, sizeof tmp, fmt, ap); va_end(ap); if (k < 0) return; if ((size_t)k >= sizeof tmp) k = sizeof tmp - 1;
    if (o->n + (size_t)k + 1 > o->limit) { o->full = true; return; }
    if (o->n + (size_t)k + 1 > o->cap) { size_t c = o->cap ? o->cap * 2 : 4096; while (c < o->n + (size_t)k + 1) c *= 2; char *x = realloc(o->s, c); if (!x) { o->full = true; return; } o->s = x; o->cap = c; }
    memcpy(o->s + o->n, tmp, (size_t)k); o->n += (size_t)k; o->s[o->n] = 0;
}

static int tool_read_lines(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    lmq_toolset *t = ctx; size_t l; char real[PATH_MAX];
    if (!resolve(t, lmq_json_string(lmq_json_get(args, "path"), &l), real, err, en)) return 1;
    struct stat st; if (stat(real, &st) != 0 || !S_ISREG(st.st_mode)) { snprintf(err, en, "not a regular file (use list_dir for directories)"); return 1; }
    size_t n; char *b = slurp(real, &n, err, en); if (!b) return 1;
    for (size_t i = 0; i < n && i < 8192; i++) if (b[i] == 0) { free(b); snprintf(err, en, "file looks binary"); return 1; }
    const lmq_json *oj = lmq_json_get(args, "offset"), *lj = lmq_json_get(args, "limit");
    long off = oj ? (long)lmq_json_number(oj) : 1, lim = lj ? (long)lmq_json_number(lj) : 2000; if (off < 1) off = 1; if (lim < 1) lim = 1; if (lim > 5000) lim = 5000;
    obuf o = { NULL, 0, 0, false, 60000 }; long line = 1, shown = 0; const char *p = b, *end = b + n;
    while (p < end && shown < lim) {
        const char *q = memchr(p, '\n', (size_t)(end - p)); size_t ll = q ? (size_t)(q - p) : (size_t)(end - p);
        if (line >= off) { ob_add(&o, "%6ld\t%.*s%s\n", line, (int)(ll > 2000 ? 2000 : ll), p, ll > 2000 ? " [line cut]" : ""); shown++; if (o.full) break; }
        line++; p = q ? q + 1 : end;
    }
    long total = line - 1; while (p < end) { const char *q = memchr(p, '\n', (size_t)(end - p)); total++; p = q ? q + 1 : end; }
    free(b);
    if (!o.s) { *res = strdup(off > 1 ? "(no lines at that offset)" : "(empty file)"); return 0; }
    if (off + shown - 1 < total) { size_t k = strlen(o.s); char *x = realloc(o.s, k + 120); if (x) { o.s = x; snprintf(o.s + k, 120, "[showing lines %ld-%ld of %ld; use offset to read more]", off, off + shown - 1, total); } }
    *res = o.s; return 0;
}

static int tool_write_file(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    lmq_toolset *t = ctx; size_t l, cl; char real[PATH_MAX];
    if (!resolve_new(t, lmq_json_string(lmq_json_get(args, "path"), &l), real, err, en)) return 1;
    const char *c = lmq_json_string(lmq_json_get(args, "content"), &cl);
    struct stat st; bool existed = stat(real, &st) == 0;
    if (existed && !S_ISREG(st.st_mode)) { snprintf(err, en, "not a regular file"); return 1; }
    char tmp[PATH_MAX + 8]; snprintf(tmp, sizeof tmp, "%s.lmqtmp", real);
    FILE *f = fopen(tmp, "wb"); if (!f) { snprintf(err, en, "cannot write %s", real); return 1; }
    bool ok = fwrite(c, 1, cl, f) == cl; ok = (fclose(f) == 0) && ok;
    if (!ok || rename(tmp, real) != 0) { remove(tmp); snprintf(err, en, "cannot write %s", real); return 1; }
    char b[PATH_MAX + 80]; snprintf(b, sizeof b, "%s %s (%zu bytes)", existed ? "overwrote" : "created", real, cl); *res = strdup(b); return 0;
}

static int tool_edit_file(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    lmq_toolset *t = ctx; size_t l, ol, nl; char real[PATH_MAX];
    if (!resolve(t, lmq_json_string(lmq_json_get(args, "path"), &l), real, err, en)) return 1;
    const char *old = lmq_json_string(lmq_json_get(args, "old_string"), &ol), *neu = lmq_json_string(lmq_json_get(args, "new_string"), &nl);
    const lmq_json *ra = lmq_json_get(args, "replace_all"); const bool all = ra && lmq_json_get_type(ra) == LMQ_JSON_BOOL && lmq_json_bool(ra);
    if (!ol) { snprintf(err, en, "old_string is empty (use write_file to create a file)"); return 1; }
    if (ol == nl && !memcmp(old, neu, ol)) { snprintf(err, en, "old_string and new_string are the same"); return 1; }
    size_t n; char *b = slurp(real, &n, err, en); if (!b) return 1;
    size_t count = 0; for (const char *p = b; (p = strstr(p, old)); p += ol) count++;
    if (!count) { free(b); snprintf(err, en, "old_string was not found (it must match exactly, including spaces and indentation; read the file first)"); return 1; }
    if (count > 1 && !all) { free(b); snprintf(err, en, "old_string occurs %zu times; add surrounding lines to make it unique or set replace_all", count); return 1; }
    size_t outn = n + (nl > ol ? (nl - ol) * count : 0); char *o = malloc(outn + 1); if (!o) { free(b); snprintf(err, en, "out of memory"); return 1; }
    size_t k = 0; const char *p = b, *q; size_t done = 0;
    while ((q = strstr(p, old)) && (all || done < 1)) { memcpy(o + k, p, (size_t)(q - p)); k += (size_t)(q - p); memcpy(o + k, neu, nl); k += nl; p = q + ol; done++; }
    size_t rest = strlen(p); memcpy(o + k, p, rest); k += rest; o[k] = 0;
    long line = 1; for (const char *z = b; z < b + (strstr(b, old) - b); z++) if (*z == '\n') line++;
    free(b);
    char tmp[PATH_MAX + 8]; snprintf(tmp, sizeof tmp, "%s.lmqtmp", real);
    FILE *f = fopen(tmp, "wb"); bool ok = f && fwrite(o, 1, k, f) == k; if (f) ok = (fclose(f) == 0) && ok; free(o);
    if (!ok || rename(tmp, real) != 0) { remove(tmp); snprintf(err, en, "cannot write %s", real); return 1; }
    char m[PATH_MAX + 120]; snprintf(m, sizeof m, "edited %s: replaced %zu occurrence%s (first at line %ld)", real, done, done == 1 ? "" : "s", line); *res = strdup(m); return 0;
}


/* ---- ripgrep, when installed: faster, respects .gitignore, does not follow symlinks ---- */
static const char *rg_path(void) {
    static int done; static char path[PATH_MAX];
    if (getenv("LMQ_NO_RG")) return NULL;          /* tests: the built-in search */
    if (done) return path[0] ? path : NULL;
    done = 1;
    const char *fixed[] = { "/opt/homebrew/bin/rg", "/usr/local/bin/rg", "/usr/bin/rg" };
    for (size_t i = 0; i < sizeof fixed / sizeof *fixed; i++) if (access(fixed[i], X_OK) == 0) { snprintf(path, sizeof path, "%s", fixed[i]); return path; }
    const char *env = getenv("PATH"); if (!env) return NULL;
    char buf[4096]; snprintf(buf, sizeof buf, "%s", env);
    for (char *dir = strtok(buf, ":"); dir; dir = strtok(NULL, ":")) { char c[PATH_MAX]; snprintf(c, sizeof c, "%s/rg", dir); if (access(c, X_OK) == 0) { snprintf(path, sizeof path, "%s", c); return path; } }
    return NULL;
}

/* runs argv in dir without a shell; stdout (and stderr when merge) up to cap bytes, the rest dropped; returns the exit code or -1 */
static int run_argv(const char *dir, char *const argv[], bool merge, size_t cap, char **out, size_t *outn, char *errbuf, size_t errcap) {
    int po[2], pe[2]; if (pipe(po) != 0) return -1; if (pipe(pe) != 0) { close(po[0]); close(po[1]); return -1; }
    pid_t pid = fork();
    if (pid < 0) { close(po[0]); close(po[1]); close(pe[0]); close(pe[1]); return -1; }
    if (pid == 0) {
        if (chdir(dir) != 0) _exit(126);
        int nul = open("/dev/null", O_RDONLY); if (nul >= 0) { dup2(nul, 0); close(nul); }
        dup2(po[1], 1); dup2(merge ? po[1] : pe[1], 2); close(po[0]); close(po[1]); close(pe[0]); close(pe[1]);
        execv(argv[0], argv); _exit(127);
    }
    close(po[1]); close(pe[1]);
    char *b = malloc(cap + 1); size_t n = 0; char tmp[8192]; ssize_t k;
    while ((k = read(po[0], tmp, sizeof tmp)) > 0) { size_t c = (size_t)k; if (b && n < cap) { size_t take = c < cap - n ? c : cap - n; memcpy(b + n, tmp, take); n += take; } }
    size_t en = 0; while (errcap && (k = read(pe[0], tmp, sizeof tmp)) > 0) { size_t take = (size_t)k < errcap - 1 - en ? (size_t)k : errcap - 1 - en; memcpy(errbuf + en, tmp, take); en += take; }
    if (errcap) errbuf[en] = 0;
    close(po[0]); close(pe[0]);
    int st = 0; waitpid(pid, &st, 0);
    if (b) b[n] = 0; *out = b; *outn = n;
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static const char *rel_to_root(lmq_toolset *t, const char *real) { size_t rl = strlen(t->roots[0]); return !strncmp(real, t->roots[0], rl) ? (real[rl] == '/' ? real + rl + 1 : real[rl] == 0 ? "." : real) : real; }

static int rg_search(lmq_toolset *t, const char *real, const lmq_json *args, bool files_mode, char **res, char *err, size_t en) {
    size_t l; const char *rg = rg_path(); char *argv[24]; int a = 0;
    argv[a++] = (char *)rg;
    if (files_mode) { argv[a++] = "--files"; argv[a++] = "-g"; argv[a++] = (char *)lmq_json_string(lmq_json_get(args, "pattern"), &l); }
    else {
        argv[a++] = "--line-number"; argv[a++] = "--no-heading"; argv[a++] = "--color=never"; argv[a++] = "--max-columns=300"; argv[a++] = "--max-columns-preview"; argv[a++] = "--max-count=50";
        const lmq_json *cj = lmq_json_get(args, "ignore_case"), *ij = lmq_json_get(args, "include");
        if (cj && lmq_json_get_type(cj) == LMQ_JSON_BOOL && lmq_json_bool(cj)) argv[a++] = "-i";
        if (ij) { argv[a++] = "-g"; argv[a++] = (char *)lmq_json_string(ij, &l); }
        argv[a++] = "-e"; argv[a++] = (char *)lmq_json_string(lmq_json_get(args, "pattern"), &l);
    }
    const char *rel = rel_to_root(t, real);
    argv[a++] = "--"; if (strcmp(rel, ".")) argv[a++] = (char *)rel; argv[a] = NULL;       /* no path: ripgrep searches the workspace and prints paths without ./ */
    char *o = NULL; size_t on = 0; char eb[400];
    int rc = run_argv(t->roots[0], argv, false, 24000, &o, &on, eb, sizeof eb);
    if (rc < 0 || rc >= 2) { free(o); char *nl = strchr(eb, '\n'); if (nl && nl[1]) { char *n2 = strchr(nl + 1, '\n'); if (n2) *n2 = 0; } snprintf(err, en, "%s: %s", files_mode ? "file search failed" : "bad regular expression or search error", eb[0] ? eb : "ripgrep failed"); return 1; }
    if (!o || !on) { free(o); *res = strdup(files_mode ? "No files matched." : "No matches."); return 0; }
    /* keep whole lines and say when the list was cut */
    int lines = 0; size_t keep = on; for (size_t i = 0; i < on; i++) if (o[i] == '\n' && ++lines >= (files_mode ? 500 : 300)) { keep = i + 1; break; }
    bool cut = keep < on || on >= 24000; if (on >= 24000) { while (keep && o[keep - 1] != '\n') keep--; }
    o[keep] = 0;
    if (cut) { char *x = realloc(o, keep + 80); if (x) { o = x; snprintf(o + keep, 80, "[list cut at %d %s; narrow the pattern or path]", lines, files_mode ? "files" : "matches"); } }
    *res = o; return 0;
}

static bool skip_dir(const char *name) { return name[0] == '.' || !strcmp(name, "node_modules") || !strcmp(name, "build") || !strcmp(name, "dist") || !strcmp(name, "target") || !strcmp(name, "__pycache__") || !strcmp(name, "venv"); }

typedef struct { regex_t re; const char *include; obuf *o; int matches, files; const char *root; size_t rootlen; int mode; const char *pattern; } walk_ctx;   /* mode 0 grep, 1 glob */

static void walk(walk_ctx *w, const char *dir, int depth) {
    if (depth > 24 || w->o->full) return;
    DIR *d = opendir(dir); if (!d) return; struct dirent *e;
    while ((e = readdir(d)) && !w->o->full) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char p[PATH_MAX]; snprintf(p, sizeof p, "%s/%s", dir, e->d_name);
        struct stat st; if (lstat(p, &st) != 0) continue;
        const char *rel = p + w->rootlen + (p[w->rootlen] == '/' ? 1 : 0);
        if (S_ISDIR(st.st_mode)) { if (!skip_dir(e->d_name)) walk(w, p, depth + 1); continue; }
        if (!S_ISREG(st.st_mode)) continue;
        if (w->mode == 1) {
            const bool hit = strchr(w->pattern, '/') ? fnmatch(w->pattern, rel, 0) == 0 || (!strncmp(w->pattern, "**/", 3) && fnmatch(w->pattern + 3, rel, 0) == 0) : fnmatch(w->pattern, e->d_name, 0) == 0;
            if (hit) { if (w->matches >= 500) { w->o->full = true; break; } ob_add(w->o, "%s\n", rel); w->matches++; }
            continue;
        }
        if (w->include && fnmatch(w->include, e->d_name, 0) != 0) continue;
        if (st.st_size > (8 << 20)) continue;
        size_t n; char er[64]; char *b = slurp(p, &n, er, sizeof er); if (!b) continue;
        bool bin = false; for (size_t i = 0; i < n && i < 4096; i++) if (!b[i]) { bin = true; break; }
        if (!bin) {
            long line = 1; char *s = b; int infile = 0;
            while (*s && !w->o->full) {
                char *q = strchr(s, '\n'); if (q) *q = 0;
                if (regexec(&w->re, s, 0, NULL, 0) == 0) { ob_add(w->o, "%s:%ld: %.300s\n", rel, line, s); w->matches++; infile++; if (w->matches >= 300) { w->o->full = true; } }
                line++; if (!q) break; s = q + 1;
            }
            if (infile) w->files++;
        }
        free(b);
    }
    closedir(d);
}

static int tool_grep(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    lmq_toolset *t = ctx; size_t l; char real[PATH_MAX]; const lmq_json *pj = lmq_json_get(args, "path"), *ij = lmq_json_get(args, "include"), *cj = lmq_json_get(args, "ignore_case");
    if (!resolve(t, pj ? lmq_json_string(pj, &l) : ".", real, err, en)) return 1;
    if (rg_path()) return rg_search(t, real, args, false, res, err, en);
    walk_ctx w; memset(&w, 0, sizeof w);
    const char *pat = lmq_json_string(lmq_json_get(args, "pattern"), &l);
    int rc = regcomp(&w.re, pat, REG_EXTENDED | REG_NOSUB | (cj && lmq_json_get_type(cj) == LMQ_JSON_BOOL && lmq_json_bool(cj) ? REG_ICASE : 0));
    if (rc) { char m[200]; regerror(rc, &w.re, m, sizeof m); snprintf(err, en, "bad regular expression: %s", m); return 1; }
    obuf o = { NULL, 0, 0, false, 24000 }; w.o = &o; w.include = ij ? lmq_json_string(ij, &l) : NULL; w.root = real; w.rootlen = strlen(real); w.mode = 0;
    struct stat st; if (stat(real, &st) == 0 && S_ISREG(st.st_mode)) { char dir[PATH_MAX]; snprintf(dir, sizeof dir, "%s", real); char *sl = strrchr(dir, '/'); if (sl) *sl = 0; w.rootlen = strlen(dir); w.include = strrchr(real, '/') + 1; walk(&w, dir, 24); }
    else walk(&w, real, 0);
    regfree(&w.re);
    if (!o.s) { *res = strdup("No matches."); return 0; }
    if (o.full) { size_t k = strlen(o.s); char *x = realloc(o.s, k + 80); if (x) { o.s = x; snprintf(o.s + k, 80, "[stopped after %d matches; narrow the pattern or path]", w.matches); } }
    *res = o.s; return 0;
}

static int tool_glob(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    lmq_toolset *t = ctx; size_t l; char real[PATH_MAX]; const lmq_json *pj = lmq_json_get(args, "path");
    if (!resolve(t, pj ? lmq_json_string(pj, &l) : ".", real, err, en)) return 1;
    if (rg_path()) return rg_search(t, real, args, true, res, err, en);
    walk_ctx w; memset(&w, 0, sizeof w); obuf o = { NULL, 0, 0, false, 24000 };
    w.o = &o; w.root = real; w.rootlen = strlen(real); w.mode = 1; w.pattern = lmq_json_string(lmq_json_get(args, "pattern"), &l);
    walk(&w, real, 0);
    if (!o.s) { *res = strdup("No files matched."); return 0; }
    if (o.full) { size_t k = strlen(o.s); char *x = realloc(o.s, k + 60); if (x) { o.s = x; strcpy(o.s + k, "[stopped at 500 files]"); } }
    *res = o.s; return 0;
}

/* runs a shell command in the first root with a timeout; output (stdout and stderr together) is kept as head and tail */
static int tool_run_command(void *ctx, const lmq_json *args, char **res, char *err, size_t en) {
    lmq_toolset *t = ctx; size_t l; const char *cmd = lmq_json_string(lmq_json_get(args, "command"), &l);
    const lmq_json *tj = lmq_json_get(args, "timeout_seconds"); int tmo = tj ? (int)lmq_json_number(tj) : 60; if (tmo < 1) tmo = 1; if (tmo > 600) tmo = 600;
    int pfd[2]; if (pipe(pfd) != 0) { snprintf(err, en, "cannot create a pipe"); return 1; }
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); snprintf(err, en, "cannot start the shell"); return 1; }
    if (pid == 0) {
        setpgid(0, 0); if (chdir(t->roots[0]) != 0) _exit(126);
        int nul = open("/dev/null", O_RDONLY); if (nul >= 0) { dup2(nul, 0); close(nul); }
        dup2(pfd[1], 1); dup2(pfd[1], 2); close(pfd[0]); close(pfd[1]);
        execl("/bin/zsh", "zsh", "-c", cmd, (char *)NULL); _exit(127);
    }
    close(pfd[1]); fcntl(pfd[0], F_SETFL, O_NONBLOCK);
    const size_t HEAD = 8000, TAIL = 8000; char *head = malloc(HEAD + 1), *tail = malloc(TAIL + 1); size_t hn = 0, tn = 0, total = 0;
    time_t t0 = time(NULL); int status = 0; bool done = false, timed_out = false;
    while (!done) {
        char buf[8192]; ssize_t k = read(pfd[0], buf, sizeof buf);
        if (k > 0) { for (ssize_t i = 0; i < k; i++) { if (hn < HEAD) head[hn++] = buf[i]; else { if (tn == TAIL) { memmove(tail, tail + 1, TAIL - 1); tn--; } tail[tn++] = buf[i]; } } total += (size_t)k; continue; }
        if (k == 0) { waitpid(pid, &status, 0); done = true; break; }
        if (errno != EAGAIN) { waitpid(pid, &status, 0); done = true; break; }
        if (time(NULL) - t0 > tmo) { kill(-pid, SIGKILL); waitpid(pid, &status, 0); timed_out = true; break; }
        usleep(20000);
    }
    close(pfd[0]);
    obuf o = { NULL, 0, 0, false, HEAD + TAIL + 400 };
    if (timed_out) ob_add(&o, "[stopped after %d s]\n", tmo); else ob_add(&o, "exit code %d\n", WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status));
    head[hn] = 0; tail[tn] = 0;
    ob_add(&o, "%s", hn ? "" : "(no output)\n");
    if (o.s) { size_t k = o.n; char *x = realloc(o.s, k + hn + tn + 100); if (x) { o.s = x; memcpy(o.s + k, head, hn); k += hn; if (tn) k += (size_t)sprintf(o.s + k, "\n[... %zu bytes skipped ...]\n", total - hn - tn), memcpy(o.s + k, tail, tn), k += tn; o.s[k] = 0; } }
    free(head); free(tail);
    *res = o.s ? o.s : strdup("(no output)"); return 0;
}

bool lmq_toolset_add_builtins(lmq_toolset *t) {
    bool ok = true;
    ok = ok && lmq_toolset_add(t, "calculator", "Evaluate an arithmetic expression. Supports + - * / % ^, parentheses, pi, e and the functions sqrt, abs, sin, cos, tan, ln, log10, exp, floor, ceil, round, min, max, pow.",
        "{\"type\":\"object\",\"properties\":{\"expression\":{\"type\":\"string\",\"description\":\"The expression, for example (17 * 23) + sqrt(144)\"}},\"required\":[\"expression\"]}", tool_calculator, NULL, NULL);
    ok = ok && lmq_toolset_add(t, "current_time", "Get the current date and time in ISO 8601 format.",
        "{\"type\":\"object\",\"properties\":{\"timezone\":{\"type\":\"string\",\"enum\":[\"utc\",\"local\"],\"description\":\"utc (default) or local\"}}}", tool_time, NULL, NULL);
    if (t->cfg.n_roots) {
        ok = ok && lmq_toolset_add(t, "read_file", "Read a text file with line numbers. Use offset and limit for long files. Read a file before editing it.",
            "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File path (relative to the workspace or absolute)\"},\"offset\":{\"type\":\"integer\",\"description\":\"First line to show (default 1)\"},\"limit\":{\"type\":\"integer\",\"description\":\"Number of lines (default 2000)\"}},\"required\":[\"path\"]}", tool_read_lines, t, NULL);
        ok = ok && lmq_toolset_add(t, "list_dir", "List the entries of a directory (directories end with /).",
            "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Directory path (default: the workspace)\"}}}", tool_list_dir, t, NULL);
        ok = ok && lmq_toolset_add(t, "glob", "Find files by glob pattern, e.g. *.c or src/**/*.h (ripgrep rules: .gitignore and hidden files are skipped).",
            "{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\",\"description\":\"Shell pattern for the file name, or for the path when it contains /\"},\"path\":{\"type\":\"string\",\"description\":\"Directory to search (default: the workspace)\"}},\"required\":[\"pattern\"]}", tool_glob, t, NULL);
        ok = ok && lmq_toolset_add(t, "grep", "Search file contents with a regular expression (ripgrep syntax; .gitignore and hidden files are skipped). Returns path:line:text for each match.",
            "{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\",\"description\":\"Regular expression\"},\"path\":{\"type\":\"string\",\"description\":\"File or directory (default: the workspace)\"},\"include\":{\"type\":\"string\",\"description\":\"Only files whose name matches this pattern, e.g. *.c\"},\"ignore_case\":{\"type\":\"boolean\"}},\"required\":[\"pattern\"]}", tool_grep, t, NULL);
        ok = ok && lmq_toolset_add(t, "write_file", "Create or overwrite a file with the given content (directories are created). Prefer edit_file for changes to an existing file.",
            "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File path\"},\"content\":{\"type\":\"string\",\"description\":\"The complete new file content\"}},\"required\":[\"path\",\"content\"]}", tool_write_file, t, NULL);
        ok = ok && lmq_toolset_add(t, "edit_file", "Replace an exact piece of text in a file. old_string must match exactly (including indentation) and be unique unless replace_all is true.",
            "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File path\"},\"old_string\":{\"type\":\"string\",\"description\":\"Exact text to replace\"},\"new_string\":{\"type\":\"string\",\"description\":\"Replacement text\"},\"replace_all\":{\"type\":\"boolean\",\"description\":\"Replace every occurrence (default false)\"}},\"required\":[\"path\",\"old_string\",\"new_string\"]}", tool_edit_file, t, NULL);
        if (t->cfg.allow_shell) ok = ok && lmq_toolset_add(t, "run_command", "Run a shell command (zsh) in the workspace and return its exit code and output (stdout and stderr). Use for builds, tests, git and similar.",
            "{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\",\"description\":\"The command line\"},\"timeout_seconds\":{\"type\":\"integer\",\"description\":\"Stop after this many seconds (default 60, at most 600)\"}},\"required\":[\"command\"]}", tool_run_command, t, NULL);
    }
    return ok && lmq_tools_add_net(t);
}
