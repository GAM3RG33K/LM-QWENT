#include "json.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lmq_json {
    lmq_json_type type;
    bool b;
    bool integer;
    double num;
    char *text;            /* string value, or number source text */
    size_t len;
    struct lmq_json **kids;
    char **keys;
    size_t n, cap;
};

#define MAX_DEPTH 64

static lmq_json *node(lmq_json_type t) { lmq_json *j = calloc(1, sizeof *j); if (j) j->type = t; return j; }

void lmq_json_free(lmq_json *j) {
    if (!j) return;
    for (size_t i = 0; i < j->n; i++) { lmq_json_free(j->kids[i]); if (j->keys) free(j->keys[i]); }
    free(j->kids); free(j->keys); free(j->text); free(j);
}

lmq_json_type lmq_json_get_type(const lmq_json *j) { return j->type; }
bool lmq_json_bool(const lmq_json *j) { return j->b; }
double lmq_json_number(const lmq_json *j) { return j->num; }
bool lmq_json_is_integer(const lmq_json *j) { return j->type == LMQ_JSON_NUMBER && j->integer; }
const char *lmq_json_string(const lmq_json *j, size_t *len) { if (len) *len = j->len; return j->text ? j->text : ""; }
size_t lmq_json_size(const lmq_json *j) { return j->n; }
const lmq_json *lmq_json_at(const lmq_json *a, size_t i) { return a->type == LMQ_JSON_ARRAY && i < a->n ? a->kids[i] : NULL; }
const char *lmq_json_key_at(const lmq_json *o, size_t i) { return o->type == LMQ_JSON_OBJECT && i < o->n ? o->keys[i] : NULL; }
const lmq_json *lmq_json_value_at(const lmq_json *o, size_t i) { return o->type == LMQ_JSON_OBJECT && i < o->n ? o->kids[i] : NULL; }
const lmq_json *lmq_json_get(const lmq_json *o, const char *key) {
    if (!o || o->type != LMQ_JSON_OBJECT) return NULL;
    for (size_t i = 0; i < o->n; i++) if (!strcmp(o->keys[i], key)) return o->kids[i];
    return NULL;
}

static bool grow(lmq_json *j) {
    if (j->n < j->cap) return true;
    size_t nc = j->cap ? j->cap * 2 : 4;
    lmq_json **k = realloc(j->kids, nc * sizeof *k); if (!k) return false; j->kids = k;
    if (j->type == LMQ_JSON_OBJECT) { char **ks = realloc(j->keys, nc * sizeof *ks); if (!ks) return false; j->keys = ks; }
    j->cap = nc; return true;
}

lmq_json *lmq_json_new_null(void) { return node(LMQ_JSON_NULL); }
lmq_json *lmq_json_new_bool(bool v) { lmq_json *j = node(LMQ_JSON_BOOL); if (j) j->b = v; return j; }
lmq_json *lmq_json_new_int(int64_t v) {
    lmq_json *j = node(LMQ_JSON_NUMBER); if (!j) return NULL;
    char b[32]; snprintf(b, sizeof b, "%lld", (long long)v); j->text = strdup(b); j->len = strlen(b); j->integer = true; j->num = (double)v;
    if (!j->text) { free(j); return NULL; } return j;
}
lmq_json *lmq_json_new_string(const char *s, size_t n) {
    lmq_json *j = node(LMQ_JSON_STRING); if (!j) return NULL;
    j->text = malloc(n + 1); if (!j->text) { free(j); return NULL; } memcpy(j->text, s, n); j->text[n] = 0; j->len = n; return j;
}
lmq_json *lmq_json_new_array(void) { return node(LMQ_JSON_ARRAY); }
lmq_json *lmq_json_new_object(void) { return node(LMQ_JSON_OBJECT); }
bool lmq_json_array_push(lmq_json *a, lmq_json *item) { if (a->type != LMQ_JSON_ARRAY || !item || !grow(a)) return false; a->kids[a->n++] = item; return true; }
bool lmq_json_object_set(lmq_json *o, const char *key, lmq_json *val) {
    if (o->type != LMQ_JSON_OBJECT || !val) return false;
    for (size_t i = 0; i < o->n; i++) if (!strcmp(o->keys[i], key)) { lmq_json_free(o->kids[i]); o->kids[i] = val; return true; } /* Python: first position, last value */
    if (!grow(o)) return false;
    o->keys[o->n] = strdup(key); if (!o->keys[o->n]) return false;
    o->kids[o->n++] = val; return true;
}

/* ---------------- parser ---------------- */

typedef struct { const char *s; size_t n, i; char *err; size_t errn; } ps;

static lmq_json *fail(ps *p, const char *msg) { if (p->err && p->errn) snprintf(p->err, p->errn, "%s at byte %zu", msg, p->i); return NULL; }
static void ws(ps *p) { while (p->i < p->n && (p->s[p->i] == ' ' || p->s[p->i] == '\t' || p->s[p->i] == '\n' || p->s[p->i] == '\r')) p->i++; }

static int hex4(const char *s) { int v = 0; for (int k = 0; k < 4; k++) { char c = s[k]; v <<= 4; if (c >= '0' && c <= '9') v |= c - '0'; else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10; else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10; else return -1; } return v; }

static int put8(char *o, uint32_t cp) {
    if (cp < 0x80) { o[0] = (char)cp; return 1; }
    if (cp < 0x800) { o[0] = (char)(0xc0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 0x3f)); return 2; }
    if (cp < 0x10000) { o[0] = (char)(0xe0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 0x3f)); o[2] = (char)(0x80 | (cp & 0x3f)); return 3; }
    o[0] = (char)(0xf0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 0x3f)); o[2] = (char)(0x80 | ((cp >> 6) & 0x3f)); o[3] = (char)(0x80 | (cp & 0x3f)); return 4;
}

static int utf8_len(const unsigned char *s, size_t avail) {
    unsigned char c = s[0];
    if (c < 0x80) return 1;
    if (c >= 0xc2 && c <= 0xdf && avail >= 2 && (s[1] & 0xc0) == 0x80) return 2;
    if (c >= 0xe0 && c <= 0xef && avail >= 3 && (s[1] & 0xc0) == 0x80 && (s[2] & 0xc0) == 0x80) { uint32_t cp = ((c & 0xf) << 12) | ((s[1] & 0x3f) << 6) | (s[2] & 0x3f); if (cp >= 0x800 && !(cp >= 0xd800 && cp <= 0xdfff)) return 3; }
    if (c >= 0xf0 && c <= 0xf4 && avail >= 4 && (s[1] & 0xc0) == 0x80 && (s[2] & 0xc0) == 0x80 && (s[3] & 0xc0) == 0x80) { uint32_t cp = ((c & 7) << 18) | ((s[1] & 0x3f) << 12) | ((s[2] & 0x3f) << 6) | (s[3] & 0x3f); if (cp >= 0x10000 && cp <= 0x10ffff) return 4; }
    return 0;
}

static char *parse_str(ps *p, size_t *outn) {
    p->i++; /* opening quote */
    char *o = malloc(p->n - p->i + 1); size_t k = 0; if (!o) return NULL;
    for (;;) {
        if (p->i >= p->n) { free(o); fail(p, "unterminated string"); return NULL; }
        unsigned char c = (unsigned char)p->s[p->i];
        if (c == '"') { p->i++; break; }
        if (c < 0x20) { free(o); fail(p, "control character in string"); return NULL; }
        if (c == '\\') {
            if (p->i + 1 >= p->n) { free(o); fail(p, "bad escape"); return NULL; }
            char e = p->s[p->i + 1]; p->i += 2;
            switch (e) {
            case '"': o[k++] = '"'; break; case '\\': o[k++] = '\\'; break; case '/': o[k++] = '/'; break;
            case 'b': o[k++] = '\b'; break; case 'f': o[k++] = '\f'; break; case 'n': o[k++] = '\n'; break; case 'r': o[k++] = '\r'; break; case 't': o[k++] = '\t'; break;
            case 'u': {
                if (p->i + 4 > p->n) { free(o); fail(p, "bad \\u escape"); return NULL; }
                int v = hex4(p->s + p->i); p->i += 4; if (v < 0) { free(o); fail(p, "bad \\u escape"); return NULL; }
                uint32_t cp = (uint32_t)v;
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    if (p->i + 6 <= p->n && p->s[p->i] == '\\' && p->s[p->i + 1] == 'u') { int lo = hex4(p->s + p->i + 2); if (lo >= 0xdc00 && lo <= 0xdfff) { cp = 0x10000 + ((cp - 0xd800) << 10) + ((uint32_t)lo - 0xdc00); p->i += 6; } else { free(o); fail(p, "unpaired surrogate"); return NULL; } }
                    else { free(o); fail(p, "unpaired surrogate"); return NULL; }
                } else if (cp >= 0xdc00 && cp <= 0xdfff) { free(o); fail(p, "unpaired surrogate"); return NULL; }
                k += (size_t)put8(o + k, cp); break; }
            default: free(o); fail(p, "bad escape"); return NULL;
            }
            continue;
        }
        int l = utf8_len((const unsigned char *)p->s + p->i, p->n - p->i);
        if (!l) { free(o); fail(p, "invalid UTF-8"); return NULL; }
        memcpy(o + k, p->s + p->i, (size_t)l); k += (size_t)l; p->i += (size_t)l;
    }
    o[k] = 0; *outn = k; return o;
}

static lmq_json *parse_val(ps *p, int depth) {
    if (depth >= MAX_DEPTH) return fail(p, "nesting too deep");
    ws(p);
    if (p->i >= p->n) return fail(p, "unexpected end");
    char c = p->s[p->i];
    if (c == '{') {
        lmq_json *o = lmq_json_new_object(); if (!o) return fail(p, "out of memory");
        p->i++; ws(p);
        if (p->i < p->n && p->s[p->i] == '}') { p->i++; return o; }
        for (;;) {
            ws(p);
            if (p->i >= p->n || p->s[p->i] != '"') { lmq_json_free(o); return fail(p, "expected a string key"); }
            size_t kn; char *key = parse_str(p, &kn); if (!key) { lmq_json_free(o); return NULL; }
            ws(p); if (p->i >= p->n || p->s[p->i] != ':') { free(key); lmq_json_free(o); return fail(p, "expected ':'"); } p->i++;
            lmq_json *v = parse_val(p, depth + 1); if (!v) { free(key); lmq_json_free(o); return NULL; }
            if (strlen(key) != kn) { free(key); lmq_json_free(v); lmq_json_free(o); return fail(p, "NUL in object key"); }
            bool ok = lmq_json_object_set(o, key, v); free(key);
            if (!ok) { lmq_json_free(v); lmq_json_free(o); return fail(p, "out of memory"); }
            ws(p); if (p->i < p->n && p->s[p->i] == ',') { p->i++; continue; }
            if (p->i < p->n && p->s[p->i] == '}') { p->i++; return o; }
            lmq_json_free(o); return fail(p, "expected ',' or '}'");
        }
    }
    if (c == '[') {
        lmq_json *a = lmq_json_new_array(); if (!a) return fail(p, "out of memory");
        p->i++; ws(p);
        if (p->i < p->n && p->s[p->i] == ']') { p->i++; return a; }
        for (;;) {
            lmq_json *v = parse_val(p, depth + 1); if (!v) { lmq_json_free(a); return NULL; }
            if (!lmq_json_array_push(a, v)) { lmq_json_free(v); lmq_json_free(a); return fail(p, "out of memory"); }
            ws(p); if (p->i < p->n && p->s[p->i] == ',') { p->i++; continue; }
            if (p->i < p->n && p->s[p->i] == ']') { p->i++; return a; }
            lmq_json_free(a); return fail(p, "expected ',' or ']'");
        }
    }
    if (c == '"') {
        size_t n; char *t = parse_str(p, &n); if (!t) return NULL;
        lmq_json *j = node(LMQ_JSON_STRING); if (!j) { free(t); return fail(p, "out of memory"); } j->text = t; j->len = n; return j;
    }
    if (p->n - p->i >= 4 && !strncmp(p->s + p->i, "true", 4)) { p->i += 4; return lmq_json_new_bool(true); }
    if (p->n - p->i >= 5 && !strncmp(p->s + p->i, "false", 5)) { p->i += 5; return lmq_json_new_bool(false); }
    if (p->n - p->i >= 4 && !strncmp(p->s + p->i, "null", 4)) { p->i += 4; return lmq_json_new_null(); }
    if (c == '-' || (c >= '0' && c <= '9')) {
        size_t st = p->i, i = p->i; bool integer = true;
        if (p->s[i] == '-') i++;
        if (i >= p->n) return fail(p, "bad number");
        if (p->s[i] == '0') i++; else if (p->s[i] >= '1' && p->s[i] <= '9') { while (i < p->n && p->s[i] >= '0' && p->s[i] <= '9') i++; } else return fail(p, "bad number");
        if (i < p->n && p->s[i] == '.') { integer = false; i++; size_t d = i; while (i < p->n && p->s[i] >= '0' && p->s[i] <= '9') i++; if (i == d) return fail(p, "bad number"); }
        if (i < p->n && (p->s[i] == 'e' || p->s[i] == 'E')) { integer = false; i++; if (i < p->n && (p->s[i] == '+' || p->s[i] == '-')) i++; size_t d = i; while (i < p->n && p->s[i] >= '0' && p->s[i] <= '9') i++; if (i == d) return fail(p, "bad number"); }
        lmq_json *j = node(LMQ_JSON_NUMBER); if (!j) return fail(p, "out of memory");
        j->len = i - st; j->text = malloc(j->len + 1); if (!j->text) { free(j); return fail(p, "out of memory"); }
        memcpy(j->text, p->s + st, j->len); j->text[j->len] = 0; j->integer = integer; j->num = strtod(j->text, NULL);
        if (isinf(j->num)) { lmq_json_free(j); return fail(p, "number out of range"); }
        p->i = i; return j;
    }
    return fail(p, "unexpected character");
}

lmq_json *lmq_json_parse(const char *s, size_t n, char *err, size_t err_size) {
    ps p = { s, n, 0, err, err_size };
    lmq_json *j = parse_val(&p, 0);
    if (j) { ws(&p); if (p.i != n) { lmq_json_free(j); return fail(&p, "trailing data"); } }
    return j;
}

/* ---------------- writers ---------------- */

typedef struct { char *b; size_t n, cap; bool oom; } sb;
static void sput(sb *s, const char *p, size_t n) {
    if (s->oom) return;
    if (s->n + n + 1 > s->cap) { size_t nc = s->cap ? s->cap : 256; while (s->n + n + 1 > nc) nc *= 2; char *x = realloc(s->b, nc); if (!x) { s->oom = true; return; } s->b = x; s->cap = nc; }
    memcpy(s->b + s->n, p, n); s->n += n; s->b[s->n] = 0;
}
static void sputs(sb *s, const char *p) { sput(s, p, strlen(p)); }

static void put_string(sb *s, const char *t, size_t n) {
    sput(s, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)t[i];
        switch (c) {
        case '"': sputs(s, "\\\""); break; case '\\': sputs(s, "\\\\"); break; case '\n': sputs(s, "\\n"); break; case '\r': sputs(s, "\\r"); break;
        case '\t': sputs(s, "\\t"); break; case '\b': sputs(s, "\\b"); break; case '\f': sputs(s, "\\f"); break;
        default: if (c < 0x20) { char u[8]; snprintf(u, sizeof u, "\\u%04x", c); sputs(s, u); } else sput(s, (const char *)&c, 1);
        }
    }
    sput(s, "\"", 1);
}

/* Python repr(float): shortest digits that round-trip, fixed notation for 1e-4 <= |x| < 1e16 */
static void put_float(sb *s, double x) {
    if (x == 0) { sputs(s, signbit(x) ? "-0.0" : "0.0"); return; }
    char buf[40]; int prec;
    for (prec = 0; prec < 17; prec++) { snprintf(buf, sizeof buf, "%.*e", prec, x); if (strtod(buf, NULL) == x) break; }
    snprintf(buf, sizeof buf, "%.*e", prec, x);
    char *e = strchr(buf, 'e'); int exp10 = atoi(e + 1); *e = 0;
    char digits[24]; size_t nd = 0; bool neg = buf[0] == '-';
    for (char *c = buf + (neg ? 1 : 0); *c; c++) if (*c != '.') digits[nd++] = *c;
    digits[nd] = 0;
    sb tmp = { 0 };
    if (neg) sputs(&tmp, "-");
    if (exp10 >= -4 && exp10 < 16) {
        if (exp10 >= 0) {
            for (int i = 0; i <= exp10; i++) sput(&tmp, i < (int)nd ? &digits[i] : "0", 1);
            sput(&tmp, ".", 1);
            if ((int)nd > exp10 + 1) sputs(&tmp, digits + exp10 + 1); else sput(&tmp, "0", 1);
        } else {
            sputs(&tmp, "0."); for (int i = 0; i < -exp10 - 1; i++) sput(&tmp, "0", 1); sputs(&tmp, digits);
        }
    } else {
        sput(&tmp, digits, 1);
        if (nd > 1) { sput(&tmp, ".", 1); sputs(&tmp, digits + 1); }
        char ex[16]; snprintf(ex, sizeof ex, "e%c%02d", exp10 < 0 ? '-' : '+', abs(exp10)); sputs(&tmp, ex);
    }
    if (tmp.b) sput(s, tmp.b, tmp.n);
    free(tmp.b);
}

static void dump(sb *s, const lmq_json *j, bool compact) {
    switch (j->type) {
    case LMQ_JSON_NULL: sputs(s, "null"); break;
    case LMQ_JSON_BOOL: sputs(s, j->b ? "true" : "false"); break;
    case LMQ_JSON_NUMBER:
        if (j->integer) { /* Python keeps the digits; "-0" stays "0"? json.loads("-0") is 0 -> dumps "0" */
            if (!strcmp(j->text, "-0")) sputs(s, "0"); else sput(s, j->text, j->len);
        } else put_float(s, j->num);
        break;
    case LMQ_JSON_STRING: put_string(s, j->text, j->len); break;
    case LMQ_JSON_ARRAY:
        sput(s, "[", 1);
        for (size_t i = 0; i < j->n; i++) { if (i) sputs(s, compact ? "," : ", "); dump(s, j->kids[i], compact); }
        sput(s, "]", 1); break;
    case LMQ_JSON_OBJECT:
        sput(s, "{", 1);
        for (size_t i = 0; i < j->n; i++) { if (i) sputs(s, compact ? "," : ", "); put_string(s, j->keys[i], strlen(j->keys[i])); sputs(s, compact ? ":" : ": "); dump(s, j->kids[i], compact); }
        sput(s, "}", 1); break;
    }
}

static char *dump_all(const lmq_json *j, size_t *len, bool compact) {
    sb s = { 0 }; dump(&s, j, compact);
    if (s.oom) { free(s.b); return NULL; }
    if (!s.b) { s.b = strdup(""); }
    if (len) *len = s.n;
    return s.b;
}
char *lmq_json_dump(const lmq_json *j, size_t *len) { return dump_all(j, len, false); }
char *lmq_json_dump_compact(const lmq_json *j, size_t *len) { return dump_all(j, len, true); }
