/* JSON library against fixtures produced by Python's json module, plus builders and limits.
 * Usage: test-json tests/fixtures/json_cases.txt */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; if (fails < 15) { printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static char *unesc(const char *s, size_t n, size_t *outn) {
    char *o = malloc(n + 1); size_t k = 0;
    for (size_t i = 0; i < n; i++) { if (s[i] == '\\' && i + 1 < n) { char c = s[++i]; o[k++] = c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c; } else o[k++] = s[i]; }
    o[k] = 0; *outn = k; return o;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s cases.txt\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "r"); if (!f) return 2;
    char *line = NULL; size_t cap = 0; ssize_t len; int ok_cases = 0, err_cases = 0; char err[200];
    while ((len = getline(&line, &cap, f)) > 0) {
        if (line[len - 1] == '\n') line[--len] = 0;
        if (!strncmp(line, "OK\t", 3)) {
            char *t1 = strchr(line + 3, '\t'); *t1 = 0;
            size_t in_n, want_n; char *in = unesc(line + 3, strlen(line + 3), &in_n), *want = unesc(t1 + 1, strlen(t1 + 1), &want_n);
            lmq_json *j = lmq_json_parse(in, in_n, err, sizeof err);
            CHECK(j != NULL, "rejected valid input %.60s: %s", in, err);
            if (j) {
                size_t dn; char *d = lmq_json_dump(j, &dn);
                CHECK(d && dn == want_n && !memcmp(d, want, want_n), "dump differs\n   input: %.100s\n   want:  %.100s\n   got:   %.100s", in, want, d ? d : "(null)");
                free(d);
                /* compact output parses back to the same Python-style text */
                char *c = lmq_json_dump_compact(j, NULL); lmq_json *j2 = lmq_json_parse(c, strlen(c), err, sizeof err);
                char *d2 = j2 ? lmq_json_dump(j2, NULL) : NULL; CHECK(d2 && !strcmp(d2, want), "compact round trip differs for %.60s", in);
                free(c); free(d2); lmq_json_free(j2); lmq_json_free(j);
            }
            free(in); free(want); ok_cases++;
        } else if (!strncmp(line, "ERR\t", 4)) {
            size_t in_n; char *in = unesc(line + 4, strlen(line + 4), &in_n);
            lmq_json *j = lmq_json_parse(in, in_n, err, sizeof err);
            CHECK(j == NULL, "accepted invalid input %.60s", in); lmq_json_free(j); free(in); err_cases++;
        }
    }
    /* things Python accepts and this parser refuses on purpose */
    { const char *refused[] = { "NaN", "Infinity", "-Infinity", "\"\\ud800\"", "\"\\udc00x\"", "1e999", "\"\xff\"", "[1]\x00" };
      for (size_t i = 0; i < sizeof refused / sizeof *refused; i++) { lmq_json *j = lmq_json_parse(refused[i], strlen(refused[i]) + (i == 7 ? 1 : 0), err, sizeof err); CHECK(j == NULL, "refused-by-design input %zu accepted", i); lmq_json_free(j); } }
    /* accessors and builders */
    { const char *doc = "{\"a\":[1,2.5,\"x\"],\"b\":{\"c\":true}}"; lmq_json *j = lmq_json_parse(doc, strlen(doc), err, sizeof err);
      CHECK(j && lmq_json_size(j) == 2 && lmq_json_get_type(lmq_json_get(j, "a")) == LMQ_JSON_ARRAY && lmq_json_size(lmq_json_get(j, "a")) == 3, "tree shape");
      CHECK(lmq_json_is_integer(lmq_json_at(lmq_json_get(j, "a"), 0)) && !lmq_json_is_integer(lmq_json_at(lmq_json_get(j, "a"), 1)), "integer flag");
      size_t sl; CHECK(!strcmp(lmq_json_string(lmq_json_at(lmq_json_get(j, "a"), 2), &sl), "x") && sl == 1, "string accessor");
      CHECK(lmq_json_bool(lmq_json_get(lmq_json_get(j, "b"), "c")) && !lmq_json_get(j, "zz"), "bool and missing key");
      CHECK(!strcmp(lmq_json_key_at(j, 1), "b"), "key order"); lmq_json_free(j); }
    { lmq_json *o = lmq_json_new_object(); lmq_json_object_set(o, "n", lmq_json_new_int(-42)); lmq_json_object_set(o, "s", lmq_json_new_string("h\"i\n", 4));
      lmq_json *a = lmq_json_new_array(); lmq_json_array_push(a, lmq_json_new_null()); lmq_json_array_push(a, lmq_json_new_bool(false)); lmq_json_object_set(o, "l", a);
      char *d = lmq_json_dump(o, NULL); CHECK(d && !strcmp(d, "{\"n\": -42, \"s\": \"h\\\"i\\n\", \"l\": [null, false]}"), "builder output %s", d ? d : "(null)"); free(d); lmq_json_free(o); }
    /* nesting at the limit parses, one more fails */
    { char deep[200]; memset(deep, '[', 64); memset(deep + 64, ']', 64); lmq_json *j = lmq_json_parse(deep, 128, err, sizeof err); CHECK(j != NULL, "nesting 64 refused"); lmq_json_free(j);
      memset(deep, '[', 65); memset(deep + 65, ']', 65); j = lmq_json_parse(deep, 130, err, sizeof err); CHECK(j == NULL, "nesting 65 accepted"); lmq_json_free(j); }
    printf("json: %d valid and %d invalid fixture cases from Python, refusals by design, accessors, builders and limits\n%s\n", ok_cases, err_cases, fails ? "FAILED" : "passed");
    return fails != 0;
}
