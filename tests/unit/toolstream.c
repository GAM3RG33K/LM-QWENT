/* Incremental tool-call reader against lmq_chat_parse_tool_calls: whatever the chunking of the text, the streamed
 * arguments must join into the same JSON the whole-text parser returns. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat.h"
#include "json.h"
#include "toolstream.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

typedef struct { char names[8][64]; char *args[8]; size_t n[8]; int started, ended; } rec;
static void on_start(void *c, int i, const char *name) { rec *r = c; snprintf(r->names[i], 64, "%s", name); r->started++; }
static void on_args(void *c, int i, const char *f, size_t n) { rec *r = c; r->args[i] = realloc(r->args[i], r->n[i] + n + 1); memcpy(r->args[i] + r->n[i], f, n); r->n[i] += n; r->args[i][r->n[i]] = 0; }
static void on_end(void *c, int i) { (void)i; rec *r = c; r->ended++; }

static const char *TOOLS[] = {
    "{\"type\":\"function\",\"function\":{\"name\":\"write\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}}}",
    "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"},\"offset\":{\"type\":\"integer\"},\"deep\":{\"type\":\"boolean\"},\"tags\":{\"type\":\"array\"}}}}}",
};

static void run(const char *name, const char *text, size_t chunk) {
    const size_t len = strlen(text);
    rec r; memset(&r, 0, sizeof r);
    lmq_ts_events ev = { on_start, on_args, on_end };
    lmq_toolstream *ts = lmq_ts_new(TOOLS, 2, &ev, &r);
    for (size_t k = chunk; ; k += chunk) { const bool fin = k >= len; lmq_ts_feed(ts, text, fin ? len : k, fin); if (fin) break; }
    lmq_parsed_call *calls = NULL; char *content = NULL; char err[200];
    const int n = lmq_chat_parse_tool_calls(text, len, TOOLS, 2, &calls, &content, err, sizeof err);
    CHECK(n == lmq_ts_calls(ts), "%s chunk %zu: calls %d vs %d (%s)", name, chunk, lmq_ts_calls(ts), n, n < 0 ? err : "");
    CHECK(r.started == r.ended, "%s chunk %zu: started %d ended %d", name, chunk, r.started, r.ended);
    for (int i = 0; i < n && i < 8; i++) {
        CHECK(!strcmp(r.names[i], calls[i].name), "%s: name %s vs %s", name, r.names[i], calls[i].name);
        lmq_json *a = r.args[i] ? lmq_json_parse(r.args[i], r.n[i], NULL, 0) : NULL, *b = lmq_json_parse(calls[i].arguments, strlen(calls[i].arguments), NULL, 0);
        CHECK(a != NULL, "%s chunk %zu: streamed arguments are not JSON: %s", name, chunk, r.args[i] ? r.args[i] : "(none)");
        if (a && b) { char *da = lmq_json_dump_compact(a, NULL), *db = lmq_json_dump_compact(b, NULL); CHECK(!strcmp(da, db), "%s chunk %zu: %s vs %s", name, chunk, da, db); free(da); free(db); }
        lmq_json_free(a); lmq_json_free(b);
    }
    for (int i = 0; i < 8; i++) free(r.args[i]);
    if (n > 0) lmq_chat_free_calls(calls, n, content);
    lmq_ts_free(ts);
}

int main(void) {
    const char *cases[][2] = {
        { "write", "<tool_call>\n<function=write>\n<parameter=path>\n/tmp/a.svg\n</parameter>\n<parameter=content>\n<svg width=\"9\">\n  <text>a \\ b \"q\" \xc3\xa9 \xe2\x80\x94 \xf0\x9f\x98\x80</text>\n</svg>\n</parameter>\n</function>\n</tool_call>" },
        { "typed", "<tool_call>\n<function=read>\n<parameter=path>\nx.c\n</parameter>\n<parameter=offset>\n40\n</parameter>\n<parameter=deep>\ntrue\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>" },
        { "two", "<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=write>\n<parameter=path>\nb\n</parameter>\n<parameter=content>\n\n</parameter>\n</function>\n</tool_call>" },
        { "noargs", "<tool_call>\n<function=ping>\n</function>\n</tool_call>" },
        { "unknown", "<tool_call>\n<function=ping>\n<parameter=n>\n12\n</parameter>\n<parameter=s>\nhello world\n</parameter>\n</function>\n</tool_call>" },
        { "angle", "<tool_call>\n<function=write>\n<parameter=content>\nif (a < b && c > d) { x = \"</param\"; }\n</parameter>\n</function>\n</tool_call>" },
        { "nonl", "<tool_call>\n<function=write>\n<parameter=content>no newline at all</parameter>\n</function>\n</tool_call>" },
        { "lead", "<tool_call><function=write><parameter=path>\n\nkeeps blank\n\n</parameter></function></tool_call>" },
    };
    const size_t chunks[] = { 1, 2, 3, 5, 8, 13, 64, 100000 };
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++)
        for (size_t k = 0; k < sizeof chunks / sizeof chunks[0]; k++) run(cases[c][0], cases[c][1], chunks[k]);
    /* a reply cut off inside a string value still ends as a closed object */
    { rec r; memset(&r, 0, sizeof r); lmq_ts_events ev = { on_start, on_args, on_end }; lmq_toolstream *ts = lmq_ts_new(TOOLS, 2, &ev, &r);
      const char *cut = "<tool_call>\n<function=write>\n<parameter=content>\nabc \"x\" de";
      lmq_ts_feed(ts, cut, strlen(cut), false); lmq_ts_feed(ts, cut, strlen(cut), true);
      lmq_json *a = r.args[0] ? lmq_json_parse(r.args[0], r.n[0], NULL, 0) : NULL; CHECK(a != NULL, "cut-off call is not JSON: %s", r.args[0] ? r.args[0] : "(none)"); lmq_json_free(a);
      CHECK(r.ended == 1, "cut-off call not ended"); free(r.args[0]); lmq_ts_free(ts); }
    if (fails) { printf("%d failures\n", fails); return 1; }
    printf("toolstream: ok\n"); return 0;
}
