/* Chat template renderer against fixtures rendered by the checkpoint's own Jinja
 * template (scripts/gen_chat_fixtures.py): text, token ids against the llama.cpp
 * reference tokenizer, tool schemas, tool calls, tool-result ordering, and reading calls
 * back out of rendered text. Usage: test-chat shard1.gguf fixtures.txt */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat.h"
#include "gguf.h"
#include "json.h"
#include "llama.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static char *unesc(const char *s, size_t n, size_t *outn) {
    char *o = malloc(n + 1); size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\\' && i + 1 < n) { char c = s[++i]; o[k++] = c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c; }
        else o[k++] = s[i];
    }
    o[k] = 0; if (outn) *outn = k; return o;
}

#define MAXM 16
#define MAXC 4
typedef struct {
    char name[80]; lmq_chat_opts o; char *reasoning_effort;
    lmq_chat_msg m[MAXM]; lmq_chat_tool_call calls[MAXM][MAXC];
    char *tools[8]; char *mem[160]; size_t nm, nmem, ntools;
    char *expect; size_t expect_n; bool error;
} kase;

static char *keep(kase *k, char *p) { k->mem[k->nmem++] = p; return p; }

/* split a tab separated line into up to five fields in place */
static int split_tabs(char *s, char **f, int max) { int n = 0; f[n++] = s; for (char *c = s; *c && n < max; c++) if (*c == '\t') { *c = 0; f[n++] = c + 1; } return n; }

static void run_case(kase *k, lmq_tokenizer *tok, const struct llama_vocab *vocab, int *cases, int *token_checked, int *errors_checked, int *injection_checked, int *tool_cases, int *parse_checked) {
    (*cases)++;
    k->o.tools = (const char *const *)k->tools; k->o.n_tools = k->ntools;
    char out[16384];
    int64_t n = lmq_chat_render_text(k->m, k->nm, &k->o, out, sizeof out);
    if (k->ntools || strstr(k->name, "tool")) (*tool_cases)++;
    if (k->error) {
        CHECK(n < 0, "%s: template rejects this case but the renderer produced text", k->name);
        int32_t ids[1024]; CHECK(lmq_chat_render(tok, k->m, k->nm, &k->o, ids, 1024) < 0, "%s: renderer accepted a rejected case (ids)", k->name);
        (*errors_checked)++;
        return;
    }
    CHECK(n == (int64_t)k->expect_n && memcmp(out, k->expect, k->expect_n) == 0, "%s: text differs\n   want: %.400s\n   got:  %.400s", k->name, k->expect, n >= 0 ? out : "(error)");
    int32_t ids[4096], ref[4096];
    int64_t r = lmq_chat_render(tok, k->m, k->nm, &k->o, ids, 4096);
    bool injection = !strcmp(k->name, "special_in_content") || !strcmp(k->name, "tool_argument_string_special") || !strcmp(k->name, "tool_result_with_marker_text");
    if (injection) {
        /* literal marker strings inside message data must not become control ids: the control ids equal those of the same chat with the strings blanked */
        lmq_chat_msg alt[MAXM]; lmq_chat_tool_call ac[MAXM][MAXC]; memcpy(alt, k->m, sizeof alt); memcpy(ac, k->calls, sizeof ac);
        for (size_t i = 0; i < k->nm; i++) {
            if (alt[i].content && (strstr(alt[i].content, "<|im_end|>") || strstr(alt[i].content, "<think>") || strstr(alt[i].content, "<tool_call>") || strstr(alt[i].content, "</think>"))) alt[i].content = "x  y  z";
            for (size_t c = 0; c < alt[i].n_tool_calls && c < MAXC; c++) if (ac[i][c].arguments && strstr(ac[i][c].arguments, "<tool_call>")) ac[i][c].arguments = "{\"a\": \"blanked\", \"b\": \"x\\ty\", \"c\": \"\"}";
            if (alt[i].tool_calls) alt[i].tool_calls = ac[i];
        }
        int32_t ids2[4096]; int64_t r2 = lmq_chat_render(tok, alt, k->nm, &k->o, ids2, 4096);
        int c1 = 0, c2 = 0;
        for (int64_t i = 0; i < r; i++) if (lmq_tokenizer_type(tok, ids[i]) == LMQ_TOK_CONTROL) c1++;
        for (int64_t i = 0; i < r2; i++) if (lmq_tokenizer_type(tok, ids2[i]) == LMQ_TOK_CONTROL) c2++;
        CHECK(r > 0 && c1 == c2, "%s: %d control ids vs %d for the blanked chat: message data injected a control token", k->name, c1, c2);
        (*injection_checked)++;
    } else {
        int rr = llama_tokenize(vocab, k->expect, (int32_t)k->expect_n, ref, 4096, false, true);
        CHECK(r == rr && r > 0 && memcmp(ids, ref, (size_t)rr * 4) == 0, "%s: ids differ from the reference tokenization of the rendered text (ours %lld, ref %d)", k->name, (long long)r, rr);
        (*token_checked)++;
    }
    /* reading calls back: the assistant message's rendered tool-call text parses to the same calls */
    for (size_t i = 0; i < k->nm; i++) {
        if (!k->m[i].n_tool_calls || injection) continue;
        const char *t = strstr(out, "<tool_call>"); size_t from = 0, mi = 0;
        /* find the i-th assistant message's calls: render that message alone with the same tools */
        lmq_chat_msg one[1] = { k->m[i] }; lmq_chat_opts o = k->o; o.add_generation_prompt = false; o.n_tools = 0; o.tools = NULL;
        char text[8192]; (void)t; (void)from; (void)mi;
        if (lmq_chat_render_text(one, 1, &o, text, sizeof text) < 0) continue;
        const char *body = strstr(text, "<|im_start|>assistant\n"); if (!body) continue;
        body += strlen("<|im_start|>assistant\n"); const char *tc = strstr(body, "<tool_call>");
        char err[200]; lmq_parsed_call *calls; char *content; int got = lmq_chat_parse_tool_calls(tc, strlen(tc), (const char *const *)k->tools, k->ntools, &calls, &content, err, sizeof err);
        CHECK(got == (int)k->m[i].n_tool_calls, "%s: parsed %d calls, rendered %zu (%s)", k->name, got, k->m[i].n_tool_calls, got < 0 ? err : "");
        for (int c = 0; c < got && c < (int)k->m[i].n_tool_calls; c++) {
            const lmq_chat_tool_call *w = &k->m[i].tool_calls[c];
            CHECK(!strcmp(calls[c].name, w->name), "%s: call %d name %s != %s", k->name, c, calls[c].name, w->name);
            lmq_json *a = w->arguments && *w->arguments ? lmq_json_parse(w->arguments, strlen(w->arguments), err, sizeof err) : lmq_json_new_object();
            lmq_json *b = lmq_json_parse(calls[c].arguments, strlen(calls[c].arguments), err, sizeof err);
            char *da = a && lmq_json_get_type(a) == LMQ_JSON_OBJECT ? lmq_json_dump(a, NULL) : strdup("{}"), *db = b ? lmq_json_dump(b, NULL) : NULL;
            CHECK(db && !strcmp(da, db), "%s: call %d arguments read back as %s, rendered %s", k->name, c, db ? db : "(null)", da);
            free(da); free(db); lmq_json_free(a); lmq_json_free(b);
        }
        lmq_chat_free_calls(calls, got, content); (*parse_checked)++;
    }
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s shard1.gguf fixtures.txt\n", argv[0]); return 2; }
    int fd = open(argv[1], O_RDONLY); const char *err; lmq_gguf *g = fd >= 0 ? lmq_gguf_open_fd(fd, &err) : NULL;
    char msg[200]; lmq_tokenizer *tok = g ? lmq_tokenizer_load(g, fd, msg, sizeof msg) : NULL;
    if (!tok) { printf("tokenizer load failed\n"); return 2; }
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { printf("reference vocab load failed\n"); return 2; }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);

    FILE *f = fopen(argv[2], "r"); if (!f) { printf("no fixtures\n"); return 2; }
    char *line = NULL; size_t cap = 0; ssize_t len;
    kase k; memset(&k, 0, sizeof k); bool open = false; int cases = 0, token_checked = 0, errors_checked = 0, injection_checked = 0, tool_cases = 0, parse_checked = 0;
    while ((len = getline(&line, &cap, f)) >= 0 || open) {
        if (len >= 0 && line[len - 1] == '\n') line[--len] = 0;
        if (!open) { if (len > 5 && !strncmp(line, "CASE ", 5)) { memset(&k, 0, sizeof k); snprintf(k.name, sizeof k.name, "%s", line + 5); k.o = lmq_chat_default_opts(); open = true; } continue; }
        if (len >= 0 && !strncmp(line, "OPT ", 4)) {
            char *eq = strchr(line + 4, '='); *eq = 0; const char *key = line + 4, *val = eq + 1;
            if (!strcmp(key, "add_generation_prompt")) k.o.add_generation_prompt = !strcmp(val, "true");
            else if (!strcmp(key, "preserve_thinking")) k.o.preserve_thinking = !strcmp(val, "true");
            else if (!strcmp(key, "enable_thinking")) k.o.enable_thinking = !strcmp(val, "true");
            else if (!strcmp(key, "reasoning_effort")) { k.reasoning_effort = strdup(val + 1); k.reasoning_effort[strlen(k.reasoning_effort) - 1] = 0; k.o.reasoning_effort = k.reasoning_effort; }
        } else if (len >= 0 && !strncmp(line, "TOOL ", 5)) {
            k.tools[k.ntools++] = keep(&k, unesc(line + 5, strlen(line + 5), NULL));
        } else if (len >= 0 && !strncmp(line, "MSG ", 4)) {
            char *fld[5]; int nf = split_tabs(line + 4, fld, 5);
            lmq_chat_msg *m = &k.m[k.nm]; memset(m, 0, sizeof *m);
            m->role = keep(&k, strdup(fld[0])); m->content = keep(&k, unesc(fld[1], strlen(fld[1]), NULL));
            if (nf > 2 && strcmp(fld[2], "<none>")) m->reasoning = keep(&k, unesc(fld[2], strlen(fld[2]), NULL));
            if (nf > 3 && strcmp(fld[3], "<none>")) m->tool_call_id = keep(&k, unesc(fld[3], strlen(fld[3]), NULL));
            if (nf > 4 && strcmp(fld[4], "<none>")) {
                char *js = unesc(fld[4], strlen(fld[4]), NULL); char je[160]; lmq_json *arr = lmq_json_parse(js, strlen(js), je, sizeof je);
                if (!arr) { printf("bad calls json in fixture %s: %s\n", k.name, je); return 2; }
                for (size_t c = 0; c < lmq_json_size(arr) && c < MAXC; c++) {
                    const lmq_json *cj = lmq_json_at(arr, c), *id = lmq_json_get(cj, "id"), *nm = lmq_json_get(cj, "name"), *ar = lmq_json_get(cj, "arguments"); size_t l;
                    lmq_chat_tool_call *tc = &k.calls[k.nm][c];
                    tc->id = id && lmq_json_get_type(id) == LMQ_JSON_STRING ? keep(&k, strdup(lmq_json_string(id, &l))) : NULL;
                    tc->name = keep(&k, strdup(lmq_json_string(nm, &l)));
                    if (ar && lmq_json_get_type(ar) != LMQ_JSON_NULL) tc->arguments = keep(&k, lmq_json_dump(ar, NULL));
                    m->n_tool_calls++;
                }
                m->tool_calls = k.calls[k.nm]; lmq_json_free(arr); free(js);
            }
            k.nm++;
        } else if (len >= 0 && !strncmp(line, "EXPECT ", 7)) {
            k.expect = unesc(line + 7, strlen(line + 7), &k.expect_n);
        } else if (len >= 0 && !strcmp(line, "ERROR")) {
            k.error = true;
        } else {   /* blank line: case complete */
            run_case(&k, tok, vocab, &cases, &token_checked, &errors_checked, &injection_checked, &tool_cases, &parse_checked);
            for (size_t i = 0; i < k.nmem; i++) free(k.mem[i]);
            free(k.expect); free(k.reasoning_effort); open = false;
        }
        if (len < 0) break;
    }
    /* small output buffer is reported; an unresolved tool message renders; bad tool JSON is refused */
    { lmq_chat_msg um = LMQ_MSG("user", "hello"); lmq_chat_opts o = lmq_chat_default_opts(); int32_t tiny[2];
      CHECK(lmq_chat_render(tok, &um, 1, &o, tiny, 2) == LMQ_TOK_ERR_SMALL, "small buffer not reported");
      const char *bad_tools[] = { "{not json" }; o.tools = bad_tools; o.n_tools = 1; int32_t ids[256];
      CHECK(lmq_chat_render(tok, &um, 1, &o, ids, 256) == LMQ_CHAT_ERR_TOOLS, "malformed tool JSON accepted");
      const char *notobj[] = { "[1,2]" }; o.tools = notobj; CHECK(lmq_chat_render(tok, &um, 1, &o, ids, 256) == LMQ_CHAT_ERR_TOOLS, "non-object tool accepted"); }
    /* reading calls: schema typing, malformed calls, plain replies */
    { const char *tools[] = { "{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"properties\":{\"s\":{\"type\":\"string\"},\"i\":{\"type\":\"integer\"},\"b\":{\"type\":\"boolean\"},\"a\":{\"type\":\"array\"}}}}}" };
      const char *reply = "I'll look.\n<tool_call>\n<function=f>\n<parameter=s>\n123\n</parameter>\n<parameter=i>\n42\n</parameter>\n<parameter=b>\ntrue\n</parameter>\n<parameter=a>\n[1, \"x\"]\n</parameter>\n<parameter=extra>\nplain words\n</parameter>\n</function>\n</tool_call>";
      lmq_parsed_call *c; char *content; char e[200];
      int n = lmq_chat_parse_tool_calls(reply, strlen(reply), tools, 1, &c, &content, e, sizeof e);
      CHECK(n == 1 && !strcmp(c[0].name, "f") && !strcmp(c[0].arguments, "{\"s\": \"123\", \"i\": 42, \"b\": true, \"a\": [1, \"x\"], \"extra\": \"plain words\"}") && !strcmp(content, "I'll look.\n"), "typed read-back: %s | %s", n > 0 ? c[0].arguments : e, content ? content : "");
      lmq_chat_free_calls(c, n, content);
      n = lmq_chat_parse_tool_calls("just text", 9, tools, 1, &c, &content, e, sizeof e); CHECK(n == 0 && !strcmp(content, "just text"), "plain reply"); lmq_chat_free_calls(c, n, content);
      const char *bad[] = { "<tool_call>\n<function=f>\n", "<tool_call>\n<param=x>\n</tool_call>", "<tool_call>\n<function=f>\n<parameter=i>\nnot a number\n</parameter>\n</function>\n</tool_call>", "<tool_call>\n<function=f\n</function>\n</tool_call>", "<tool_call>\n<function=f>\n<parameter=s>\nx\n</function>\n</tool_call>" };
      for (int i = 0; i < 5; i++) { n = lmq_chat_parse_tool_calls(bad[i], strlen(bad[i]), tools, 1, &c, &content, e, sizeof e); CHECK(n < 0 && e[0], "malformed call %d accepted", i); }
      const char *two = "<tool_call>\n<function=a>\n</function>\n</tool_call><tool_call>\n<function=b>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";
      n = lmq_chat_parse_tool_calls(two, strlen(two), NULL, 0, &c, &content, e, sizeof e); CHECK(n == 2 && !strcmp(c[0].name, "a") && !strcmp(c[0].arguments, "{}") && !strcmp(c[1].arguments, "{\"x\": 1}"), "two calls without schema"); lmq_chat_free_calls(c, n, content); }
    printf("chat cases: %d (token ids compared with the reference: %d, rejected like the template: %d, injection checks: %d, tool cases: %d, calls read back: %d)\n", cases, token_checked, errors_checked, injection_checked, tool_cases, parse_checked);
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
