/* Chat template renderer against fixtures rendered by the checkpoint's own Jinja
 * template (scripts/gen_chat_fixtures.py), then token ids against the llama.cpp
 * reference tokenizer on that text. Usage: test-chat shard1.gguf fixtures.txt */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat.h"
#include "gguf.h"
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

typedef struct { char name[64]; lmq_chat_opts o; char *reasoning_effort; lmq_chat_msg m[16]; char *mem[48]; size_t nm, nmem; char *expect; size_t expect_n; bool error; } kase;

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
    kase k; memset(&k, 0, sizeof k); bool open = false; int cases = 0, token_checked = 0, errors_checked = 0, injection_checked = 0;
    while (open || (len = getline(&line, &cap, f)) >= 0) {
        if (!open) {
            if (len > 0 && line[len - 1] == '\n') line[--len] = 0;
            if (!strncmp(line, "CASE ", 5)) { memset(&k, 0, sizeof k); strncpy(k.name, line + 5, sizeof k.name - 1); k.o = lmq_chat_default_opts(); open = true; }
            continue;
        }
        len = getline(&line, &cap, f);
        if (len > 0 && line[len - 1] == '\n') line[--len] = 0;
        if (len >= 0 && !strncmp(line, "OPT ", 4)) {
            char *eq = strchr(line + 4, '='); *eq = 0; const char *key = line + 4, *val = eq + 1;
            if (!strcmp(key, "add_generation_prompt")) k.o.add_generation_prompt = !strcmp(val, "true");
            else if (!strcmp(key, "preserve_thinking")) k.o.preserve_thinking = !strcmp(val, "true");
            else if (!strcmp(key, "enable_thinking")) k.o.enable_thinking = !strcmp(val, "true");
            else if (!strcmp(key, "reasoning_effort")) { k.reasoning_effort = strdup(val + 1); k.reasoning_effort[strlen(k.reasoning_effort) - 1] = 0; k.o.reasoning_effort = k.reasoning_effort; }
        } else if (len >= 0 && !strncmp(line, "MSG ", 4)) {
            char *t1 = strchr(line + 4, '\t'), *t2 = strchr(t1 + 1, '\t'); *t1 = 0; *t2 = 0;
            lmq_chat_msg *m = &k.m[k.nm++];
            k.mem[k.nmem++] = strdup(line + 4); m->role = k.mem[k.nmem - 1];
            k.mem[k.nmem++] = unesc(t1 + 1, strlen(t1 + 1), NULL); m->content = k.mem[k.nmem - 1];
            if (strcmp(t2 + 1, "<none>")) { k.mem[k.nmem++] = unesc(t2 + 1, strlen(t2 + 1), NULL); m->reasoning = k.mem[k.nmem - 1]; }
        } else if (len >= 0 && !strncmp(line, "EXPECT ", 7)) {
            k.expect = unesc(line + 7, strlen(line + 7), &k.expect_n);
        } else if (len >= 0 && !strcmp(line, "ERROR")) {
            k.error = true;
        } else { /* blank line: case complete */
            cases++;
            char out[8192];
            int64_t n = lmq_chat_render_text(k.m, k.nm, &k.o, out, sizeof out);
            if (k.error) {
                CHECK(n < 0, "%s: template rejects this case but the renderer produced text", k.name);
                int32_t ids[256]; CHECK(lmq_chat_render(tok, k.m, k.nm, &k.o, ids, 256) < 0, "%s: renderer accepted a rejected case (ids)", k.name);
                errors_checked++;
            } else {
                CHECK(n == (int64_t)k.expect_n && memcmp(out, k.expect, k.expect_n) == 0, "%s: text differs\n   want: %s\n   got:  %s", k.name, k.expect, n >= 0 ? out : "(error)");
                int32_t ids[2048], ref[2048];
                int64_t r = lmq_chat_render(tok, k.m, k.nm, &k.o, ids, 2048);
                if (!strcmp(k.name, "special_in_content")) {
                    /* literal special strings in message text must not become control ids: the control ids equal those of the same chat with the strings removed */
                    lmq_chat_msg alt[16]; memcpy(alt, k.m, sizeof alt); alt[0].content = "x  y  z";
                    int32_t ids2[2048]; int64_t r2 = lmq_chat_render(tok, alt, k.nm, &k.o, ids2, 2048);
                    int c1 = 0, c2 = 0;
                    for (int64_t i = 0; i < r; i++) if (lmq_tokenizer_type(tok, ids[i]) == LMQ_TOK_CONTROL) c1++;
                    for (int64_t i = 0; i < r2; i++) if (lmq_tokenizer_type(tok, ids2[i]) == LMQ_TOK_CONTROL) c2++;
                    CHECK(r > 0 && c1 == c2, "%s: %d control ids vs %d for the sanitized chat: message text injected a control token", k.name, c1, c2);
                    injection_checked++;
                } else {
                    int rr = llama_tokenize(vocab, k.expect, (int32_t)k.expect_n, ref, 2048, false, true);
                    CHECK(r == rr && r > 0 && memcmp(ids, ref, (size_t)rr * 4) == 0, "%s: ids differ from the reference tokenization of the rendered text (ours %lld, ref %d)", k.name, (long long)r, rr);
                    token_checked++;
                }
            }
            for (size_t i = 0; i < k.nmem; i++) free(k.mem[i]);
            free(k.expect); free(k.reasoning_effort);
            open = false;
        }
        if (len < 0) break;
    }
    /* small output buffer is reported */
    { lmq_chat_msg um = { "user", "hello", NULL }; lmq_chat_opts o = lmq_chat_default_opts(); int32_t tiny[2];
      CHECK(lmq_chat_render(tok, &um, 1, &o, tiny, 2) == LMQ_TOK_ERR_SMALL, "small buffer not reported");
      lmq_chat_msg tm = { "tool", "x", NULL }; int32_t ids[64];
      CHECK(lmq_chat_render(tok, &tm, 1, &o, ids, 64) == LMQ_CHAT_ERR_UNSUPPORTED, "tool role not reported as unsupported"); }
    printf("chat cases: %d (token ids compared with the reference: %d, rejected like the template: %d, injection checks: %d)\n", cases, token_checked, errors_checked, injection_checked);
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
