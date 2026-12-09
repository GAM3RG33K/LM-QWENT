/* Tool runtime: schema validation, calculator, time, bounded file access, and over local mock
 * servers the web_search and fetch_url tools. MCP tests live in tests/mcp.c.
 * Usage: test-tools [tests/fixtures/mock_server.py] */
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "tools.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static char *call(lmq_toolset *t, const char *name, const char *args, bool *err) { return lmq_toolset_call(t, name, args, err); }

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    char dir[] = "/tmp/lmq-tools-XXXXXX"; if (!mkdtemp(dir)) return 2;
    char root[300], outside[300], path[400]; snprintf(root, sizeof root, "%s/root", dir); snprintf(outside, sizeof outside, "%s/outside", dir); mkdir(root, 0755); mkdir(outside, 0755);
    snprintf(path, sizeof path, "%s/notes.txt", root); FILE *f = fopen(path, "w"); fputs("hello notes\ncaf\xc3\xa9\n", f); fclose(f);
    snprintf(path, sizeof path, "%s/big.txt", root); f = fopen(path, "w"); for (int i = 0; i < 5000; i++) fputs("0123456789abcdef0123456789abcdef\n", f); fclose(f);
    snprintf(path, sizeof path, "%s/bin.dat", root); f = fopen(path, "wb"); fwrite("ab\0cd", 1, 5, f); fclose(f);
    snprintf(path, sizeof path, "%s/secret.txt", outside); f = fopen(path, "w"); fputs("top secret", f); fclose(f);
    snprintf(path, sizeof path, "%s/sub", root); mkdir(path, 0755);
    char link[400]; snprintf(link, sizeof link, "%s/escape", root); snprintf(path, sizeof path, "%s/secret.txt", outside); symlink(path, link);
    char dlink[400]; snprintf(dlink, sizeof dlink, "%s/dirlink", root); symlink(outside, dlink);

    const char *roots[] = { root };
    lmq_tools_config cfg = { roots, 1, NULL, true, 4096, 5, true };
    lmq_toolset *t = lmq_toolset_new(&cfg); CHECK(lmq_toolset_add_builtins(t), "builtins");
    bool e; char *r;

    /* registry */
    CHECK(lmq_toolset_count(t) == 10, "tool count %zu", lmq_toolset_count(t));   /* calculator, time, read, list, glob, grep, write, edit, shell, fetch */
    CHECK(!lmq_toolset_add(t, "calculator", "dup", "{}", NULL, NULL, NULL), "duplicate or null function accepted");
    CHECK(!lmq_toolset_add(t, "bad name!", "x", "{}", (lmq_tool_fn)1, NULL, NULL), "invalid name accepted");
    { size_t n; char **s = lmq_toolset_schemas(t, &n); CHECK(n == lmq_toolset_count(t) && strstr(s[0], "\"type\": \"function\"") && strstr(s[0], "\"name\": \"calculator\""), "schema form: %s", s[0]); lmq_toolset_free_schemas(s, n); }

    /* validation */
    r = call(t, "calculator", "{}", &e); CHECK(e && strstr(r, "missing required argument 'expression'"), "missing arg: %s", r); free(r);
    r = call(t, "calculator", "{\"expression\": 5}", &e); CHECK(e && strstr(r, "must be of type string"), "type: %s", r); free(r);
    r = call(t, "calculator", "{\"expression\": \"1\", \"extra\": 1}", &e); CHECK(e && strstr(r, "unknown argument 'extra'"), "unknown arg: %s", r); free(r);
    r = call(t, "calculator", "[1]", &e); CHECK(e && strstr(r, "JSON object"), "non-object: %s", r); free(r);
    r = call(t, "calculator", "{bad", &e); CHECK(e && !strncmp(r, "Error:", 6), "bad json: %s", r); free(r);
    r = call(t, "nope", "{}", &e); CHECK(e && strstr(r, "unknown tool"), "unknown tool: %s", r); free(r);
    r = call(t, "current_time", "{\"timezone\": \"mars\"}", &e); CHECK(e && strstr(r, "not one of the allowed values"), "enum: %s", r); free(r);

    /* calculator */
    const struct { const char *expr, *want; } calc[] = { {"1+2*3", "7"}, {"(17*23)+sqrt(144)", "403"}, {"2^10", "1024"}, {"2^3^2", "512"}, {"-3^2", "-9"}, {"10 % 4", "2"}, {"7/2", "3.5"}, {"pi", "3.14159265358979"}, {"max(3, 9) - min(1, 2)", "8"}, {"round(2.5)+floor(1.9)+ceil(1.1)", "6"}, {"1e3 + .5", "1000.5"}, {"((((1))))", "1"}, {"abs(-4) * pow(2,3)", "32"} };
    for (size_t i = 0; i < sizeof calc / sizeof *calc; i++) { char a[200]; snprintf(a, sizeof a, "{\"expression\": \"%s\"}", calc[i].expr); r = call(t, "calculator", a, &e); CHECK(!e && !strcmp(r, calc[i].want), "%s = %s (want %s)", calc[i].expr, r, calc[i].want); free(r); }
    const char *bad_expr[] = { "1/0", "sqrt(-1)", "ln(0)", "1 +", "(1", "2 3", "foo(1)", "x", "1; rm -rf /", "$(ls)", "" };
    for (size_t i = 0; i < sizeof bad_expr / sizeof *bad_expr; i++) { char a[200]; snprintf(a, sizeof a, "{\"expression\": \"%s\"}", bad_expr[i]); r = call(t, "calculator", a, &e); CHECK(e && !strncmp(r, "Error:", 6), "bad expression %s accepted: %s", bad_expr[i], r); free(r); }
    { char deep[300]; memset(deep, '(', 100); deep[100] = '1'; memset(deep + 101, ')', 100); deep[201] = 0; char a[400]; snprintf(a, sizeof a, "{\"expression\": \"%s\"}", deep); r = call(t, "calculator", a, &e); CHECK(e && strstr(r, "nested too deeply"), "deep nesting: %s", r); free(r); }

    /* time */
    r = call(t, "current_time", "{}", &e); CHECK(!e && strlen(r) == 20 && r[10] == 'T' && r[19] == 'Z', "utc time %s", r); free(r);
    r = call(t, "current_time", "{\"timezone\": \"local\"}", &e); CHECK(!e && strlen(r) == 24, "local time %s", r); free(r);

    /* files */
    r = call(t, "read_file", "{\"path\": \"notes.txt\"}", &e); CHECK(!e && !strcmp(r, "     1\thello notes\n     2\tcaf\xc3\xa9\n"), "read relative: %s", r); free(r);
    snprintf(path, sizeof path, "{\"path\": \"%s/notes.txt\"}", root); r = call(t, "read_file", path, &e); CHECK(!e && strstr(r, "hello"), "read absolute"); free(r);
    r = call(t, "read_file", "{\"path\": \"../outside/secret.txt\"}", &e); CHECK(e && strstr(r, "outside the allowed"), "dotdot: %s", r); free(r);
    snprintf(path, sizeof path, "{\"path\": \"%s/secret.txt\"}", outside); r = call(t, "read_file", path, &e); CHECK(e && strstr(r, "outside the allowed"), "absolute outside: %s", r); free(r);
    r = call(t, "read_file", "{\"path\": \"escape\"}", &e); CHECK(e && strstr(r, "outside the allowed"), "symlink file escape: %s", r); free(r);
    r = call(t, "read_file", "{\"path\": \"dirlink/secret.txt\"}", &e); CHECK(e && strstr(r, "outside the allowed"), "symlink dir escape: %s", r); free(r);
    r = call(t, "read_file", "{\"path\": \"/etc/passwd\"}", &e); CHECK(e, "etc/passwd readable"); free(r);
    r = call(t, "read_file", "{\"path\": \"bin.dat\"}", &e); CHECK(e && strstr(r, "binary"), "binary: %s", r); free(r);
    r = call(t, "read_file", "{\"path\": \"sub\"}", &e); CHECK(e && strstr(r, "not a regular file"), "directory read: %s", r); free(r);
    r = call(t, "read_file", "{\"path\": \"missing.txt\"}", &e); CHECK(e && strstr(r, "no such file"), "missing: %s", r); free(r);
    r = call(t, "read_file", "{\"path\": \"big.txt\", \"offset\": 4999, \"limit\": 5}", &e); CHECK(!e && strstr(r, "  4999\t") && strstr(r, "  5000\t") && !strstr(r, "[showing"), "offset read: %.120s", r); free(r);
    r = call(t, "read_file", "{\"path\": \"big.txt\", \"limit\": 3}", &e); CHECK(!e && strstr(r, "[showing lines 1-3 of 5000"), "limit note: %.200s", r); free(r);
    r = call(t, "read_file", "{\"path\": \"big.txt\"}", &e); CHECK(!e && strstr(r, "truncated") != NULL && strlen(r) <= 4096 + 80, "result cap applied: len %zu", strlen(r)); free(r);
    /* write, edit, glob, grep, shell */
    r = call(t, "write_file", "{\"path\": \"new/dir/a.c\", \"content\": \"int x = 1;\\nint y = 1;\\n\"}", &e); CHECK(!e && strstr(r, "created"), "write new: %s", r); free(r);
    r = call(t, "write_file", "{\"path\": \"../outside/evil.txt\", \"content\": \"x\"}", &e); CHECK(e && strstr(r, "outside"), "write outside: %s", r); free(r);
    r = call(t, "write_file", "{\"path\": \"dirlink/evil.txt\", \"content\": \"x\"}", &e); CHECK(e && strstr(r, "outside"), "write through symlink: %s", r); free(r);
    r = call(t, "edit_file", "{\"path\": \"new/dir/a.c\", \"old_string\": \" = 1;\", \"new_string\": \" = 2;\"}", &e); CHECK(e && strstr(r, "occurs 2 times"), "edit ambiguous: %s", r); free(r);
    r = call(t, "edit_file", "{\"path\": \"new/dir/a.c\", \"old_string\": \"int y = 1;\", \"new_string\": \"int y = 3;\"}", &e); CHECK(!e && strstr(r, "replaced 1 occurrence"), "edit unique: %s", r); free(r);
    r = call(t, "edit_file", "{\"path\": \"new/dir/a.c\", \"old_string\": \"nope\", \"new_string\": \"x\"}", &e); CHECK(e && strstr(r, "not found"), "edit missing: %s", r); free(r);
    r = call(t, "edit_file", "{\"path\": \"new/dir/a.c\", \"old_string\": \" = \", \"new_string\": \"=\", \"replace_all\": true}", &e); CHECK(!e && strstr(r, "replaced 2 occurrences"), "edit all: %s", r); free(r);
    r = call(t, "read_file", "{\"path\": \"new/dir/a.c\"}", &e); CHECK(!e && strstr(r, "int x=1;") && strstr(r, "int y=3;"), "edited content: %s", r); free(r);
    r = call(t, "glob", "{\"pattern\": \"*.c\"}", &e); CHECK(!e && strstr(r, "new/dir/a.c"), "glob: %s", r); free(r);
    r = call(t, "glob", "{\"pattern\": \"**/*.txt\"}", &e); CHECK(!e && strstr(r, "notes.txt") && strstr(r, "big.txt") && !strstr(r, "secret"), "glob path: %s", r); free(r);
    r = call(t, "grep", "{\"pattern\": \"y=3\"}", &e); CHECK(!e && strstr(r, "new/dir/a.c:2:") && strstr(r, "int y=3;"), "grep: %s", r); free(r);
    r = call(t, "grep", "{\"pattern\": \"HELLO\", \"ignore_case\": true, \"include\": \"*.txt\"}", &e); CHECK(!e && strstr(r, "notes.txt:1:"), "grep icase: %s", r); free(r);
    r = call(t, "grep", "{\"pattern\": \"top secret\"}", &e); CHECK(!e && !strcmp(r, "No matches."), "grep stays inside: %s", r); free(r);
    r = call(t, "grep", "{\"pattern\": \"(\"}", &e); CHECK(e && strstr(r, "regular expression"), "grep bad regex: %s", r); free(r);
    r = call(t, "run_command", "{\"command\": \"pwd; echo out; echo err 1>&2; exit 3\"}", &e); CHECK(!e && strstr(r, "exit code 3") && strstr(r, "/root") && strstr(r, "out") && strstr(r, "err"), "shell: %s", r); free(r);
    r = call(t, "run_command", "{\"command\": \"sleep 5\", \"timeout_seconds\": 1}", &e); CHECK(!e && strstr(r, "stopped after 1 s"), "shell timeout: %s", r); free(r);
    r = call(t, "list_dir", "{}", &e); CHECK(!e && strstr(r, "notes.txt\n") && strstr(r, "sub/\n") && strstr(r, "big.txt"), "list: %s", r); free(r);
    r = call(t, "list_dir", "{\"path\": \"..\"}", &e); CHECK(e && strstr(r, "outside the allowed"), "list parent: %s", r); free(r);
    r = call(t, "list_dir", "{\"path\": \"sub\"}", &e); CHECK(!e && !strcmp(r, "(empty)"), "empty dir: %s", r); free(r);

    /* network tools against the local mock server */
    if (argc > 1) {
        char cmd[400]; snprintf(cmd, sizeof cmd, "echo $$; exec python3 %s", argv[1]); FILE *srv = popen(cmd, "r"); char line[100]; int port = 0, spid = 0;
        if (!srv || !fgets(line, sizeof line, srv) || sscanf(line, "%d", &spid) != 1 || !fgets(line, sizeof line, srv) || sscanf(line, "PORT %d", &port) != 1) { printf("mock server failed to start\n"); return 2; }
        char su[100]; snprintf(su, sizeof su, "http://127.0.0.1:%d", port);
        lmq_tools_config nc = { roots, 1, su, true, 8192, 3, false };
        lmq_toolset *n = lmq_toolset_new(&nc); lmq_toolset_add_builtins(n);
        char a[300];
        r = call(n, "web_search", "{\"query\": \"mixture of experts\", \"max_results\": 3}", &e); CHECK(!e && strstr(r, "1. Result 1 for mixture of experts") && strstr(r, "3. Result 3") && !strstr(r, "4. Result 4") && strstr(r, "http://example.test/1") && strstr(r, "..."), "search: %s", r); free(r);
        r = call(n, "web_search", "{\"query\": \"nothing\"}", &e); CHECK(!e && !strcmp(r, "No results."), "empty search: %s", r); free(r);
        r = call(n, "web_search", "{\"query\": \"caf\\u00e9 & more\"}", &e); CHECK(!e && strstr(r, "caf\xc3\xa9 & more"), "encoded query: %.80s", r); free(r);
        snprintf(a, sizeof a, "{\"url\": \"%s/page\"}", su); r = call(n, "fetch_url", a, &e); CHECK(!e && strstr(r, "Heading") && strstr(r, "Hello & welcome") && strstr(r, "one") && !strstr(r, "var x") && !strstr(r, "<p>"), "html to text: %s", r); free(r);
        snprintf(a, sizeof a, "{\"url\": \"%s/text\"}", su); r = call(n, "fetch_url", a, &e); CHECK(!e && !strcmp(r, "plain text body"), "plain: %s", r); free(r);
        snprintf(a, sizeof a, "{\"url\": \"%s/redirect-ok\"}", su); r = call(n, "fetch_url", a, &e); CHECK(!e && !strcmp(r, "plain text body"), "followed redirect: %s", r); free(r);
        snprintf(a, sizeof a, "{\"url\": \"%s/missing\"}", su); r = call(n, "fetch_url", a, &e); CHECK(e && strstr(r, "HTTP 404"), "404: %s", r); free(r);
        snprintf(a, sizeof a, "{\"url\": \"%s/binary\"}", su); r = call(n, "fetch_url", a, &e); CHECK(e && strstr(r, "not text"), "binary: %s", r); free(r);
        snprintf(a, sizeof a, "{\"url\": \"%s/big\"}", su); r = call(n, "fetch_url", a, &e); CHECK(!e && strstr(r, "truncated") && strlen(r) <= 8192 + 80, "big page capped, len %zu", strlen(r)); free(r);
        snprintf(a, sizeof a, "{\"url\": \"%s/slow\"}", su); r = call(n, "fetch_url", a, &e); CHECK(e && strstr(r, "timed out"), "timeout: %s", r); free(r);
        snprintf(a, sizeof a, "{\"url\": \"%s/redirect-private\"}", su); r = call(n, "fetch_url", a, &e); CHECK(e, "redirect to a private address followed: %s", r); free(r);
        r = call(n, "fetch_url", "{\"url\": \"file:///etc/passwd\"}", &e); CHECK(e && strstr(r, "only http"), "file url: %s", r); free(r);
        r = call(n, "fetch_url", "{\"url\": \"ftp://example.com/x\"}", &e); CHECK(e && strstr(r, "only http"), "ftp url: %s", r); free(r);
        lmq_tools_config strict = { roots, 1, su, false, 8192, 3, false };
        lmq_toolset *s = lmq_toolset_new(&strict); lmq_toolset_add_builtins(s);
        snprintf(a, sizeof a, "{\"url\": \"%s/text\"}", su); r = call(s, "fetch_url", a, &e); CHECK(e && strstr(r, "private"), "loopback allowed by default: %s", r); free(r);
        r = call(s, "fetch_url", "{\"url\": \"http://169.254.169.254/latest/meta-data\"}", &e); CHECK(e && strstr(r, "private"), "metadata address allowed: %s", r); free(r);
        r = call(s, "fetch_url", "{\"url\": \"http://[::1]:1/\"}", &e); CHECK(e && strstr(r, "private"), "ipv6 loopback allowed: %s", r); free(r);
        r = call(s, "web_search", "{\"query\": \"x\"}", &e); CHECK(!e && strstr(r, "1. Result 1"), "search uses the configured instance even when it is local: %s", r); free(r);
        lmq_toolset_free(s); lmq_toolset_free(n);
        kill(spid, SIGTERM); pclose(srv);
    }
    lmq_toolset_free(t);
    snprintf(path, sizeof path, "rm -rf %s", dir); if (system(path)) {}
    printf("tools: registry, validation, calculator, time, bounded files%s checked\n%s\n", argc > 1 ? ", web_search and fetch_url over a local server" : "", fails ? "FAILED" : "passed");
    return fails != 0;
}
