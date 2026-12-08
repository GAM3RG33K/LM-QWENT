/* MCP client against local mock servers: stdio and Streamable HTTP (JSON and event-stream
 * replies), errors, timeouts with stale replies, bad servers, and the config-file loader.
 * Usage: test-mcp tests/fixtures/mock_server.py tests/fixtures/mock_mcp_stdio.py */
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "tools.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static char *call(lmq_toolset *t, const char *n, const char *a, bool *e) { return lmq_toolset_call(t, n, a, e); }
static bool has(lmq_toolset *t, const char *name) { for (size_t i = 0; i < lmq_toolset_count(t); i++) if (!strcmp(lmq_toolset_name(t, i), name)) return true; return false; }

static lmq_toolset *with_config(const char *json, char **warn) {
    char path[] = "/tmp/lmq-mcp-cfg-XXXXXX"; int fd = mkstemp(path); if (fd < 0) return NULL; if (write(fd, json, strlen(json)) < 0) {} close(fd);
    char err[200]; lmq_toolset *t = lmq_toolset_from_config_file(path, warn, err, sizeof err); unlink(path);
    if (!t) printf("config error: %s\n", err);
    return t;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc != 3) { fprintf(stderr, "usage: %s mock_server.py mock_mcp_stdio.py\n", argv[0]); return 2; }
    char cmd[400]; snprintf(cmd, sizeof cmd, "echo $$; exec python3 %s", argv[1]); FILE *srv = popen(cmd, "r"); char line[100]; int port = 0, spid = 0;
    if (!srv || !fgets(line, sizeof line, srv) || sscanf(line, "%d", &spid) != 1 || !fgets(line, sizeof line, srv) || sscanf(line, "PORT %d", &port) != 1) { printf("mock server failed to start\n"); return 2; }
    char cfg[2000], *warn = NULL; bool e; char *r;

    /* stdio server */
    snprintf(cfg, sizeof cfg, "{\"timeout_seconds\": 1, \"mcp\": [{\"name\": \"mock stdio\", \"command\": \"python3\", \"args\": [\"%s\"]}]}", argv[2]);
    lmq_toolset *t = with_config(cfg, &warn);
    CHECK(t && !warn && has(t, "mcp_mock_stdio_echo") && has(t, "mcp_mock_stdio_slow") && has(t, "mcp_mock_stdio_fail") && has(t, "calculator"), "stdio tools registered (warnings: %s)", warn ? warn : "none");
    r = call(t, "mcp_mock_stdio_echo", "{\"text\": \"hi there\"}", &e); CHECK(!e && !strcmp(r, "hi there"), "stdio echo: %s", r); free(r);
    r = call(t, "mcp_mock_stdio_echo", "{}", &e); CHECK(e && strstr(r, "missing required argument 'text'"), "schema validation before the server: %s", r); free(r);
    r = call(t, "mcp_mock_stdio_fail", "{}", &e); CHECK(e && !strcmp(r, "Error: it failed"), "isError result: %s", r); free(r);
    r = call(t, "mcp_mock_stdio_slow", "{\"seconds\": 1.3}", &e); CHECK(e && strstr(r, "timed out"), "timeout: %s", r); free(r);
    r = call(t, "mcp_mock_stdio_echo", "{\"text\": \"after timeout\"}", &e); CHECK(!e && !strcmp(r, "after timeout"), "stale reply skipped after a timeout: %s", r); free(r);
    { size_t n; char **s = lmq_toolset_schemas(t, &n); int found = 0; for (size_t i = 0; i < n; i++) if (strstr(s[i], "mcp_mock_stdio_echo") && strstr(s[i], "MCP server mock stdio") && strstr(s[i], "\"required\": [\"text\"]")) found = 1; CHECK(found, "schema exposed to the model"); lmq_toolset_free_schemas(s, n); }
    lmq_toolset_free(t);

    /* HTTP: JSON replies and event streams */
    for (int sse = 0; sse < 2; sse++) {
        snprintf(cfg, sizeof cfg, "{\"mcp\": [{\"name\": \"web\", \"url\": \"http://127.0.0.1:%d/%s\", \"headers\": {\"X-Test\": \"1\"}}]}", port, sse ? "mcp-sse" : "mcp");
        t = with_config(cfg, &warn);
        CHECK(t && !warn && has(t, "mcp_web_echo") && has(t, "mcp_web_add"), "http tools registered (sse=%d, warnings: %s)", sse, warn ? warn : "none");
        if (!t) continue;
        r = call(t, "mcp_web_echo", "{\"text\": \"héllo\"}", &e); CHECK(!e && !strcmp(r, "héllo"), "http echo (sse=%d): %s", sse, r); free(r);
        r = call(t, "mcp_web_add", "{\"a\": 2, \"b\": 3.5}", &e); CHECK(!e && !strcmp(r, "5.5\n[non-text content omitted]"), "http add with an image part (sse=%d): %s", sse, r); free(r);
        r = call(t, "mcp_web_add", "{\"a\": \"2\", \"b\": 3}", &e); CHECK(e && strstr(r, "must be of type number"), "validation: %s", r); free(r);
        lmq_toolset_free(t);
    }

    /* bad servers do not break the toolset */
    snprintf(cfg, sizeof cfg, "{\"timeout_seconds\": 2, \"mcp\": [{\"name\": \"nocmd\", \"command\": \"/no/such/program\"}, {\"name\": \"deadurl\", \"url\": \"http://127.0.0.1:1/mcp\"}, {\"name\": \"neither\"}, {\"name\": \"exits\", \"command\": \"true\"}, {\"name\": \"good\", \"url\": \"http://127.0.0.1:%d/mcp\"}]}", port);
    t = with_config(cfg, &warn);
    CHECK(t && warn && strstr(warn, "nocmd") == NULL ? true : (t && warn != NULL), "warnings reported");
    CHECK(t && warn && strstr(warn, "cannot start") && strstr(warn, "deadurl") && strstr(warn, "needs a command or a url") && strstr(warn, "exits"), "each bad server named in the warnings: %s", warn ? warn : "(none)");
    CHECK(t && has(t, "mcp_good_echo") && has(t, "calculator") && !has(t, "mcp_deadurl_echo"), "good server and built-ins survive");
    free(warn); lmq_toolset_free(t);

    /* config errors */
    { char err[200]; lmq_toolset *x = lmq_toolset_from_config_file("/no/such/file.json", NULL, err, sizeof err); CHECK(!x && strstr(err, "cannot open"), "missing config: %s", err);
      char path[] = "/tmp/lmq-badcfg-XXXXXX"; int fd = mkstemp(path); if (write(fd, "[1]", 3) < 0) {} close(fd); x = lmq_toolset_from_config_file(path, NULL, err, sizeof err); CHECK(!x && strstr(err, "JSON object"), "non-object config: %s", err); unlink(path); }
    kill(spid, SIGTERM); pclose(srv);
    printf("mcp: stdio and HTTP (JSON and event-stream) servers, errors, timeouts, bad servers and the config loader checked\n%s\n", fails ? "FAILED" : "passed");
    return fails != 0;
}
