#ifndef LMQ_TOOLS_H
#define LMQ_TOOLS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "json.h"

/* A set of callable tools: bounded built-ins, a SearXNG search tool, and tools served by
 * MCP servers. Every call is validated against the tool's JSON schema (object, required
 * properties present, types match, no unknown properties) before it runs, results are
 * truncated to max_result_bytes, and any failure becomes an error string for the model
 * rather than a crash. A shell (run_command) is only added when allow_shell is set; MCP
 * servers are processes the user configured. */
typedef struct lmq_toolset lmq_toolset;

/* Runs one tool. Returns 0 and a malloc'd text result, or non-zero with a message in err. */
typedef int (*lmq_tool_fn)(void *ctx, const lmq_json *args, char **result, char *err, size_t err_size);

typedef struct {
    const char *const *allowed_roots; size_t n_roots;   /* read_file and list_dir only see these directories */
    const char *searxng_url;                            /* base URL of a SearXNG instance, or NULL to omit web_search */
    bool allow_private_network;                         /* fetch_url may reach loopback and private addresses */
    size_t max_result_bytes;                            /* 0 selects 16 KiB */
    int timeout_seconds;                                /* network and MCP calls; 0 selects 20 */
    bool allow_shell;                                   /* add run_command (a shell in the first root) */
} lmq_tools_config;

lmq_toolset *lmq_toolset_new(const lmq_tools_config *cfg);
void lmq_toolset_free(lmq_toolset *t);

/* Adds the offline built-ins: calculator, current_time, read_file, list_dir (the last two only
 * when roots are configured), web_search (when searxng_url is set) and fetch_url. */
bool lmq_toolset_add_builtins(lmq_toolset *t);

/* Registers a tool. schema_json is the parameters object (JSON Schema). Name must be
 * [A-Za-z0-9_-]{1,64} and unused. */
bool lmq_toolset_add(lmq_toolset *t, const char *name, const char *description, const char *schema_json, lmq_tool_fn fn, void *ctx, void (*free_ctx)(void *));

size_t lmq_toolset_count(const lmq_toolset *t);
const char *lmq_toolset_name(const lmq_toolset *t, size_t i);

/* Tool schemas in the form chat templates take: one JSON object text per tool
 * {"type":"function","function":{name,description,parameters}}. Free with lmq_toolset_free_schemas. */
char **lmq_toolset_schemas(const lmq_toolset *t, size_t *n);
void lmq_toolset_free_schemas(char **s, size_t n);

/* Validates and runs a call. arguments_json is the JSON object text from the parsed call.
 * Always returns a malloc'd, NUL-terminated text for the model: the result, or
 * "Error: ..." (and *is_error is set). */
char *lmq_toolset_call(lmq_toolset *t, const char *name, const char *arguments_json, bool *is_error);

/* Validation on its own (used by the call path and by tests). Returns true when args fit schema. */
bool lmq_tools_validate(const lmq_json *schema, const lmq_json *args, char *err, size_t err_size);

/* Reads a JSON config file:
 *   {"allowed_roots": [...], "searxng": "http://...", "allow_private_network": false,
 *    "max_result_bytes": 16384, "timeout_seconds": 20,
 *    "mcp": [ {"name": "x", "command": "prog", "args": [...], "env": {...}} | {"name": "y", "url": "http://...", "headers": {...}} ]}
 * and returns a toolset with the built-ins and every MCP server's tools. A server that fails to
 * start is reported in warnings (malloc'd text, may be NULL when none) and skipped. */
lmq_toolset *lmq_toolset_from_config_file(const char *path, char **warnings, char *err, size_t err_size);

#endif
