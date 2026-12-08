#ifndef LMQ_TOOLS_INTERNAL_H
#define LMQ_TOOLS_INTERNAL_H

#include "tools.h"

/* configuration the built-ins read back from their toolset */
const lmq_tools_config *lmq_toolset_config(const lmq_toolset *t);
size_t lmq_toolset_max_result(const lmq_toolset *t);

/* implemented in tools_net.m: web_search and fetch_url */
bool lmq_tools_add_net(lmq_toolset *t);

/* implemented in mcp.c: adds every tool of one MCP server; transport and credentials come from its config object */
bool lmq_tools_add_mcp_server(lmq_toolset *t, const lmq_json *server_cfg, char *err, size_t err_size);

/* run fn(ctx) when the toolset is freed (closing MCP connections) */
void lmq_toolset_on_free(lmq_toolset *t, void (*fn)(void *), void *ctx);

#endif
