#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tools_internal.h"

lmq_toolset *lmq_toolset_from_config_file(const char *path, char **warnings, char *err, size_t en) {
    if (warnings) *warnings = NULL;
    FILE *f = fopen(path, "rb"); if (!f) { snprintf(err, en, "cannot open %s", path); return NULL; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz < 0 || sz > (1 << 20)) { fclose(f); snprintf(err, en, "config file too large"); return NULL; }
    char *buf = malloc((size_t)sz + 1); size_t n = fread(buf, 1, (size_t)sz, f); fclose(f);
    lmq_json *j = lmq_json_parse(buf, n, err, en); free(buf);
    if (!j) return NULL;
    if (lmq_json_get_type(j) != LMQ_JSON_OBJECT) { lmq_json_free(j); snprintf(err, en, "config must be a JSON object"); return NULL; }

    lmq_tools_config cfg; memset(&cfg, 0, sizeof cfg); size_t l;
    const lmq_json *roots = lmq_json_get(j, "allowed_roots"), *sx = lmq_json_get(j, "searxng"), *pv = lmq_json_get(j, "allow_private_network"), *mr = lmq_json_get(j, "max_result_bytes"), *ts = lmq_json_get(j, "timeout_seconds");
    const char *rp[16]; size_t nr = 0;
    for (size_t i = 0; roots && lmq_json_get_type(roots) == LMQ_JSON_ARRAY && i < lmq_json_size(roots) && nr < 16; i++) { const lmq_json *r = lmq_json_at(roots, i); if (lmq_json_get_type(r) == LMQ_JSON_STRING) rp[nr++] = lmq_json_string(r, &l); }
    cfg.allowed_roots = rp; cfg.n_roots = nr;
    if (sx && lmq_json_get_type(sx) == LMQ_JSON_STRING) cfg.searxng_url = lmq_json_string(sx, &l);
    if (pv && lmq_json_get_type(pv) == LMQ_JSON_BOOL) cfg.allow_private_network = lmq_json_bool(pv);
    if (mr && lmq_json_get_type(mr) == LMQ_JSON_NUMBER && lmq_json_number(mr) >= 256) cfg.max_result_bytes = (size_t)lmq_json_number(mr);
    if (ts && lmq_json_get_type(ts) == LMQ_JSON_NUMBER && lmq_json_number(ts) >= 1) cfg.timeout_seconds = (int)lmq_json_number(ts);
    lmq_toolset *t = lmq_toolset_new(&cfg);
    if (!t || !lmq_toolset_add_builtins(t)) { lmq_toolset_free(t); lmq_json_free(j); snprintf(err, en, "cannot set up the built-in tools"); return NULL; }
    const lmq_json *mcp = lmq_json_get(j, "mcp"); size_t wcap = 0, wn = 0; char *w = NULL;
    for (size_t i = 0; mcp && lmq_json_get_type(mcp) == LMQ_JSON_ARRAY && i < lmq_json_size(mcp); i++) {
        char e2[300] = "";
        if (!lmq_tools_add_mcp_server(t, lmq_json_at(mcp, i), e2, sizeof e2) && warnings) {
            size_t k = strlen(e2) + 2; if (wn + k + 1 > wcap) { wcap = (wn + k + 1) * 2; w = realloc(w, wcap); }
            wn += (size_t)snprintf(w + wn, wcap - wn, "%s\n", e2);
        }
    }
    if (warnings) *warnings = w; else free(w);
    lmq_json_free(j); return t;
}
