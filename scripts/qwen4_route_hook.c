#include "ggml-backend.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool capture(struct ggml_tensor *tensor, bool ask, void *context) {
    FILE *trace = context;
    const char prefix[] = "ffn_moe_topk-";
    const char *name = ggml_get_name(tensor);
    if (strncmp(name, prefix, sizeof(prefix) - 1) != 0) return false;
    const char *layer = name + sizeof(prefix) - 1;
    if (!*layer || layer[strspn(layer, "0123456789")]) return false;
    if (ask) return true;
    if (tensor->type != GGML_TYPE_I32 || tensor->ne[0] != 8 ||
        tensor->ne[1] < 0 || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        fprintf(stderr, "route layout %s type=%d %lld %lld %lld %lld\n",
                name, tensor->type, tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);
        abort();
    }
    /* Keep the layer marker when the last layer has no output rows. */
    if (tensor->ne[1] == 0) fprintf(trace, "%s\n", layer);
    for (int64_t token = 0; token < tensor->ne[1]; token++) {
        fprintf(trace, "%s", layer);
        uint32_t seen[8];
        for (int expert = 0; expert < 8; expert++) {
            uint32_t id;
            ggml_backend_tensor_get(tensor, &id, token * tensor->nb[1] + expert * tensor->nb[0], sizeof(id));
            if (id >= 256) {
                fprintf(stderr, "route range %s token=%lld slot=%d id=%u\n", name, token, expert, id);
                abort();
            }
            for (int prev = 0; prev < expert; prev++) {
                if (seen[prev] == id) {
                    fprintf(stderr, "route duplicate %s token=%lld slot=%d id=%u\n", name, token, expert, id);
                    abort();
                }
            }
            seen[expert] = id;
            fprintf(trace, " %u", id);
        }
        fputc('\n', trace);
    }
    if (fflush(trace)) abort();
    return true;
}

static void observe(ggml_backend_sched_t scheduler, ggml_backend_sched_eval_callback callback, void *context) {
    static FILE *trace;
    const char *path = getenv("LMQ_CAPTURE_PATH");
    if (path) {
        if (callback) abort();
        if (!trace && !(trace = fopen(path, "wx"))) abort();
        callback = capture;
        context = trace;
    }
    ggml_backend_sched_set_eval_callback(scheduler, callback, context);
}

__attribute__((used, section("__DATA,__interpose")))
static const struct {
    void (*replacement)(ggml_backend_sched_t, ggml_backend_sched_eval_callback, void *);
    void (*original)(ggml_backend_sched_t, ggml_backend_sched_eval_callback, void *);
} hook = {observe, ggml_backend_sched_set_eval_callback};
