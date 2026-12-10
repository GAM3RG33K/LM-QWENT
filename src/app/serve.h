#ifndef LMQ_SERVE_H
#define LMQ_SERVE_H

#include <stdbool.h>

#include "model.h"
#include "sampler.h"

/* lmq serve: an OpenAI-compatible HTTP server on top of one loaded model.
 *   GET  /health
 *   GET  /v1/models
 *   POST /v1/chat/completions   (messages, tools, tool_choice, stream, max_tokens, temperature, top_p, top_k, seed, stop,
 *                                reasoning_effort, chat_template_kwargs.enable_thinking)
 * One request runs at a time. The session is kept between requests: a request whose prompt extends what the session
 * already holds only processes the new tokens; otherwise the server restores the newest checkpoint or the system-prompt
 * snapshot that matches and processes the rest. */
typedef struct {
    const char *host;          /* bind address; default 127.0.0.1 */
    int port;                  /* default 8080 */
    const char *api_key;       /* when set, requests must send "Authorization: Bearer KEY"; required for a non-loopback host */
    lmq_sampler sampler;       /* defaults; a request may override temperature, top_p and top_k */
    int max_tokens;            /* reply limit when the request names none */
    int think;                 /* 1 thinking on (default), 0 off */
    const char *effort;        /* xhigh, high or low (default low); a request's reasoning_effort overrides */
    bool snapshots;            /* restore and save the system-prompt snapshot */
    bool checkpoints;          /* keep a rolling checkpoint of the session at the end of each long prompt */
    const char *snap_dir;      /* NULL: ~/.cache/lmq */
    const char *model_dir;     /* the model folder (names the warm-up record); may be NULL */
} lmq_serve_config;

/* Runs until SIGINT or SIGTERM. Returns a process exit code. */
int lmq_serve(lmq_model *m, const lmq_serve_config *cfg);

#endif
