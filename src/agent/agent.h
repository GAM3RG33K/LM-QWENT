#ifndef LMQ_AGENT_H
#define LMQ_AGENT_H

#include <stdbool.h>
#include <stddef.h>

#include "chat.h"
#include "tools.h"

/* A growing conversation (owned strings) and the logic that turns a model reply into the next
 * messages: it separates reasoning from the answer, reads tool calls, asks the approval callback,
 * runs each call, and adds the assistant message with its calls and one tool message per result. */
typedef struct lmq_conv lmq_conv;

lmq_conv *lmq_conv_new(void);
void lmq_conv_free(lmq_conv *c);
bool lmq_conv_add(lmq_conv *c, const char *role, const char *content);          /* system, user */
bool lmq_conv_add_images(lmq_conv *c, const char *role, const char *content, size_t n_images, const char *const *labels); /* labels: NULL or n_images strings (copied) */ /* user: images precede the text */
/* Appends a copy of a whole message: role, content, reasoning, tool calls and tool_call_id (images are not copied). */
bool lmq_conv_add_msg(lmq_conv *c, const lmq_chat_msg *m);
const lmq_chat_msg *lmq_conv_messages(const lmq_conv *c, size_t *n);             /* valid until the next add */

/* Called before each tool runs; return false to refuse (the model is told the user declined). */
typedef bool (*lmq_approve_fn)(void *ctx, const char *tool, const char *arguments_json);
/* Called after each tool ran, for display. */
typedef void (*lmq_tool_event_fn)(void *ctx, const char *tool, const char *arguments_json, const char *result, bool is_error);

typedef struct {
    lmq_toolset *tools;
    lmq_approve_fn approve; void *approve_ctx;          /* NULL approves everything */
    lmq_tool_event_fn on_tool; void *event_ctx;
    char **schemas; size_t n_schemas;                    /* the tool schemas the model was shown (needed to type arguments) */
    int max_calls_per_reply;                             /* 0 selects 8; extra calls are refused with an error message */
} lmq_agent;

/* Adds the model's reply to the conversation. `reply` is the generated text up to but excluding
 * <|im_end|>. Returns the number of tool calls executed (the caller should generate again), 0 for
 * a final answer, or -1 when the reply held a malformed tool call (message in err; the reply is
 * kept as the assistant's answer so the conversation stays valid). */
int lmq_agent_add_reply(lmq_conv *c, const lmq_agent *a, const char *reply, char *err, size_t err_size);

/* The visible answer of the last assistant message (content without reasoning); NULL when none. */
const char *lmq_conv_last_answer(const lmq_conv *c);

#endif
