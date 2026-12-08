#ifndef LMQ_CHAT_H
#define LMQ_CHAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tokenizer.h"

typedef struct {
    const char *role;      /* system, developer, user, assistant */
    const char *content;   /* NULL is empty */
    const char *reasoning; /* assistant only; NULL when the message has no reasoning field */
} lmq_chat_msg;

typedef struct {
    int enable_thinking;           /* -1 unset, 0 false, 1 true */
    const char *reasoning_effort;  /* NULL unset, else xhigh, high, low or off */
    bool preserve_thinking;        /* template default true */
    bool add_generation_prompt;
} lmq_chat_opts;

enum { LMQ_CHAT_ERR_ROLE = -10, LMQ_CHAT_ERR_THINKING = -11, LMQ_CHAT_ERR_UNSUPPORTED = -12, LMQ_CHAT_ERR_VOCAB = -13 };
/* tokenizer errors (LMQ_TOK_ERR_*) are passed through unchanged */

lmq_chat_opts lmq_chat_default_opts(void);

/* Renders the Qwen4 chat template to token ids. Template-owned markers
 * (<|im_start|>, <|im_end|>, <think>, </think>) become their token ids and message
 * text is encoded with NO special-token recognition, so a message containing
 * "<|im_end|>" stays ordinary text and cannot end its own turn. Roles other than
 * system, developer, user and assistant (tools, tool calls, media parts) are
 * refused as LMQ_CHAT_ERR_UNSUPPORTED rather than guessed. Returns the id count,
 * a negative error, or LMQ_TOK_ERR_SMALL when cap is too small. */
int64_t lmq_chat_render(const lmq_tokenizer *tok, const lmq_chat_msg *msgs, size_t n, const lmq_chat_opts *opts, int32_t *out, size_t cap);

/* Same text as the template would produce, for tests and debugging. Returns the
 * byte length (excluding NUL) or a negative error; truncates safely to cap. */
int64_t lmq_chat_render_text(const lmq_chat_msg *msgs, size_t n, const lmq_chat_opts *opts, char *out, size_t cap);

#endif
