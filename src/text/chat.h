#ifndef LMQ_CHAT_H
#define LMQ_CHAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tokenizer.h"

typedef struct {
    const char *id;         /* NULL when the call has no id */
    const char *name;
    const char *arguments;  /* JSON object text; NULL or "" for a call without arguments */
} lmq_chat_tool_call;

typedef struct {
    const char *role;       /* system, developer, user, assistant, tool */
    const char *content;    /* NULL is empty; text only (media comes through n_images) */
    const char *reasoning;  /* assistant only; NULL when the message has no reasoning field */
    const lmq_chat_tool_call *tool_calls; /* assistant only */
    size_t n_tool_calls;
    const char *tool_call_id;             /* tool only; links a result to the call it answers */
    size_t n_images;                      /* system/user: images placed before the text, each rendered as <|vision_start|><|image_pad|><|vision_end|> (one pad id; the caller expands it to the image's tokens) */
    const char *const *image_labels;      /* optional (NULL or n_images entries, entries may be NULL): plain text before each image's markers, e.g. a video group timestamp */
} lmq_chat_msg;

/* A message with just a role and text. */
#define LMQ_MSG(role_, content_) ((lmq_chat_msg){ (role_), (content_), NULL, NULL, 0, NULL, 0, NULL })

typedef struct {
    int enable_thinking;           /* -1 unset, 0 false, 1 true */
    const char *reasoning_effort;  /* NULL unset, else xhigh, high, low or off */
    bool preserve_thinking;        /* template default true */
    bool add_generation_prompt;
    const char *const *tools;      /* tool schemas, each one JSON object text (the form passed to a Python chat template); NULL for none */
    size_t n_tools;
} lmq_chat_opts;

enum { LMQ_CHAT_ERR_ROLE = -10, LMQ_CHAT_ERR_THINKING = -11, LMQ_CHAT_ERR_UNSUPPORTED = -12, LMQ_CHAT_ERR_VOCAB = -13, LMQ_CHAT_ERR_TOOLS = -14 };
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

/* ---- reading tool calls out of a model reply ---- */
typedef struct { char *name; char *arguments; /* JSON object text, Python formatting */ } lmq_parsed_call;

/* JSON schema type of parameter `key` of tool `fname` ("string", "integer", ...; "?" when the schema does not say; NULL for an unknown tool). The result is valid until the next call. */
const char *lmq_chat_schema_type(const char *const *tools, size_t nt, const char *fname, const char *key);

/* Splits an assistant reply into the text before the first <tool_call> and the calls it
 * contains, in the model's format:
 *   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>
 * A value becomes JSON by the tool's schema when the tool is known (string parameters stay
 * strings, integer/number/boolean/array/object values are parsed); without a schema a value
 * that parses as JSON is taken as JSON and anything else as a string. Returns the number of
 * calls (0 for a plain reply) or a negative value with a message in err for a malformed call
 * (unclosed block, missing name or parameter close, value that does not fit its declared
 * type). *calls and *content are malloc'd; release with lmq_chat_free_calls. */
int lmq_chat_parse_tool_calls(const char *text, size_t len, const char *const *tools_json, size_t n_tools,
                              lmq_parsed_call **calls, char **content, char *err, size_t err_size);
void lmq_chat_free_calls(lmq_parsed_call *calls, int n, char *content);

#endif
