#ifndef LMQ_TOOLSTREAM_H
#define LMQ_TOOLSTREAM_H

#include <stdbool.h>
#include <stddef.h>

/* Incremental reader of the model's tool-call text
 *   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>
 * that reports each call as it is written instead of after the whole reply: the call's name as soon as it is known,
 * then the arguments as fragments of one JSON object, then the end of the call. A string parameter streams its value
 * character by character (JSON-escaped); a parameter of any other type is held until its closing tag, then written as
 * parsed JSON, so the fragments always join into the same object lmq_chat_parse_tool_calls returns. */
typedef struct {
    void (*call_start)(void *ctx, int index, const char *name);
    void (*arguments)(void *ctx, int index, const char *fragment, size_t n);   /* JSON text; the first fragment starts the object, the last closes it */
    void (*call_end)(void *ctx, int index);
} lmq_ts_events;

typedef struct lmq_toolstream lmq_toolstream;

/* tools: the tool schemas (JSON text) used for parameter types, as for lmq_chat_parse_tool_calls; may be NULL. */
lmq_toolstream *lmq_ts_new(const char *const *tools, size_t n_tools, const lmq_ts_events *ev, void *ctx);
/* buf[0..len) is the whole text from the first <tool_call> on; call again with the longer text as it grows. final: the
 * text is complete (an unfinished call is closed). */
void lmq_ts_feed(lmq_toolstream *ts, const char *buf, size_t len, bool final);
int lmq_ts_calls(const lmq_toolstream *ts);          /* calls started so far */
void lmq_ts_free(lmq_toolstream *ts);

#endif
