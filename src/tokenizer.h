#ifndef LMQ_TOKENIZER_H
#define LMQ_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

typedef struct lmq_tokenizer lmq_tokenizer;

enum { LMQ_TOK_NORMAL = 1, LMQ_TOK_UNKNOWN = 2, LMQ_TOK_CONTROL = 3, LMQ_TOK_USER = 4, LMQ_TOK_UNUSED = 5, LMQ_TOK_BYTE = 6 };

/* Builds the byte-level BPE tokenizer (tokenizer.ggml.model "gpt2", pre "qwen4")
 * from GGUF metadata. Refuses other tokenizer kinds, duplicate token text,
 * token_type/token count mismatch, malformed merges, normal tokens holding
 * characters outside the byte alphabet, and BOS/EOS auto-insertion flags. */
lmq_tokenizer *lmq_tokenizer_load(const lmq_gguf *g, int fd, char *msg, size_t msg_size);
void lmq_tokenizer_free(lmq_tokenizer *t);

uint32_t lmq_tokenizer_vocab_size(const lmq_tokenizer *t);
/* Heap bytes held by the tokenizer, for the engine memory ledger. */
size_t lmq_tokenizer_bytes(const lmq_tokenizer *t);

enum { LMQ_TOK_ERR_UTF8 = -1, LMQ_TOK_ERR_NOMEM = -2, LMQ_TOK_ERR_SMALL = -3, LMQ_TOK_ERR_ID = -4 };

/* Encodes UTF-8 text. With parse_special, control, unknown and user-defined
 * tokens written literally in the text become their ids; without it only
 * user-defined tokens do (as in the reference). Returns the token count or a
 * negative LMQ_TOK_ERR_*: invalid UTF-8 is refused, never altered or guessed.
 * LMQ_TOK_ERR_SMALL means cap was too small (size with _count first). */
int64_t lmq_tokenizer_encode(const lmq_tokenizer *t, const char *text, size_t len, bool parse_special,
                             int32_t *out, size_t cap);
/* Encodes text with NO special-token recognition at all: literal "<|im_end|>" or
 * "<tool_call>" in the text become ordinary pieces. Use this for message content so
 * user text can never inject a control or user-defined token. Same returns as encode. */
int64_t lmq_tokenizer_encode_plain(const lmq_tokenizer *t, const char *text, size_t len, int32_t *out, size_t cap);
/* Id of the token whose text is exactly this string, or -1. */
int32_t lmq_tokenizer_find(const lmq_tokenizer *t, const char *text, size_t len);

/* Number of tokens encode would produce, or a negative error. */
int64_t lmq_tokenizer_encode_count(const lmq_tokenizer *t, const char *text, size_t len, bool parse_special);

/* Raw bytes of one token. Control and unknown tokens give their literal text
 * only when special is set, otherwise nothing. Returns the byte count,
 * LMQ_TOK_ERR_ID for an invalid id, or LMQ_TOK_ERR_SMALL when cap is too small. */
int64_t lmq_tokenizer_piece(const lmq_tokenizer *t, int32_t id, bool special, char *buf, size_t cap);
int lmq_tokenizer_type(const lmq_tokenizer *t, int32_t id);

#endif
