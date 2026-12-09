#ifndef LMQ_NGRAM_H
#define LMQ_NGRAM_H

#include <stdbool.h>
#include <stdint.h>

enum { LMQ_NGRAM_HEADS = 16 };

typedef struct {
    uint32_t previous;
    uint32_t older;
} lmq_ngram_history;

typedef struct {
    uint32_t vocab_size;
    uint32_t eos;
    uint64_t multipliers[3];
    uint32_t head_sizes[LMQ_NGRAM_HEADS];
} lmq_ngram_config;

/* Start a sequence with both history entries set to config->eos.
 * Copy the history before speculative tokens and restore it on rejection.
 */
bool lmq_ngram_step(const lmq_ngram_config *config, lmq_ngram_history *history,
                    uint32_t token, uint64_t rows[LMQ_NGRAM_HEADS]);

#endif
