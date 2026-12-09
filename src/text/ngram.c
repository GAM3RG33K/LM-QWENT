#include "ngram.h"

bool lmq_ngram_step(const lmq_ngram_config *config, lmq_ngram_history *history,
                    uint32_t token, uint64_t rows[LMQ_NGRAM_HEADS])
{
    if (!config || !history || !rows || token >= config->vocab_size ||
        config->eos >= config->vocab_size ||
        history->previous >= config->vocab_size || history->older >= config->vocab_size) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (!config->multipliers[i] ||
            config->multipliers[i] > INT64_MAX / (uint64_t)config->vocab_size) {
            return false;
        }
    }
    for (int i = 0; i < LMQ_NGRAM_HEADS; ++i) {
        if (!config->head_sizes[i]) return false;
    }

    uint32_t older = history->previous == config->eos ? config->eos : history->older;
    uint64_t bigram = (token * config->multipliers[0]) ^
                      (history->previous * config->multipliers[1]);
    uint64_t trigram = bigram ^ (older * config->multipliers[2]);
    uint64_t offset = 0;
    for (int i = 0; i < LMQ_NGRAM_HEADS; ++i) {
        uint64_t mixed = i < LMQ_NGRAM_HEADS / 2 ? bigram : trigram;
        rows[i] = offset + mixed % config->head_sizes[i];
        offset += config->head_sizes[i];
    }
    history->older = history->previous;
    history->previous = token;
    return true;
}
