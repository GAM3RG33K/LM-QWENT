#ifndef LMQ_SAMPLER_H
#define LMQ_SAMPLER_H

#include <stddef.h>
#include <stdint.h>

/* Temperature, top-k and top-p sampling over a logit vector. */
typedef struct { float temp; int top_k; float top_p; } lmq_sampler;

/* Mixes a seed into the generator state (call before generating for a repeatable run). */
void lmq_rng_seed(uint64_t seed);
void lmq_rng_randomize(void);

/* Picks a token. temp <= 0 is greedy. top_k above 4096 is not allowed (scratch and idx hold 4096 entries). */
/* Repetition penalties over the last tokens of hist, applied to logits in place (llama.cpp semantics):
 * repeat > 1 divides a positive logit and multiplies a negative one once per distinct recent token;
 * presence is subtracted once per distinct token, freq once per occurrence. Tokens in keep[] are never touched. */
void lmq_penalize(float *logits, uint32_t vocab, const int32_t *hist, size_t n, float repeat, float presence, float freq, const int32_t *keep, int n_keep);

/* Length of the block when the last tokens of hist are one block of 4 to 1024 tokens repeated at least `times` times in a row, else 0. */
size_t lmq_is_looping(const int32_t *hist, size_t n, int times);

/* One check for a reply that has gone round in circles; hist is everything generated so far. Returns 0 when it has not,
 * 1 when one block repeats exactly (*block tokens, *times in a row: 4 times for 16 tokens or more, 8 for 8 or more, else 24),
 * 2 when the text is mostly made of 12-token runs it already wrote (a loop with small changes in each round).
 * fuzzy = 0 skips the second test, for code and tool-call arguments where markup legitimately repeats. */
int lmq_find_loop(const int32_t *hist, size_t n, int fuzzy, size_t *block, size_t *times);

uint32_t lmq_sample(const lmq_sampler *s, const float *logits, uint32_t vocab, float *scratch, uint32_t *idx);

#endif
