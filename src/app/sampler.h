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

/* True when the last tokens of hist are one block of 4 to 256 tokens repeated at least `times` times in a row. */
int lmq_is_looping(const int32_t *hist, size_t n, int times);

uint32_t lmq_sample(const lmq_sampler *s, const float *logits, uint32_t vocab, float *scratch, uint32_t *idx);

#endif
