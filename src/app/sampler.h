#ifndef LMQ_SAMPLER_H
#define LMQ_SAMPLER_H

#include <stdint.h>

/* Temperature, top-k and top-p sampling over a logit vector. */
typedef struct { float temp; int top_k; float top_p; } lmq_sampler;

/* Mixes a seed into the generator state (call before generating for a repeatable run). */
void lmq_rng_seed(uint64_t seed);
void lmq_rng_randomize(void);

/* Picks a token. temp <= 0 is greedy. top_k above 4096 is not allowed (scratch and idx hold 4096 entries). */
uint32_t lmq_sample(const lmq_sampler *s, const float *logits, uint32_t vocab, float *scratch, uint32_t *idx);

#endif
