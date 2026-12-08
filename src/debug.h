#ifndef LMQ_DEBUG_H
#define LMQ_DEBUG_H

#include <stddef.h>
#include <stdint.h>

/* Optional tracing of intermediate tensors. Off unless a sink is installed, so the
 * cost in normal runs is one pointer test per call site. Names follow the llama.cpp
 * reference graph where an equivalent tensor exists, so a comparison can pair them. */
typedef void (*lmq_debug_fn)(void *ctx, const char *name, uint32_t layer, const float *x, size_t n);
void lmq_debug_set(lmq_debug_fn fn, void *ctx);
void lmq_debug_set_layer(uint32_t layer);          /* the model sets this before each layer */
void lmq_debug_emit(const char *name, const float *x, size_t n);
int lmq_debug_enabled(void);

#define LMQ_DBG(name, x, n) do { if (lmq_debug_enabled()) lmq_debug_emit((name), (x), (n)); } while (0)

#endif
