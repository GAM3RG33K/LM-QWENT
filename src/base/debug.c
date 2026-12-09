#include "debug.h"

static lmq_debug_fn g_fn; static void *g_ctx; static uint32_t g_layer;
void lmq_debug_set(lmq_debug_fn fn, void *ctx) { g_fn = fn; g_ctx = ctx; }
void lmq_debug_set_layer(uint32_t layer) { g_layer = layer; }
int lmq_debug_enabled(void) { return g_fn != 0; }
void lmq_debug_emit(const char *name, const float *x, size_t n) { if (g_fn) g_fn(g_ctx, name, g_layer, x, n); }
