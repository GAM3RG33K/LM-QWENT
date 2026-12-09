#ifndef LMQ_MTL_H
#define LMQ_MTL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Metal runtime: kernels compiled from llama.cpp's mul_mv sources (plus engine kernels) at first use,
 * GPU-visible memory allocated as shared buffers (the CPU pointer and the GPU buffer are the same memory),
 * and command buffers that record many dispatches before one commit. */

uint64_t lmq_mtl_recommended_bytes(void);            /* Metal's recommended maximum working set of the device (0 without a device) */
bool lmq_mtl_available(void);                        /* device present and library compiled */
bool lmq_mtl_supports_mv(uint32_t gguf_type);

/* Page-aligned zeroed shared memory. Pointers handed to the encode functions must lie inside such an
 * allocation. Returns NULL on failure. */
void *lmq_mtl_alloc(size_t bytes);
void lmq_mtl_free(void *p);
size_t lmq_mtl_allocated_bytes(void);

typedef struct lmq_mtl_cmd lmq_mtl_cmd;
lmq_mtl_cmd *lmq_mtl_begin(void);

/* y[r] = dot(row r of w, x) for rows x cols weights of the given codec (llama.cpp kernel, float activations). */
bool lmq_mtl_enc_mv(lmq_mtl_cmd *c, uint32_t type, const void *w, uint64_t rows, uint64_t cols, const float *x, float *y);

/* Y[t*rows + r] = dot(row r of w, X[t*cols ..]) for n input vectors (llama.cpp's matrix-matrix kernel: tiles are staged in half
 * precision unless exact32 is set, which keeps float32 tiles and runs slower). */
bool lmq_mtl_enc_mm(lmq_mtl_cmd *c, uint32_t type, const void *w, uint64_t rows, uint64_t cols, const float *X, uint32_t n, float *Y, bool exact32);
bool lmq_mtl_supports_mm(uint32_t gguf_type);
/* Force float32 tiles for every matrix-matrix product (default on: closer to the CPU path, slightly slower). */
void lmq_mtl_set_mm_exact(bool on);

/* Expert-indexed: for each of n_ids slots, y[i*rows ..] = W[ids[i]] x_i, where expert (slot) k starts at
 * slab + k*slot_bytes. x_stride is the float distance between inputs of consecutive ids (0: one shared input). */
bool lmq_mtl_enc_mv_id(lmq_mtl_cmd *c, uint32_t type, const void *slab, uint64_t slot_bytes, uint64_t rows, uint64_t cols,
                       const int32_t *ids, uint32_t n_ids, const float *x, uint64_t x_stride, float *y);

/* Launches an engine kernel by name. params (psize bytes) is bound at index 0, buffers at 1..nbuf (each pointer must
 * lie inside lmq_mtl_alloc memory and span at least `bytes`). Grid is in threadgroups, tx*ty*tz threads each. */
typedef struct { const void *ptr; size_t bytes; } lmq_mtl_arg;
bool lmq_mtl_enc(lmq_mtl_cmd *c, const char *kernel, const void *params, size_t psize, const lmq_mtl_arg *bufs, int nbuf,
                 uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz);

/* Commits and optionally waits; the command is released. Returns false when the device reported an error. */
bool lmq_mtl_commit(lmq_mtl_cmd *c, bool wait);
/* GPU busy time (GPUEndTime - GPUStartTime) summed per tag of committed commands; tags 0..7. */
void lmq_mtl_set_tag(lmq_mtl_cmd *c, int tag);
double lmq_mtl_gpu_seconds(int tag);
/* Blocks until every committed command has finished. */
void lmq_mtl_sync(void);

#endif
