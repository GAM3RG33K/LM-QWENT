#ifndef LMQ_GPU_H
#define LMQ_GPU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Metal matvec for packed GGML weights (one SIMD group per output row). Results
 * agree with the CPU path to float rounding (the GPU accumulates in float), not
 * bit for bit. Codecs without a GPU kernel report unsupported so callers fall back. */

bool lmq_gpu_available(void);                 /* a Metal device exists and the kernels compiled */
bool lmq_gpu_supports(uint32_t gguf_type);

/* Registers a page-aligned region (mmap or posix_memalign memory) so weights inside
 * it are read in place; split into buffers below the device limit. Returns false if
 * unaligned or the device refuses. Unregistered pointers are copied per call. */
bool lmq_gpu_register_region(const void *base, size_t length);

/* y = W x. Fails for unsupported codecs, shapes the kernel cannot take, or device errors. */
bool lmq_gpu_matvec(uint32_t type, uint64_t rows, uint64_t cols, const uint8_t *data, const float *x, float *y);

/* Bytes of GPU-visible memory the layer holds itself (scratch and tables), for the ledger. */
size_t lmq_gpu_scratch_bytes(void);

#endif
