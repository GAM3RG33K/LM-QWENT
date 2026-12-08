#ifndef LMQ_KV_H
#define LMQ_KV_H

#include "budget.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum { LMQ_KV_RAM = 0, LMQ_KV_SSD = 1 } lmq_kv_backend;

typedef struct {
    lmq_kv_backend backend;
    size_t block_size;
    uint64_t max_blocks;
    uint64_t count;
    unsigned char *ram;
    int fd;
    lmq_budget *budget;
    uint64_t reserved_bytes;
} lmq_kv;

/* SSD temporary file is created in directory_path and unlinked immediately. */
bool lmq_kv_init(lmq_kv *kv, lmq_kv_backend backend, size_t block_size,
                 uint64_t max_blocks, const char *directory_path,
                 lmq_budget *budget);
void lmq_kv_destroy(lmq_kv *kv);
bool lmq_kv_append(lmq_kv *kv, const void *block);
bool lmq_kv_read(const lmq_kv *kv, uint64_t index, void *block_out);
bool lmq_kv_rollback(lmq_kv *kv, uint64_t earlier_block_count);

#endif
