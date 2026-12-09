#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include "kv.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <unistd.h>

static bool transfer(int fd, void *buf, size_t len, off_t offset, bool write_op)
{
    size_t done = 0;
    while (done < len) {
        ssize_t n = write_op ? pwrite(fd, (const char *)buf + done, len - done,
                                      offset + (off_t)done)
                             : pread(fd, (char *)buf + done, len - done,
                                     offset + (off_t)done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += (size_t)n;
    }
    return true;
}

static bool byte_offset(const lmq_kv *kv, uint64_t index, off_t *offset)
{
    uint64_t size = (uint64_t)kv->block_size;
    if (size == 0 || index > (uint64_t)INT64_MAX / size) return false;
    *offset = (off_t)(index * size);
    return true;
}

bool lmq_kv_init(lmq_kv *kv, lmq_kv_backend backend, size_t block_size,
                 uint64_t max_blocks, const char *directory_path,
                 lmq_budget *budget)
{
    uint64_t total;
    if (kv == NULL) return false;
    memset(kv, 0, sizeof(*kv));
    kv->fd = -1;
    if (block_size == 0 || max_blocks == 0 ||
        (backend != LMQ_KV_RAM && backend != LMQ_KV_SSD) ||
        max_blocks > UINT64_MAX / (uint64_t)block_size) return false;
    total = max_blocks * (uint64_t)block_size;
    if (total > (uint64_t)INT64_MAX) return false;
    if (backend == LMQ_KV_RAM && total > (uint64_t)SIZE_MAX) return false;
    kv->backend = backend;
    kv->block_size = block_size;
    kv->max_blocks = max_blocks;
    kv->budget = budget;
    if (backend == LMQ_KV_RAM) {
        if (budget == NULL || !lmq_budget_reserve(budget, total)) return false;
        kv->reserved_bytes = total;
        kv->ram = malloc((size_t)total);
        if (kv->ram == NULL) {
            (void)lmq_budget_release(budget, total);
            memset(kv, 0, sizeof(*kv));
            kv->fd = -1;
            return false;
        }
    } else {
        char *template_path;
        size_t n;
        int fd;
        if (directory_path == NULL || directory_path[0] == '\0') return false;
        n = strlen(directory_path);
        if (n > SIZE_MAX - sizeof("/.lmq-kv-XXXXXX")) return false;
        template_path = malloc(n + sizeof("/.lmq-kv-XXXXXX"));
        if (template_path == NULL) return false;
        memcpy(template_path, directory_path, n);
        if (n != 0 && directory_path[n - 1] == '/') {
            memcpy(template_path + n, ".lmq-kv-XXXXXX", sizeof(".lmq-kv-XXXXXX"));
        } else {
            memcpy(template_path + n, "/.lmq-kv-XXXXXX", sizeof("/.lmq-kv-XXXXXX"));
        }
        fd = mkstemp(template_path);
        if (fd < 0) { free(template_path); return false; }
        if (unlink(template_path) != 0) { close(fd); unlink(template_path); free(template_path); return false; }
        free(template_path);
        if (fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) { close(fd); return false; }
#ifdef F_NOCACHE
        if (fcntl(fd, F_NOCACHE, 1) != 0) { close(fd); return false; }
#endif
        kv->fd = fd;
    }
    return true;
}

void lmq_kv_destroy(lmq_kv *kv)
{
    if (kv == NULL) return;
    free(kv->ram);
    if (kv->fd >= 0) close(kv->fd);
    if (kv->reserved_bytes != 0 && kv->budget != NULL)
        (void)lmq_budget_release(kv->budget, kv->reserved_bytes);
    memset(kv, 0, sizeof(*kv));
    kv->fd = -1;
}

bool lmq_kv_append(lmq_kv *kv, const void *block)
{
    off_t offset;
    if (kv == NULL || block == NULL || kv->count >= kv->max_blocks ||
        !byte_offset(kv, kv->count, &offset)) return false;
    if (kv->backend == LMQ_KV_RAM && kv->ram != NULL)
        memcpy(kv->ram + (size_t)offset, block, kv->block_size);
    else if (kv->backend == LMQ_KV_SSD) {
        if (kv->fd < 0 || !transfer(kv->fd, (void *)block, kv->block_size, offset, true)) return false;
    } else return false;
    kv->count++;
    return true;
}

bool lmq_kv_read(const lmq_kv *kv, uint64_t index, void *block_out)
{
    off_t offset;
    if (kv == NULL || block_out == NULL || index >= kv->count ||
        !byte_offset(kv, index, &offset)) return false;
    if (kv->backend == LMQ_KV_RAM) {
        memcpy(block_out, kv->ram + (size_t)offset, kv->block_size);
        return true;
    }
    return kv->backend == LMQ_KV_SSD && kv->fd >= 0 &&
           transfer(kv->fd, block_out, kv->block_size, offset, false);
}

bool lmq_kv_rollback(lmq_kv *kv, uint64_t earlier_block_count)
{
    if (kv == NULL || earlier_block_count > kv->count) return false;
    if (kv->backend == LMQ_KV_SSD) {
        off_t end;
        if (kv->fd < 0 || !byte_offset(kv, earlier_block_count, &end) ||
            ftruncate(kv->fd, end) != 0) return false;
    } else if (kv->backend != LMQ_KV_RAM) return false;
    kv->count = earlier_block_count;
    return true;
}
