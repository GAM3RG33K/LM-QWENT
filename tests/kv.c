#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "kv.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>

static void exercise(lmq_kv_backend backend, const char *dir, lmq_budget *budget)
{
    lmq_kv kv;
    const unsigned char a[4] = {1, 2, 3, 4};
    const unsigned char b[4] = {5, 6, 7, 8};
    const unsigned char c[4] = {9, 10, 11, 12};
    unsigned char out[4];
    assert(lmq_kv_init(&kv, backend, sizeof(a), 3, dir, budget));
    assert(lmq_kv_append(&kv, a));
    assert(lmq_kv_append(&kv, b));
    assert(lmq_kv_read(&kv, 0, out) && memcmp(out, a, 4) == 0);
    assert(lmq_kv_read(&kv, 1, out) && memcmp(out, b, 4) == 0);
    assert(!lmq_kv_read(&kv, 2, out));
    assert(!lmq_kv_rollback(&kv, 3));
    assert(lmq_kv_rollback(&kv, 1));
    assert(!lmq_kv_read(&kv, 1, out));
    assert(lmq_kv_append(&kv, c));
    assert(lmq_kv_read(&kv, 1, out) && memcmp(out, c, 4) == 0);
    assert(lmq_kv_append(&kv, b));
    assert(!lmq_kv_append(&kv, a));
    lmq_kv_destroy(&kv);
}

static void exercise_pages(lmq_kv_backend backend, const char *dir, lmq_budget *budget)
{
    const size_t size = 16U * 1024U + 1U;
    unsigned char *input = malloc(size);
    unsigned char *output = malloc(size);
    lmq_kv kv;
    lmq_budget page_budget;
    lmq_budget *active_budget = budget;
    assert(input != NULL && output != NULL);
    if (backend == LMQ_KV_RAM) {
        assert(lmq_budget_init(&page_budget, LMQ_ENGINE_BYTE_CAP - 3U * size));
        active_budget = &page_budget;
    }
    assert(lmq_kv_init(&kv, backend, size, 3, dir, active_budget));
    for (size_t i = 0; i < size; i++) input[i] = (unsigned char)(i * 37U);
    assert(lmq_kv_append(&kv, input));
    memset(input, 0x5a, size);
    assert(lmq_kv_append(&kv, input));
    memset(input, 0xa5, size);
    assert(lmq_kv_append(&kv, input));
    assert(lmq_kv_read(&kv, 2, output) && memcmp(input, output, size) == 0);
    assert(lmq_kv_rollback(&kv, 1));
    assert(lmq_kv_read(&kv, 0, output));
    for (size_t i = 0; i < size; i++) assert(output[i] == (unsigned char)(i * 37U));
    memset(input, 0x3c, size);
    assert(lmq_kv_append(&kv, input));
    assert(lmq_kv_read(&kv, 1, output) && memcmp(input, output, size) == 0);
    if (backend == LMQ_KV_SSD) {
        assert(ftruncate(kv.fd, (off_t)(size + size / 2U)) == 0);
        assert(!lmq_kv_read(&kv, 1, output));
    }
    lmq_kv_destroy(&kv);
    free(output);
    free(input);
}

int main(void)
{
    char dir[] = "/tmp/lmq-kv-test-XXXXXX";
    lmq_budget budget;
    lmq_kv kv;
    assert(mkdtemp(dir) != NULL);
    assert(lmq_budget_init(&budget, LMQ_ENGINE_BYTE_CAP - 12));
    assert(lmq_kv_init(&kv, LMQ_KV_RAM, 4, 3, dir, &budget));
    assert(budget.reserved_bytes == 12);
    lmq_kv_destroy(&kv);
    assert(budget.reserved_bytes == 0);
    exercise(LMQ_KV_RAM, dir, &budget);
    exercise(LMQ_KV_SSD, dir, &budget);
    exercise_pages(LMQ_KV_RAM, dir, &budget);
    exercise_pages(LMQ_KV_SSD, dir, &budget);
    assert(!lmq_kv_init(&kv, LMQ_KV_RAM, 4, 3, dir, NULL));
    assert(!lmq_kv_init(&kv, LMQ_KV_SSD, 0, 3, dir, &budget));
    assert(!lmq_kv_init(&kv, (lmq_kv_backend)9, 4, 3, dir, &budget));
    assert(!lmq_kv_init(&kv, LMQ_KV_SSD, 4, 3, "/no/such/directory", &budget));
    assert(rmdir(dir) == 0);
    puts("kv tests passed");
    return 0;
}
