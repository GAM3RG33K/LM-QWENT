#define _DARWIN_C_SOURCE 1
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
#include <fcntl.h>
#endif

#define MEMORY_LIMIT (512ULL * 1024ULL * 1024ULL)

typedef struct {
    uint64_t id;
    uint64_t age;
    int valid;
    unsigned char *data;
} Slot;

static int parse_u64(const char *s, uint64_t *out) {
    uint64_t n = 0;
    if (!s || !*s) return -1;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p < '0' || *p > '9') return -1;
        unsigned d = (unsigned)(*p - '0');
        if (n > (UINT64_MAX - d) / 10) return -1;
        n = n * 10 + d;
    }
    *out = n;
    return 0;
}

static int read_block(int fd, unsigned char *buf, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, buf + done, len - done, (off_t)(off + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

/* Read one decimal ID without allocating in proportion to trace line length. */
static int next_id(FILE *trace, uint64_t *id, int *eof) {
    char digits[20];
    size_t n = 0;
    int c;
    *eof = 0;
    while ((c = fgetc(trace)) != EOF && c != '\n') {
        if (c < '0' || c > '9' || n == sizeof(digits)) return -1;
        digits[n++] = (char)c;
    }
    if (c == EOF && ferror(trace)) return -1;
    if (c == EOF && n == 0) { *eof = 1; return 0; }
    if (n == 0) return -1;
    char number[21];
    memcpy(number, digits, n);
    number[n] = '\0';
    return parse_u64(number, id);
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s PACK TRACE BLOCK_BYTES CACHE_SLOTS\n", argv[0]);
        return 2;
    }
    uint64_t block_u64, slots_u64;
    if (parse_u64(argv[3], &block_u64) || parse_u64(argv[4], &slots_u64) ||
        block_u64 == 0 || slots_u64 == 0 || block_u64 > SIZE_MAX || slots_u64 > SIZE_MAX) {
        fprintf(stderr, "invalid block size or cache slot count\n"); return 2;
    }
    size_t block_size = (size_t)block_u64, nslots = (size_t)slots_u64;
    if (nslots > (MEMORY_LIMIT / sizeof(Slot)) ||
        block_size > (MEMORY_LIMIT - nslots * sizeof(Slot)) / nslots) {
        fprintf(stderr, "cache exceeds 512 MiB benchmark memory limit\n"); return 2;
    }
    int pack_fd = open(argv[1], O_RDONLY);
    if (pack_fd < 0) { perror("open pack"); return 1; }
#ifdef F_NOCACHE
    if (fcntl(pack_fd, F_NOCACHE, 1) < 0) { perror("F_NOCACHE"); close(pack_fd); return 1; }
#endif
    int trace_fd = open(argv[2], O_RDONLY);
    if (trace_fd < 0) { perror("open trace"); close(pack_fd); return 1; }
    struct stat st;
    if (fstat(pack_fd, &st) < 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        fprintf(stderr, "pack must be a regular file\n"); close(trace_fd); close(pack_fd); return 1;
    }
    if (st.st_size == 0 || (uint64_t)st.st_size % block_u64 != 0) {
        fprintf(stderr, "pack must contain complete, nonempty blocks\n"); close(trace_fd); close(pack_fd); return 1;
    }
    Slot *cache = calloc(nslots, sizeof(*cache));
    unsigned char *storage = malloc(nslots * block_size);
    if (!cache || !storage) { fprintf(stderr, "cache allocation failed\n"); free(cache); free(storage); close(trace_fd); close(pack_fd); return 1; }
    for (size_t i = 0; i < nslots; ++i) cache[i].data = storage + i * block_size;

    uint64_t hits = 0, misses = 0, bytes_read = 0, age = 0;
    struct timespec start, end;
    if (clock_gettime(CLOCK_MONOTONIC, &start) < 0) { perror("clock_gettime"); return 1; }
    FILE *trace = fdopen(trace_fd, "r");
    if (!trace) { perror("fdopen"); return 1; }
    int failed = 0;
    uint64_t trace_lines = 0;
    for (;;) {
        uint64_t id;
        int eof;
        if (next_id(trace, &id, &eof) < 0) {
            fprintf(stderr, "invalid or oversized trace line\n"); failed = 1; break;
        }
        if (eof) break;
        ++trace_lines;
        if (id > UINT64_MAX / block_u64) {
            fprintf(stderr, "invalid block ID in trace\n"); failed = 1; break;
        }
        uint64_t offset = id * block_u64;
        if (offset > (uint64_t)st.st_size || block_u64 > (uint64_t)st.st_size - offset) {
            fprintf(stderr, "trace block is outside pack or truncated\n"); failed = 1; break;
        }
        size_t found = nslots;
        for (size_t i = 0; i < nslots; ++i) if (cache[i].valid && cache[i].id == id) { found = i; break; }
        if (found != nslots) { ++hits; cache[found].age = ++age; continue; }
        size_t victim = 0;
        for (size_t i = 0; i < nslots; ++i) {
            if (!cache[i].valid) { victim = i; break; }
            if (cache[i].age < cache[victim].age) victim = i;
        }
        if (read_block(pack_fd, cache[victim].data, block_size, offset) < 0) {
            fprintf(stderr, "short or failed pack read\n"); failed = 1; break;
        }
        cache[victim].id = id; cache[victim].age = ++age; cache[victim].valid = 1;
        ++misses; bytes_read += block_u64;
    }
    if (trace_lines == 0) { fprintf(stderr, "trace is empty\n"); failed = 1; }
    if (clock_gettime(CLOCK_MONOTONIC, &end) < 0) { perror("clock_gettime"); failed = 1; }
    if (!failed) {
        double elapsed = (double)(end.tv_sec - start.tv_sec) + (double)(end.tv_nsec - start.tv_nsec) / 1e9;
        printf("{\"elapsed_seconds\":%.9f,\"hits\":%" PRIu64 ",\"misses\":%" PRIu64 ",\"read_bytes\":%" PRIu64 "}\n", elapsed, hits, misses, bytes_read);
    }
    fclose(trace); close(pack_fd); free(storage); free(cache);
    return failed ? 1 : 0;
}
