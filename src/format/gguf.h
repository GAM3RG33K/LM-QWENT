#ifndef LMQ_GGUF_H
#define LMQ_GGUF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define LMQ_GGUF_MAX_DIMS 4
#define LMQ_GGUF_NAME_MAX 128

typedef struct {
    char name[LMQ_GGUF_NAME_MAX];
    uint32_t type;            /* ggml_type id */
    uint32_t n_dims;
    uint64_t dims[LMQ_GGUF_MAX_DIMS];
    uint64_t offset;          /* relative to data_offset */
    uint64_t abs_offset;      /* absolute file offset */
    uint64_t nbytes;          /* 0 when type is unsupported */
} lmq_gguf_tensor;

/* One metadata entry. Scalars are decoded in place. Strings and arrays are kept
 * as file offsets so large tokenizer tables are never copied at open time. */
typedef struct {
    char key[LMQ_GGUF_NAME_MAX];
    uint32_t type;        /* GGUF value type id (0..12) */
    uint32_t elem_type;   /* arrays only */
    uint64_t count;       /* arrays: element count; strings: byte length */
    uint64_t data_offset; /* absolute offset of string bytes or array payload */
    union { uint64_t u; int64_t i; double f; } v;
} lmq_gguf_kv;

typedef struct {
    uint32_t version;
    uint64_t tensor_count;
    uint64_t kv_count;
    uint64_t alignment;
    uint64_t data_offset;
    uint64_t file_size;
    lmq_gguf_tensor *tensors;
    lmq_gguf_kv *kvs;      /* kv_count entries; keys of 128+ bytes are not retained */
    uint64_t kv_stored;
} lmq_gguf;

/* Parses only the header and tensor index from fd. Rejects bad magic,
 * unsupported versions, oversize counts/strings, tensors outside the file and
 * unaligned or overlapping offsets. Returns NULL and sets *err on failure. */
lmq_gguf *lmq_gguf_open_fd(int fd, const char **err);
void lmq_gguf_free(lmq_gguf *g);
const lmq_gguf_tensor *lmq_gguf_find(const lmq_gguf *g, const char *name);

/* Bytes for n elements in one row of the given ggml type; 0 if unsupported.
 * Supported: F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K..Q6_K IQ1_S IQ1_M
 * IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_NL IQ4_XS MXFP4. */
size_t lmq_gguf_row_bytes(uint32_t type, uint64_t n);
uint32_t lmq_gguf_block_elems(uint32_t type);

/* Load-time gate: refuses a file holding any tensor the engine cannot decode
 * (unsupported type or row length not a block multiple). On failure writes a
 * message naming the first offending tensor and its type id into msg. */
bool lmq_gguf_check_codecs(const lmq_gguf *g, char *msg, size_t msg_size);

/* Refuses when any of the n required names is missing. msg names the first. */
bool lmq_gguf_require(const lmq_gguf *g, const char *const *names, size_t n,
                      char *msg, size_t msg_size);

/* Byte range of one expert in a stacked tensor with dims [cols, rows, experts].
 * Fails for non-3D tensors, unsupported codecs or expert >= experts. The range
 * is absolute within the file and lies inside the tensor. */
bool lmq_gguf_expert_slice(const lmq_gguf_tensor *t, uint64_t expert,
                           uint64_t *abs_offset, uint64_t *nbytes);

/* Metadata lookup. Getters accept any integer width and fail on type mismatch,
 * negative values for the unsigned getter, or a missing key. */
const lmq_gguf_kv *lmq_gguf_kv_find(const lmq_gguf *g, const char *key);
bool lmq_gguf_get_u64(const lmq_gguf *g, const char *key, uint64_t *out);
bool lmq_gguf_get_f64(const lmq_gguf *g, const char *key, double *out);
bool lmq_gguf_get_bool(const lmq_gguf *g, const char *key, bool *out);
/* Copies a string value (NUL-terminated, fails if it does not fit). */
bool lmq_gguf_get_string(const lmq_gguf *g, int fd, const char *key, char *buf, size_t size);

/* Reads an integer/bool array into out (widened to int64). Fails if the key is
 * missing, not an integer-like array, or longer than max. */
bool lmq_gguf_get_int_array(const lmq_gguf *g, int fd, const char *key, int64_t *out, size_t max, size_t *n);

#endif
