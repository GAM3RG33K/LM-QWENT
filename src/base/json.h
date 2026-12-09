#ifndef LMQ_JSON_H
#define LMQ_JSON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Small JSON tree. Strict parser (RFC 8259, UTF-8, no NaN/Infinity, nesting limit 64) and
 * two writers: lmq_json_dump reproduces Python's json.dumps(ensure_ascii=False) byte for
 * byte (separators ", " and ": ", shortest float repr, insertion order, a duplicate key
 * keeps its first position with the last value), lmq_json_dump_compact uses "," and ":". */
typedef struct lmq_json lmq_json;
typedef enum { LMQ_JSON_NULL, LMQ_JSON_BOOL, LMQ_JSON_NUMBER, LMQ_JSON_STRING, LMQ_JSON_ARRAY, LMQ_JSON_OBJECT } lmq_json_type;

lmq_json *lmq_json_parse(const char *s, size_t n, char *err, size_t err_size);   /* NULL on error, message in err */
void lmq_json_free(lmq_json *j);

lmq_json_type lmq_json_get_type(const lmq_json *j);
bool lmq_json_bool(const lmq_json *j);
double lmq_json_number(const lmq_json *j);
bool lmq_json_is_integer(const lmq_json *j);               /* number written without fraction or exponent */
const char *lmq_json_string(const lmq_json *j, size_t *len); /* NUL-terminated; len excludes the NUL */
size_t lmq_json_size(const lmq_json *j);                    /* array length or object member count */
const lmq_json *lmq_json_at(const lmq_json *arr, size_t i);
const lmq_json *lmq_json_get(const lmq_json *obj, const char *key);
const char *lmq_json_key_at(const lmq_json *obj, size_t i);
const lmq_json *lmq_json_value_at(const lmq_json *obj, size_t i);

lmq_json *lmq_json_new_null(void);
lmq_json *lmq_json_new_bool(bool v);
lmq_json *lmq_json_new_int(int64_t v);
lmq_json *lmq_json_new_string(const char *s, size_t n);
lmq_json *lmq_json_new_array(void);
lmq_json *lmq_json_new_object(void);
bool lmq_json_array_push(lmq_json *arr, lmq_json *item);                 /* takes ownership on success */
bool lmq_json_object_set(lmq_json *obj, const char *key, lmq_json *val); /* takes ownership on success */

char *lmq_json_dump(const lmq_json *j, size_t *len);          /* malloc'd, NUL-terminated; free() it */
char *lmq_json_dump_compact(const lmq_json *j, size_t *len);

#endif
