#ifndef LMQ_MODELFILE_H
#define LMQ_MODELFILE_H

#include <stdbool.h>
#include <stddef.h>

/* The lmq-modelfile: one small text file that remembers where the model is and how `lmq chat` and `lmq serve` should
 * behave, so the next run needs no arguments. Lines are `key value`; `#` starts a comment. Unknown keys are ignored.
 *
 * Lookup order: --modelfile PATH, ./lmq-modelfile, ~/.config/lmq/lmq-modelfile. Command-line flags override the file. */
typedef struct {
    char model_dir[1024];     /* folder with the GGUF shards (directly, or in UD-IQ1_S/ or UD-IQ4_XS/) */
    unsigned context;         /* context window in tokens; 0 = 131072 */
    int kv_bits;              /* 8 or 16 */
    double ram_gb;            /* engine memory budget in GB; 0 = default (about 46% of RAM) */
    int think;                /* 1 on, 0 off */
    char effort[16];          /* xhigh, high, low, off or default */
    float temp;
    int top_k;
    float top_p;
    int max_tokens;           /* reply limit */
    int tools;                /* chat: built-in tools on or off */
    char permissions[16];     /* ask, dangerous or yolo */
    char mmproj[512];         /* vision projector file; empty = off */
    char system[2048];        /* empty = the default prompt, "none" = no system prompt, otherwise one line of text */
    char host[64];            /* serve */
    int port;                 /* serve */
    char cache_route[32];     /* off, on or SKIP,MARGIN (--cache-route) */
    unsigned prefill_block;   /* 1024 or 2048 tokens (--prefill-block) */
} lmq_modelfile;

void lmq_modelfile_defaults(lmq_modelfile *m);

/* Finds the modelfile to use. With explicit set, that path (exists tells whether it is there yet). Otherwise ./lmq-modelfile,
 * then ~/.config/lmq/lmq-modelfile; when neither exists, out is the global path where a new file belongs. */
void lmq_modelfile_find(const char *explicit_path, char *out, size_t cap, bool *exists);

bool lmq_modelfile_load(const char *path, lmq_modelfile *m, char *err, size_t err_size);
bool lmq_modelfile_save(const char *path, const lmq_modelfile *m, char *err, size_t err_size);

/* True when dir (or dir/UD-IQ1_S or dir/UD-IQ4_XS) holds at least one model .gguf file. */
bool lmq_modelfile_dir_ok(const char *dir);

/* Asks for the values on the terminal, one question at a time; Enter keeps the value in brackets. for_serve adds the server
 * questions. Returns false when input ended before a model folder was given. */
bool lmq_modelfile_form(lmq_modelfile *m, const char *save_path, bool for_serve);

#endif
