#ifndef LMQ_VISION_H
#define LMQ_VISION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Vision encoder for the qwen3vl_merger projector (mmproj GGUF): resize + patch
 * embedding + 27-block ViT with 2D rotary positions + 2x2 spatial merge + two-layer
 * projector. Output tokens are in the order the language model consumes them
 * (merged 2x2 blocks in raster order of blocks). */

typedef struct lmq_vision lmq_vision;

typedef struct {
    float *embd;      /* n_tokens * embd_dim floats, owned (free with lmq_vision_image_free) */
    int n_tokens;
    int grid_w, grid_h; /* token grid (patches / merge) */
} lmq_vision_image;

lmq_vision *lmq_vision_open(const char *mmproj_path, char *err, size_t err_size);
void lmq_vision_free(lmq_vision *v);
int lmq_vision_embd_dim(const lmq_vision *v);  /* projector output size (LLM hidden size) */

/* Target size after smart_resize for a w x h image given a token cap (0 = 4096).
 * Fails for non-positive sizes. */
bool lmq_vision_target_size(const lmq_vision *v, int w, int h, int max_tokens, int *out_w, int *out_h);

/* Pillow-compatible bicubic resize of interleaved RGB8 (exposed for tests). */
bool lmq_vision_resize_rgb(const uint8_t *src, int sw, int sh, int dw, int dh, uint8_t *dst);

/* Encodes interleaved RGB8. */
bool lmq_vision_encode(lmq_vision *v, const uint8_t *rgb, int w, int h, int max_tokens,
                       lmq_vision_image *out, char *err, size_t err_size);
void lmq_vision_image_free(lmq_vision_image *img);

/* Decodes a PNG/JPEG/etc. file or buffer to RGB8 (ImageIO; alpha composited on white). Caller frees. */
uint8_t *lmq_image_decode(const void *data, size_t n, int *w, int *h);

#endif
