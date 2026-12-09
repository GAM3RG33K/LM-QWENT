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
/* Video, as mtmd's qwen3vl: frame size for a clip of n_frames (max_pixels over all frames, 0 = reference
 * default), then one encode per group of two consecutive frames (f1 NULL for a last odd frame, which then
 * behaves like a still image). Frames are RGB8 of w x h. */
bool lmq_vision_video_frame_size(const lmq_vision *v, int n_frames, int width, int height, int64_t max_pixels, int *ow, int *oh);
bool lmq_vision_encode_group(lmq_vision *v, const uint8_t *f0, const uint8_t *f1, int w, int h,
                             lmq_vision_image *out, char *err, size_t err_size);

void lmq_vision_image_free(lmq_vision_image *img);

/* Decodes frames of a video file (AVFoundation) at the given source-frame indices, resized to w x h
 * (Pillow bicubic). Returns n RGB8 frames (array malloc'd, free each and the array) and the source
 * frame count and fps; NULL on failure. indices == NULL samples n frames evenly,
 * round(linspace(0, total - 1, n)), like the reference processors. */
uint8_t **lmq_video_frames(const char *path, int n, int w, int h, double *fps_out, int *total_out);
bool lmq_video_info(const char *path, int *w, int *h, double *fps, int *total);

/* Decodes a PNG/JPEG/etc. file or buffer to RGB8 (ImageIO; alpha composited on white). Caller frees. */
uint8_t *lmq_image_decode(const void *data, size_t n, int *w, int *h);

#endif
