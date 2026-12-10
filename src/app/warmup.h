#ifndef LMQ_WARMUP_H
#define LMQ_WARMUP_H

#include <stdbool.h>
#include <stddef.h>

/* The screen of `lmq warm-up`: a header listing the supported tools (found or missing), an overall progress bar over the tools, the
 * tool being read (what it is, how far the prefill is, speed, ETA) and the finished ones. wu_frame builds the whole screen as text;
 * the caller redraws it in place. */
typedef struct { char name[16], version[48]; bool installed, todo; } wu_tool;
typedef struct { char name[32], version[48], kind[24]; size_t tokens; double secs; bool ok; } wu_result;
typedef struct {
    char model[64];
    wu_tool tools[8]; int ntools;
    int todo, finished;
    double t_start;                 /* monotonic seconds when the warm-up began */
    int cur;                        /* index in tools of the running one, -1 when none */
    char phase[80];                 /* what is happening right now */
    bool update;                    /* the tool already has a snapshot (it is replaced when the prompt changed) */
    size_t total, done, from;       /* prefill: tokens to read, tokens read (including the part restored from the cache), tokens restored at the start */
    double rate;                    /* tokens per second so far; 0 until known */
    double t_prog;                  /* monotonic time of the last progress sample */
    double t_cur_start;
    wu_result res[8]; int nres;
} wu_state;

/* Writes the screen into out and returns its number of lines. */
int wu_frame(const wu_state *s, double now, int width, bool color, char *out, size_t cap);

/* The same look for the other commands. Load screen: what the model loader is doing (stage, done/total, elapsed). Request screen: one prompt being read by
 * `lmq serve` or `lmq chat` (who sent it, tokens to read, how many were restored from the cache, speed, ETA). Both return the number of lines. */
#include <stdint.h>
#include <stdio.h>
int wu_load_frame(char *out, size_t cap, int width, bool color, const char *cmd, const char *model, const char *stage, uint64_t done, uint64_t total, double elapsed, const char *note);
int wu_request_frame(char *out, size_t cap, int width, bool color, const char *cmd, const char *who, size_t total, size_t from, size_t done, double rate, double elapsed, const char *note);
/* Draws a frame in place of the previous one (*prev_lines lines tall; updated), and removes it again. */
void wu_draw(FILE *f, const char *frame, int lines, int *prev_lines);
void wu_clear(FILE *f, int *prev_lines);

/* The screen of `lmq setup --auto`: a list of steps (done, running, waiting, failed, skipped) and, while a file downloads, its bar, speed and ETA. */
typedef struct { const char *label; int state; /* 0 waiting, 1 running, 2 done, 3 failed, 4 skipped */ char note[96]; } wu_step;
int wu_setup_frame(char *out, size_t cap, int width, bool color, const wu_step *steps, int n, const char *file, uint64_t done, uint64_t total, double rate, double elapsed, double total_elapsed);

#endif
