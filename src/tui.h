#ifndef LMQ_TUI_H
#define LMQ_TUI_H

#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Full-screen chat interface for a terminal: alternate screen, a header bar, the conversation scrolling in the
 * middle, a status bar and an input line at the bottom. The renderer turns the model's stream into blocks:
 * the user's message, a collapsed or dimmed thinking block, the answer with light markdown (headings, lists,
 * bold, inline code, fenced code blocks, word wrap), tool-call cards and approval prompts. Progress and
 * statistics go to the bars, not into the conversation. */

extern volatile sig_atomic_t tui_stop;        /* set by Ctrl-C while the model is writing */

bool tui_active(void);
void tui_start(const char *title, const char *workspace, uint32_t window);
void tui_restore(void);
void tui_welcome(const char *const *lines, int n);

/* One line of input on the bottom row (editing, history, bracketed paste). 1: a line, 2: empty, 0: quit (Ctrl-D). */
int tui_read_line(char *out, size_t cap);

void tui_set_status(const char *text);        /* the status bar's normal text */
void tui_progress(const char *fmt, ...) __attribute__((format(printf, 1, 2)));   /* transient status bar text; NULL format restores */
void tui_progress_clear(void);
void tui_stats(size_t used, uint32_t window, double tok_s, double mem_gb);

void tui_user(const char *text, int n_images);
void tui_note(int kind, const char *fmt, ...) __attribute__((format(printf, 2, 3)));   /* kind 0 dim, 1 warning, 2 error */
void tui_command_echo(const char *line);
void tui_command_output_begin(void);
void tui_command_output_end(void);

void tui_reply_begin(bool thinking);
void tui_reply_text(const char *p, size_t n);  /* complete UTF-8 text of one or more tokens */
void tui_reply_end(int tokens, double seconds, bool stopped);

void tui_tool_result(const char *name, const char *args, const char *result, bool bad);
bool tui_approve(const char *name, const char *args);

void tui_set_show_thinking(bool on);
bool tui_show_thinking(void);

#endif
