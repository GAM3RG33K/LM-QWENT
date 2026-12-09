#include "tui.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <sys/stat.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include "json.h"

/* colours (256-colour palette) */
#define RS "\033[0m"
#define DIM "\033[2m"
#define BOLD "\033[1m"
#define ACCENT "\033[38;5;74m"
#define USERC "\033[38;5;111m"
#define TOOLC "\033[38;5;179m"
#define OKC "\033[38;5;71m"
#define ERRC "\033[38;5;167m"
#define WARNC "\033[38;5;179m"
#define ICODE "\033[38;5;180m"
#define HEADC "\033[1;38;5;117m"
#define CODEC "\033[38;5;252m"
#define THINKC "\033[3;38;5;245m"          /* thinking: grey italic */

volatile sig_atomic_t tui_stop;

static struct {
    bool on; int rows, cols;
    struct termios cooked, noecho;
    char left[200], right[160], status[400], prog[400];
    char hist[40][2048]; int nhist;
    bool show_think;
    char workspace[PATH_MAX]; size_t used; uint32_t window; double prog_t0; int frame; bool spin_run; pthread_t spin;
} T;

/* streaming renderer state */
static struct {
    int mode;                 /* 0 answer, 1 thinking, 2 inside a tool call (not shown) */
    int col, width;
    char word[4096]; int wlen, wvis;
    bool line_start, started, any, code, fence_hdr, heading, quote, bold, icode, star;
    char lead[16]; int llen;
    char lang[32]; int langn;
    int think_tokens, tokens; double t0, think_t0;
} R;

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

bool tui_active(void) { return T.on; }
void tui_set_show_thinking(bool on) { T.show_think = on; }
bool tui_show_thinking(void) { return T.show_think; }

/* ---------------- screen ---------------- */

/* The chat runs in the terminal's normal screen: everything printed stays in the terminal's own scrollback (scroll up to the
 * first message, search, copy). Only two transient things are drawn in place: a one-line progress indicator while nothing
 * else is being written, and the status line plus input line while waiting for a message. */
static bool prog_shown;
static pthread_mutex_t M;                 /* every write to the terminal holds it: the spinner thread draws too */
#define L() pthread_mutex_lock(&M)
#define U() pthread_mutex_unlock(&M)

static void width_now(void) {
    struct winsize w;
    if (ioctl(1, TIOCGWINSZ, &w) == 0 && w.ws_col >= 40) { T.rows = w.ws_row; T.cols = w.ws_col; } else { T.rows = 24; T.cols = 80; }
    R.width = T.cols - 3; if (R.width > 110) R.width = 110;
}
static void clear_prog(void) { if (prog_shown) { fputs("\r\033[K", stdout); prog_shown = false; } }
static const char *const FRAMES[] = { "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
static void draw_prog(void) {
    if (!T.on) return;
    if (!T.prog[0]) { clear_prog(); fflush(stdout); return; }
    if (R.col != 0 && !prog_shown) return;                       /* a line is being written: the progress waits */
    char t[400]; snprintf(t, sizeof t, "%s · %.0f s", T.prog, now_s() - T.prog_t0); if ((int)strlen(t) > T.cols - 6) t[T.cols - 6 > 0 ? T.cols - 6 : 0] = 0;
    printf("\r\033[K" ACCENT "  %s %s" RS, FRAMES[T.frame % 10], t); fflush(stdout); prog_shown = true;
}
static void *spinner(void *arg) {         /* keeps the progress line moving while the engine is busy */
    (void)arg;
    while (T.spin_run) {
        usleep(110000);
        L(); if (T.on && T.prog[0]) { T.frame++; draw_prog(); } U();
    }
    return NULL;
}

void tui_restore(void) {
    if (!T.on) return;
    L(); T.on = false; T.spin_run = false; U();
    clear_prog(); fputs(RS "\033[?2004l\033[?25h\n", stdout); fflush(stdout);
    tcsetattr(0, TCSANOW, &T.cooked);
}
static void on_signal(int sig) { if (sig == SIGINT) { tui_stop = 1; return; } tui_restore(); _exit(128 + sig); }

void tui_start(const char *title, const char *workspace, uint32_t window) {
    (void)workspace;
    tcgetattr(0, &T.cooked); T.noecho = T.cooked; T.noecho.c_lflag &= ~ECHO;
    snprintf(T.left, sizeof T.left, "%s", title);
    snprintf(T.right, sizeof T.right, "ctx 0/%u", window);
    T.on = true; atexit(tui_restore);
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = on_signal; sigaction(SIGINT, &sa, NULL); sigaction(SIGTERM, &sa, NULL); sigaction(SIGHUP, &sa, NULL);
    width_now(); T.show_think = true; T.window = window;
    { pthread_mutexattr_t at; pthread_mutexattr_init(&at); pthread_mutexattr_settype(&at, PTHREAD_MUTEX_RECURSIVE); pthread_mutex_init(&M, &at); }
    T.spin_run = true; pthread_create(&T.spin, NULL, spinner, NULL); pthread_detach(T.spin);
    fputs("\033[?2004h", stdout); fflush(stdout); tcsetattr(0, TCSANOW, &T.noecho);
}

static void wrap_plain(const char *text, const char *gut, const char *cont, int indent);
static void welcome_(const char *const *lines, int n) {
    clear_prog();
    printf("\n");
    for (int i = 0; i < n; i++) wrap_plain(lines[i], i == 0 ? "  " BOLD ACCENT : "  " DIM, i == 0 ? "  " BOLD ACCENT : "  " DIM "             ", i == 0 ? 2 : 15);   /* continuation lines line up under the values */
    printf(RS);
    fflush(stdout);
}

void tui_set_status(const char *text) { L(); snprintf(T.status, sizeof T.status, "%s", text); U(); }
void tui_set_workspace(const char *path) { snprintf(T.workspace, sizeof T.workspace, "%s", path ? path : ""); }
void tui_progress(const char *fmt, ...) {
    L();
    if (!fmt) { T.prog[0] = 0; } else { if (!T.prog[0]) T.prog_t0 = now_s(); va_list ap; va_start(ap, fmt); vsnprintf(T.prog, sizeof T.prog, fmt, ap); va_end(ap); }
    draw_prog(); U();
}
void tui_progress_clear(void) { L(); T.prog[0] = 0; clear_prog(); fflush(stdout); U(); }
static void fmt_count(char *b, size_t cap, size_t v) { if (v >= 1000) snprintf(b, cap, "%zu,%03zu", v / 1000, v % 1000); else snprintf(b, cap, "%zu", v); }
void tui_stats(size_t used, uint32_t window, double tok_s, double mem_gb) {
    L(); T.used = used; T.window = window;
    char u[32], w[32]; fmt_count(u, sizeof u, used); fmt_count(w, sizeof w, window);
    snprintf(T.right, sizeof T.right, "context %s / %s (%.1f%%) · %.1f tok/s · mem %.1f GB", u, w, window ? 100.0 * (double)used / window : 0.0, tok_s, mem_gb);
    U();
}
/* the workspace path with the home folder shortened to ~ */
static void short_path(const char *p, char *out, size_t cap) { const char *h = getenv("HOME"); size_t hl = h ? strlen(h) : 0; if (h && hl && !strncmp(p, h, hl) && (p[hl] == '/' || !p[hl])) snprintf(out, cap, "~%s", p + hl); else snprintf(out, cap, "%s", p); }

/* ---------------- input ---------------- */

int tui_read_line(char *out, size_t cap) {
    L(); width_now(); clear_prog(); T.prog[0] = 0;
    { char cwd[PATH_MAX + 4]; short_path(T.workspace, cwd, sizeof cwd);
      char st[900]; snprintf(st, sizeof st, "%s · %s", T.right, T.status); if ((int)strlen(st) > T.cols - 3) st[T.cols - 3] = 0;
      if ((int)strlen(cwd) > T.cols - 10) memmove(cwd, cwd + strlen(cwd) - (size_t)(T.cols - 10), (size_t)(T.cols - 9));
      printf("\n" DIM "  %s" RS "\n" ACCENT "  ▸ %s" RS "\n", st, cwd); fflush(stdout); }     /* status and working-directory lines above the prompt */
    U();
    struct termios raw = T.cooked; raw.c_lflag &= ~(ICANON | ISIG | ECHO); raw.c_cc[VMIN] = 1; raw.c_cc[VTIME] = 0; tcsetattr(0, TCSANOW, &raw);
    size_t len = 0, cur = 0; int hi = T.nhist; bool paste = false; int rc = 0;
    if (cap > 65536) cap = 65536;
    out[0] = 0;
    for (;;) {
        const size_t room = (size_t)T.cols - 6; size_t start = cur > room ? cur - room : 0;
        char shown[600]; size_t k = 0; for (size_t i = start; i < len && k < sizeof shown - 4 && k < (size_t)T.cols - 5; i++) shown[k++] = out[i] == '\n' ? ' ' : out[i]; shown[k] = 0;
        printf("\r\033[K " USERC "❯" RS " %s\r\033[%zuC", len ? shown : DIM "message, /help, Ctrl-D quits" RS, 3 + (cur - start));
        fflush(stdout);
        unsigned char c; ssize_t got = read(0, &c, 1);
        if (got != 1) { if (got < 0 && errno == EINTR) continue; rc = 0; break; }
        if (c == 27) {
            unsigned char sq[8]; int n = 0; fd_set fs; struct timeval tv;
            while (n < 6) { FD_ZERO(&fs); FD_SET(0, &fs); tv.tv_sec = 0; tv.tv_usec = 30000; if (select(1, &fs, NULL, NULL, &tv) <= 0 || read(0, &sq[n], 1) != 1) break; n++; if (n >= 2 && ((sq[n - 1] >= 'A' && sq[n - 1] <= 'Z') || sq[n - 1] == '~')) break; }
            if (n >= 2 && sq[0] == '[') {
                if (sq[1] == 'D' && cur) { do cur--; while (cur && (out[cur] & 0xC0) == 0x80); }
                else if (sq[1] == 'C' && cur < len) { do cur++; while (cur < len && (out[cur] & 0xC0) == 0x80); }
                else if (sq[1] == 'H' || (sq[1] == '1' && n > 2 && sq[2] == '~')) cur = 0;
                else if (sq[1] == 'F' || (sq[1] == '4' && n > 2 && sq[2] == '~')) cur = len;
                else if (sq[1] == 'A' && hi > 0) { hi--; snprintf(out, cap, "%s", T.hist[hi]); len = cur = strlen(out); }
                else if (sq[1] == 'B') { if (hi < T.nhist) hi++; if (hi < T.nhist) snprintf(out, cap, "%s", T.hist[hi]); else out[0] = 0; len = cur = strlen(out); }
                else if (sq[1] == '3' && n > 2 && sq[2] == '~' && cur < len) { memmove(out + cur, out + cur + 1, len - cur); len--; }
                else if (sq[1] == '2' && n > 3 && sq[2] == '0' && sq[3] == '0') paste = true;
                else if (sq[1] == '2' && n > 3 && sq[2] == '0' && sq[3] == '1') paste = false;
            }
            continue;
        }
        if (c == '\r' || c == '\n') {
            if (paste) { if (len + 1 < cap) { memmove(out + cur + 1, out + cur, len - cur + 1); out[cur++] = '\n'; len++; } continue; }
            rc = len ? 1 : 2; break;
        }
        if (c == 4) { if (!len) { rc = 0; break; } continue; }
        if (c == 3) { len = cur = 0; out[0] = 0; continue; }
        if (c == 1) { cur = 0; continue; } if (c == 5) { cur = len; continue; }
        if (c == 21) { memmove(out, out + cur, len - cur + 1); len -= cur; cur = 0; continue; }
        if (c == 11) { out[cur] = 0; len = cur; continue; }
        if (c == 23) { size_t e = cur; while (e && out[e - 1] == ' ') e--; while (e && out[e - 1] != ' ') e--; memmove(out + e, out + cur, len - cur + 1); len -= cur - e; cur = e; continue; }
        if (c == 127 || c == 8) { if (cur) { size_t e = cur; do e--; while (e && (out[e] & 0xC0) == 0x80); memmove(out + e, out + cur, len - cur + 1); len -= cur - e; cur = e; } continue; }
        if (c == '\t') c = ' ';
        if (c >= 32) { if (len + 1 < cap) { memmove(out + cur + 1, out + cur, len - cur + 1); out[cur++] = (char)c; len++; } }
    }
    tcsetattr(0, TCSANOW, &T.noecho);
    printf("\r\033[K\033[1A\r\033[K\033[1A\r\033[K\033[1A\r\033[K"); fflush(stdout);       /* remove the prompt, the two status lines and the blank line above them */
    if (rc == 1) { if (T.nhist < 40) T.nhist++; else memmove(T.hist, T.hist + 1, sizeof T.hist - sizeof T.hist[0]); snprintf(T.hist[T.nhist - 1], sizeof T.hist[0], "%s", out); }
    return rc;
}


/* ---------------- clickable paths (OSC 8 hyperlinks; Cmd-click in iTerm2, Ghostty, WezTerm, kitty, VS Code) ---------------- */

/* cand: a word or a "path:line" prefix. Writes file://... into url when it names an existing file or folder. */
static bool path_link(const char *cand, size_t n, char *url, size_t cap) {
    if (n < 2 || n > 900) return false;
    char p[1024]; memcpy(p, cand, n); p[n] = 0;
    while (n && strchr(".,;:)]}'\"`*", p[n - 1])) p[--n] = 0;                 /* trailing punctuation */
    char *c = strchr(p, ':'); if (c && c[1] >= '0' && c[1] <= '9') *c = 0;    /* path:line[:col] */
    while (*p && strchr("([{'\"`*", *p)) memmove(p, p + 1, strlen(p));
    if (!*p || (!strchr(p, '/') && !strchr(p, '.'))) return false;
    if (strstr(p, "://")) return false;
    char full[PATH_MAX * 2];
    if (p[0] == '/') snprintf(full, sizeof full, "%s", p);
    else if (p[0] == '~' && p[1] == '/' && getenv("HOME")) snprintf(full, sizeof full, "%s%s", getenv("HOME"), p + 1);
    else if (T.workspace[0]) snprintf(full, sizeof full, "%s/%s", T.workspace, p);
    else return false;
    struct stat st; char real[PATH_MAX]; if (stat(full, &st) != 0 || !realpath(full, real)) return false;
    size_t k = (size_t)snprintf(url, cap, "file://");
    for (const char *q = real; *q && k + 4 < cap; q++) { unsigned char ch = (unsigned char)*q; if (ch == ' ' || ch == '%' || ch == '#' || ch == '?') k += (size_t)snprintf(url + k, cap - k, "%%%02X", ch); else url[k++] = (char)ch; }
    url[k] = 0; return true;
}
static void link_open(const char *url) { printf("\033]8;;%s\033\\", url); }
static void link_close(void) { fputs("\033]8;;\033\\", stdout); }

/* ---------------- wrapped text output ---------------- */

static void style(void) {
    fputs(RS, stdout);
    if (R.mode == 1) { fputs(THINKC, stdout); return; }
    if (R.code) { fputs(CODEC, stdout); return; }
    if (R.heading) fputs(HEADC, stdout);
    if (R.quote) fputs(DIM, stdout);
    if (R.bold) fputs(BOLD, stdout);
    if (R.icode) fputs(ICODE, stdout);
}
static void gutter(void) {               /* the start of every visual line of the current block */
    if (R.mode == 1) fputs(RS DIM "  ┊ ", stdout);
    else if (R.code) fputs(RS DIM "  │ ", stdout);
    else if (R.quote) fputs(RS DIM "  ▏ ", stdout);
    else fputs("  ", stdout);
    R.col = 4; if (!(R.mode == 1 || R.code || R.quote)) R.col = 2;
    style();
}
static void ensure_line(void) { if (R.col == 0) gutter(); }
static void newline(void) { fputs(RS "\n", stdout); R.col = 0; }
static void flush_word(void) {
    if (!R.wlen) return;
    ensure_line();
    if (R.col + R.wvis > R.width && R.col > 4) { newline(); gutter(); }
    char url[2100] = ""; bool linked = false;
    if (R.mode == 0) {                                   /* a word that names an existing file becomes a link */
        char plain[1024]; size_t pn = 0;
        for (int i = 0; i < R.wlen && pn < sizeof plain - 1; i++) { if (R.word[i] == 27) { while (i < R.wlen && R.word[i] != 'm') i++; continue; } plain[pn++] = R.word[i]; }
        linked = path_link(plain, pn, url, sizeof url);
    }
    if (linked) link_open(url);
    fwrite(R.word, 1, (size_t)R.wlen, stdout); R.col += R.wvis; R.wlen = R.wvis = 0;
    if (linked) link_close();
}
static void word_raw(const char *s) { size_t n = strlen(s); if (R.wlen + (int)n < (int)sizeof R.word) { memcpy(R.word + R.wlen, s, n); R.wlen += (int)n; } }
static void word_char(unsigned char c) {
    if (R.wlen + 1 >= (int)sizeof R.word || R.wvis >= R.width - 6) flush_word();
    R.word[R.wlen++] = (char)c; if ((c & 0xC0) != 0x80) R.wvis++;
}
static void put_space(void) { flush_word(); ensure_line(); if (R.col < R.width) { fputc(' ', stdout); R.col++; } }

static void restyle_into_word(void) {
    char s[64] = RS; if (R.heading) strcat(s, HEADC); if (R.quote) strcat(s, DIM); if (R.bold) strcat(s, BOLD); if (R.icode) strcat(s, ICODE);
    word_raw(s);
}

/* inline markdown: **bold** and `code`; other characters as words */
static void inline_char(unsigned char c) {
    if (R.star && c != '*') { R.star = false; word_char('*'); }
    if (c == '*') { if (R.star) { R.star = false; R.bold = !R.bold; restyle_into_word(); } else R.star = true; return; }
    if (c == '`') { R.icode = !R.icode; restyle_into_word(); return; }
    if (c == ' ') { put_space(); return; }
    word_char(c);
}

/* how the characters held at the start of a line read: -1 plain text, 0 could still be a marker, 1 heading, 2 bullet, 3 numbered, 4 fence, 5 quote */
static int lead_kind(const char *s, int n) {
    int i = 0;
    if (s[0] == '#') { while (i < n && s[i] == '#') i++; if (i > 6) return -1; if (i == n) return 0; return s[i] == ' ' && i + 1 == n ? 1 : -1; }
    if (s[0] == '-' || s[0] == '*' || s[0] == '+') { if (n == 1) return 0; return s[1] == ' ' && n == 2 ? 2 : -1; }
    if (s[0] >= '0' && s[0] <= '9') { while (i < n && i < 3 && s[i] >= '0' && s[i] <= '9') i++; if (i == n) return 0; if (s[i] != '.') return -1; if (i + 1 == n) return 0; return s[i + 1] == ' ' && i + 2 == n ? 3 : -1; }
    if (s[0] == '`') { while (i < n && s[i] == '`') i++; if (i < n) return -1; return i == 3 ? 4 : 0; }
    if (s[0] == '>') { if (n == 1) return 0; return s[1] == ' ' && n == 2 ? 5 : -1; }
    return -1;
}

static void end_line(void) {
    if (R.star) { R.star = false; word_char('*'); }
    flush_word();
    if (R.col) newline();
    else if (R.started && !R.code && R.mode == 0) { fputs("\n", stdout); }       /* blank line between paragraphs */
    R.heading = R.quote = false; R.icode = false; R.bold = false;
    R.line_start = true; R.llen = 0;
}

static void answer_char(unsigned char c) {
    if (R.fence_hdr) {                                  /* rest of a ``` line: the language name */
        if (c == '\n') {
            R.fence_hdr = false;
            if (!R.code) { R.code = true; fputs(RS DIM "  ╭─", stdout); if (R.langn) { R.lang[R.langn] = 0; printf(" %s", R.lang); } fputs(RS "\n", stdout); R.col = 0; }
            else { R.code = false; fputs(RS DIM "  ╰─" RS "\n", stdout); R.col = 0; }
            R.line_start = true; R.llen = 0;
        } else if (R.langn < 30 && c != ' ') R.lang[R.langn++] = (char)c;
        return;
    }
    if (c == '\n') {
        if (!R.started) return;                         /* no blank lines before the answer */
        if (R.llen && R.code) { for (int i = 0; i < R.llen; i++) { ensure_line(); fputc(R.lead[i], stdout); R.col++; } R.llen = 0; }
        else if (R.llen) { const int k = R.llen; R.llen = 0; for (int i = 0; i < k; i++) inline_char((unsigned char)R.lead[i]); }
        if (R.code) { if (R.col) newline(); else { gutter(); newline(); } R.line_start = true; return; }
        end_line(); return;
    }
    R.started = true; R.any = true;
    if (R.code) {
        if (R.line_start) {
            if (c == '`' && R.llen < 3) { R.lead[R.llen++] = (char)c; if (R.llen == 3) { R.llen = 0; R.line_start = false; R.fence_hdr = true; R.langn = 0; } return; }
            for (int i = 0; i < R.llen; i++) { ensure_line(); fputc(R.lead[i], stdout); R.col++; } R.llen = 0; R.line_start = false;
        }
        ensure_line(); if (R.col >= R.width + 2) { newline(); gutter(); }
        fputc(c, stdout); if ((c & 0xC0) != 0x80) R.col++;
        return;
    }
    if (R.line_start) {
        if (c == ' ' && R.llen == 0) { ensure_line(); fputc(' ', stdout); R.col++; return; }   /* indentation */
        if (R.llen < 15) R.lead[R.llen++] = (char)c;
        const int k = lead_kind(R.lead, R.llen);
        if (k == 0) return;
        R.line_start = false;
        const int held = R.llen; R.llen = 0;
        switch (k) {
        case 1: R.heading = true; ensure_line(); style(); return;
        case 2: ensure_line(); fputs(ACCENT "•" RS " ", stdout); R.col += 2; style(); return;
        case 3: ensure_line(); fputs(ACCENT, stdout); fwrite(R.lead, 1, (size_t)held - 1, stdout); fputs(RS " ", stdout); R.col += held; style(); return;
        case 4: R.fence_hdr = true; R.langn = 0; return;
        case 5: R.quote = true; ensure_line(); return;
        default: for (int i = 0; i < held; i++) inline_char((unsigned char)R.lead[i]); return;
        }
    }
    inline_char(c);
}

static void think_char(unsigned char c) {
    if (!T.show_think) return;
    if (R.think_tokens == 1 && R.col == 0 && !R.wlen && !R.any) { if (c == '\n' || c == ' ') return; }   /* skip leading blank lines */
    if (c == '\n') { flush_word(); if (R.col) newline(); return; }
    if (c == ' ') { put_space(); return; }
    word_char(c);
}

/* ---------------- conversation blocks ---------------- */

/* word-wrapped text: gut starts the first line, cont every wrapped line after it (both end at column indent) */
static void wrap_plain(const char *text, const char *gut, const char *cont, int indent) {
    int col = 0; bool first = true; const char *p = text;
    while (*p) {
        if (col == 0) { fputs(first ? gut : cont, stdout); col = indent; first = false; }
        if (*p == '\n') { fputs("\n", stdout); col = 0; p++; continue; }
        const char *e = p; int vis = 0; while (*e && *e != ' ' && *e != '\n') { if ((*e & 0xC0) != 0x80) vis++; e++; }
        if (col + vis > R.width && col > indent) { fputs("\n", stdout); fputs(cont, stdout); col = indent; }
        fwrite(p, 1, (size_t)(e - p), stdout); col += vis; p = e;
        if (*p == ' ') { if (col < R.width) { fputc(' ', stdout); col++; } p++; }
    }
    if (col) fputs("\n", stdout);
}

static void user_(const char *text, int n_images) {
    clear_prog();
    printf("\n");
    wrap_plain(text, USERC "  ▌ " RS BOLD, USERC "  ▌ " RS BOLD, 4);
    if (n_images > 0) printf(DIM "    [%d image%s attached]" RS "\n", n_images, n_images == 1 ? "" : "s");
    printf(RS "\n"); fflush(stdout);
}

static void note_(int kind, char *b) {
    clear_prog();
    size_t n = strlen(b); while (n && (b[n - 1] == '\n')) b[--n] = 0;
    char *s = b; while (*s == '\n') s++;
    if (!*s) return;
    const char *g = kind == 2 ? ERRC "  ✗ " RS ERRC : kind == 1 ? WARNC "  ! " RS WARNC : DIM "  · ";
    wrap_plain(s, g, kind == 2 ? ERRC "    " : kind == 1 ? WARNC "    " : DIM "    ", 4); printf(RS); fflush(stdout);
}

void tui_command_echo(const char *line) { L(); clear_prog(); U(); printf("\n" DIM "  ❯ %s" RS "\n", line); fflush(stdout); }
void tui_command_output_begin(void) { L(); fflush(stdout); fputs(DIM, stderr); }
void tui_command_output_end(void) { fputs(RS, stderr); fflush(stderr); U(); }

static void reply_begin_(bool thinking) {
    memset(&R.word, 0, sizeof R.word);
    const int width = R.width;
    memset(&R, 0, sizeof R); R.width = width ? width : 76;
    R.mode = thinking ? 1 : 0; R.line_start = true; R.t0 = R.think_t0 = now_s();
    tui_progress(thinking ? "thinking…" : "writing…");
    fflush(stdout);
}

static void end_thinking(void) {
    clear_prog();
    flush_word(); if (R.col) newline();
    const double s = now_s() - R.think_t0;
    if (R.think_tokens > 0) printf(DIM "  ◇ thought for %.1f s · %d tokens" RS "\n\n", s, R.think_tokens);
    R.mode = 0; R.line_start = true; R.col = 0; R.started = false;
    tui_progress_clear();
}

static void reply_text_(const char *p, size_t n) {
    R.tokens++;
    if (n == 8 && !memcmp(p, "</think>", 8)) { if (R.mode == 1) end_thinking(); fflush(stdout); return; }
    if (n == 11 && !memcmp(p, "<tool_call>", 11)) { if (R.mode == 1) end_thinking(); flush_word(); if (R.col) newline(); R.mode = 2; tui_progress("preparing a tool call…"); fflush(stdout); return; }
    if (n == 12 && !memcmp(p, "</tool_call>", 12)) { R.mode = 0; R.line_start = true; R.started = false; tui_progress_clear(); return; }
    if (R.mode == 2) return;
    if (R.mode == 1) {
        R.think_tokens++;
        if (T.show_think && prog_shown) { clear_prog(); T.prog[0] = 0; }
        if (!T.show_think && (R.think_tokens % 4) == 1) tui_progress("thinking… %d tokens · %.0f s   (Ctrl-C stops)", R.think_tokens, now_s() - R.think_t0);
        for (size_t i = 0; i < n; i++) think_char((unsigned char)p[i]);
    } else {
        if (prog_shown) { clear_prog(); T.prog[0] = 0; }
        for (size_t i = 0; i < n; i++) answer_char((unsigned char)p[i]);
    }
    fflush(stdout);
}

static void reply_end_(int tokens, double seconds, bool stopped) {
    clear_prog();
    if (R.mode == 1) { flush_word(); if (R.col) newline(); if (!T.show_think) printf(DIM "  ◇ thinking stopped after %d tokens" RS "\n", R.think_tokens); }
    if (R.llen) { const int k = R.llen; R.llen = 0; for (int i = 0; i < k; i++) inline_char((unsigned char)R.lead[i]); }
    if (R.star) { R.star = false; word_char('*'); }
    flush_word(); if (R.col) newline();
    if (R.code) { fputs(RS DIM "  ╰─" RS "\n", stdout); }
    if (R.any || stopped) printf(RS DIM "  %d tokens · %.1f tok/s · %.1f s · context %.1f%% used%s" RS "\n", tokens, seconds > 0 ? tokens / seconds : 0.0, seconds, T.window ? 100.0 * (double)T.used / T.window : 0.0, stopped ? " · stopped" : "");
    fflush(stdout); tui_progress_clear();
}

/* ---------------- tools ---------------- */

static void args_summary(const char *args, char *out, size_t cap) {
    out[0] = 0; char err[64]; lmq_json *j = lmq_json_parse(args, strlen(args), err, sizeof err);
    if (!j) { snprintf(out, cap, "%s", args); return; }
    size_t k = 0;
    for (size_t i = 0; i < lmq_json_size(j) && k + 8 < cap; i++) {
        const lmq_json *v = lmq_json_value_at(j, i); size_t l; const char *key = lmq_json_key_at(j, i);
        char val[400];
        if (lmq_json_get_type(v) == LMQ_JSON_STRING) snprintf(val, sizeof val, "%s", lmq_json_string(v, &l));
        else if (lmq_json_get_type(v) == LMQ_JSON_NUMBER) snprintf(val, sizeof val, "%g", lmq_json_number(v));
        else if (lmq_json_get_type(v) == LMQ_JSON_BOOL) snprintf(val, sizeof val, "%s", lmq_json_bool(v) ? "true" : "false");
        else snprintf(val, sizeof val, "…");
        for (char *c = val; *c; c++) if (*c == '\n' || *c == '\t') *c = ' ';
        if (strlen(val) > 80) strcpy(val + 77, "…");
        /* the first argument shows bare (a path, a command, a query); the others as key=value */
        k += (size_t)snprintf(out + k, cap - k, i == 0 ? "%s%s" : "  %s=%s", i == 0 ? "" : key, val);
    }
    lmq_json_free(j);
}

static void tool_result_(const char *name, const char *args, const char *result, bool bad) {
    clear_prog();
    char sum[400]; args_summary(args, sum, sizeof sum);
    int lines = 0; for (const char *c = result; *c; c++) if (*c == '\n') lines++; if (result[0] && result[strlen(result) - 1] != '\n') lines++;
    { char url[2100]; char first[420]; snprintf(first, sizeof first, "%s", sum); char *sp = strstr(first, "  "); if (sp) *sp = 0;
      printf(TOOLC "  ◆ %s" RS " " DIM, name);
      if (path_link(first, strlen(first), url, sizeof url)) { link_open(url); fputs(sum, stdout); link_close(); } else fputs(sum, stdout);
      printf(RS "  %s\n", bad ? ERRC "✗" RS : OKC "✓" RS); }
    const char *p = result; int shown = 0;
    while (*p && shown < (bad ? 3 : 4)) {
        const char *e = strchr(p, '\n'); size_t l = e ? (size_t)(e - p) : strlen(p);
        int vis = 0; size_t cut = 0; while (cut < l && vis < R.width - 6) { if (((unsigned char)p[cut] & 0xC0) != 0x80) vis++; cut++; }
        { char url[2100]; size_t pre = 0; while (pre < cut && p[pre] != ':' && p[pre] != ' ' && p[pre] != '\t') pre++;
          const bool lk = !bad && pre > 1 && path_link(p, pre, url, sizeof url);
          printf("%s    ", bad ? ERRC : DIM);
          if (lk) { link_open(url); fwrite(p, 1, pre, stdout); link_close(); fwrite(p + pre, 1, cut - pre, stdout); } else fwrite(p, 1, cut, stdout);
          printf("%s" RS "\n", cut < l ? "…" : ""); }
        shown++; if (!e) break; p = e + 1;
    }
    if (lines > shown) printf(DIM "    … %d more line%s" RS "\n", lines - shown, lines - shown == 1 ? "" : "s");
    if (!result[0]) printf(DIM "    (no output)" RS "\n");
    printf("\n"); fflush(stdout);
}

static bool approve_(const char *name, const char *args) {
    clear_prog();
    char sum[400]; args_summary(args, sum, sizeof sum);
    printf(WARNC "  ? %s" RS " %s\n" WARNC "    allow?" RS " [y]es / [n]o " , name, sum); fflush(stdout);
    tui_progress("waiting for your answer: y allows this call, n declines it");
    struct termios raw = T.cooked; raw.c_lflag &= ~(ICANON | ISIG | ECHO); raw.c_cc[VMIN] = 1; raw.c_cc[VTIME] = 0; tcsetattr(0, TCSANOW, &raw);
    unsigned char c = 0; bool yes = false;
    for (;;) { ssize_t k = read(0, &c, 1); if (k < 0 && errno == EINTR) continue; if (k != 1) break; if (c == 'y' || c == 'Y') { yes = true; break; } if (c == 'n' || c == 'N' || c == 3 || c == 27 || c == '\r' || c == '\n') break; }
    tcsetattr(0, TCSANOW, &T.noecho);
    printf("%s\n\n", yes ? OKC "allowed" RS : ERRC "declined" RS); fflush(stdout);
    tui_progress_clear();
    return yes;
}

/* ---------------- locked entry points ---------------- */
void tui_welcome(const char *const *lines, int n) { L(); welcome_(lines, n); U(); }
void tui_user(const char *text, int n_images) { L(); user_(text, n_images); U(); }
void tui_reply_begin(bool thinking) { L(); reply_begin_(thinking); U(); }
void tui_reply_text(const char *p, size_t n) { L(); reply_text_(p, n); U(); }
void tui_reply_end(int tokens, double seconds, bool stopped) { L(); reply_end_(tokens, seconds, stopped); U(); }
void tui_tool_result(const char *name, const char *args, const char *result, bool bad) { L(); tool_result_(name, args, result, bad); U(); }
bool tui_approve(const char *name, const char *args) { L(); const bool r = approve_(name, args); U(); return r; }
void tui_note(int kind, const char *fmt, ...) { char b[1200]; va_list ap; va_start(ap, fmt); vsnprintf(b, sizeof b, fmt, ap); va_end(ap); L(); note_(kind, b); U(); }
void tui_replay(const char *role, const char *text) {
    L();
    if (!strcmp(role, "user")) { user_(text, 0); U(); return; }
    const int width = R.width; memset(&R, 0, sizeof R); R.width = width ? width : 76; R.line_start = true;
    clear_prog();
    for (const char *c = text; *c; c++) answer_char((unsigned char)*c);
    if (R.llen) { const int k = R.llen; R.llen = 0; for (int i = 0; i < k; i++) inline_char((unsigned char)R.lead[i]); }
    if (R.star) { R.star = false; word_char('*'); }
    flush_word(); if (R.col) newline();
    if (R.code) fputs(RS DIM "  ╰─" RS "\n", stdout);
    fputs(RS "\n", stdout); fflush(stdout); U();
}
