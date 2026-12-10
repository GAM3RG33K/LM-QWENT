/* The screen of lmq warm-up (see warmup.h). */
#include "warmup.h"

#include <stdio.h>
#include <string.h>

typedef struct { char *p; size_t cap, len; int lines; bool color; } sb;

static void put(sb *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
#include <stdarg.h>
static void put(sb *b, const char *fmt, ...) {
    if (b->len + 1 >= b->cap) return;
    va_list ap; va_start(ap, fmt); const int k = vsnprintf(b->p + b->len, b->cap - b->len, fmt, ap); va_end(ap);
    if (k > 0) b->len += (size_t)k < b->cap - b->len ? (size_t)k : b->cap - b->len - 1;
}
static const char *C(const sb *b, const char *code) { return b->color ? code : ""; }
#define RST "\033[0m"
#define BOLD "\033[1m"
#define DIM "\033[2m"
#define RED "\033[31m"
#define GREEN "\033[32m"
#define YELLOW "\033[33m"
#define CYAN "\033[36m"

static void clock_str(char *o, size_t cap, double secs) { if (secs < 0) secs = 0; const int t = (int)(secs + 0.5); if (t >= 3600) snprintf(o, cap, "%d:%02d:%02d", t / 3600, (t / 60) % 60, t % 60); else snprintf(o, cap, "%02d:%02d", t / 60, t % 60); }
static void count_str(char *o, size_t cap, size_t n) { if (n >= 1000000) snprintf(o, cap, "%zu,%03zu,%03zu", n / 1000000, (n / 1000) % 1000, n % 1000); else if (n >= 1000) snprintf(o, cap, "%zu,%03zu", n / 1000, n % 1000); else snprintf(o, cap, "%zu", n); }

static void bar(sb *b, double frac, int width, const char *fill_color) {
    if (frac < 0) frac = 0; if (frac > 1) frac = 1;
    const int full = (int)(frac * width + 1e-9);
    put(b, "%s", C(b, fill_color));
    for (int i = 0; i < full; i++) put(b, "█");
    put(b, "%s%s", C(b, RST), C(b, DIM));
    for (int i = full; i < width; i++) put(b, "░");
    put(b, "%s", C(b, RST));
}

static void rule(sb *b, int width) { put(b, "%s", C(b, DIM)); for (int i = 0; i < width; i++) put(b, "─"); put(b, "%s\n", C(b, RST)); b->lines++; }

int wu_frame(const wu_state *s, double now, int width, bool color, char *out, size_t cap) {
    sb b = { out, cap, 0, 0, color }; out[0] = 0;
    if (width < 60) width = 60; if (width > 100) width = 100;
    const int inner = width - 2;
    char a[32], c[32], d[32], e[32];

    /* header */
    put(&b, "\n %sLM-QWENT%s  %swarm-up%s", C(&b, BOLD CYAN), C(&b, RST), C(&b, BOLD), C(&b, RST));
    { const int used = 1 + 10 + 2 + 7; const int ml = (int)strlen(s->model); const int pad = width - used - ml - 1; for (int i = 0; i < pad; i++) put(&b, " "); put(&b, "%s%s%s", C(&b, DIM), s->model, C(&b, RST)); }
    put(&b, "\n"); b.lines += 2; rule(&b, width);

    int found = 0; for (int i = 0; i < s->ntools; i++) if (s->tools[i].installed) found++;
    put(&b, " %sTools%s    ", C(&b, DIM), C(&b, RST));
    for (int i = 0; i < s->ntools; i++) {
        const wu_tool *t = &s->tools[i];
        if (t->installed) put(&b, "%s✔%s %s%s%s %s%s%s   ", C(&b, GREEN), C(&b, RST), C(&b, BOLD), t->name, C(&b, RST), C(&b, DIM), t->version, C(&b, RST));
        else put(&b, "%s✘ %s (not installed)%s   ", C(&b, RED), t->name, C(&b, RST));
    }
    put(&b, "\n"); b.lines++;
    put(&b, " %sFound%s    %d of %d supported tools\n", C(&b, DIM), C(&b, RST), found, s->ntools); b.lines++;

    /* overall */
    double frac = s->todo > 0 ? (double)s->finished / s->todo : 1.0;
    if (s->cur >= 0 && s->todo > 0 && s->total > 0) frac += ((double)(s->done < s->total ? s->done : s->total) / (double)s->total) / s->todo;
    if (frac > 1) frac = 1;
    clock_str(a, sizeof a, now - s->t_start);
    put(&b, " %sOverall%s  ", C(&b, DIM), C(&b, RST)); bar(&b, frac, inner - 44 > 20 ? 30 : 20, GREEN);
    put(&b, "  %d / %d tools   %selapsed %s%s\n", s->finished, s->todo, C(&b, DIM), a, C(&b, RST)); b.lines++;
    rule(&b, width);

    /* current tool */
    if (s->cur >= 0) {
        const wu_tool *t = &s->tools[s->cur];
        put(&b, " %s▶ %s%s %s%s%s", C(&b, BOLD CYAN), t->name, C(&b, RST), C(&b, DIM), t->version, C(&b, RST));
        const char *kind = s->update ? "update of the existing snapshot" : "new snapshot";
        { const int used = 3 + (int)strlen(t->name) + 1 + (int)strlen(t->version); const int kl = (int)strlen(kind); for (int i = 0; i < width - used - kl - 2; i++) put(&b, " "); }
        put(&b, "%s%s%s\n", C(&b, YELLOW), kind, C(&b, RST)); b.lines++;
        put(&b, "   %sStatus%s    %s\n", C(&b, DIM), C(&b, RST), s->phase); b.lines++;
        if (s->total > 0) {
            count_str(a, sizeof a, s->total); count_str(c, sizeof c, s->done < s->total ? s->done : s->total);
            put(&b, "   %sPrompt%s    %s tokens to read%s\n", C(&b, DIM), C(&b, RST), a, s->from ? " (the first part comes from the cache)" : ""); b.lines++;
            const double pf = (double)(s->done < s->total ? s->done : s->total) / (double)s->total;
            put(&b, "   %sPrefill%s   ", C(&b, DIM), C(&b, RST)); bar(&b, pf, inner - 44 > 20 ? 30 : 20, CYAN);
            put(&b, "  %3d%%   %s / %s\n", (int)(pf * 100 + 0.5), c, a); b.lines++;
            const double el = now - s->t_cur_start;
            clock_str(d, sizeof d, el);
            if (s->rate > 0.5 && s->total > s->done) { const double eta = (double)(s->total - s->done) / s->rate; clock_str(e, sizeof e, eta); put(&b, "   %sSpeed%s     %.0f tok/s   %sETA%s %s   %selapsed%s %s\n", C(&b, DIM), C(&b, RST), s->rate, C(&b, DIM), C(&b, RST), e, C(&b, DIM), C(&b, RST), d); }
            else if (s->rate > 0.5) put(&b, "   %sSpeed%s     %.0f tok/s   %selapsed%s %s\n", C(&b, DIM), C(&b, RST), s->rate, C(&b, DIM), C(&b, RST), d);
            else put(&b, "   %sSpeed%s     measuring…   %selapsed%s %s\n", C(&b, DIM), C(&b, RST), C(&b, DIM), C(&b, RST), d);
            b.lines++;
        } else {
            clock_str(d, sizeof d, now - s->t_cur_start);
            put(&b, "   %sElapsed%s   %s\n", C(&b, DIM), C(&b, RST), d); b.lines++;
        }
        rule(&b, width);
    }

    /* finished tools */
    for (int i = 0; i < s->nres; i++) {
        const wu_result *r = &s->res[i]; clock_str(d, sizeof d, r->secs); count_str(a, sizeof a, r->tokens);
        if (r->ok) put(&b, " %s✔%s %s%-9s%s %s%-10s%s %-22s %9s tokens   %s\n", C(&b, GREEN), C(&b, RST), C(&b, BOLD), r->name, C(&b, RST), C(&b, DIM), r->version, C(&b, RST), r->kind, a, d);
        else put(&b, " %s✘ %-9s %-10s %s%s\n", C(&b, RED), r->name, r->version, r->kind, C(&b, RST));
        b.lines++;
    }
    if (s->cur < 0 && s->finished >= s->todo && s->todo > 0) { put(&b, "\n %sDone.%s Start a tool with %slmq launch <tool>%s; its first request now finds the system prompt ready.\n", C(&b, BOLD GREEN), C(&b, RST), C(&b, BOLD), C(&b, RST)); b.lines += 2; }
    return b.lines;
}

static void head(sb *b, int width, const char *cmd, const char *right) {
    put(b, "\n %sLM-QWENT%s  %s%s%s", C(b, BOLD CYAN), C(b, RST), C(b, BOLD), cmd, C(b, RST));
    const int used = 1 + 10 + 2 + (int)strlen(cmd), rl = (int)strlen(right), pad = width - used - rl - 1;
    for (int i = 0; i < pad; i++) put(b, " ");
    put(b, "%s%s%s\n", C(b, DIM), right, C(b, RST)); b->lines += 2; rule(b, width);
}

int wu_load_frame(char *out, size_t cap, int width, bool color, const char *cmd, const char *model, const char *stage, uint64_t done, uint64_t total, double elapsed, const char *note) {
    sb b = { out, cap, 0, 0, color }; out[0] = 0; if (width < 60) width = 60; if (width > 100) width = 100;
    char a[32]; clock_str(a, sizeof a, elapsed);
    head(&b, width, cmd, model);
    put(&b, " %sLoading%s   %s\n", C(&b, DIM), C(&b, RST), stage); b.lines++;
    if (total > 0) { const double f = (double)done / (double)total; put(&b, " %sProgress%s  ", C(&b, DIM), C(&b, RST)); bar(&b, f, 30, CYAN); put(&b, "  %3d%%   %llu / %llu\n", (int)(f * 100 + 0.5), (unsigned long long)done, (unsigned long long)total); b.lines++; }
    put(&b, " %sElapsed%s   %s", C(&b, DIM), C(&b, RST), a);
    if (note && note[0]) put(&b, "      %s%s%s", C(&b, DIM), note, C(&b, RST));
    put(&b, "\n"); b.lines++; rule(&b, width);
    return b.lines;
}

int wu_request_frame(char *out, size_t cap, int width, bool color, const char *cmd, const char *who, size_t total, size_t from, size_t done, double rate, double elapsed, const char *note) {
    sb b = { out, cap, 0, 0, color }; out[0] = 0; if (width < 60) width = 60; if (width > 100) width = 100;
    char a[32], c[32], d[32], e[32];
    head(&b, width, cmd, who);
    if (done > total) done = total; if (from > total) from = total;
    const size_t span = total > from ? total - from : 1, got = done > from ? done - from : 0;
    count_str(a, sizeof a, total);
    put(&b, " %sPrompt%s    %s tokens", C(&b, DIM), C(&b, RST), a);
    if (from) { count_str(c, sizeof c, from); put(&b, "  %s(%s restored from the cache)%s", C(&b, DIM), c, C(&b, RST)); }
    put(&b, "\n"); b.lines++;
    const double f = total > from ? (double)got / (double)span : 1.0;
    count_str(c, sizeof c, got); count_str(d, sizeof d, total > from ? total - from : 0);
    put(&b, " %sPrefill%s   ", C(&b, DIM), C(&b, RST)); bar(&b, f, 30, CYAN); put(&b, "  %3d%%   %s / %s read\n", (int)(f * 100 + 0.5), c, d); b.lines++;
    clock_str(e, sizeof e, elapsed);
    if (rate > 0.5 && total > done) { char g[32]; clock_str(g, sizeof g, (double)(total - done) / rate); put(&b, " %sSpeed%s     %.0f tok/s   %sETA%s %s   %selapsed%s %s\n", C(&b, DIM), C(&b, RST), rate, C(&b, DIM), C(&b, RST), g, C(&b, DIM), C(&b, RST), e); }
    else if (rate > 0.5) put(&b, " %sSpeed%s     %.0f tok/s   %selapsed%s %s\n", C(&b, DIM), C(&b, RST), rate, C(&b, DIM), C(&b, RST), e);
    else put(&b, " %sSpeed%s     measuring…   %selapsed%s %s\n", C(&b, DIM), C(&b, RST), C(&b, DIM), C(&b, RST), e);
    b.lines++;
    if (note && note[0]) { put(&b, " %s%s%s\n", C(&b, DIM), note, C(&b, RST)); b.lines++; }
    rule(&b, width);
    return b.lines;
}

void wu_draw(FILE *f, const char *frame, int lines, int *prev_lines) {
    if (*prev_lines) fprintf(f, "\033[%dA\r", *prev_lines);
    for (const char *p = frame, *e; *p; p = e + 1) { e = strchr(p, '\n'); if (!e) { fputs(p, f); break; } fwrite(p, 1, (size_t)(e - p), f); fputs("\033[K\n", f); }
    fputs("\033[J", f); fflush(f); *prev_lines = lines;
}
void wu_clear(FILE *f, int *prev_lines) { if (*prev_lines) { fprintf(f, "\033[%dA\r\033[J", *prev_lines); fflush(f); *prev_lines = 0; } }

int wu_setup_frame(char *out, size_t cap, int width, bool color, const wu_step *steps, int n, const char *file, uint64_t done, uint64_t total, double rate, double elapsed, double total_elapsed) {
    sb b = { out, cap, 0, 0, color }; out[0] = 0; if (width < 60) width = 60; if (width > 100) width = 100;
    char a[32], c[32]; clock_str(a, sizeof a, total_elapsed);
    head(&b, width, "setup --auto", a);
    for (int i = 0; i < n; i++) {
        const wu_step *t = &steps[i];
        const char *icon = t->state == 2 ? "✔" : t->state == 1 ? "▶" : t->state == 3 ? "✘" : t->state == 4 ? "–" : "○";
        const char *col = t->state == 2 ? GREEN : t->state == 1 ? BOLD CYAN : t->state == 3 ? RED : DIM;
        put(&b, " %s%s%s %-34s %s%s%s\n", C(&b, col), icon, C(&b, RST), t->label, C(&b, DIM), t->note, C(&b, RST)); b.lines++;
    }
    if (file && file[0] && total > 0) {
        const double f = (double)done / (double)total;
        put(&b, "\n   %s%s%s\n", C(&b, BOLD), file, C(&b, RST)); b.lines += 2;
        put(&b, "   "); bar(&b, f, 30, CYAN);
        snprintf(c, sizeof c, "%.2f / %.2f GB", (double)done / 1e9, (double)total / 1e9);
        put(&b, "  %3d%%   %s\n", (int)(f * 100 + 0.5), c); b.lines++;
        if (rate > 1e5) { char e[32]; clock_str(e, sizeof e, (double)(total - done) / rate); put(&b, "   %.1f MB/s   %sETA%s %s   %selapsed%s %s\n", rate / 1e6, C(&b, DIM), C(&b, RST), e, C(&b, DIM), C(&b, RST), (clock_str(a, sizeof a, elapsed), a)); }
        else { clock_str(a, sizeof a, elapsed); put(&b, "   measuring…   %selapsed%s %s\n", C(&b, DIM), C(&b, RST), a); }
        b.lines++;
    }
    rule(&b, width);
    return b.lines;
}
