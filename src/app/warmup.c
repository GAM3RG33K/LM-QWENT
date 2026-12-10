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
