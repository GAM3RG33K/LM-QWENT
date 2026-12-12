/* lmq: command-line front end.
 *   lmq info  MODEL_DIR
 *   lmq chat  MODEL_DIR [options] PROMPT
 * MODEL_DIR holds the shards, directly or in a UD-IQ1_S or UD-IQ4_XS subdirectory.
 * The full-depth run pages ~22 GB of weights from SSD through the page cache and
 * is slow on this CPU-only engine; run it with other heavy apps closed. */
#include <dirent.h>
#include <errno.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <mach/mach.h>

#include "agent.h"
#include "chat.h"
#include "linear.h"
#include "model.h"
#include "attn.h"
#include "http.h"
#include "budget.h"
#include "mtl.h"
#include "vision.h"
#include "tui.h"
#include "sessions.h"
#include "sampler.h"
#include "snapshots.h"
#include "serve.h"
#include "warmup.h"
#include "update.h"
#include "setup.h"
#include "launch.h"
#include "modelfile.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

static size_t phys_footprint(void) {
    task_vm_info_data_t info; mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) != KERN_SUCCESS) return 0;
    return (size_t)info.phys_footprint;
}

static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

static size_t find_shards(const char *dir, char **paths, size_t max) {
    char sub[1024]; snprintf(sub, sizeof sub, "%s/UD-IQ1_S", dir);
    DIR *d = opendir(sub); const char *base = sub;
    if (!d) { snprintf(sub, sizeof sub, "%s/UD-IQ4_XS", dir); d = opendir(sub); base = sub; }
    if (!d) { d = opendir(dir); base = dir; }
    if (!d) return 0;
    size_t n = 0; struct dirent *e;
    while ((e = readdir(d)) && n < max) {
        size_t l = strlen(e->d_name);
        if (l > 5 && !strcmp(e->d_name + l - 5, ".gguf") && strncmp(e->d_name, "mmproj", 6)) {
            paths[n] = malloc(strlen(base) + l + 2); sprintf(paths[n], "%s/%s", base, e->d_name); n++;
        }
    }
    closedir(d);
    qsort(paths, n, sizeof *paths, cmp_str);
    return n;
}

/* prints complete UTF-8 sequences only; keeps an incomplete tail for the next token */
typedef struct { unsigned char pend[8]; size_t n; } utf8out;
static void emit(utf8out *u, const char *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (u->n == sizeof u->pend) { fwrite(u->pend, 1, u->n, stdout); u->n = 0; } /* never expected: malformed run */
        u->pend[u->n++] = (unsigned char)p[i];
    }
    size_t cut = u->n;
    for (size_t k = 1; k <= 3 && k <= u->n; k++) {
        unsigned char c = u->pend[u->n - k];
        if ((c & 0xc0) == 0x80) continue;
        size_t need = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1;
        if (need > k) cut = u->n - k;
        break;
    }
    fwrite(u->pend, 1, cut, stdout);
    memmove(u->pend, u->pend + cut, u->n - cut); u->n -= cut;
}

/* Tool permission levels: 1 ask before every call, 2 ask only for dangerous tools, 3 full access (never ask). */
enum { PERM_ASK = 1, PERM_DANGEROUS = 2, PERM_YOLO = 3 };
static const char *perm_name(int p) { return p == PERM_YOLO ? "full access (yolo)" : p == PERM_DANGEROUS ? "ask for dangerous tools" : "always ask"; }
static int perm_parse(const char *v) { return !strcmp(v, "ask") || !strcmp(v, "1") ? PERM_ASK : !strcmp(v, "dangerous") || !strcmp(v, "2") ? PERM_DANGEROUS : !strcmp(v, "yolo") || !strcmp(v, "full") || !strcmp(v, "3") ? PERM_YOLO : 0; }
/* Safe tools only compute, or read inside the workspace; writing files, running commands, the network and outside servers (configured and MCP tools) are dangerous. */
static bool tool_is_dangerous(const char *tool) {
    static const char *safe[] = { "calculator", "current_time", "read_file", "list_dir", "glob", "grep" };     /* read-only, inside the workspace */
    for (size_t i = 0; i < sizeof safe / sizeof *safe; i++) if (!strcmp(tool, safe[i])) return false;
    return true;
}
static bool approve_tool(void *ctx, const char *tool, const char *args) {
    const int perm = ctx ? *(const int *)ctx : PERM_ASK;
    if (perm == PERM_YOLO || (perm == PERM_DANGEROUS && !tool_is_dangerous(tool))) { if (tui_active()) tui_progress("running %s…", tool); return true; }
    if (tui_active()) { const bool ok = tui_approve(tool, args); if (ok) tui_progress("running %s…", tool); return ok; }
    fprintf(stderr, "\nThe model wants to run %s %s\nAllow? [y/N] ", tool, args); fflush(stderr);
    char line[16]; if (!fgets(line, sizeof line, stdin)) return false;
    return line[0] == 'y' || line[0] == 'Y';
}
static void show_tool(void *ctx, const char *tool, const char *args, const char *result, bool bad) {
    (void)ctx; if (tui_active()) { tui_tool_result(tool, args, result, bad); return; }
    char shown[301]; snprintf(shown, sizeof shown, "%s", result);
    fprintf(stderr, "[tool %s%s] %s -> %s%s\n", tool, bad ? " failed" : "", args, shown, strlen(result) > 300 ? "..." : "");
}

static int g_panel_lines;            /* height of the prompt screen on stderr, 0 when none */
/* One-line live status on stderr: phase, bar, count, rate, ETA, memory, expert-cache hit rate. */
static void status(const lmq_model *m, const char *phase, long done, long total, double t0, bool final_line) {
    const double el = now() - t0, rate = el > 0 ? (double)done / el : 0, eta = rate > 0 && total > done ? (double)(total - done) / rate : 0;
    if (tui_active()) { if (total > 8) tui_progress("reading the prompt · %ld/%ld tokens · %ld%% · %.0f tok/s · %dm%02ds left", done, total, total ? 100 * done / total : 0, rate, (int)eta / 60, (int)eta % 60); return; }
    if (!strcmp(phase, "prefill") && total > 1024 && isatty(2) && !getenv("NO_PANEL")) {             /* a long prompt: the same screen as lmq serve and lmq warm-up */
        char *buf = malloc(8192);
        if (buf) {
            int w = 80; { struct winsize ws; if (ioctl(2, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) w = ws.ws_col; }
            const int lines = wu_request_frame(buf, 8192, w - 1, !getenv("NO_COLOR"), "chat", "your prompt", (size_t)total, 0, (size_t)done, rate, el, NULL);
            wu_draw(stderr, buf, lines, &g_panel_lines); free(buf); return;
        }
    }
    lmq_model_stats st = lmq_model_get_stats(m);
    const double hit = st.cache_hits + st.cache_misses ? 100.0 * (double)st.cache_hits / (double)(st.cache_hits + st.cache_misses) : 0;
    char bar[25]; const int fill = total > 0 ? (int)(24 * done / total) : 0;
    for (int i = 0; i < 24; i++) bar[i] = i < fill ? '#' : '.'; bar[24] = 0;
    fprintf(stderr, "\r\033[K[%-7s %s] %ld/%ld %3ld%%  %.2f tok/s  elapsed %.0fs  eta %dm%02ds  mem %.1f GB  experts hit %.0f%%%s",
            phase, bar, done, total, total ? 100 * done / total : 0, rate, el, (int)eta / 60, (int)eta % 60, (double)phys_footprint() / 1e9, hit, final_line ? "\n" : "");
    fflush(stderr);
}

/* the part of a reply after its thinking block */
static const char *answer_of(const char *reply) {
    const char *e = strstr(reply, "</think>"); const char *a = e ? e + 8 : reply;
    while (*a == '\n' || *a == ' ') a++;
    return a;
}

static void usage(void) {
    fprintf(stderr, "usage: lmq setup                                   (asks for the model folder and defaults once, saves an lmq-modelfile)\n"
                    "       lmq chat [MODEL_DIR] [PROMPT] ...             (without arguments: an interactive chat from the lmq-modelfile)\n"
                    "       lmq serve [MODEL_DIR] ...                     (OpenAI/Anthropic/Responses server from the lmq-modelfile)\n"
                    "       common: --modelfile FILE  --setup  --no-modelfile\n"
                    "       lmq info MODEL_DIR\n"
                    "       lmq update [--check]                           (upgrades lmq through Homebrew: GAM3RG33K/tap/lmq)\n"
                    "       lmq --version\n"
                    "       lmq warm-up [pi|opencode|claude|codex]...      (reads each installed tool's system prompt once and saves its snapshot, so the first real session starts in seconds)\n"
                    "       lmq launch pi|opencode|claude|codex [--model DIR] [--port N] [-- CLIENT ARGS]   (starts lmq serve and runs the agent against it; lmq launch --list)\n"
                    "       lmq serve MODEL_DIR [--host IP] [--port N] [--api-key KEY] [--context N] [--ram-gb N] [--kv-bits 8|16] [--effort xhigh|high|low] [--no-think] [--temp T] [--top-k K] [--top-p P] [--max-tokens N] [--no-snap] [--no-checkpoint] [--experts N] [--cache-route on|off|SKIP,MARGIN] [--prefill-block 1024|2048]\n"
                    "       lmq chat MODEL_DIR [--system TEXT] [--max-tokens N] [--temp T] [--top-k K] [--top-p P] [--seed S]\n"
                    "                           [--effort xhigh|high|low|off] [--no-think] [--interactive|-i] [--context N] [--ram-fraction 0.45..0.5 | --ram-gb N] [--kv-bits 8|16] [--os-cache on|off] [--gpu] [--ggml-compat]\n                           [--kv-dir DIR] [--kv-resident PAGES]\n                           [--mmproj FILE --image FILE ... [--image-tokens N]]\n                           [--video FILE [--video-frames N] [--video-tokens N]]\n                           [--no-batch] [--exact-dot] [--cpu] [--expert-cache-mb N] [--experts N] [--cache-route on|off|SKIP,MARGIN] [--prefill-block 1024|2048] [--tools] [--tools-config FILE] [--yes-tools] [--max-rounds N] PROMPT\n");
}


/* ---- interactive setup menu and in-chat commands ---- */

/* Chat default system prompt (about 110 tokens): an assistant that is also a careful coding agent. "/system none" or --system none removes it. */
static char k_default_system[2600];
/* The chat's identity and working rules (about 150 tokens). Built once the model is open so it can name the checkpoint. */
static void build_default_system(const char *model, const char *quant, const char *workspace, const char *also) {
    snprintf(k_default_system, sizeof k_default_system,
        "You are LM-QWENT Chat, an AI assistant and coding agent powered by the %s model (%s quantization), running entirely on the user's Mac with no cloud service. "
        "When asked who or what you are, say you are LM-QWENT Chat powered by %s; you are not Claude, ChatGPT or any other hosted assistant. "
        "Answer directly and concisely. For code: write correct, minimal, working code; read files and run tools before changing things; explain what you changed and why in a few lines; say when you are unsure instead of guessing. "
        "Use tools when they help (files, search, shell, web search, calculator, current time) and never invent tool results. Ask one short question when a request is ambiguous. "
        "The workspace is %s (relative paths and commands start there); file tools may also use absolute paths under %s.",
        model, quant, model, workspace ? workspace : ".", also && also[0] ? also : "the workspace only");
}

typedef struct {
    int set;                    /* bit flags of what the menu changed: 1 think, 2 effort, 4 temp, 8 max tokens, 16 mmproj, 32 system, 64 tools */
    int tools, perm;
    int think; char effort[16]; float temp; int max_tokens; char mmproj[512]; char system[2048];
} menu_t;

static void read_text(const char *prompt, char *out, size_t cap) {
    fprintf(stderr, "%s", prompt); fflush(stderr);
    if (!fgets(out, (int)cap, stdin)) { out[0] = 0; return; }
    size_t l = strlen(out); while (l && (out[l - 1] == '\n' || out[l - 1] == '\r')) out[--l] = 0;
}

/* Text menu shown before the model loads (the settings that decide what is loaded and reserved). Enter on an empty line starts. */
static void startup_menu(lmq_model_options *mopt, menu_t *mt) {
    int think = 1; char effort[16] = "low"; float temp = 0.7f; int maxt = 32768; uint32_t ctx = mopt->max_context ? mopt->max_context : 131072; char mm[512] = ""; char sys[2048] = ""; double ram = 0; int tools = 1, perm = PERM_ASK;
    for (;;) {
        fprintf(stderr, "\n  LM-QWENT chat setup  (type a number to change it, Enter to start)\n"
                        "   1) thinking          %s\n   2) effort            %s   (xhigh | high | low | off | default)\n   3) temperature       %.2f\n   4) max reply tokens  %d\n"
                        "   5) context window    %u tokens   (more = more memory; 131072 needs a few GB)\n   6) memory budget     %s\n"
                        "   7) vision            %s   (the 0.9 GB image encoder is loaded only while an image is read, then freed)\n   8) system prompt     %s\n   9) tools             %s   (built-in tools; each call asks you first)\n  10) KV cache          %s   (8-bit halves the memory of long contexts; 16 = half precision)\n  11) permissions       %s   (ask | dangerous | yolo)\n",
                think ? "on" : "off", effort, temp, maxt, ctx, ram > 0 ? "set" : "default (about 46% of RAM)", mm[0] ? mm : "off", !sys[0] ? "default (assistant and coding agent)" : !strcmp(sys, "none") ? "none" : "custom", tools ? "on" : "off", lmq_attn_kv_q8() ? "8-bit" : "16-bit", perm_name(perm));
        char in[64]; read_text("  > ", in, sizeof in);
        if (!in[0]) break;
        char v[2048];
        switch (atoi(in)) {
        case 1: read_text("  thinking on or off: ", v, sizeof v); think = strcmp(v, "off") != 0; mt->set |= 1; break;
        case 2: read_text("  effort (xhigh, high, low, off, default): ", v, sizeof v); snprintf(effort, sizeof effort, "%s", v[0] ? v : "default"); mt->set |= 2; break;
        case 3: read_text("  temperature (0 = greedy): ", v, sizeof v); temp = (float)atof(v); mt->set |= 4; break;
        case 4: read_text("  max reply tokens: ", v, sizeof v); if (atoi(v) > 0) maxt = atoi(v); mt->set |= 8; break;
        case 5: read_text("  context window in tokens (e.g. 8192, 32768, 131072): ", v, sizeof v); if (strtoul(v, NULL, 10) >= 512) ctx = (uint32_t)strtoul(v, NULL, 10); break;
        case 6: read_text("  memory budget in GB (2 to 12, empty = default): ", v, sizeof v);
                if (!v[0]) { ram = 0; break; }
                { (void)lmq_mtl_available(); const double gb = strtod(v, NULL); const uint64_t cap = (uint64_t)(gb * 1e9), mem75 = lmq_budget_cap_from_fraction(0.5) / 2 * 3, rec = lmq_mtl_recommended_bytes();
                  if (cap < 2000000000ull || (mem75 && cap > mem75) || (rec && cap > rec)) fprintf(stderr, "  not accepted (2 GB up to 75%% of memory / Metal's working set)\n"); else { ram = gb; lmq_budget_set_cap(cap); } }
                break;
        case 7: read_text("  path of the vision projector (mmproj .gguf), empty = off: ", mm, sizeof mm); mt->set |= 16; break;
        case 8: read_text("  system prompt (empty = the default, \"none\" = no system prompt): ", sys, sizeof sys); mt->set |= 32; break;
        case 9: read_text("  tools on or off: ", v, sizeof v); tools = !strcmp(v, "on"); mt->set |= 64; break;
        case 11: read_text("  permissions (ask = before every tool call, dangerous = only for network/file/shell tools, yolo = never ask): ", v, sizeof v); if (perm_parse(v)) perm = perm_parse(v); else fprintf(stderr, "  not accepted\n"); break;
        case 10: read_text("  KV cache bits (8 or 16): ", v, sizeof v); if (atoi(v) == 8) lmq_attn_set_kv_q8(true); else if (atoi(v) == 16) lmq_attn_set_kv_q8(false); break;
        default: fprintf(stderr, "  unknown choice\n");
        }
    }
    mopt->max_context = ctx; mt->tools = tools; mt->perm = perm; mt->think = think; snprintf(mt->effort, sizeof mt->effort, "%s", effort); mt->temp = temp; mt->max_tokens = maxt; snprintf(mt->mmproj, sizeof mt->mmproj, "%s", mm); snprintf(mt->system, sizeof mt->system, "%s", sys);
    mt->set |= 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128;      /* the menu's values win over command-line defaults */
}


typedef struct {
    lmq_sampler *sm; const char **effort; int *think; int *max_tokens; const char **system; char **system_own; int *reset; const char **mmproj;
    char queue[8][1024]; int nq; int *perm;
    char resume[64]; const char *sid;              /* /resume ID waiting for the next message; the current session id */
} chat_cs;

/* Runs one slash command. Returns 1 to quit, 0 when handled. */
static int chat_command(chat_cs *c, char *line, lmq_model *m, uint32_t window, size_t used) {
    char *arg = strchr(line, ' '); if (arg) { *arg++ = 0; while (*arg == ' ') arg++; } else arg = line + strlen(line);
    const char *cmd = line;
    if (!strcmp(cmd, "/quit")) return 1;
    if (!strcmp(cmd, "/help")) { fprintf(stderr,
        "  /think on|off        thinking before the answer (next message)\n  /effort xhigh|high|low|off|default\n  /temp T   /top-k K   /top-p P   /seed S   /max N (reply tokens)\n"
        "  /system TEXT|default|none   new system prompt (starts a new conversation at your next message)\n  /reset               forget the conversation\n"
        "  /vision PATH|off     image encoder file (loaded only while an image is read)\n  /image PATH          attach an image to your next message\n"
        "  /sessions  /session  /resume ID   saved chats: list, this one, continue another\n  /permissions ask|dangerous|yolo   tool approval level\n  /thinking show|hide  show the model's thinking text or only a summary line\n  /status  /stats      settings, context use, memory and cache numbers\n  /quit\n"); return 0; }
    if (!strcmp(cmd, "/think")) { if (!strcmp(arg, "on")) *c->think = 1; else if (!strcmp(arg, "off")) *c->think = 0; else { fprintf(stderr, "  /think on|off\n"); return 0; } fprintf(stderr, "  thinking %s\n", arg); return 0; }
    if (!strcmp(cmd, "/effort")) { if (!strcmp(arg, "default") || !arg[0]) *c->effort = NULL; else if (!strcmp(arg, "xhigh") || !strcmp(arg, "high") || !strcmp(arg, "low") || !strcmp(arg, "off")) { static char eb[16]; snprintf(eb, sizeof eb, "%s", arg); *c->effort = eb; } else { fprintf(stderr, "  /effort xhigh|high|low|off|default\n"); return 0; } fprintf(stderr, "  effort %s%s\n", *c->effort ? *c->effort : "default", *c->think == 0 ? " (used when thinking is on)" : ""); return 0; }
    if (!strcmp(cmd, "/temp")) { c->sm->temp = (float)atof(arg); fprintf(stderr, "  temperature %.2f\n", c->sm->temp); return 0; }
    if (!strcmp(cmd, "/top-k")) { c->sm->top_k = atoi(arg); fprintf(stderr, "  top-k %d\n", c->sm->top_k); return 0; }
    if (!strcmp(cmd, "/top-p")) { c->sm->top_p = (float)atof(arg); fprintf(stderr, "  top-p %.2f\n", c->sm->top_p); return 0; }
    if (!strcmp(cmd, "/seed")) { lmq_rng_seed(strtoull(arg, NULL, 10)); fprintf(stderr, "  seed set\n"); return 0; }
    if (!strcmp(cmd, "/max")) { if (atoi(arg) > 0) *c->max_tokens = atoi(arg); fprintf(stderr, "  max reply tokens %d\n", *c->max_tokens); return 0; }
    if (!strcmp(cmd, "/system")) { free(*c->system_own); *c->system_own = NULL; if (!arg[0] || !strcmp(arg, "default")) *c->system = k_default_system; else if (!strcmp(arg, "none")) *c->system = NULL; else { *c->system_own = strdup(arg); *c->system = *c->system_own; } *c->reset = 1; fprintf(stderr, "  system prompt %s; applies from your next message, which starts a new conversation\n", !*c->system ? "removed" : *c->system == k_default_system ? "set to the default" : "set"); return 0; }
    if (!strcmp(cmd, "/sessions")) {
        lmq_session_info list[15]; const int n = lmq_sessions_list(list, 15, NULL);
        if (!n) { fprintf(stderr, "  no saved sessions yet\n"); return 0; }
        for (int i = 0; i < n; i++) fprintf(stderr, "  %s  %s  %3d msgs  %s\n", list[i].id, list[i].updated, list[i].n_messages, list[i].title);
        fprintf(stderr, "  /resume ID (or a unique start of it) continues one; this chat is %s\n", c->sid ? c->sid : "not saved");
        return 0;
    }
    if (!strcmp(cmd, "/session")) { fprintf(stderr, "  session %s · resume it later with: lmq chat MODEL -i --resume %s\n", c->sid ? c->sid : "?", c->sid ? c->sid : "ID"); return 0; }
    if (!strcmp(cmd, "/resume")) {
        if (!arg[0]) { fprintf(stderr, "  /resume ID   (/sessions lists them)\n"); return 0; }
        lmq_conv *tmp = lmq_conv_new(); lmq_session_info info; char full[64], err[200];
        if (!tmp || !lmq_sessions_load(arg, tmp, &info, full, sizeof full, err, sizeof err)) { fprintf(stderr, "  %s\n", tmp ? err : "out of memory"); lmq_conv_free(tmp); return 0; }
        lmq_conv_free(tmp);
        snprintf(c->resume, sizeof c->resume, "%s", full); *c->reset = 1;
        fprintf(stderr, "  session %s (%d messages, %s) is loaded with your next message\n", full, info.n_messages, info.title);
        return 0;
    }
    if (!strcmp(cmd, "/thinking")) { if (!strcmp(arg, "show")) tui_set_show_thinking(true); else if (!strcmp(arg, "hide")) tui_set_show_thinking(false); else { fprintf(stderr, "  /thinking show|hide   (now: %s)\n", tui_show_thinking() ? "shown" : "hidden"); return 0; } fprintf(stderr, "  thinking text %s\n", tui_show_thinking() ? "shown" : "hidden (a one-line summary stays)"); return 0; }
    if (!strcmp(cmd, "/permissions")) { const int p = perm_parse(arg); if (!p) { fprintf(stderr, "  /permissions ask|dangerous|yolo   (now: %s)\n", perm_name(*c->perm)); return 0; } *c->perm = p; fprintf(stderr, "  tool permissions: %s%s\n", perm_name(p), p == PERM_YOLO ? " -- every tool call runs without asking" : ""); return 0; }
    if (!strcmp(cmd, "/reset")) { *c->reset = 1; fprintf(stderr, "  the conversation is cleared at your next message\n"); return 0; }
    if (!strcmp(cmd, "/vision")) { static char mb[512]; if (!strcmp(arg, "off") || !arg[0]) { *c->mmproj = NULL; fprintf(stderr, "  vision off (no image encoder is loaded)\n"); } else { FILE *f = fopen(arg, "rb"); if (!f) { fprintf(stderr, "  cannot open %s\n", arg); return 0; } fclose(f); snprintf(mb, sizeof mb, "%s", arg); *c->mmproj = mb; fprintf(stderr, "  vision on: %s\n", mb); } return 0; }
    if (!strcmp(cmd, "/image")) {
        if (!*c->mmproj) { fprintf(stderr, "  vision is off: /vision PATH-to-mmproj first\n"); return 0; }
        if (c->nq >= 8) { fprintf(stderr, "  at most 8 images per message\n"); return 0; }
        FILE *f = fopen(arg, "rb"); if (!f) { fprintf(stderr, "  cannot open %s\n", arg); return 0; } fclose(f);
        snprintf(c->queue[c->nq++], sizeof c->queue[0], "%s", arg); fprintf(stderr, "  image queued (%d); it goes with your next message\n", c->nq); return 0;
    }
    if (!strcmp(cmd, "/status") || !strcmp(cmd, "/stats")) {
        lmq_model_stats st = lmq_model_get_stats(m);
        fprintf(stderr, "  thinking %s, effort %s, temperature %.2f, top-k %d, top-p %.2f, max reply %d tokens\n  context %zu of %u tokens used; vision %s; footprint %.0f MB; expert cache hits %llu misses %llu\n",
                *c->think == 0 ? "off" : "on", *c->effort ? *c->effort : "default", c->sm->temp, c->sm->top_k, c->sm->top_p, *c->max_tokens, used, window, *c->mmproj ? "on" : "off", (double)phys_footprint() / 1e6,
                (unsigned long long)st.cache_hits, (unsigned long long)st.cache_misses);
        return 0;
    }
    fprintf(stderr, "  unknown command (try /help)\n"); return 0;
}

/* Reads the next message, running slash commands as they come. Returns 0 at end of input or /quit. */
static int next_user_line(chat_cs *c, lmq_model *m, uint32_t window, size_t used, char *line, size_t cap) {
    for (;;) {
        size_t l;
        if (tui_active()) {
            char st[400]; snprintf(st, sizeof st, "thinking %s · effort %s · temp %.2f · vision %s · tools: %s · /help",
                     *c->think == 0 ? "off" : "on", *c->effort ? *c->effort : "default", c->sm->temp, *c->mmproj ? "on" : "off", *c->perm == PERM_YOLO ? "YOLO" : *c->perm == PERM_DANGEROUS ? "ask if dangerous" : "always ask"); tui_set_status(st);
            int r = tui_read_line(line, cap);
            if (r == 0) return 0;
            if (r == 2) continue;
            l = strlen(line);
            if (line[0] != '/') tui_user(line, c->nq);
        } else {
            fprintf(stderr, "\n> "); fflush(stderr);
            if (!fgets(line, (int)cap, stdin)) return 0;
            l = strlen(line); while (l && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = 0;
            if (!l) continue;                            /* an empty line is ignored; /quit or end of input leaves */
        }
        if (line[0] == '/') {
            if (tui_active()) { tui_command_echo(line); tui_command_output_begin(); }
            const int q = chat_command(c, line, m, window, used);
            if (tui_active()) tui_command_output_end();
            if (q) return 0;
            continue;
        }
        return 1;
    }
}

/* Encodes image files on demand: the 0.9 GB projector is opened for the call and freed again. Returns the number encoded, or -1 (nothing kept). */
static int encode_images(const char *mmproj, char queue[][1024], int nq, int image_tokens, uint32_t embd, lmq_vision_image *out, uint32_t *extra, int room) {
    if (nq > room) { fprintf(stderr, "too many images in the conversation\n"); return -1; }
    char err[256]; lmq_vision *vis = lmq_vision_open(mmproj, err, sizeof err);
    if (!vis) { fprintf(stderr, "vision: %s\n", err); return -1; }
    if ((uint32_t)lmq_vision_embd_dim(vis) != embd) { fprintf(stderr, "vision: projector width does not match the model\n"); lmq_vision_free(vis); return -1; }
    int n = 0;
    for (int k = 0; k < nq; k++) {
        FILE *f = fopen(queue[k], "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", queue[k]); goto fail; }
        fseek(f, 0, SEEK_END); long fl = ftell(f); fseek(f, 0, SEEK_SET);
        void *buf = fl > 0 && fl < (256l << 20) ? malloc((size_t)fl) : NULL;
        if (!buf || fread(buf, 1, (size_t)fl, f) != (size_t)fl) { fprintf(stderr, "cannot read %s\n", queue[k]); free(buf); fclose(f); goto fail; }
        fclose(f);
        int iw, ih; uint8_t *rgb = lmq_image_decode(buf, (size_t)fl, &iw, &ih); free(buf);
        if (!rgb) { fprintf(stderr, "cannot decode %s as an image\n", queue[k]); goto fail; }
        double tv = now(); memset(&out[n], 0, sizeof out[n]);
        if (!lmq_vision_encode(vis, rgb, iw, ih, image_tokens, &out[n], err, sizeof err)) { fprintf(stderr, "vision: %s\n", err); free(rgb); goto fail; }
        free(rgb);
        fprintf(stderr, "image %s: %dx%d -> %d tokens in %.1f s\n", queue[k], iw, ih, out[n].n_tokens, now() - tv);
        *extra += (uint32_t)out[n].n_tokens - 1; n++;
    }
    lmq_vision_free(vis); return n;
fail:
    for (int k = 0; k < n; k++) { *extra -= (uint32_t)out[k].n_tokens - 1; lmq_vision_image_free(&out[k]); }
    lmq_vision_free(vis); return -1;
}


/* Tokens that continue a session after tool results, without re-rendering history: the template text for [conversation + results] minus the text for
 * [conversation], with a marker in place of each result so that result text is encoded as plain text (a tool result can never inject special tokens).
 * Returns the token count, or -1 when the template output is not a plain extension (the caller then renders the whole conversation). */
static int64_t build_tool_tail(const lmq_tokenizer *tok, const lmq_chat_msg *msgs, size_t n, size_t ntools, const lmq_chat_opts *opts, int32_t *out, size_t cap) {
    if (!ntools || ntools >= n || ntools > 16) return -1;
    const size_t base = n - ntools; int64_t ret = -1;
    size_t tcap = 8u << 20; char *A = malloc(tcap), *B = malloc(tcap); lmq_chat_msg *tmp = malloc(n * sizeof *tmp); char mk[16][32]; char *plain_res[16];
    if (!A || !B || !tmp) goto done;
    memcpy(tmp, msgs, n * sizeof *tmp);
    for (size_t i = 0; i < ntools; i++) { snprintf(mk[i], sizeof mk[i], "@@LMQ_TOOL_%zu@@", i); plain_res[i] = (char *)(uintptr_t)msgs[base + i].content; tmp[base + i].content = mk[i]; }
    lmq_chat_opts oa = *opts, ob = *opts; oa.add_generation_prompt = false; ob.add_generation_prompt = true;
    int64_t la = lmq_chat_render_text(msgs, base, &oa, A, tcap), lb = lmq_chat_render_text(tmp, n, &ob, B, tcap);
    if (la < 0 || lb < la || (size_t)lb >= tcap || memcmp(A, B, (size_t)la)) goto done;
    {
        const char *t = B + la; const char *pre = (la >= 11 && !memcmp(A + la - 11, "<|im_end|>\n", 11)) ? "<|im_end|>\n" : "";
        char *text = malloc(strlen(pre) + strlen(t) + 1); if (!text) goto done; sprintf(text, "%s%s", pre, t);
        size_t used = 0; const char *cur = text;
        for (size_t i = 0; i <= ntools; i++) {
            const char *at = i < ntools ? strstr(cur, mk[i]) : cur + strlen(cur);
            if (!at) { free(text); goto done; }
            int64_t k = lmq_tokenizer_encode(tok, cur, (size_t)(at - cur), true, out + used, cap - used);
            if (k < 0) { free(text); goto done; }
            used += (size_t)k;
            if (i < ntools) {
                const char *res = plain_res[i] ? plain_res[i] : ""; k = lmq_tokenizer_encode_plain(tok, res, strlen(res), out + used, cap - used);
                if (k < 0) { free(text); goto done; }
                used += (size_t)k; cur = at + strlen(mk[i]);
            }
        }
        free(text); ret = (int64_t)used;
    }
done:
    free(A); free(B); free(tmp); return ret;
}


/* ---- prompt-prefix snapshots on disk: the state after the system prompt and tool block, restored instead of re-read ---- */
/* ---- loading feed ---- */
typedef struct { double t0; const char *cmd; int lines; } load_ui;
static void load_progress(void *ctx, const char *stage, uint64_t done, uint64_t total) {
    load_ui *u = ctx; char *buf = malloc(8192); if (!buf) return;
    int w = 80; { struct winsize ws; if (ioctl(2, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) w = ws.ws_col; }
    const int lines = wu_load_frame(buf, 8192, w - 1, !getenv("NO_COLOR"), u->cmd, "Qwen4-35B-A3B", stage, done, total, now() - u->t0, NULL);
    wu_draw(stderr, buf, lines, &u->lines); free(buf);
}
/* memory the machine can give right now; a machine that is already swapping loads slowly (a 200 s load was seen at 3 GB of swap) */
static void memory_preflight(void) {
    struct xsw_usage sw; size_t n = sizeof sw; vm_statistics64_data_t vs; mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    double swap_gb = 0, avail_gb = 0;
    if (sysctlbyname("vm.swapusage", &sw, &n, NULL, 0) == 0) swap_gb = (double)sw.xsu_used / 1e9;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &cnt) == KERN_SUCCESS) avail_gb = (double)(vs.free_count + vs.inactive_count + vs.purgeable_count) * (double)vm_page_size / 1e9;
    fprintf(stderr, "  memory: %.1f GB available right now, %.1f GB of swap in use\n", avail_gb, swap_gb);
    if (swap_gb > 2.0) fprintf(stderr, "  warning: the system is already swapping heavily; loading can take minutes. Closing other apps first helps.\n");
}

/* sets the engine memory budget in GB; false when the value is outside 2 GB .. 75% of memory / Metal's working set */
static bool set_ram_gb(double gb) {
    (void)lmq_mtl_available();
    const uint64_t cap = (uint64_t)(gb * 1e9), mem75 = lmq_budget_cap_from_fraction(0.5) / 2 * 3, rec = lmq_mtl_recommended_bytes();
    if (cap < 2000000000ull || (mem75 && cap > mem75) || (rec && cap > rec)) return false;
    lmq_budget_set_cap(cap); return true;
}

/* --cache-route / modelfile cache_route: on (0.15,1.5), off, or SKIP[,MARGIN] */
static bool apply_cache_route(const char *v) {
    float a = 0.15f, b = 1.5f;
    if (!strcmp(v, "off")) a = 0;
    else if (strcmp(v, "on") && (sscanf(v, "%f,%f", &a, &b) < 1 || a < 0 || a > 1 || b < 0)) return false;
    lmq_set_cache_route(a, b);
    return true;
}
/* --prefill-block / modelfile prefill_block: 1024 or 2048 tokens */
static unsigned g_req_pblock = 1024;
static bool apply_prefill_block_n(unsigned n) {
    if (n != 1024 && n != 2048) return false;
    lmq_set_prefill_block(n); g_req_pblock = n;
    return true;
}
static bool apply_prefill_block(const char *v) { return apply_prefill_block_n((unsigned)strtoul(v, NULL, 10)); }

int main(int argc, char **argv) {
    lmq_rng_randomize();                           /* sampling differs from run to run; --seed N (or a request's "seed") makes it repeatable */
    if (argc >= 2 && (!strcmp(argv[1], "--version") || !strcmp(argv[1], "-V") || !strcmp(argv[1], "version"))) { printf("%s\n", lmq_version_string()); return 0; }
    if (argc >= 2 && !strcmp(argv[1], "update")) return lmq_update(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "setup")) { const int rc = lmq_setup(argc, argv); if (rc != LMQ_SETUP_FORM) return rc; }
    if (argc >= 2 && !strcmp(argv[1], "launch")) return lmq_launch(argc, argv);
    if (argc >= 2 && (!strcmp(argv[1], "warm-up") || !strcmp(argv[1], "warmup") || !strcmp(argv[1], "warm"))) return lmq_warm(argc, argv);
    if (argc < 2) { usage(); return 2; }
    const char *cmd = argv[1];
    const bool is_serve = !strcmp(cmd, "serve"), is_chat = !strcmp(cmd, "chat"), is_setup = !strcmp(cmd, "setup");
    if (!is_serve && !is_chat && !is_setup && strcmp(cmd, "info")) { usage(); return 2; }
    /* MODEL_DIR is optional now: the lmq-modelfile remembers it. A first argument counts as the folder only when it is one. */
    int opt0 = 2; const char *dir = NULL;
    if (argc >= 3 && argv[2][0] != '-') {
        struct stat dst;
        if (!stat(argv[2], &dst) && S_ISDIR(dst.st_mode)) { dir = argv[2]; opt0 = 3; }
        else if (argv[2][0] == '/' || argv[2][0] == '~' || argv[2][0] == '.') { fprintf(stderr, "%s is not a folder\n", argv[2]); return 2; }
        else if (!is_chat) { usage(); return 2; }
    }
    lmq_modelfile mf; lmq_modelfile_defaults(&mf); bool have_mf = false, menu_flag = false;
    {
        const char *mf_arg = NULL; bool setup = is_setup, no_mf = false;
        for (int i = opt0; i < argc; i++) {
            if (!strcmp(argv[i], "--modelfile") && i + 1 < argc) mf_arg = argv[++i];
            else if (!strcmp(argv[i], "--setup")) setup = true;
            else if (!strcmp(argv[i], "--no-modelfile")) no_mf = true;
            else if (!strcmp(argv[i], "--menu")) menu_flag = true;
        }
        if (!no_mf) {
            char mfpath[1100], merr[300]; bool exists = false;
            lmq_modelfile_find(mf_arg, mfpath, sizeof mfpath, &exists);
            if (exists) { if (!lmq_modelfile_load(mfpath, &mf, merr, sizeof merr)) { fprintf(stderr, "%s\n", merr); return 1; } have_mf = true; }
            if ((setup || !exists) && (is_chat || is_serve || is_setup)) {
                const bool tty = isatty(0) && isatty(2);
                if (tty) {
                    if (dir && !exists) snprintf(mf.model_dir, sizeof mf.model_dir, "%s", dir);
                    if (!lmq_modelfile_form(&mf, mfpath, is_serve)) return 1;
                    if (!lmq_modelfile_save(mfpath, &mf, merr, sizeof merr)) { fprintf(stderr, "%s\n", merr); return 1; }
                    fprintf(stderr, "  saved %s; next time just run `lmq %s`.\n\n", mfpath, is_serve ? "serve" : "chat"); have_mf = true;
                } else if (is_setup) { fprintf(stderr, "lmq setup needs a terminal\n"); return 2; }
            }
        }
        if (is_setup) return 0;
    }
    if (!dir && have_mf && mf.model_dir[0]) dir = mf.model_dir;
    if (!dir) { fprintf(stderr, "no model folder: run `lmq setup` once in a terminal, or pass MODEL_DIR (lmq %s MODEL_DIR)\n", cmd); return 2; }
    char *paths[8]; size_t np = find_shards(dir, paths, 8);
    if (np == 0) { fprintf(stderr, "no .gguf shards found in %s\n", dir); return 1; }
    char msg[512];
    double t0 = now();
    bool exact = false, cpu_only = false;
    lmq_model_options mopt = { 0, 0, false, false, 0, false, NULL, 0, 0 };
    if (is_chat || is_serve) lmq_attn_set_kv_q8(true);
    if ((is_chat || is_serve) && have_mf) {
        if (mf.context) mopt.max_context = mf.context;
        lmq_attn_set_kv_q8(mf.kv_bits != 16);
        if (mf.ram_gb > 0 && !set_ram_gb(mf.ram_gb)) fprintf(stderr, "modelfile: ram_gb %g is outside the allowed range; using the default budget\n", mf.ram_gb);
        if (mf.cache_route[0] && !apply_cache_route(mf.cache_route)) fprintf(stderr, "modelfile: cache_route %s is not on, off or SKIP,MARGIN; leaving it off\n", mf.cache_route);
        if (mf.prefill_block && !apply_prefill_block_n(mf.prefill_block)) fprintf(stderr, "modelfile: prefill_block %u is not 1024 or 2048; using 1024\n", mf.prefill_block);
    }          /* chat defaults: 8-bit KV cache, 131072-token window (command-line flags override) */
    for (int i = opt0; i < argc; i++) {
        if (!strcmp(argv[i], "--context") && i + 1 < argc) mopt.max_context = (uint32_t)strtoul(argv[i + 1], NULL, 10);
        if (!strcmp(argv[i], "--ram-fraction") && i + 1 < argc) { uint64_t cap = lmq_budget_cap_from_fraction(strtod(argv[i + 1], NULL)); if (!cap) { fprintf(stderr, "--ram-fraction must be between 0.45 and 0.5\n"); return 2; } lmq_budget_set_cap(cap); }
        if (!strcmp(argv[i], "--os-cache") && i + 1 < argc) lmq_model_set_os_cache(strcmp(argv[i + 1], "off") != 0);
        if (!strcmp(argv[i], "--ram-gb") && i + 1 < argc) {      /* explicit budget in GB, for long contexts; may exceed the 45-50% default but never Metal's recommended working set or 75% of memory */
            (void)lmq_mtl_available(); const double gb = strtod(argv[i + 1], NULL); const uint64_t cap = (uint64_t)(gb * 1e9), mem75 = lmq_budget_cap_from_fraction(0.5) / 2 * 3, rec = lmq_mtl_recommended_bytes();
            if (cap < 2000000000ull || (mem75 && cap > mem75) || (rec && cap > rec)) { fprintf(stderr, "--ram-gb must be between 2 and %.1f (75%% of memory, Metal working set %.1f)\n", (double)(rec && rec < mem75 ? rec : mem75) / 1e9, (double)rec / 1e9); return 2; }
            lmq_budget_set_cap(cap);
        }
        if (!strcmp(argv[i], "--kv-bits") && i + 1 < argc) { if (atoi(argv[i + 1]) == 8) lmq_attn_set_kv_q8(true); else if (atoi(argv[i + 1]) == 16) lmq_attn_set_kv_q8(false); else { fprintf(stderr, "--kv-bits 8 or 16\n"); return 2; } }
        if (!strcmp(argv[i], "--gpu")) mopt.use_gpu = true;
        if (!strcmp(argv[i], "--cpu")) cpu_only = true;
        if (!strcmp(argv[i], "--expert-cache-mb") && i + 1 < argc) mopt.expert_cache_bytes = strtoull(argv[i + 1], NULL, 10) << 20;
        if (!strcmp(argv[i], "--ggml-compat")) mopt.ggml_compat = true;
        if (!strcmp(argv[i], "--kv-dir") && i + 1 < argc) mopt.kv_ssd_dir = argv[i + 1];
        if (!strcmp(argv[i], "--kv-resident") && i + 1 < argc) mopt.kv_resident_pages = (uint32_t)strtoul(argv[i + 1], NULL, 10);
        if (!strcmp(argv[i], "--mtp")) mopt.use_mtp = true;
        if (!strcmp(argv[i], "--cache-route") && i + 1 < argc && !apply_cache_route(argv[i + 1])) { fprintf(stderr, "--cache-route takes on, off or SKIP[,MARGIN] (for example 0.15,1.5)\n"); return 2; }
        if (!strcmp(argv[i], "--prefill-block") && i + 1 < argc && !apply_prefill_block(argv[i + 1])) { fprintf(stderr, "--prefill-block takes 1024 or 2048\n"); return 2; }
        if (!strcmp(argv[i], "--experts") && i + 1 < argc) { const long v = strtol(argv[i + 1], NULL, 10); if (v < 1 || v > 64) { fprintf(stderr, "--experts takes a number of routed experts per token (1 to the checkpoint's count)\n"); return 2; } mopt.experts_used = (uint32_t)v; }
        if (!strcmp(argv[i], "--exact-dot")) exact = true;
    }
    if ((!strcmp(cmd, "chat") || is_serve) && !mopt.max_context) mopt.max_context = 131072;
    menu_t mt; memset(&mt, 0, sizeof mt);
    if (is_chat && menu_flag && isatty(0)) startup_menu(&mopt, &mt);      /* the old per-run menu, on request (--menu); the modelfile form replaces it by default */
    lmq_set_exact_dot(exact); lmq_set_qdot(!exact);     /* default: integer dots as llama.cpp; --exact-dot: float activations, all-double accumulation */
    if (!cpu_only && !mopt.kv_ssd_dir && !exact && !mopt.ggml_compat && !mopt.use_mtp) mopt.use_gpu = true;      /* Metal is the default engine; --cpu, --kv-dir, --mtp and --exact-dot use the CPU path */
    load_ui lui = { now(), is_serve ? "serve" : "chat", 0 };
    const bool live_ui = (!strcmp(cmd, "chat") || is_serve) && isatty(2);
    if (live_ui) { memory_preflight(); lmq_model_set_progress(load_progress, &lui); }
    lmq_model *m = lmq_model_open_ex((const char *const *)paths, np, &mopt, msg, sizeof msg);
    lmq_model_set_progress(NULL, NULL); if (live_ui) wu_clear(stderr, &lui.lines);
    if (!m) { fprintf(stderr, "cannot open model: %s\n", msg); return 1; }
    fprintf(stderr, "model ready in %.2f s (%zu shards, %u layers, vocab %u, context window %u); footprint %.0f MB\n",
            now() - t0, np, lmq_model_layers(m), lmq_model_vocab(m), lmq_model_window(m), (double)phys_footprint() / 1e6);
    if (g_req_pblock > 1024) {
        if (lmq_model_prefill_block(m) == g_req_pblock) fprintf(stderr, "prompt blocks of %u tokens (borrow %u expert-cache slots while a long prompt is read)\n", g_req_pblock, lmq_model_prefill_block_slots(m));
        else fprintf(stderr, "prompt blocks stay at 1024 tokens: %u-token blocks would need more than a third of the expert cache (GPU engine only)\n", g_req_pblock);
    }

    if (is_chat && dir) {
        char sd[1100], canon[1100]; size_t nt = 0; long nw = 0;
        if (lmq_snap_dir_path(NULL, sd, sizeof sd) && !lmq_warmup_status(sd, lmq_snap_canon(dir, canon, sizeof canon), &nt, &nw))
            fprintf(stderr, "note: no warm-up on record for this model. A long system prompt (a coding tool's, for instance) is read in full the first time, about 2 to 3 minutes;\n      `lmq warm-up` prepares the supported tools once. Chat works without it.\n");
    }
    if (!strcmp(cmd, "info")) {
        lmq_session *s = lmq_session_new(m);
        printf("session state %.1f MB, tokenizer %.1f MB\n", s ? (double)lmq_session_bytes(s) / 1e6 : 0.0, (double)lmq_tokenizer_bytes(lmq_model_tokenizer(m)) / 1e6);
        lmq_session_free(s); lmq_model_close(m);
        return 0;
    }
    if (is_serve) {
        lmq_serve_config sc = { "127.0.0.1", 8080, NULL, { 0.7f, 20, 0.95f }, 32768, 1, "low", true, true, NULL, NULL };
        char canon[1100]; sc.model_dir = lmq_snap_canon(dir, canon, sizeof canon);
        if (have_mf) {
            sc.host = mf.host; sc.port = mf.port; sc.sampler = (lmq_sampler){ mf.temp, mf.top_k, mf.top_p }; sc.max_tokens = mf.max_tokens; sc.think = mf.think;
            sc.effort = strcmp(mf.effort, "default") && strcmp(mf.effort, "off") ? mf.effort : "low";
        }
        for (int i = opt0; i < argc; i++) {
            if (!strcmp(argv[i], "--host") && i + 1 < argc) sc.host = argv[++i];
            else if (!strcmp(argv[i], "--port") && i + 1 < argc) sc.port = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--api-key") && i + 1 < argc) sc.api_key = argv[++i];
            else if (!strcmp(argv[i], "--temp") && i + 1 < argc) sc.sampler.temp = (float)atof(argv[++i]);
            else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) sc.sampler.top_k = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) sc.sampler.top_p = (float)atof(argv[++i]);
            else if (!strcmp(argv[i], "--seed") && i + 1 < argc) lmq_rng_seed(strtoull(argv[++i], NULL, 10));
            else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) sc.max_tokens = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--effort") && i + 1 < argc) sc.effort = argv[++i];
            else if (!strcmp(argv[i], "--no-think")) sc.think = 0;
            else if (!strcmp(argv[i], "--modelfile") && i + 1 < argc) i++;
            else if (!strcmp(argv[i], "--setup") || !strcmp(argv[i], "--no-modelfile") || !strcmp(argv[i], "--menu")) { }
            else if (!strcmp(argv[i], "--no-snap")) sc.snapshots = false;
            else if (!strcmp(argv[i], "--no-checkpoint")) sc.checkpoints = false;
            else if (!strcmp(argv[i], "--snap-dir") && i + 1 < argc) sc.snap_dir = argv[++i];
            else if ((!strcmp(argv[i], "--context") || !strcmp(argv[i], "--kv-bits") || !strcmp(argv[i], "--ram-gb") || !strcmp(argv[i], "--os-cache") || !strcmp(argv[i], "--ram-fraction") || !strcmp(argv[i], "--expert-cache-mb") || !strcmp(argv[i], "--experts") || !strcmp(argv[i], "--cache-route") || !strcmp(argv[i], "--prefill-block")) && i + 1 < argc) i++;     /* read before the model opened */
            else if (!strcmp(argv[i], "--gpu") || !strcmp(argv[i], "--cpu")) { }
            else { fprintf(stderr, "serve: unknown option %s\n", argv[i]); usage(); return 2; }
        }
        const int rc = lmq_serve(m, &sc); lmq_model_close(m); return rc;
    }
    if (strcmp(cmd, "chat")) { usage(); return 2; }

    const char *system = k_default_system, *prompt = NULL, *effort = "low", *tools_config = NULL; int max_tokens = 32768, no_tools_flag = 0, tools_flag = 0; int snap_on = 1, no_tui = 0, perm = PERM_ASK, no_search = 0; const char *workspace = NULL, *searxng = NULL;
    static const char *allow_dirs[16] = { "/Users" }; int n_allow = 1, allow_set = 0;
    const char *resume_arg = NULL; int continue_last = 0, no_save = 0; static char sid[64] = "";      /* saved-session id of this chat */      /* folders the file tools may use besides the workspace (default: every user's home) */ const char *snap_dir = NULL; int no_think = 0, no_batch = 0, use_tools = 0, max_rounds = INT_MAX, interactive = 0; const char *mmproj = NULL, *img_files[8], *video_file = NULL; int n_img_files = 0, image_tokens = 256, video_frames = 8, video_tokens = 512; lmq_sampler sm = { 0, 40, 0.95f };
    if (have_mf) {                          /* the modelfile supplies the defaults; command-line flags below override them */
        if (!mf.system[0]) system = k_default_system; else if (!strcmp(mf.system, "none")) system = NULL; else system = mf.system;
        effort = strcmp(mf.effort, "default") ? mf.effort : NULL;
        max_tokens = mf.max_tokens; sm.temp = mf.temp; sm.top_k = mf.top_k; sm.top_p = mf.top_p; no_think = !mf.think;
        if (!mf.tools) no_tools_flag = 1;
        { const int pp = perm_parse(mf.permissions); if (pp) perm = pp; }
        if (mf.mmproj[0]) mmproj = mf.mmproj;
    }
    for (int i = opt0; i < argc; i++) {
        if (!strcmp(argv[i], "--system") && i + 1 < argc) { system = argv[++i]; if (!strcmp(system, "none")) system = NULL; }
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) sm.temp = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) sm.top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top-p") && i + 1 < argc) sm.top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) lmq_rng_seed(strtoull(argv[++i], NULL, 10));
        else if (!strcmp(argv[i], "--effort") && i + 1 < argc) { effort = argv[++i]; if (!strcmp(effort, "default")) effort = NULL; }
        else if (!strcmp(argv[i], "--no-think")) no_think = 1;
        else if (!strcmp(argv[i], "--no-batch")) no_batch = 1;
        else if (!strcmp(argv[i], "--interactive") || !strcmp(argv[i], "-i")) interactive = 1;
        else if (!strcmp(argv[i], "--no-menu") || !strcmp(argv[i], "--menu") || !strcmp(argv[i], "--setup") || !strcmp(argv[i], "--no-modelfile")) { /* read before the model loads */ }
        else if (!strcmp(argv[i], "--modelfile") && i + 1 < argc) i++;
        else if (!strcmp(argv[i], "--no-tui")) no_tui = 1;
        else if (!strcmp(argv[i], "--no-snap")) snap_on = 0;
        else if (!strcmp(argv[i], "--snap-dir") && i + 1 < argc) snap_dir = argv[++i];
        else if (!strcmp(argv[i], "--tools")) { use_tools = 1; tools_flag = 1; }
        else if (!strcmp(argv[i], "--no-tools")) no_tools_flag = 1;
        else if (!strcmp(argv[i], "--workspace") && i + 1 < argc) workspace = argv[++i];
        else if (!strcmp(argv[i], "--allow-dir") && i + 1 < argc) { if (!allow_set) { n_allow = 0; allow_set = 1; } if (n_allow < 16) allow_dirs[n_allow++] = argv[++i]; else ++i; }
        else if (!strcmp(argv[i], "--workspace-only")) { n_allow = 0; allow_set = 1; }
        else if (!strcmp(argv[i], "--resume") && i + 1 < argc) resume_arg = argv[++i];
        else if (!strcmp(argv[i], "--continue")) continue_last = 1;
        else if (!strcmp(argv[i], "--no-save")) no_save = 1;
        else if (!strcmp(argv[i], "--searxng") && i + 1 < argc) searxng = argv[++i];
        else if (!strcmp(argv[i], "--no-search")) no_search = 1;
        else if (!strcmp(argv[i], "--tools-config") && i + 1 < argc) { tools_config = argv[++i]; use_tools = 1; tools_flag = 1; }
        else if (!strcmp(argv[i], "--yes-tools")) perm = PERM_YOLO;          /* same as --permissions yolo */
        else if (!strcmp(argv[i], "--permissions") && i + 1 < argc) { perm = perm_parse(argv[++i]); if (!perm) { fprintf(stderr, "--permissions ask|dangerous|yolo\n"); return 2; } }
        else if (!strcmp(argv[i], "--max-rounds") && i + 1 < argc) max_rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mmproj") && i + 1 < argc) mmproj = argv[++i];
        else if (!strcmp(argv[i], "--image") && i + 1 < argc) { if (n_img_files >= 8) { fprintf(stderr, "at most 8 images\n"); return 2; } img_files[n_img_files++] = argv[++i]; }
        else if (!strcmp(argv[i], "--video") && i + 1 < argc) video_file = argv[++i];
        else if (!strcmp(argv[i], "--video-frames") && i + 1 < argc) video_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--video-tokens") && i + 1 < argc) video_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--image-tokens") && i + 1 < argc) image_tokens = atoi(argv[++i]);
        else if ((!strcmp(argv[i], "--context") || !strcmp(argv[i], "--kv-bits") || !strcmp(argv[i], "--ram-gb") || !strcmp(argv[i], "--os-cache") || !strcmp(argv[i], "--ram-fraction") || !strcmp(argv[i], "--kv-dir") || !strcmp(argv[i], "--kv-resident") || !strcmp(argv[i], "--expert-cache-mb") || !strcmp(argv[i], "--experts") || !strcmp(argv[i], "--cache-route") || !strcmp(argv[i], "--prefill-block")) && i + 1 < argc) i++; /* read before the model opens */
        else if (!strcmp(argv[i], "--gpu") || !strcmp(argv[i], "--ggml-compat") || !strcmp(argv[i], "--mtp") || !strcmp(argv[i], "--exact-dot") || !strcmp(argv[i], "--cpu")) { /* read before the model opens */ }
        else if (argv[i][0] != '-' && !prompt) prompt = argv[i];
        else { usage(); return 2; }
    }
    if (!prompt && !interactive && isatty(0)) interactive = 1;      /* `lmq chat` alone is an interactive chat */
    static char cwd_buf[PATH_MAX]; if (!workspace) workspace = getcwd(cwd_buf, sizeof cwd_buf);
    { char where[1200] = ""; size_t k = 0; for (int i = 0; i < n_allow && k < sizeof where - 4; i++) k += (size_t)snprintf(where + k, sizeof where - k, "%s%s", i ? ", " : "", allow_dirs[i]);
      build_default_system(lmq_model_name(m), strrchr(dir, '/') ? strrchr(dir, '/') + 1 : dir, workspace, where); }
    static char first_line[65536];
    int think = no_think ? 0 : -1, reset_flag = 0; char *system_own = NULL;
    if (interactive && !tools_flag && !no_tools_flag) use_tools = 1;      /* chat default: the built-in tools on (each call asks first) */
    if (mt.set) {                                   /* what the setup menu chose */
        if (mt.set & 128) perm = mt.perm; if (mt.set & 64) use_tools = mt.tools; if (no_tools_flag) use_tools = 0; think = mt.think ? -1 : 0; effort = strcmp(mt.effort, "default") ? mt.effort : NULL; sm.temp = mt.temp; max_tokens = mt.max_tokens; mmproj = mt.mmproj[0] ? mt.mmproj : NULL; system = !mt.system[0] ? k_default_system : strcmp(mt.system, "none") ? mt.system : NULL;
    }
    if (interactive && !no_tui && isatty(0) && isatty(1) && isatty(2)) { char ttl[200]; snprintf(ttl, sizeof ttl, "LM-QWENT Chat · %s", lmq_model_name(m)); tui_start(ttl, NULL, lmq_model_window(m)); }
    else if (mt.set && isatty(2) && isatty(0)) {      /* plain screen: the setup menu and the loading feed give way to a header */
        fprintf(stderr, "\033[2J\033[H");
        fprintf(stderr, "  lmq chat   Qwen4 35B-A3B (%s)   context %u   %s\n  /help lists the commands, /quit leaves\n  ------------------------------------------------------------\n", strrchr(dir, '/') ? strrchr(dir, '/') + 1 : dir, lmq_model_window(m), lmq_attn_kv_q8() ? "KV 8-bit" : "KV 16-bit");
    }
    chat_cs cs = { &sm, &effort, &think, &max_tokens, &system, &system_own, &reset_flag, &mmproj, {{0}}, 0, &perm, "", NULL };

    lmq_toolset *ts = NULL; char **schemas = NULL; size_t ns = 0;
    if (use_tools) {
        char terr[300], *warn = NULL;
        if (tools_config) ts = lmq_toolset_from_config_file(tools_config, &warn, terr, sizeof terr);
        else {          /* chat default: file tools in the workspace (the current directory unless --workspace), a shell, web search through SearXNG when one answers */
            static const char *roots[1 + 16]; size_t nr = 0; if (workspace) roots[nr++] = workspace;
            for (int i = 0; i < n_allow && nr < 17; i++) roots[nr++] = allow_dirs[i];
            lmq_tools_config tc; memset(&tc, 0, sizeof tc); tc.allowed_roots = roots; tc.n_roots = nr; tc.allow_shell = true;
            if (!searxng && !no_search) { lmq_http_response hr; char he[128]; static const char *hh[] = { "Accept: application/json", NULL };
                if (lmq_http_request("GET", "http://localhost:8888/search?q=ping&format=json", hh, NULL, 0, 2, 65536, true, &hr, he, sizeof he)) { if (hr.status == 200) searxng = "http://localhost:8888"; lmq_http_free(&hr); } }
            tc.searxng_url = no_search ? NULL : searxng;
            ts = lmq_toolset_new(&tc); if (ts && !lmq_toolset_add_builtins(ts)) { lmq_toolset_free(ts); ts = NULL; snprintf(terr, sizeof terr, "cannot set up the built-in tools"); } }
        if (!ts) { fprintf(stderr, "tools: %s\n", terr); return 1; }
        if (warn) { fprintf(stderr, "tools: warning: %s", warn); free(warn); }
        schemas = lmq_toolset_schemas(ts, &ns);
        if (!(interactive && !no_tui && isatty(0) && isatty(1) && isatty(2))) fprintf(stderr, "tools: %zu available", lmq_toolset_count(ts)); if (!(interactive && !no_tui && isatty(0) && isatty(1) && isatty(2))) { for (size_t i = 0; i < lmq_toolset_count(ts); i++) fprintf(stderr, "%s%s", i ? ", " : " (", lmq_toolset_name(ts, i)); fprintf(stderr, ")\n"); }
    }

    if (tui_active()) tui_set_workspace(workspace);
    lmq_conv *resumed = NULL;
    if (interactive && (resume_arg || continue_last)) {     /* continue a saved chat: its messages are read again on the first turn */
        char rid[64] = ""; if (resume_arg) snprintf(rid, sizeof rid, "%s", resume_arg);
        else { lmq_session_info li[1]; if (lmq_sessions_list(li, 1, workspace) == 1) snprintf(rid, sizeof rid, "%s", li[0].id); }
        if (!rid[0]) { fprintf(stderr, "no saved session for this workspace\n"); return 1; }
        lmq_session_info info; char err[200]; resumed = lmq_conv_new();
        if (!resumed || !lmq_sessions_load(rid, resumed, &info, sid, sizeof sid, err, sizeof err)) { fprintf(stderr, "cannot resume: %s\n", err); return 1; }
    }
    if (interactive && !sid[0] && !no_save) lmq_sessions_new_id(sid, sizeof sid);
    cs.sid = sid[0] ? sid : NULL;
    if (tui_active()) {                       /* who, where, what is available */
        char l0[200], l1[1200], l2[1400], l3[200], l4[200]; char cwd2[PATH_MAX]; const char *ws = workspace ? workspace : getcwd(cwd2, sizeof cwd2);
        snprintf(l0, sizeof l0, "LM-QWENT Chat · powered by %s (%s) · running locally", lmq_model_name(m), strrchr(dir, '/') ? strrchr(dir, '/') + 1 : dir);
        { size_t k1 = (size_t)snprintf(l1, sizeof l1, "workspace    %s", ws ? ws : "?"); if (n_allow) { k1 += (size_t)snprintf(l1 + k1, sizeof l1 - k1, "  (files also under "); for (int i = 0; i < n_allow && k1 < sizeof l1 - 8; i++) k1 += (size_t)snprintf(l1 + k1, sizeof l1 - k1, "%s%s", i ? ", " : "", allow_dirs[i]); snprintf(l1 + k1, sizeof l1 - k1, ")"); } }
        size_t k = (size_t)snprintf(l2, sizeof l2, "tools        ");
        if (ts) { for (size_t i = 0; i < lmq_toolset_count(ts) && k < sizeof l2 - 40; i++) k += (size_t)snprintf(l2 + k, sizeof l2 - k, "%s%s", i ? ", " : "", lmq_toolset_name(ts, i)); snprintf(l2 + k, sizeof l2 - k, "  (%s)", perm == PERM_YOLO ? "full access: no questions" : perm == PERM_DANGEROUS ? "asks before writing, running or going online" : "asks before every call"); }
        else snprintf(l2 + k, sizeof l2 - k, "off");
        snprintf(l3, sizeof l3, "context      %u tokens · KV %s · thinking %s, effort %s", lmq_model_window(m), lmq_attn_kv_q8() ? "8-bit" : "16-bit", think == 0 ? "off" : "on", effort ? effort : "default");
        snprintf(l4, sizeof l4, "type a message · /help for commands · Ctrl-C stops a reply · Ctrl-D quits");
        char l5[200]; snprintf(l5, sizeof l5, "session      %s%s", sid[0] ? sid : "not saved (--no-save)", resumed ? "  (resumed)" : "  (resume later with --resume <id>, /sessions lists them)");
        const char *wl[] = { l0, l1, l2, l5, l3, l4 }; tui_welcome(wl, 6);
    }
    if (resumed) {                            /* show the saved conversation */
        size_t nm; const lmq_chat_msg *mm = lmq_conv_messages(resumed, &nm);
        for (size_t i = 0; i < nm; i++) {
            const lmq_chat_msg *x = &mm[i]; if (!x->role) continue;
            if (!strcmp(x->role, "user")) { if (tui_active()) tui_replay("user", x->content ? x->content : ""); else printf("\n> %s\n", x->content ? x->content : ""); }
            else if (!strcmp(x->role, "assistant") && x->content && x->content[0]) { if (tui_active()) tui_replay("assistant", x->content); else printf("%s\n", x->content); }
            else if (!strcmp(x->role, "tool") && tui_active()) {
                const char *nm2 = "tool", *ar = "{}";
                for (size_t k = i; k > 0; k--) { const lmq_chat_msg *y = &mm[k - 1]; for (size_t q = 0; q < y->n_tool_calls; q++) if (y->tool_calls[q].id && x->tool_call_id && !strcmp(y->tool_calls[q].id, x->tool_call_id)) { nm2 = y->tool_calls[q].name; ar = y->tool_calls[q].arguments ? y->tool_calls[q].arguments : "{}"; k = 1; break; } }
                tui_tool_result(nm2, ar, x->content ? x->content : "", false);
            }
        }
        if (tui_active()) tui_note(0, "resumed session %s · the conversation is read again with your next message", sid);
    }
    if (interactive && !prompt) {            /* the first message comes from the terminal (slash commands work before it) */
        if (!next_user_line(&cs, m, lmq_model_window(m), 0, first_line, sizeof first_line)) return 0;
        prompt = first_line; reset_flag = 0;
    }
    if (!prompt || max_tokens < 1 || max_rounds < 1) { usage(); return 2; }

    /* images: decode and encode up front, each becomes a block of embeddings fed in place of one <|image_pad|> */
    lmq_vision_image imgs[128]; memset(imgs, 0, sizeof imgs); char labels[128][40]; const char *label_ptr[128] = { 0 }; int n_imgs = 0; uint32_t img_extra = 0;
    if ((n_img_files || video_file) && !mmproj) { fprintf(stderr, "--image needs --mmproj FILE\n"); return 2; }
    if (n_img_files || video_file) {
        char verr[256]; lmq_vision *vis = lmq_vision_open(mmproj, verr, sizeof verr);
        if (!vis) { fprintf(stderr, "vision: %s\n", verr); return 1; }
        if ((uint32_t)lmq_vision_embd_dim(vis) != lmq_model_embd(m)) { fprintf(stderr, "vision: projector width %d does not match the model's %u\n", lmq_vision_embd_dim(vis), lmq_model_embd(m)); return 1; }
        for (int k = 0; k < n_img_files; k++) {
            FILE *f = fopen(img_files[k], "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", img_files[k]); return 1; }
            fseek(f, 0, SEEK_END); long fl = ftell(f); fseek(f, 0, SEEK_SET);
            void *buf = fl > 0 && fl < (256l << 20) ? malloc((size_t)fl) : NULL;
            if (!buf || fread(buf, 1, (size_t)fl, f) != (size_t)fl) { fprintf(stderr, "cannot read %s\n", img_files[k]); fclose(f); return 1; }
            fclose(f);
            int iw, ih; uint8_t *rgb = lmq_image_decode(buf, (size_t)fl, &iw, &ih); free(buf);
            if (!rgb) { fprintf(stderr, "cannot decode %s as an image\n", img_files[k]); return 1; }
            double tv = now();
            if (!lmq_vision_encode(vis, rgb, iw, ih, image_tokens, &imgs[n_imgs], verr, sizeof verr)) { fprintf(stderr, "vision: %s\n", verr); free(rgb); return 1; }
            free(rgb);
            fprintf(stderr, "image %s: %dx%d -> %d tokens (%dx%d) in %.1f s\n", img_files[k], iw, ih, imgs[n_imgs].n_tokens, imgs[n_imgs].grid_w, imgs[n_imgs].grid_h, now() - tv);
            img_extra += (uint32_t)imgs[n_imgs].n_tokens - 1; n_imgs++;
        }
        if (video_file) {
            int vw, vh, total; double fps;
            if (!lmq_video_info(video_file, &vw, &vh, &fps, &total)) { fprintf(stderr, "cannot read video %s\n", video_file); return 1; }
            /* mtmd sampling: 2 fps, 4..768 frames, at most the source frames; capped by --video-frames */
            int nf = (int)((double)total / fps * 2.0); if (nf < 4) nf = 4; if (nf > 768) nf = 768; if (nf > total) nf = total;
            if (video_frames > 0 && nf > video_frames) nf = video_frames;
            if (nf > 240) nf = 240;
            if (nf < 1) { fprintf(stderr, "video has no frames\n"); return 1; }
            int fw, fh; if (!lmq_vision_video_frame_size(vis, nf, vw, vh, video_tokens > 0 ? (int64_t)video_tokens * 2 * 1024 : 0, &fw, &fh)) { fprintf(stderr, "bad video size\n"); return 1; }
            double tv = now(); double sfps; int stotal;
            uint8_t **fr = lmq_video_frames(video_file, nf, fw, fh, &sfps, &stotal);
            if (!fr) { fprintf(stderr, "cannot decode frames of %s\n", video_file); return 1; }
            fprintf(stderr, "video %s: %dx%d %.1f fps %d frames; sampling %d frames at %dx%d (%d tokens per pair)\n", video_file, vw, vh, fps, total, nf, fw, fh, (fw / 32) * (fh / 32));
            const double step = nf > 1 ? (double)(total - 1) / (nf - 1) : 0.0;
            for (int g = 0; g * 2 < nf; g++) {
                if (n_imgs >= 128) { fprintf(stderr, "too many images and video groups\n"); return 1; }
                const int first = g * 2, last = first + 1 < nf ? first + 1 : nf - 1;
                snprintf(labels[n_imgs], sizeof labels[0], "<%.1f seconds>", (nearbyint(first * step) / fps + nearbyint(last * step) / fps) / 2.0);
                label_ptr[n_imgs] = labels[n_imgs];
                double tg = now();
                if (!lmq_vision_encode_group(vis, fr[first], first + 1 < nf ? fr[first + 1] : NULL, fw, fh, &imgs[n_imgs], verr, sizeof verr)) { fprintf(stderr, "vision: %s\n", verr); return 1; }
                fprintf(stderr, "\rvideo group %d/%d: %d tokens (%.1f s)", g + 1, (nf + 1) / 2, imgs[n_imgs].n_tokens, now() - tg);
                img_extra += (uint32_t)imgs[n_imgs].n_tokens - 1; n_imgs++;
            }
            fprintf(stderr, "\nvideo encoded in %.1f s\n", now() - tv);
            for (int k = 0; k < nf; k++) free(fr[k]);
            free(fr);
        }
        lmq_vision_free(vis);
    }
    if (cs.nq) { int got = encode_images(mmproj, cs.queue, cs.nq, image_tokens, (uint32_t)lmq_model_embd(m), imgs + n_imgs, &img_extra, 128 - n_imgs); cs.nq = 0; if (got < 0) return 1; n_imgs += got; }
    lmq_conv *conv = lmq_conv_new();
    if (system) lmq_conv_add(conv, "system", system);
    if (resumed) { size_t nm; const lmq_chat_msg *mm = lmq_conv_messages(resumed, &nm); for (size_t i = 0; i < nm; i++) if (mm[i].role && strcmp(mm[i].role, "system")) lmq_conv_add_msg(conv, &mm[i]); lmq_conv_free(resumed); resumed = NULL; }
    lmq_conv_add_images(conv, "user", prompt, (size_t)n_imgs, label_ptr);
    lmq_chat_opts opts = lmq_chat_default_opts();
    opts.reasoning_effort = effort; opts.enable_thinking = think;
    opts.tools = (const char *const *)schemas; opts.n_tools = ns;
    lmq_agent agent = { ts, approve_tool, &perm, show_tool, NULL, schemas, ns, 1000000 };      /* no practical cap on calls per reply */
    const lmq_tokenizer *tok = lmq_model_tokenizer(m);
    const uint32_t window = lmq_model_window(m), full = lmq_model_layers(m), V = lmq_model_vocab(m);
    int32_t *ids = malloc(window * sizeof *ids), *fed = malloc(window * sizeof *fed); size_t nfed = 0;
    float *logits = malloc((size_t)V * sizeof *logits), *scratch = malloc(4096 * sizeof *scratch); uint32_t *idx = malloc(4096 * sizeof *idx);
    char *reply = malloc(1 << 20);
    lmq_session *s = NULL;
    if (!ids || !fed || !logits || !scratch || !idx || !reply) { fprintf(stderr, "out of memory\n"); return 1; }
    const int32_t pad = lmq_tokenizer_find(tok, "<|image_pad|>", 13), stop = lmq_tokenizer_find(tok, "<|im_end|>", 10), eos = lmq_tokenizer_find(tok, "<|endoftext|>", 13);
    int exit_code = 0;

    char *pending_user = NULL; int phase = 0, budget_cap = 0, tool_rounds = 0; bool no_inplace = false; static char pq[8][1024]; int pq_n = 0;      /* phase 1: the model is writing a summary to compress the conversation; pending_user: the message that triggered it */
    int32_t *pending = NULL; size_t pending_n = 0;       /* interactive: the next turn's tokens, appended to what the session already holds */
    for (int round = 0; round < max_rounds || interactive; round++) {
        opts.reasoning_effort = think == 0 ? NULL : effort; opts.enable_thinking = think;     /* an effort needs thinking on */
        int64_t np_;
        if (pending_n) { memcpy(ids, fed, nfed * sizeof *ids); memcpy(ids + nfed, pending, pending_n * sizeof *ids); np_ = (int64_t)(nfed + pending_n); pending_n = 0; }
        else { size_t nm; const lmq_chat_msg *msgs = lmq_conv_messages(conv, &nm); np_ = lmq_chat_render(tok, msgs, nm, &opts, ids, window); }
        if (np_ < 0) { fprintf(stderr, "cannot render the conversation (error %lld; too long for the %u-token window?)\n", (long long)np_, window); if (interactive) goto turn_recover; exit_code = 1; break; }
        int budget = max_tokens; if ((uint32_t)np_ + img_extra + (uint32_t)budget > window) budget = (int)(window - (uint32_t)np_ - img_extra);
        if (budget_cap > 0) budget = budget_cap;          /* the summary may be longer than a normal reply limit */
        if ((uint32_t)np_ + img_extra >= window) budget = 0;
        if (budget < 1) { fprintf(stderr, "the conversation fills the context window\n"); if (interactive) goto turn_recover; exit_code = 1; break; }
        /* continue the session when what it already processed is a prefix of the new prompt, otherwise start over */
        size_t cp = 0; while (cp < nfed && cp < (size_t)np_ && fed[cp] == ids[cp]) cp++;
        if (!s || cp != nfed) { lmq_session_free(s); s = lmq_session_new(m); nfed = 0; if (!s) { fprintf(stderr, "out of memory\n"); if (interactive) goto turn_recover; exit_code = 1; break; } }
        /* a snapshot of the state after the system prompt and tools (everything before the first user turn), when there is one */
        int64_t pfx_n = 0; char snap_path[1500] = "", sdir[1100] = ""; bool want_save = false;
        if (snap_on && nfed == 0 && (system || ns > 0) && !no_batch && lmq_model_snapshot_id(m) && lmq_snap_dir_path(snap_dir, sdir, sizeof sdir)) {
            const int32_t im_start = lmq_tokenizer_find(tok, "<|im_start|>", 12); int32_t uid[4]; const int64_t un = lmq_tokenizer_encode_plain(tok, "user", 4, uid, 4);
            for (int64_t q = 1; q + 1 < np_ && un > 0; q++) if (ids[q] == im_start && ids[q + 1] == uid[0]) { pfx_n = q; break; }
            if (pfx_n >= 32 && pfx_n < np_) {
                uint64_t hh = 1469598103934665603ull ^ lmq_model_snapshot_id(m); for (int64_t q = 0; q < pfx_n; q++) { hh ^= (uint32_t)ids[q]; hh *= 1099511628211ull; }
                snprintf(snap_path, sizeof snap_path, "%s/%016llx.lmqsnap", sdir, (unsigned long long)hh);
                double ts = now(); FILE *tf = fopen(snap_path, "rb");
                if (tf) { fclose(tf);
                    if (lmq_session_load(s, snap_path)) { memcpy(fed, ids, (size_t)pfx_n * sizeof *fed); nfed = (size_t)pfx_n; if (tui_active()) tui_progress("system prompt and tools restored from a snapshot in %.2f s", now() - ts); else fprintf(stderr, "[snapshot restored: the first %lld tokens (system prompt and tools) in %.2f s]\n", (long long)pfx_n, now() - ts); utimes(snap_path, NULL); }
                    else { fprintf(stderr, "[snapshot unusable, reading the prompt instead]\n"); lmq_session_free(s); s = lmq_session_new(m); if (!s) { fprintf(stderr, "out of memory\n"); if (interactive) goto turn_recover; exit_code = 1; break; } }
                } else want_save = true;
            }
        }
        const int64_t stage_target[2] = { want_save ? pfx_n : 0, np_ };
        for (int stage = want_save ? 0 : 1; stage < 2 && !exit_code; stage++) {
        double tp = now(); int64_t todo = stage_target[stage] - (int64_t)nfed;
        long total_slots = (long)todo, done_slots = 0;
        for (int64_t q = 0; q < todo; q++) if (pad >= 0 && ids[nfed + (size_t)q] == pad) { size_t w = 0; for (size_t z = 0; z < nfed + (size_t)q; z++) if (ids[z] == pad) w++; if ((int)w < n_imgs) total_slots += imgs[w].n_tokens - 1; }
        const size_t D = lmq_model_embd(m);
        for (int64_t i = 0; i < todo && !exit_code;) {
            if (pad >= 0 && ids[nfed] == pad) {
                size_t which = 0; for (size_t q = 0; q < nfed; q++) if (ids[q] == pad) which++;
                if ((int)which >= n_imgs) { fprintf(stderr, "image placeholder without an image\n"); if (interactive) goto turn_recover; exit_code = 1; break; }
                const lmq_vision_image *im = &imgs[which]; const uint32_t base = lmq_session_next_position(s);
                for (int k = 0; k < im->n_tokens && !exit_code;) {
                    const int B = no_batch ? 1 : (im->n_tokens - k < LMQ_PREFILL_BLOCK ? im->n_tokens - k : LMQ_PREFILL_BLOCK);
                    lmq_prefill_item items[LMQ_PREFILL_BLOCK];
                    for (int b = 0; b < B; b++) { const int r = (k + b) / im->grid_w, c = (k + b) % im->grid_w; items[b] = (lmq_prefill_item){ 0, im->embd + (size_t)(k + b) * D, true, { base, base + (uint32_t)r, base + (uint32_t)c } }; }
                    if (!lmq_prefill(m, s, items, (size_t)B)) { fprintf(stderr, "\nforward failed in image %zu\n", which); if (interactive) goto turn_recover; exit_code = 1; break; }
                    k += B; done_slots += B;
                    status(m, "prefill", done_slots, total_slots, tp, false);
                }
                if (exit_code) break;
                lmq_session_skip_positions(s, (uint32_t)(im->grid_w > im->grid_h ? im->grid_w : im->grid_h));
                fed[nfed] = ids[nfed]; nfed++; i++;
                continue;
            }
            /* a run of plain tokens; the last prompt token goes alone through lmq_forward for its logits */
            int64_t run = 0;
            const int64_t pblock = (int64_t)lmq_model_prefill_block(m);
            while (!no_batch && run < pblock && i + run < todo - 1 && !(pad >= 0 && ids[nfed + (size_t)run] == pad)) run++;
            if (run > 0) {
                lmq_prefill_item items[LMQ_PREFILL_BLOCK_MAX];
                for (int64_t b = 0; b < run; b++) items[b] = (lmq_prefill_item){ (uint32_t)ids[nfed + (size_t)b], NULL, false, { 0, 0, 0 } };
                if (!lmq_prefill(m, s, items, (size_t)run)) { fprintf(stderr, "\nforward failed at prompt token %zu\n", nfed); if (interactive) goto turn_recover; exit_code = 1; break; }
            } else {
                run = 1;
                if (!lmq_forward(m, s, (uint32_t)ids[nfed], full, i + 1 == todo ? logits : NULL)) { fprintf(stderr, "\nforward failed at prompt token %zu\n", nfed); if (interactive) goto turn_recover; exit_code = 1; break; }
            }
            for (int64_t b = 0; b < run; b++) fed[nfed + (size_t)b] = ids[nfed + (size_t)b];
            nfed += (size_t)run; i += run; done_slots += (long)run;
            status(m, "prefill", done_slots, total_slots, tp, false);
        }
        if (exit_code) break;
        if (stage == 0) {
            double ts = now();
            wu_clear(stderr, &g_panel_lines);
            if (lmq_session_save(s, snap_path)) { if (!tui_active()) fprintf(stderr, "\r\033[K[snapshot of the first %lld tokens saved in %.2f s]\n", (long long)pfx_n, now() - ts); lmq_snap_prune(sdir, 4); }
            else if (!tui_active()) fprintf(stderr, "\r\033[K[snapshot not saved]\n");
            continue;
        }
        if (todo > 0 && tui_active()) tui_progress_clear();
        else if (todo > 0) { wu_clear(stderr, &g_panel_lines); fprintf(stderr, "\r\033[Kprompt %lld new tokens in %.1f s (%.2f tok/s)%s\n", (long long)todo, now() - tp, (double)todo / (now() - tp), todo < np_ ? " (earlier tokens reused)" : ""); }
        else { fprintf(stderr, "no new prompt tokens\n"); if (interactive) goto turn_recover; exit_code = 1; break; }
        }       /* stages */
        if (exit_code) break;

        utf8out u = { {0}, 0 }; double tg = now(); int gen = 0; size_t rl = 0;
        tui_stop = 0; bool stopped = false; const bool tui = tui_active();
        if (tui) tui_reply_begin(think != 0);
        const size_t gen_a0 = nfed;
        for (; gen < budget; gen++) {
            if (tui_stop) { tui_stop = 0; stopped = true; if (!tui) printf("\n[stopped]"); break; }
            if ((gen & 15) == 15 && lmq_find_loop(fed + gen_a0, nfed - gen_a0, 1, NULL, NULL)) { if (tui) tui_note(0, "the reply was cut: the model began repeating itself"); else fprintf(stderr, "\n[the reply was cut: the model began repeating itself]\n"); break; }
            uint32_t next = lmq_sample(&sm, logits, V, scratch, idx);
            if ((int32_t)next == stop || (int32_t)next == eos) break;
            char piece[256]; int64_t pn = lmq_tokenizer_piece(tok, (int32_t)next, true, piece, sizeof piece);
            if (pn > 0) { if (tui) tui_reply_text(piece, (size_t)pn); else emit(&u, piece, (size_t)pn); }
            if (pn > 0) { /* the reply text keeps the tag for the tool-call parser */ if (rl + (size_t)pn < (1u << 20) - 1) { memcpy(reply + rl, piece, (size_t)pn); rl += (size_t)pn; } }
            fflush(stdout);
            if (!isatty(1) && isatty(2)) status(m, "generate", gen + 1, budget, tg, false);   /* text goes elsewhere: show a live bar */
            if (!lmq_forward(m, s, next, full, logits)) { fprintf(stderr, "\nforward failed while generating\n"); if (interactive) goto turn_recover; exit_code = 1; break; }
            fed[nfed++] = (int32_t)next;
        }
        reply[rl] = 0; if (!tui) { printf("\n"); if (!isatty(1) && isatty(2)) fprintf(stderr, "\n"); }
        if (getenv("LMQ_PROF")) lmq_prof_report();
        if (tui) tui_stats(nfed, window, gen / (now() - tg), (double)phys_footprint() / 1e9);
        if (tui) tui_reply_end(gen, now() - tg, stopped); else { lmq_model_stats st = lmq_model_get_stats(m); fprintf(stderr, "generated %d tokens in %.1f s (%.2f tok/s); peak footprint %.0f MB; experts: %.1f%% hits, %.2f GB read from SSD, %u of %u slots used\n", gen, now() - tg, gen / (now() - tg), (double)phys_footprint() / 1e6, st.cache_hits + st.cache_misses ? 100.0 * (double)st.cache_hits / (double)(st.cache_hits + st.cache_misses) : 0.0, (double)st.cache_bytes_read / 1e9, st.cache_used, st.cache_slots); }
        if (exit_code) break;
        bool asst_added = false; int tk = 0;
        if (use_tools && stopped) { if (tui_active()) tui_note(0, "stopped: the tool calls of this reply were not run"); }      /* Ctrl-C ends the tool loop too */
        if (use_tools && !stopped) {                /* run the reply's tool calls (the assistant message and the results join the conversation) */
            char perr[300] = "";
            tk = lmq_agent_add_reply(conv, &agent, reply, perr, sizeof perr); asst_added = true;
            if (tk < 0) { fprintf(stderr, "tools: the reply held a malformed tool call (%s); kept as text\n", perr); if (!interactive) break; }
            if (tk > 0) {
                if (!interactive) { if (round + 1 == max_rounds) fprintf(stderr, "tools: reached the limit of %d rounds\n", max_rounds); continue; }
                if (++tool_rounds < max_rounds) {       /* the model reads the results and goes on: the results are appended to the session, history is not rendered again */
                    size_t nm1; const lmq_chat_msg *mm1 = lmq_conv_messages(conv, &nm1);
                    free(pending); pending = malloc(window * sizeof *pending);
                    int64_t tn = pending ? build_tool_tail(tok, mm1, nm1, (size_t)tk, &opts, pending, window) : -1;
                    pending_n = tn > 0 ? (size_t)tn : 0;
                    continue;
                }
                if (tui_active()) tui_note(1, "reached the limit of %d tool rounds for this message (--max-rounds)", max_rounds); else fprintf(stderr, "tools: reached the limit of %d rounds for this message\n", max_rounds); tool_rounds = 0; no_inplace = true;
            }
        }
        if (interactive) {
            const char *ans = answer_of(reply);
            if (phase == 1) {                       /* the summary is written: rebuild the conversation as system + summary + the last few messages + the waiting user message */
                size_t nm0; const lmq_chat_msg *om = lmq_conv_messages(conv, &nm0);
                lmq_conv *nc = lmq_conv_new(); size_t keep_from = nm0 > 4 ? nm0 - 4 : 0; while (keep_from < nm0 && strcmp(om[keep_from].role, "user")) keep_from++;
                bool okc = nc != NULL;
                if (okc && system) okc = lmq_conv_add(nc, "system", system);
                char *note = malloc(strlen(ans) + 200);
                if (okc && note) { snprintf(note, strlen(ans) + 200, "Summary of our conversation so far (older messages were removed to free context):\n%s", ans); okc = lmq_conv_add(nc, "user", note) && lmq_conv_add(nc, "assistant", "Understood. I will continue from this summary."); } else okc = false;
                for (size_t q = keep_from; okc && q < nm0; q++) if ((!strcmp(om[q].role, "user") || !strcmp(om[q].role, "assistant")) && om[q].n_tool_calls == 0 && om[q].content && om[q].content[0]) okc = lmq_conv_add(nc, om[q].role, om[q].content);
                free(note);
                if (okc) { for (int k = 0; k < n_imgs; k++) lmq_vision_image_free(&imgs[k]); n_imgs = 0; img_extra = 0; }      /* earlier images are not carried over */
                int got = 0; if (okc && pq_n) { got = encode_images(mmproj, pq, pq_n, image_tokens, (uint32_t)lmq_model_embd(m), imgs, &img_extra, 128); if (got < 0) { okc = false; } else n_imgs = got; }
                if (okc) okc = lmq_conv_add_images(nc, "user", pending_user, (size_t)(got > 0 ? got : 0), NULL);
                pq_n = 0;
                if (!okc) { fprintf(stderr, "compaction failed\n"); lmq_conv_free(nc); goto turn_recover; }
                lmq_conv_free(conv); conv = nc; phase = 0; budget_cap = 0; free(pending_user); pending_user = NULL; pending_n = 0;
                if (tui_active()) tui_note(1, "context compressed: the conversation was replaced by a summary and the last messages"); else fprintf(stderr, "\n[context compressed: the conversation was replaced by a summary and the last messages]\n");
                continue;                           /* the next round renders the rebuilt conversation (a new session: it is read once) and answers the waiting message */
            }
            if (!asst_added) lmq_conv_add(conv, "assistant", ans);
            tool_rounds = 0;
            if (0) {
        turn_recover:                           /* a failed turn does not end the chat: drop the session state, the next message re-reads the conversation */
                lmq_session_free(s); s = NULL; nfed = 0; no_inplace = true; phase = 0; budget_cap = 0; pending_n = 0; tool_rounds = 0; tui_stop = 0;
                if (tui_active()) { tui_progress_clear(); tui_note(2, "that message could not be completed; the chat continues (/reset starts a new conversation, /quit or Ctrl-D leaves)"); } else fprintf(stderr, "\n[that message could not be completed; the chat continues (/reset starts a new conversation, /quit or Ctrl-D leaves)]\n");
            }
            if (cs.sid && !lmq_sessions_save(cs.sid, conv, lmq_model_name(m), workspace) && tui_active()) tui_note(1, "the session could not be saved");
            static char line[65536];
            if (!next_user_line(&cs, m, window, nfed, line, sizeof line)) break;
            if (tui_active()) tui_progress("preparing…");
            size_t l = strlen(line);
            if (reset_flag) {                       /* /reset or /system: a new conversation starts with this message */
                reset_flag = 0;
                for (int k = 0; k < n_imgs; k++) lmq_vision_image_free(&imgs[k]); n_imgs = 0; img_extra = 0;
                int got = 0; if (cs.nq) { got = encode_images(mmproj, cs.queue, cs.nq, image_tokens, (uint32_t)lmq_model_embd(m), imgs, &img_extra, 128); cs.nq = 0; if (got < 0) got = 0; n_imgs = got; }
                lmq_conv *nc = lmq_conv_new(); bool okc = nc != NULL;
                if (okc && system) okc = lmq_conv_add(nc, "system", system);
                if (okc && cs.resume[0]) {         /* /resume: the saved messages come first */
                    lmq_session_info info; char err[200]; static char rsid[64];
                    if (lmq_sessions_load(cs.resume, nc, &info, rsid, sizeof rsid, err, sizeof err)) { cs.sid = rsid; if (tui_active()) tui_note(0, "resumed session %s (%d messages)", rsid, info.n_messages); }
                    else if (tui_active()) tui_note(2, "cannot resume: %s", err);
                    cs.resume[0] = 0;
                } else if (okc) { static char nsid[64]; if (!no_save) { lmq_sessions_new_id(nsid, sizeof nsid); cs.sid = nsid; } }
                if (okc) okc = lmq_conv_add_images(nc, "user", line, (size_t)got, NULL);
                if (!okc) { fprintf(stderr, "cannot start a new conversation\n"); lmq_conv_free(nc); goto turn_recover; }
                lmq_conv_free(conv); conv = nc; pending_n = 0; if (tui_active()) tui_note(0, "new conversation"); else fprintf(stderr, "[new conversation]\n");
                continue;
            }
            /* the template text with a marker where the user's words go; only the template parts may carry special tokens, the user's text is encoded as plain text */
            static const char marker[] = "@@LMQ_USER_TEXT@@";
            const bool compact = window >= 4096 && (double)nfed + (double)l / 2.0 + 96.0 + (double)max_tokens >= 0.9 * (double)window;
            int nq = 0;
            if (!compact && cs.nq) { int got = encode_images(mmproj, cs.queue, cs.nq, image_tokens, (uint32_t)lmq_model_embd(m), imgs + n_imgs, &img_extra, 128 - n_imgs); cs.nq = 0; if (got > 0) { n_imgs += got; nq = got; } }
            lmq_chat_opts topt = opts; topt.tools = NULL; topt.n_tools = 0; if (compact) topt.enable_thinking = 0;       /* the tool block is already in the session */
            lmq_chat_msg um = LMQ_MSG("user", marker); um.n_images = compact ? 0 : (size_t)nq;
            char tail[4096]; int64_t tl = lmq_chat_render_text(&um, 1, &topt, tail, sizeof tail);
            char *at = tl > 0 && (size_t)tl < sizeof tail ? strstr(tail, marker) : NULL;
            if (!at) { fprintf(stderr, "cannot render the message\n"); goto turn_recover; }
            char before[4200], after[4200]; snprintf(before, sizeof before, "<|im_end|>\n%.*s", (int)(at - tail), tail); snprintf(after, sizeof after, "%s", at + sizeof marker - 1);
            static const char ask[] = "Summarize our conversation so far for your own later use. Keep every fact, decision, name, number, file path and open task. Be concise (under 400 words). Output only the summary.";
            const char *utext = line; size_t ulen = l;
            if (compact) { free(pending_user); pending_user = strdup(line); utext = ask; ulen = sizeof ask - 1; phase = 1; budget_cap = (int)(window - (uint32_t)nfed - 128 > 700 ? 700 : (int)(window - (uint32_t)nfed) - 128); if (budget_cap < 64) { fprintf(stderr, "no room left to compress; /reset starts a new conversation\n"); goto turn_recover; }
                       memcpy(pq, cs.queue, sizeof pq); pq_n = cs.nq; cs.nq = 0;
                       if (tui_active()) tui_note(1, "the next message would fill the context (%.0f%% used): compressing the conversation first", 100.0 * (double)nfed / (double)window); else fprintf(stderr, "[the next message would fill the context (%.0f%% used): compressing the conversation first]\n", 100.0 * (double)nfed / (double)window); }
            else lmq_conv_add_images(conv, "user", line, (size_t)nq, NULL);
            free(pending); pending = malloc(window * sizeof *pending);
            if (!pending) { fprintf(stderr, "out of memory\n"); goto turn_recover; }
            int64_t n1 = lmq_tokenizer_encode(tok, before, strlen(before), true, pending, window);
            int64_t n2 = n1 < 0 ? n1 : lmq_tokenizer_encode_plain(tok, utext, ulen, pending + n1, window - (size_t)n1);
            int64_t n3 = n2 < 0 ? n2 : lmq_tokenizer_encode(tok, after, strlen(after), true, pending + n1 + n2, window - (size_t)(n1 + n2));
            if (n3 < 0) { fprintf(stderr, "cannot tokenize the message\n"); goto turn_recover; }
            int64_t pn = n1 + n2 + n3;
            pending_n = no_inplace ? 0 : (size_t)pn; no_inplace = false; continue;   /* after unanswered tool results the next round renders the whole conversation instead */
        }
        break;
    }
    for (int k = 0; k < n_imgs; k++) lmq_vision_image_free(&imgs[k]);
    if (interactive && cs.sid) { lmq_sessions_save(cs.sid, conv, lmq_model_name(m), workspace); tui_restore(); fprintf(stderr, "session %s saved · continue it with: %s chat %s -i --resume %s\n", cs.sid, argv[0], dir, cs.sid); }
    lmq_session_free(s); lmq_conv_free(conv); lmq_toolset_free_schemas(schemas, ns); lmq_toolset_free(ts); lmq_model_close(m);
    return exit_code;
}
