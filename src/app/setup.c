/* lmq setup: system checks, disk-space breakdown, automatic set-up (see setup.h). */
#include "setup.h"

#include <errno.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "launch.h"
#include "modelfile.h"
#include "snapshots.h"
#include "warmup.h"

#define GB 1000000000ull
/* what a set-up needs on disk (standard checkpoint; sizes pinned in scripts/verify_qwen4.py) */
/* the checkpoints setup can fetch: files are relative to the model folder, sizes pinned in scripts/verify_qwen4.py */
typedef struct { const char *rel; uint64_t size; } vfile;
typedef struct { const char *profile, *sub, *label, *mmproj; vfile f[3]; int nf; } variant;
static const variant V_STD1 = { "standard", "", "Model shards (UD-IQ1_S, 2 files)", "mmproj-F16.gguf",
    { { "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf", 9752076384ull }, { "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf", 11520258240ull }, { "mmproj-F16.gguf", 899283200ull } }, 3 };
static const variant V_UNC1 = { "uncensored", "uncensored", "Model file (OpenUncensored IQ1_M)", "mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf",
    { { "uncensored/OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ1_M.gguf", 21796426624ull }, { "uncensored/mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf", 899283680ull } }, 2 };
static const variant V_STD4 = { "standard-iq4xs", "standard-iq4xs", "Model shards (UD-IQ4_XS, 2 files)", "mmproj-F16.gguf",
    { { "standard-iq4xs/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20516282464ull }, { "standard-iq4xs/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", 11520258240ull }, { "standard-iq4xs/mmproj-F16.gguf", 899283200ull } }, 3 };
static const variant V_UNC4 = { "uncensored-iq4xs", "uncensored-iq4xs", "Model file (OpenUncensored IQ4_XS)", "mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf",
    { { "uncensored-iq4xs/OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf", 32227349376ull }, { "uncensored-iq4xs/mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf", 899283680ull } }, 2 };

#define WARMUP_BYTES (1 * GB)              /* system-prompt snapshots of four coding tools: 0.84 GB measured */
#define CHAT_BYTES (3 * GB)                /* chat sessions and snapshots: the snapshot folder is capped at 3 GB */
#define HEADROOM_BYTES (4 * GB)            /* swap and free space the system wants; 1 to 3 GB of swap has been seen under load */

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
static bool G_color = false;
static const char *col(const char *c) { return G_color ? c : ""; }
#define RST "\033[0m"
#define BOLD "\033[1m"
#define DIM "\033[2m"
#define RED "\033[31m"
#define GREEN "\033[32m"
#define YELLOW "\033[33m"
#define CYAN "\033[36m"

static char *home_join(const char *rel) { const char *h = getenv("HOME"); if (!h) return NULL; size_t n = strlen(h) + strlen(rel) + 2; char *p = malloc(n); if (p) snprintf(p, n, "%s/%s", h, rel); return p; }

static bool file_size_is(const char *path, uint64_t size) { struct stat st; return stat(path, &st) == 0 && (uint64_t)st.st_size == size; }

/* the volume's free bytes for a folder that may not exist yet: the nearest existing parent decides */
static uint64_t free_bytes_for(const char *dir) {
    char p[PATH_MAX]; snprintf(p, sizeof p, "%s", dir);
    for (;;) {
        struct statfs sf; if (statfs(p, &sf) == 0) return (uint64_t)sf.f_bavail * (uint64_t)sf.f_bsize;
        char *slash = strrchr(p, '/'); if (!slash || slash == p) { snprintf(p, sizeof p, "/"); if (statfs(p, &sf) == 0) return (uint64_t)sf.f_bavail * (uint64_t)sf.f_bsize; return 0; }
        *slash = 0;
    }
}

static void first_line(const char *cmd, char *out, size_t cap) {
    out[0] = 0; FILE *f = popen(cmd, "r"); if (!f) return;
    if (fgets(out, (int)cap, f)) { size_t n = strlen(out); while (n && (out[n - 1] == '\n' || out[n - 1] == '\r')) out[--n] = 0; }
    pclose(f);
}

typedef struct { bool arm; char macos[32]; bool xcode; char clang[96]; bool python; char py[64]; bool brew; } sysinfo;
static void probe_system(sysinfo *s) {
    memset(s, 0, sizeof *s);
    char arch[32] = ""; size_t n = sizeof arch; sysctlbyname("hw.machine", arch, &n, NULL, 0); s->arm = !strncmp(arch, "arm64", 5);
    first_line("sw_vers -productVersion 2>/dev/null", s->macos, sizeof s->macos);
    s->xcode = system("xcode-select -p >/dev/null 2>&1") == 0;
    if (s->xcode) first_line("/usr/bin/clang --version 2>/dev/null | head -1", s->clang, sizeof s->clang);
    if (s->xcode && system("/usr/bin/python3 --version >/dev/null 2>&1") == 0) { s->python = true; first_line("/usr/bin/python3 --version 2>&1", s->py, sizeof s->py); }
    else if (system("command -v python3 >/dev/null 2>&1") == 0) { s->python = true; first_line("python3 --version 2>&1", s->py, sizeof s->py); }
    s->brew = system("command -v brew >/dev/null 2>&1") == 0;
}

static void fmt_gb(char *o, size_t cap, uint64_t b) { if (b >= GB / 10) snprintf(o, cap, "%.1f GB", (double)b / 1e9); else if (b >= 1000000) snprintf(o, cap, "%.0f MB", (double)b / 1e6); else snprintf(o, cap, "%s", b ? "< 1 MB" : "0"); }

typedef struct { uint64_t need_now, recommended, avail; bool enough, comfortable; } disk_t;

static bool variant_file_ok(const char *dir, const vfile *f) { char p[PATH_MAX]; snprintf(p, sizeof p, "%s/%s", dir, f->rel); return file_size_is(p, f->size); }
static bool variant_complete(const char *dir, const variant *v) { for (int i = 0; i < v->nf; i++) if (!variant_file_ok(dir, &v->f[i])) return false; return true; }
static uint64_t variant_missing(const char *dir, const variant *v) { uint64_t n = 0; for (int i = 0; i < v->nf; i++) if (!variant_file_ok(dir, &v->f[i])) n += v->f[i].size; return n; }

/* prints the checks and the breakdown for a model folder; returns whether the machine can go on (Apple silicon) in *ok */
static disk_t report(const char *dir, const variant *const *vs, int nv, bool want_warmup, bool *ok) {
    sysinfo si; probe_system(&si);
    fprintf(stderr, "\n %sLM-QWENT%s  %ssetup%s\n\n", col(BOLD CYAN), col(RST), col(BOLD), col(RST));
    fprintf(stderr, " %sSystem%s\n", col(BOLD), col(RST));
    fprintf(stderr, "   %s Apple silicon%s\n", si.arm ? (G_color ? "\033[32m✔\033[0m" : "ok") : (G_color ? "\033[31m✘\033[0m" : "NO"), si.arm ? "" : "  (this build needs an M-series Mac)");
    fprintf(stderr, "   %s macOS %s\n", si.macos[0] ? (G_color ? "\033[32m✔\033[0m" : "ok") : "?", si.macos[0] ? si.macos : "(unknown)");
    if (si.xcode) fprintf(stderr, "   %s Xcode command-line tools: %s %s(needed only to build from source: a Homebrew install or `lmq update`)%s\n", G_color ? "\033[32m✔\033[0m" : "ok", si.clang[0] ? si.clang : "found", col(DIM), col(RST));
    else fprintf(stderr, "   %s Xcode command-line tools not found %s(optional; needed to build from source or for a Homebrew install: `xcode-select --install`)%s\n", G_color ? "\033[33m!\033[0m" : "!", col(DIM), col(RST));
    fprintf(stderr, "   %s Python 3: %s %s(only the model download uses it)%s\n", si.python ? (G_color ? "\033[32m✔\033[0m" : "ok") : (G_color ? "\033[33m!\033[0m" : "!"), si.python ? si.py : "not found", col(DIM), col(RST));
    *ok = si.arm;

    uint64_t need_dl = 0; for (int k = 0; k < nv; k++) need_dl += variant_missing(dir, vs[k]);
    const uint64_t warm = want_warmup ? WARMUP_BYTES : WARMUP_BYTES;
    disk_t d; memset(&d, 0, sizeof d);
    d.need_now = need_dl + warm;
    d.recommended = need_dl + warm + CHAT_BYTES + HEADROOM_BYTES;
    d.avail = free_bytes_for(dir);
    d.enough = d.avail >= d.need_now; d.comfortable = d.avail >= d.recommended;
    char b[48], c[48];
    fprintf(stderr, "\n %sDisk space%s for %s\n", col(BOLD), col(RST), dir);
    for (int k = 0; k < nv; k++) {
        uint64_t sh = 0, mm = 0; bool shp = true, mmp = true;
        for (int q = 0; q < vs[k]->nf; q++) { const bool isg = strstr(vs[k]->f[q].rel, "mmproj") != NULL; const bool okf = variant_file_ok(dir, &vs[k]->f[q]); if (isg) { mm += vs[k]->f[q].size; mmp = mmp && okf; } else { sh += vs[k]->f[q].size; shp = shp && okf; } }
        fmt_gb(b, sizeof b, sh); fprintf(stderr, "   %-44s %9s   %s\n", vs[k]->label, b, shp ? "already downloaded" : "to download");
        fmt_gb(b, sizeof b, mm); fprintf(stderr, "   %-44s %9s   %s\n", "Vision projector (mmproj)", b, mmp ? "already downloaded" : "to download");
    }
    fprintf(stderr, "   %-44s %9s\n", "Settings and tool configs (modelfile, ...)", "< 1 MB");
    fmt_gb(b, sizeof b, WARMUP_BYTES); fprintf(stderr, "   %-44s %9s   %s\n", "Warm-up snapshots (system prompts of 4 tools)", b, "~0.84 GB measured");
    fmt_gb(b, sizeof b, CHAT_BYTES); fprintf(stderr, "   %-44s %9s   %s\n", "Chat sessions and snapshots (capped)", b, "grows with use, never above this");
    fmt_gb(b, sizeof b, HEADROOM_BYTES); fprintf(stderr, "   %-44s %9s   %s\n", "Headroom for swap and the system", b, "recommended");
    fprintf(stderr, "   %s\n", "──────────────────────────────────────────────────────────────────────");
    fmt_gb(b, sizeof b, d.need_now); fmt_gb(c, sizeof c, d.avail);
    fprintf(stderr, "   %-44s %9s   %s%s%s\n", "Needed now (downloads + warm-up)", b, col(d.enough ? GREEN : RED), d.enough ? "enough free space" : "NOT ENOUGH free space", col(RST));
    fmt_gb(b, sizeof b, d.recommended);
    fprintf(stderr, "   %-44s %9s   %s%s%s\n", "Recommended free space", b, col(d.comfortable ? GREEN : YELLOW), d.comfortable ? "comfortable" : d.enough ? "tight: caches and swap may crowd the disk" : "below what is needed", col(RST));
    fprintf(stderr, "   %-44s %9s\n", "Free on this volume", c);
    fprintf(stderr, "   %s(Not counted: Xcode command-line tools about 1.5 to 3 GB if missing, another model about 22 to 33 GB, logs about 1 MB.)%s\n\n", col(DIM), col(RST));
    return d;
}

/* ---- finding and running the downloader ---- */
static bool find_downloader(char *out, size_t cap) {
    const char *env = getenv("LMQ_SETUP_DOWNLOADER"); if (env && access(env, R_OK) == 0) { snprintf(out, cap, "%s", env); return true; }
    char self[PATH_MAX], real[PATH_MAX]; uint32_t sz = sizeof self;
    if (_NSGetExecutablePath(self, &sz) == 0 && realpath(self, real)) {
        char *slash = strrchr(real, '/'); if (slash) *slash = 0;                      /* .../bin or .../build */
        const char *rel[] = { "../share/lmq/verify_qwen4.py", "../scripts/verify_qwen4.py" };
        for (int i = 0; i < 2; i++) { snprintf(out, cap, "%s/%s", real, rel[i]); if (access(out, R_OK) == 0) return true; }
    }
    return false;
}

/* newest report.jsonl under dir/verification */
static bool latest_report(const char *dir, char *out, size_t cap) {
    char vd[PATH_MAX]; snprintf(vd, sizeof vd, "%s/verification", dir);
    char cmd[PATH_MAX + 64]; snprintf(cmd, sizeof cmd, "ls -1t '%s' 2>/dev/null | head -1", vd);
    char name[128]; first_line(cmd, name, sizeof name); if (!name[0]) return false;
    snprintf(out, cap, "%s/%s/report.jsonl", vd, name); return access(out, R_OK) == 0;
}
static double json_num(const char *j, const char *key) { char k[48]; snprintf(k, sizeof k, "\"%s\":", key); const char *p = strstr(j, k); return p ? atof(p + strlen(k)) : 0; }
static bool json_str(const char *j, const char *key, char *out, size_t cap) { char k[48]; snprintf(k, sizeof k, "\"%s\": \"", key); const char *p = strstr(j, k); if (!p) { snprintf(k, sizeof k, "\"%s\":\"", key); p = strstr(j, k); if (!p) return false; } p += strlen(k); size_t n = 0; while (*p && *p != '"' && n + 1 < cap) out[n++] = *p++; out[n] = 0; return true; }

static int term_width(void) { struct winsize w; if (ioctl(2, TIOCGWINSZ, &w) == 0 && w.ws_col > 0) return w.ws_col; return 80; }
static int g_lines = 0;
static void draw(const wu_step *steps, int n, const char *file, uint64_t done, uint64_t total, double rate, double el, double tel, bool tty) {
    if (!tty) return;
    char *buf = malloc(8192); if (!buf) return;
    const int lines = wu_setup_frame(buf, 8192, term_width() - 1, G_color, steps, n, file, done, total, rate, el, tel);
    wu_draw(stderr, buf, lines, &g_lines); free(buf);
}

/* runs `python3 verify_qwen4.py DIR --download-only --profile NAME`, drawing progress from its report; returns the exit status */
static int run_download(const char *script, const char *dir, const char *profile, wu_step *steps, int n, double t_all, bool tty) {
    char *logp = home_join(".cache/lmq/setup-download.log"); char *ld = home_join(".cache/lmq"); if (ld) { char cmd[PATH_MAX + 16]; snprintf(cmd, sizeof cmd, "mkdir -p '%s'", ld); if (system(cmd)) {} free(ld); }
    const pid_t pid = fork();
    if (pid < 0) { free(logp); return -1; }
    if (!pid) {
        if (logp) { FILE *f = freopen(logp, "w", stdout); (void)f; f = freopen(logp, "a", stderr); (void)f; }
        freopen("/dev/null", "r", stdin);
        const char *py = access("/usr/bin/python3", X_OK) == 0 ? "/usr/bin/python3" : "python3";
        execlp(py, py, "-I", script, dir, "--download-only", "--profile", profile, (char *)NULL);
        _exit(127);
    }
    free(logp);
    const double t0 = now(); const time_t wall_start = time(NULL); char rep[PATH_MAX] = ""; char file[160] = ""; uint64_t done = 0, total = 0, last_done = 0; double rate = 0, t_last = t0; int st = 0; int last_pct = -1;
    for (;;) {
        if (waitpid(pid, &st, WNOHANG) == pid) break;
        /* the newest report of THIS run: an older run's report may exist before the downloader has made its own, so look again every time and skip files older than the start */
        rep[0] = 0; if (latest_report(dir, rep, sizeof rep)) { struct stat rs; if (stat(rep, &rs) != 0 || (double)rs.st_mtime < (double)wall_start - 2.0) rep[0] = 0; }
        if (rep[0]) {
            char cmd[PATH_MAX + 64]; snprintf(cmd, sizeof cmd, "tail -1 '%s'", rep); char line[1024]; first_line(cmd, line, sizeof line);
            if (strstr(line, "download_progress")) {
                json_str(line, "file", file, sizeof file); done = (uint64_t)json_num(line, "bytes_written"); total = (uint64_t)json_num(line, "bytes");
                const double t = now(); if (done >= last_done && t - t_last >= 3) { const double r = (double)(done - last_done) / (t - t_last); rate = rate > 0 ? 0.6 * rate + 0.4 * r : r; last_done = done; t_last = t; }
                else if (done < last_done) { last_done = done; t_last = t; }
                char *slash = strrchr(file, '/'); (void)slash;
                if (!tty) { const int pct = total ? (int)(100 * done / total) : 0; if (pct / 10 != last_pct / 10) { fprintf(stderr, "setup: downloading %s: %d%%\n", file, pct); last_pct = pct; } }
            } else if (strstr(line, "file_verified")) { snprintf(steps[2].note, sizeof steps[2].note, "verified %s", file); }
        }
        draw(steps, n, file, done, total, rate, now() - t0, now() - t_all, tty);
        usleep(500000);
    }
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

typedef struct { const char *dir; bool auto_mode, check_only, uncensored, four_bit, no_download, warm_up, force; } opts_t;

static int usage_setup(void) {
    fprintf(stderr, "usage: lmq setup [--auto] [--check] [--dir DIR] [--uncensored] [--4bit] [--no-download] [--warm-up] [--force]\n"
                    "  (no flags)    checks the machine and the disk space, then asks for the model folder and your defaults\n"
                    "  --check       only reports: system checks, disk-space breakdown, whether the model is there\n"
                    "  --auto        no questions: checks, downloads the model (about 22 GB, resumable, hashes verified), saves the lmq-modelfile\n"
                    "  --dir DIR     the model folder (default: the one in the lmq-modelfile, else ~/models/qwen4)\n"
                    "  --uncensored  use the OpenUncensored IQ1_M fine-tune instead of the standard checkpoint\n"
                    "  --4bit        fetch the 4-bit checkpoints instead of the 1-bit ones: both the standard UD-IQ4_XS and the OpenUncensored\n"
                    "                IQ4_XS (about 66 GB in all); with --uncensored only the uncensored one (about 33 GB). Slower, closer to the original\n"
                    "  --no-download do not download anything (use what is in DIR)\n"
                    "  --warm-up     after the set-up, read the system prompts of the installed coding tools (about 11 minutes for four)\n"
                    "  --force       go on although the free disk space is below what is needed\n");
    return 2;
}

int lmq_setup(int argc, char **argv) {
    opts_t o; memset(&o, 0, sizeof o);
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--auto")) o.auto_mode = true;
        else if (!strcmp(argv[i], "--check")) o.check_only = true;
        else if (!strcmp(argv[i], "--dir") && i + 1 < argc) o.dir = argv[++i];
        else if (!strcmp(argv[i], "--uncensored")) o.uncensored = true;
        else if (!strcmp(argv[i], "--4bit")) o.four_bit = true;
        else if (!strcmp(argv[i], "--no-download")) o.no_download = true;
        else if (!strcmp(argv[i], "--warm-up")) o.warm_up = true;
        else if (!strcmp(argv[i], "--force")) o.force = true;
        else if (!o.auto_mode && !o.check_only && argv[i][0] != '-') return LMQ_SETUP_FORM;           /* `lmq setup MODEL_DIR ...`: the old form */
        else if (!strcmp(argv[i], "--modelfile") || !strcmp(argv[i], "--no-modelfile") || !strcmp(argv[i], "--menu")) return LMQ_SETUP_FORM;
        else return usage_setup();
    }
    G_color = isatty(2) && !getenv("NO_COLOR"); const bool tty = isatty(2) != 0;
    char *remembered = NULL; char dirbuf[PATH_MAX];
    const char *dir = o.dir;
    lmq_modelfile mf; char mfpath[1100]; bool mf_exists = false;
    lmq_modelfile_defaults(&mf); lmq_modelfile_find(NULL, mfpath, sizeof mfpath, &mf_exists);
    if (mf_exists) { char err[200]; if (!lmq_modelfile_load(mfpath, &mf, err, sizeof err)) mf_exists = false; }
    if (!dir && mf_exists && mf.model_dir[0]) dir = mf.model_dir;
    if (!dir) { remembered = home_join("models/qwen4"); dir = remembered; }
    if (dir[0] == '~' && dir[1] == '/') { char *e = home_join(dir + 2); if (e) { snprintf(dirbuf, sizeof dirbuf, "%s", e); free(e); dir = dirbuf; } }

    const variant *vs[2]; int nv = 0;                                                /* which checkpoints this run is about */
    if (o.four_bit) { if (!o.uncensored) vs[nv++] = &V_STD4; vs[nv++] = &V_UNC4; }
    else vs[nv++] = o.uncensored ? &V_UNC1 : &V_STD1;
    bool arm_ok = true; const disk_t d = report(dir, vs, nv, o.warm_up, &arm_ok);
    if (!arm_ok) { fprintf(stderr, " lmq needs an Apple silicon Mac.\n\n"); free(remembered); return 1; }
    if (!o.auto_mode && !o.check_only) { free(remembered); return LMQ_SETUP_FORM; }

    bool have_model = true;                                                          /* 4-bit files are checked by exact size, the 1-bit ones by "any .gguf there" */
    for (int k = 0; k < nv; k++) {
        char sub[PATH_MAX]; snprintf(sub, sizeof sub, "%s%s%s", dir, vs[k]->sub[0] ? "/" : "", vs[k]->sub);
        have_model = have_model && (o.four_bit ? variant_complete(dir, vs[k]) : lmq_modelfile_dir_ok(sub));
    }
    if (o.check_only) { fprintf(stderr, " Model %s in %s.\n\n", have_model ? "found" : "not found", dir); free(remembered); return d.enough || have_model ? 0 : 1; }

    /* --auto */
    wu_step steps[6]; memset(steps, 0, sizeof steps);
    steps[0].label = "System checks"; steps[1].label = "Disk space"; steps[2].label = "Model download and verification"; steps[3].label = "Settings (lmq-modelfile)"; steps[4].label = "Warm-up of the coding tools"; steps[5].label = "Done";
    const int n = 5; const double t_all = now();
    steps[0].state = 2; steps[0].note[0] = 0;
    snprintf(steps[1].note, sizeof steps[1].note, "%s", d.comfortable ? "enough, with headroom" : d.enough ? "enough, but tight" : "not enough");
    if (!d.enough && !o.force && !have_model) {
        steps[1].state = 3; draw(steps, n, NULL, 0, 0, 0, 0, 0, tty);
        fprintf(stderr, "\n Not enough free disk space for the download (%.1f GB free, %.1f GB needed now). Free some space, or pick another folder with `--dir`, or go on anyway with `--force`.\n\n", (double)d.avail / 1e9, (double)d.need_now / 1e9);
        free(remembered); return 1;
    }
    steps[1].state = 2; if (!d.enough) snprintf(steps[1].note, sizeof steps[1].note, "%s", have_model ? "model already there: nothing big to download" : "below what is needed (--force)");

    /* download */
    char script[PATH_MAX];
    if (have_model || o.no_download) { steps[2].state = 4; snprintf(steps[2].note, sizeof steps[2].note, "%s", have_model ? "model already in place" : "skipped (--no-download)"); }
    else {
        steps[2].state = 1; steps[3].state = 0;
        if (!find_downloader(script, sizeof script)) { steps[2].state = 3; draw(steps, n, NULL, 0, 0, 0, 0, 0, tty); fprintf(stderr, "\n setup: cannot find the downloader script (verify_qwen4.py). Download the model by hand with scripts/download_tui.py, then run `lmq setup --auto --no-download --dir DIR`.\n\n"); free(remembered); return 1; }
        uint64_t want = 0; for (int k = 0; k < nv; k++) want += variant_missing(dir, vs[k]);
        if (!tty) fprintf(stderr, "setup: downloading into %s (about %.1f GB)\n", dir, (double)want / 1e9);
        if (tty) fputs("\033[?25l", stderr);
        int rc = 0;
        for (int k = 0; k < nv && rc == 0; k++) {
            if (o.four_bit && variant_complete(dir, vs[k])) continue;
            rc = run_download(script, dir, vs[k]->profile, steps, n, t_all, tty);
        }
        if (tty) fputs("\033[?25h", stderr);
        if (rc != 0) { steps[2].state = 3; snprintf(steps[2].note, sizeof steps[2].note, "failed (exit %d)", rc); draw(steps, n, NULL, 0, 0, 0, 0, now() - t_all, tty);
                       fprintf(stderr, "\n setup: the download did not finish; the log is in ~/.cache/lmq/setup-download.log. Run `lmq setup --auto` again: it resumes where it stopped.\n\n"); free(remembered); return 1; }
        steps[2].state = 2; snprintf(steps[2].note, sizeof steps[2].note, "downloaded and verified");
    }

    /* settings */
    steps[3].state = 1;
    char err[200]; char ud[PATH_MAX]; snprintf(ud, sizeof ud, "%s%s%s", dir, vs[0]->sub[0] ? "/" : "", vs[0]->sub); const char *target = ud;
    if (mf_exists && !o.dir && !o.uncensored && !o.four_bit) { steps[3].state = 4; snprintf(steps[3].note, sizeof steps[3].note, "kept %s", mfpath); }
    else if (mf_exists && !o.force && mf.model_dir[0] && !strcmp(mf.model_dir, target)) { steps[3].state = 4; snprintf(steps[3].note, sizeof steps[3].note, "already points here"); }
    else if (mf_exists && !o.force) { steps[3].state = 4; snprintf(steps[3].note, sizeof steps[3].note, "kept %s (--force replaces its folder)", mfpath); }
    else { snprintf(mf.model_dir, sizeof mf.model_dir, "%s", target); if (o.uncensored || o.four_bit) snprintf(mf.mmproj, sizeof mf.mmproj, "%s", vs[0]->mmproj); char *slash = strrchr(mfpath, '/'); if (slash) { *slash = 0; char cmd[PATH_MAX + 16]; snprintf(cmd, sizeof cmd, "mkdir -p '%s'", mfpath); if (system(cmd)) {} *slash = '/'; }
           if (lmq_modelfile_save(mfpath, &mf, err, sizeof err)) { steps[3].state = 2; snprintf(steps[3].note, sizeof steps[3].note, "saved %s", mfpath); } else { steps[3].state = 3; snprintf(steps[3].note, sizeof steps[3].note, "%s", err); } }
    draw(steps, n, NULL, 0, 0, 0, 0, now() - t_all, tty);

    /* warm-up */
    int rc = 0;
    if (o.warm_up) {
        steps[4].state = 1; draw(steps, n, NULL, 0, 0, 0, 0, now() - t_all, tty);
        if (tty) { fputs("\033[0m\n", stderr); }
        char *wargv[6]; int wn = 0; wargv[wn++] = argv[0]; wargv[wn++] = "warm-up"; wargv[wn++] = "--model"; wargv[wn++] = (char *)target; wargv[wn] = NULL;
        g_lines = 0;
        rc = lmq_warm(wn, wargv);
        steps[4].state = rc == 0 ? 2 : 3; snprintf(steps[4].note, sizeof steps[4].note, "%s", rc == 0 ? "tools prepared" : "some tools failed (see above)");
    } else { steps[4].state = 4; snprintf(steps[4].note, sizeof steps[4].note, "skipped: `lmq warm-up` does it later"); }
    if (o.warm_up) g_lines = 0;                                  /* the warm-up drew its own screen below ours */
    draw(steps, n, NULL, 0, 0, 0, 0, now() - t_all, tty);
    if (!tty) for (int i = 0; i < n; i++) fprintf(stderr, "setup: %s: %s\n", steps[i].label, steps[i].note[0] ? steps[i].note : (steps[i].state == 2 ? "ok" : "-"));
    fprintf(stderr, "\n %sSet up.%s Next:  %slmq chat%s   (interactive)   ·   %slmq launch pi%s   ·   %slmq warm-up%s\n\n", col(BOLD GREEN), col(RST), col(BOLD), col(RST), col(BOLD), col(RST), col(BOLD), col(RST));
    free(remembered); return rc;
}
