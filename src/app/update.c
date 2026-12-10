/* lmq update: upgrade through Homebrew only (see update.h). */
#include "update.h"

#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef LMQ_VERSION
#define LMQ_VERSION "dev"
#endif
#ifndef LMQ_COMMIT
#define LMQ_COMMIT ""
#endif
#define TAP_FORMULA "GAM3RG33K/tap/lmq"

const char *lmq_version_string(void) {
    static char s[96];
    if (LMQ_COMMIT[0]) snprintf(s, sizeof s, "lmq %s (commit %s)", LMQ_VERSION, LMQ_COMMIT); else snprintf(s, sizeof s, "lmq %s", LMQ_VERSION);
    return s;
}

static bool is_exec(const char *p) { return p && access(p, X_OK) == 0; }

/* the brew that owns this copy: from the path of the binary (<prefix>/Cellar/lmq/<version>/bin/lmq), else the usual places */
static bool find_brew(const char *real, char *out, size_t cap) {
    const char *cell = strstr(real, "/Cellar/");
    if (cell) { snprintf(out, cap, "%.*s/bin/brew", (int)(cell - real), real); if (is_exec(out)) return true; }
    const char *env = getenv("HOMEBREW_BREW_FILE"); if (env && is_exec(env)) { snprintf(out, cap, "%s", env); return true; }
    static const char *const known[] = { "/opt/homebrew/bin/brew", "/usr/local/bin/brew" };
    for (size_t i = 0; i < sizeof known / sizeof *known; i++) if (is_exec(known[i])) { snprintf(out, cap, "%s", known[i]); return true; }
    return false;
}

/* runs brew with the arguments, output passed through; returns the exit status */
static int run_brew(const char *brew, const char *a1, const char *a2, const char *a3) {
    const pid_t pid = fork();
    if (pid < 0) return -1;
    if (!pid) { const char *argv[6]; int n = 0; argv[n++] = brew; argv[n++] = a1; if (a2) argv[n++] = a2; if (a3) argv[n++] = a3; argv[n] = NULL; execv(brew, (char *const *)argv); _exit(127); }
    int st; while (waitpid(pid, &st, 0) < 0) {}
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

/* brew's stdout for the command, trimmed; empty when there is none */
static void brew_text(const char *brew, const char *args, char *out, size_t cap) {
    char cmd[PATH_MAX + 200]; snprintf(cmd, sizeof cmd, "'%s' %s 2>/dev/null", brew, args);
    out[0] = 0; FILE *p = popen(cmd, "r"); if (!p) return;
    size_t n = fread(out, 1, cap - 1, p); out[n] = 0; pclose(p);
    while (n && (out[n - 1] == '\n' || out[n - 1] == ' ')) out[--n] = 0;
}

int lmq_update(int argc, char **argv) {
    bool check_only = false;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--check")) check_only = true;
        else { fprintf(stderr, "usage: lmq update [--check]\n  Asks Homebrew for a newer lmq and upgrades it (--check only reports). Updates come from Homebrew only.\n"); return 2; }
    }
    char self[PATH_MAX], real[PATH_MAX]; uint32_t sz = sizeof self;
    if (_NSGetExecutablePath(self, &sz) || !realpath(self, real)) { fprintf(stderr, "update: cannot find my own path\n"); return 1; }
    fprintf(stderr, "\n  %s\n", lmq_version_string());
    if (!strstr(real, "/Cellar/lmq")) {
        fprintf(stderr, "  This copy is at %s and was not installed by Homebrew, so `lmq update` leaves it alone.\n"
                        "  To get updates the easy way, install it with Homebrew:\n\n      brew install " TAP_FORMULA "\n\n"
                        "  (A copy built from a git checkout is updated with `git pull` and `make`.)\n\n", real);
        return 1;
    }
    char brew[PATH_MAX];
    if (!find_brew(real, brew, sizeof brew)) { fprintf(stderr, "  Homebrew is not available here (brew not found); run `brew upgrade " TAP_FORMULA "` yourself.\n\n"); return 1; }

    fprintf(stderr, "  Checking Homebrew for a newer version (brew update)...\n");
    if (run_brew(brew, "update", "--quiet", NULL) != 0) { fprintf(stderr, "\n  `brew update` failed; check your network and try again.\n\n"); return 1; }
    char out[512]; char cmd[300]; snprintf(cmd, sizeof cmd, "outdated --formula --verbose %s", TAP_FORMULA);
    brew_text(brew, cmd, out, sizeof out);
    if (!out[0]) { fprintf(stderr, "  lmq is up to date.\n\n"); return 0; }
    fprintf(stderr, "  A newer version is available: %s\n", out);
    if (check_only) { fprintf(stderr, "  Run `lmq update` to install it.\n\n"); return 0; }

    fprintf(stderr, "  Upgrading with Homebrew...\n\n");
    if (run_brew(brew, "upgrade", TAP_FORMULA, NULL) != 0) { fprintf(stderr, "\n  `brew upgrade` failed (see above); nothing was changed by lmq itself.\n\n"); return 1; }
    snprintf(cmd, sizeof cmd, "list --versions %s", "lmq");
    brew_text(brew, cmd, out, sizeof out);
    fprintf(stderr, "\n  Done: %s. Restart any running `lmq serve` to use the new version.\n\n", out[0] ? out : "upgraded");
    return 0;
}
