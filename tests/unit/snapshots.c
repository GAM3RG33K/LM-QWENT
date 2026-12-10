/* Per-tool snapshot manifest and warm-up status. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "snapshots.h"

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void touch(const char *dir, unsigned long long h) { char p[600]; snprintf(p, sizeof p, "%s/%016llx.lmqsnap", dir, h); FILE *f = fopen(p, "w"); if (f) { fputs("x", f); fclose(f); } }
static bool exists(const char *dir, unsigned long long h) { char p[600]; snprintf(p, sizeof p, "%s/%016llx.lmqsnap", dir, h); return access(p, F_OK) == 0; }

int main(void) {
    char dir[] = "/tmp/lmq-snaptest-XXXXXX"; if (!mkdtemp(dir)) return 2;
    size_t n = 0; long newest = 0;
    CHECK(!lmq_warmup_status(dir, "/m/a", &n, &newest) && n == 0, "empty folder reports a warm-up");
    touch(dir, 0x11); touch(dir, 0x22); touch(dir, 0x33);
    lmq_snap_register(dir, "/m/a", "pi", "1.8.0", 0x11, 12000);
    lmq_snap_register(dir, "/m/a", "claude", "2.1.3", 0x22, 9000);
    CHECK(lmq_warmup_status(dir, "/m/a", &n, &newest) && n == 2 && newest > 0, "two tools expected, got %zu", n);
    CHECK(!lmq_warmup_status(dir, "/m/b", &n, &newest), "another model folder must not count");
    /* pi's prompt changes: its old snapshot goes, the other tool's stays */
    lmq_snap_register(dir, "/m/a", "pi", "1.9.0", 0x33, 12500);
    CHECK(!exists(dir, 0x11) && exists(dir, 0x22) && exists(dir, 0x33), "replacement removed the wrong files");
    lmq_snap_tool t[8]; n = lmq_snap_tools(dir, "/m/a", t, 8);
    CHECK(n == 2, "still two tools, got %zu", n);
    bool pi_new = false; for (size_t i = 0; i < n; i++) if (!strcmp(t[i].name, "pi") && !strcmp(t[i].version, "1.9.0") && t[i].tokens == 12500) pi_new = true;
    CHECK(pi_new, "pi entry not updated");
    /* the same prompt registered again keeps its file */
    lmq_snap_register(dir, "/m/a", "pi", "1.9.0", 0x33, 12500);
    CHECK(exists(dir, 0x33) && lmq_snap_tools(dir, "/m/a", t, 8) == 2, "re-registering the same prompt changed something");
    /* a second model folder with the same prompt hash: removing one entry must not delete the shared file */
    lmq_snap_register(dir, "/m/b", "pi", "1.9.0", 0x33, 12500);
    lmq_snap_register(dir, "/m/a", "pi", "2.0.0", 0x11, 12600);
    CHECK(exists(dir, 0x33), "a file still used by another model folder was removed");
    char cmd[200]; snprintf(cmd, sizeof cmd, "rm -rf %s", dir); if (system(cmd)) {}
    if (fails) { printf("%d failures\n", fails); return 1; }
    printf("snapshots: ok\n"); return 0;
}
