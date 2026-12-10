#include "snapshots.h"

#include <dirent.h>
#include <limits.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

bool lmq_snap_dir_path(const char *dir, char *out, size_t cap) {
    const char *h = getenv("HOME");
    if (dir) snprintf(out, cap, "%s", dir); else if (h) snprintf(out, cap, "%s/.cache/lmq", h); else return false;
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s", out);
    for (char *p = tmp + 1; *p; p++) if (*p == '/') { *p = 0; mkdir(tmp, 0755); *p = '/'; }
    return mkdir(tmp, 0755) == 0 || errno == EEXIST;
}
/* keep the newest few snapshots (each is tens to hundreds of MB) */
void lmq_snap_prune(const char *dir, int keep) { lmq_snap_prune_ext(dir, ".lmqsnap", keep); }
void lmq_snap_prune_ext(const char *dir, const char *ext, int keep) {
    const size_t xl = strlen(ext);
    DIR *d = opendir(dir); if (!d) return;
    typedef struct { char name[300]; time_t t; } snap_ent; snap_ent e[256]; int n = 0; struct dirent *de;
    while ((de = readdir(d)) && n < 256) { size_t l = strlen(de->d_name); if (l > xl && !strcmp(de->d_name + l - xl, ext)) { char p[1500]; snprintf(p, sizeof p, "%s/%s", dir, de->d_name); struct stat sb; if (!stat(p, &sb)) { snprintf(e[n].name, sizeof e[n].name, "%s", de->d_name); e[n++].t = sb.st_mtime; } } }
    closedir(d);
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (e[j].t > e[i].t) { snap_ent x = e[i]; e[i] = e[j]; e[j] = x; }
    for (int i = keep; i < n; i++) { char p[1500]; snprintf(p, sizeof p, "%s/%s", dir, e[i].name); remove(p); }
}



/* removes the oldest files with the given extension until the rest fit in max_bytes */
void lmq_snap_prune_bytes(const char *dir, const char *ext, unsigned long long max_bytes) {
    DIR *d = opendir(dir); if (!d) return;
    typedef struct { char name[300]; time_t t; unsigned long long sz; } ent; ent *e = malloc(1024 * sizeof *e); int n = 0; struct dirent *de; const size_t xl = strlen(ext);
    if (!e) { closedir(d); return; }
    while ((de = readdir(d)) && n < 1024) { size_t l = strlen(de->d_name); if (l > xl && !strcmp(de->d_name + l - xl, ext)) { char p[1500]; snprintf(p, sizeof p, "%s/%s", dir, de->d_name); struct stat sb; if (!stat(p, &sb)) { snprintf(e[n].name, sizeof e[n].name, "%s", de->d_name); e[n].t = sb.st_mtime; e[n].sz = (unsigned long long)sb.st_size; n++; } } }
    closedir(d);
    unsigned long long total = 0; for (int i = 0; i < n; i++) total += e[i].sz;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (e[j].t < e[i].t) { ent x = e[i]; e[i] = e[j]; e[j] = x; }      /* oldest first */
    for (int i = 0; i < n && total > max_bytes; i++) { char p[1500]; snprintf(p, sizeof p, "%s/%s", dir, e[i].name); if (!remove(p)) total -= e[i].sz; }
    free(e);
}

unsigned long long lmq_snap_free_bytes(const char *dir) {
    struct statvfs v; if (statvfs(dir, &v)) return 0;
    return (unsigned long long)v.f_bavail * (unsigned long long)v.f_frsize;
}

/* ---- per-tool snapshot manifest: tools.txt, one line per tool and model: name, version, prefix hash, tokens, time, model folder (tab separated) ---- */
typedef struct { char name[64], version[64], model[600]; unsigned long long hash; size_t tokens; long when; } manifest_line;

static size_t manifest_read(const char *dir, manifest_line *out, size_t cap) {
    char path[1500]; snprintf(path, sizeof path, "%s/tools.txt", dir);
    FILE *f = fopen(path, "r"); if (!f) return 0;
    size_t n = 0; char line[1000];
    while (n < cap && fgets(line, sizeof line, f)) {
        manifest_line m; memset(&m, 0, sizeof m); unsigned long long h = 0, tk = 0; long w = 0;
        const int k = sscanf(line, "%63[^\t]\t%63[^\t]\t%llx\t%llu\t%ld\t%599[^\n]", m.name, m.version, &h, &tk, &w, m.model);
        if (k >= 5) { m.hash = h; m.tokens = (size_t)tk; m.when = w; out[n++] = m; }
    }
    fclose(f); return n;
}
static void manifest_write(const char *dir, const manifest_line *m, size_t n) {
    char path[1500], tmp[1520]; snprintf(path, sizeof path, "%s/tools.txt", dir); snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w"); if (!f) return;
    for (size_t i = 0; i < n; i++) fprintf(f, "%s\t%s\t%016llx\t%zu\t%ld\t%s\n", m[i].name, m[i].version, m[i].hash, m[i].tokens, m[i].when, m[i].model);
    fclose(f); rename(tmp, path);
}

void lmq_snap_register(const char *dir, const char *model_dir, const char *name, const char *version, unsigned long long hash, size_t tokens) {
    manifest_line *m = malloc(64 * sizeof *m); if (!m) return;
    const char *md = model_dir ? model_dir : "";
    size_t n = manifest_read(dir, m, 63);
    for (size_t i = 0; i < n; i++) {
        if (strcmp(m[i].name, name) || strcmp(m[i].model, md)) continue;
        if (m[i].hash != hash) {                                   /* the tool's prompt changed: the old snapshot is replaced (unless another entry shares it) */
            bool shared = false; for (size_t j = 0; j < n; j++) if (j != i && m[j].hash == m[i].hash) shared = true;
            if (!shared) { char p[1500]; snprintf(p, sizeof p, "%s/%016llx.lmqsnap", dir, m[i].hash); remove(p); }
        }
        memmove(m + i, m + i + 1, (n - i - 1) * sizeof *m); n--; i--;
    }
    manifest_line e; memset(&e, 0, sizeof e);
    snprintf(e.name, sizeof e.name, "%s", name); snprintf(e.version, sizeof e.version, "%s", version ? version : ""); snprintf(e.model, sizeof e.model, "%s", md);
    e.hash = hash; e.tokens = tokens; e.when = (long)time(NULL);
    m[n++] = e; manifest_write(dir, m, n); free(m);
}

size_t lmq_snap_tools(const char *dir, const char *model_dir, lmq_snap_tool *out, size_t cap) {
    manifest_line *m = malloc(64 * sizeof *m); if (!m) return 0;
    const size_t n = manifest_read(dir, m, 64); size_t k = 0; const char *md = model_dir ? model_dir : "";
    for (size_t i = 0; i < n && k < cap; i++) { if (strcmp(m[i].model, md)) continue; snprintf(out[k].name, sizeof out[k].name, "%s", m[i].name); snprintf(out[k].version, sizeof out[k].version, "%s", m[i].version); out[k].tokens = m[i].tokens; out[k].when = m[i].when; out[k].hash = m[i].hash; k++; }
    free(m); return k;
}

bool lmq_warmup_status(const char *dir, const char *model_dir, size_t *ntools, long *newest) {
    lmq_snap_tool t[64]; const size_t n = lmq_snap_tools(dir, model_dir, t, 64); long nw = 0;
    for (size_t i = 0; i < n; i++) if (t[i].when > nw) nw = t[i].when;
    if (ntools) *ntools = n; if (newest) *newest = nw;
    return n > 0;
}

const char *lmq_snap_canon(const char *dir, char *out, size_t cap) {
    char tmp[PATH_MAX];
    if (!dir || !realpath(dir, tmp)) { snprintf(out, cap, "%s", dir ? dir : ""); return out; }
    snprintf(out, cap, "%s", tmp); return out;
}

bool lmq_snap_exists(const char *dir, unsigned long long hash) { char p[1500]; snprintf(p, sizeof p, "%s/%016llx.lmqsnap", dir, hash); return access(p, F_OK) == 0; }
