#include "snapshots.h"

#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>

bool lmq_snap_dir_path(const char *dir, char *out, size_t cap) {
    const char *h = getenv("HOME");
    if (dir) snprintf(out, cap, "%s", dir); else if (h) snprintf(out, cap, "%s/.cache/lmq", h); else return false;
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s", out);
    for (char *p = tmp + 1; *p; p++) if (*p == '/') { *p = 0; mkdir(tmp, 0755); *p = '/'; }
    return mkdir(tmp, 0755) == 0 || errno == EEXIST;
}
/* keep the newest few snapshots (each is tens to hundreds of MB) */
void lmq_snap_prune(const char *dir, int keep) {
    DIR *d = opendir(dir); if (!d) return;
    typedef struct { char name[300]; time_t t; } snap_ent; snap_ent e[256]; int n = 0; struct dirent *de;
    while ((de = readdir(d)) && n < 256) { size_t l = strlen(de->d_name); if (l > 9 && !strcmp(de->d_name + l - 8, ".lmqsnap")) { char p[1500]; snprintf(p, sizeof p, "%s/%s", dir, de->d_name); struct stat sb; if (!stat(p, &sb)) { snprintf(e[n].name, sizeof e[n].name, "%s", de->d_name); e[n++].t = sb.st_mtime; } } }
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
