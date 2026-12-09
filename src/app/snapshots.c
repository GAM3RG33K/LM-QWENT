#include "snapshots.h"

#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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


