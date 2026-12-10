#ifndef LMQ_SNAPSHOTS_H
#define LMQ_SNAPSHOTS_H

#include <stdbool.h>
#include <stddef.h>

/* Disk snapshots of a session after a fixed prompt prefix (the system prompt and tool block), shared by the chat and the server. */

/* Creates (if needed) and returns the snapshot directory: dir when given, otherwise ~/.cache/lmq. */
bool lmq_snap_dir_path(const char *dir, char *out, size_t cap);
/* Keeps the newest `keep` *.lmqsnap files in dir and removes the rest. */
void lmq_snap_prune(const char *dir, int keep);

/* Keeps the newest `keep` files with the given extension (for example ".lmqtail") and removes the rest. */
void lmq_snap_prune_ext(const char *dir, const char *ext, int keep);
/* Removes the oldest *ext files in dir until the remaining ones take at most max_bytes. */
void lmq_snap_prune_bytes(const char *dir, const char *ext, unsigned long long max_bytes);
/* Free space on the volume holding dir, in bytes (0 when unknown). */
unsigned long long lmq_snap_free_bytes(const char *dir);

/* Per-tool manifest (tools.txt in the snapshot folder): the system-prompt snapshot of each coding tool, by tool name and version, for one model folder.
 * Registering a snapshot for a tool whose prompt changed removes that tool's old snapshot file. The manifest is also the warm-up record:
 * a model folder with at least one entry has been warmed up (lmq warm-up). */
typedef struct { char name[64], version[64]; size_t tokens; long when; unsigned long long hash; } lmq_snap_tool;
/* true when the snapshot file of that prompt hash exists in dir */
bool lmq_snap_exists(const char *dir, unsigned long long hash);
void lmq_snap_register(const char *dir, const char *model_dir, const char *name, const char *version, unsigned long long hash, size_t tokens);
size_t lmq_snap_tools(const char *dir, const char *model_dir, lmq_snap_tool *out, size_t cap);
/* The model folder as the manifest names it (absolute, symlinks resolved); out when the folder cannot be resolved is the argument as given. */
const char *lmq_snap_canon(const char *dir, char *out, size_t cap);
/* true when the model folder has been warmed up for at least one tool; ntools and newest (unix time of the latest entry) are filled when given */
bool lmq_warmup_status(const char *dir, const char *model_dir, size_t *ntools, long *newest);

#endif
