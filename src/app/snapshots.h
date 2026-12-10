#ifndef LMQ_SNAPSHOTS_H
#define LMQ_SNAPSHOTS_H

#include <stdbool.h>
#include <stddef.h>

/* Disk snapshots of a session after a fixed prompt prefix (the system prompt and tool block), shared by the chat and the server. */

/* Creates (if needed) and returns the snapshot directory: dir when given, otherwise ~/.cache/lmq. */
bool lmq_snap_dir_path(const char *dir, char *out, size_t cap);
/* Keeps the newest `keep` *.lmqsnap files in dir and removes the rest. */
void lmq_snap_prune(const char *dir, int keep);

/* Removes the oldest *ext files in dir until the remaining ones take at most max_bytes. */
void lmq_snap_prune_bytes(const char *dir, const char *ext, unsigned long long max_bytes);
/* Free space on the volume holding dir, in bytes (0 when unknown). */
unsigned long long lmq_snap_free_bytes(const char *dir);

#endif
