#ifndef LMQ_UPDATE_H
#define LMQ_UPDATE_H

/* lmq --version text, for example "lmq 0.2.0 (commit abc1234)". */
const char *lmq_version_string(void);

/* lmq update [--check]: asks Homebrew whether a newer lmq is in the GAM3RG33K/tap tap and, unless --check is given, upgrades it with `brew upgrade`.
 * Nothing is downloaded by lmq itself: copies that were not installed by Homebrew get a short explanation instead. Returns a process exit code. */
int lmq_update(int argc, char **argv);

#endif
