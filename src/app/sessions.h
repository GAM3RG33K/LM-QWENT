#ifndef LMQ_SESSIONS_H
#define LMQ_SESSIONS_H

#include <stdbool.h>
#include <stddef.h>

#include "agent.h"

/* Saved chat sessions: one JSON file per conversation in ~/.local/share/lmq/sessions (LMQ_SESSIONS_DIR overrides),
 * written after every turn so a chat can be resumed by id after the program exits. Only the conversation text is
 * stored (messages, reasoning, tool calls and results); the model's state is rebuilt by reading it again on resume. */

typedef struct {
    char id[40];
    char title[120];          /* first user message, shortened */
    char workspace[512];
    char model[128];
    char updated[32];         /* local time, YYYY-MM-DD HH:MM */
    long updated_t;
    int n_messages;
} lmq_session_info;

/* A new id: YYYYMMDD-HHMMSS-xxxx. */
void lmq_sessions_new_id(char *out, size_t cap);

/* Writes the conversation (system messages excluded). Returns false on any failure. */
bool lmq_sessions_save(const char *id, const lmq_conv *conv, const char *model, const char *workspace);

/* Loads a saved conversation into conv (appended after whatever conv already holds, e.g. a system prompt).
 * id may be a unique prefix. The full id is written to id_out. */
bool lmq_sessions_load(const char *id, lmq_conv *conv, lmq_session_info *info, char *id_out, size_t id_cap, char *err, size_t err_size);

/* The most recently updated sessions, newest first; workspace NULL lists all. Returns the count. */
int lmq_sessions_list(lmq_session_info *out, int max, const char *workspace);

#endif
