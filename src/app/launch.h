#ifndef LMQ_LAUNCH_H
#define LMQ_LAUNCH_H

/* lmq launch CLIENT [--model DIR] [--port N] [--serve-arg ARG]... [-- CLIENT ARGS...]
 * Starts `lmq serve` (unless one already answers on the port), points the client at it, runs the client and stops
 * the server it started when the client exits. Clients: pi, opencode (OpenAI format); claude, codex are listed
 * as not available until the server speaks their APIs. `lmq launch --list` shows the state. Returns an exit code. */
int lmq_launch(int argc, char **argv);

#endif
