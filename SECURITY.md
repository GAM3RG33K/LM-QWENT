# Security policy

## Supported versions

Only the latest commit on `main` is supported.

## What to be aware of

LM-QWENT Chat gives a language model tools that act on your machine:

- `read_file`, `list_dir`, `glob` and `grep` read files inside the workspace (the directory you start in, or `--workspace`) and, by default, anywhere under `/Users`; `--allow-dir` replaces that list and `--workspace-only` restricts the tools to the workspace. Paths are resolved and symlinks cannot escape the allowed folders.
- `write_file` and `edit_file` change files in the same allowed folders.
- `run_command` runs a shell (`zsh`) in the workspace with your user's permissions.
- `web_search` and `fetch_url` reach the network; fetched pages are untrusted text and may try to instruct the model (prompt injection). Tool results are encoded as plain text so they cannot inject control tokens, but the model can still be persuaded by their content.

The default permission level (`--permissions ask`) asks before every tool call. `dangerous` lets read-only tools run without asking. `yolo` (full access) runs everything without asking; use it only in a disposable workspace.

## The server (`lmq serve`)

- It binds to 127.0.0.1 by default and refuses requests whose `Host` header is not `localhost` or `127.0.0.1`, and sends no CORS headers, so a web page in your browser cannot use it.
- Any program on your machine can still call it; there is no login by default. `--api-key KEY` requires a bearer token, and binding to another address (`--host`) is refused without a key.
- The server only generates text; the tools run in the agent you connect (opencode, pi, Claude Code, Codex), with that agent's permissions and prompts.
- `lmq launch` edits `~/.pi/agent/models.json` (adds a provider, keeps a one-time backup) and writes files under `~/.config/lmq`; it does not change other agents' own configs.

## Reporting a vulnerability

Please do not open a public issue for security problems. If private vulnerability reporting is enabled on the repository, use it ("Report a vulnerability" on the repository's Security tab). Include the command line, the permission level, the steps to reproduce and the impact. This is a personal project; there is no response-time commitment.
