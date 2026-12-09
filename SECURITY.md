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

## Reporting a vulnerability

Please do not open a public issue for security problems. Use GitHub's private vulnerability reporting ("Report a vulnerability" on the repository's Security tab). Include the command line, the permission level, the steps to reproduce and the impact. We aim to acknowledge reports within a week.
