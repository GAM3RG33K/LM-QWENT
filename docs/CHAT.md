# Interactive chat

    build/lmq chat /path/to/UD-IQ1_S -i [--context N] [--max-tokens N] [--temp T] [--no-think] [--effort xhigh|high|low|off]

`-i` keeps one session alive: each message is appended to what the model already holds, so a follow-up only reads the new tokens ("earlier tokens reused" in the status line). Leave with `/quit` or Ctrl-D (on an empty input line); nothing else ends the chat. Default context is 8192; use `--context 131072` for long conversations (and `--ram-gb` for larger windows, see PERFORMANCE.md).

Context compression: when the next message plus the reply limit would pass 90% of the window (windows of 4096 tokens or more), the model first writes a summary of the conversation (up to 700 tokens, thinking off). The conversation is then rebuilt as the system prompt, the summary and the last messages, read once into a fresh session, and your message is answered from there. Checked 2026-12-09 with `--context 4096`: a codeword given in the first message was kept in the summary and recalled after the compression.

## Setup menu and in-chat commands

In a terminal, `-i` first shows a setup menu (skip it with `--no-menu`): thinking on/off, effort, temperature, max reply tokens, context window, memory budget (GB), vision (path of the projector file) and a system prompt. The context window and memory budget are applied when the model loads, so they can only be set here or on the command line.

Commands inside the chat (also usable before the first message):

    /think on|off      /effort xhigh|high|low|off|default (used when thinking is on)
    /temp T  /top-k K  /top-p P  /seed S  /max N
    /system TEXT       new system prompt; the next message starts a new conversation
    /reset             forget the conversation
    /vision PATH|off   projector file; /image PATH attaches an image to the next message
    /status  /stats    settings, context use, memory, cache hits and misses
    /help  /quit

Vision weights cost nothing while idle: the 0.9 GB image encoder is opened when an image is attached and freed right after (it adds up to a few hundred MB of footprint during the encode; a 640x488 image took 4.6 s). Checked 2026-12-09: a news-page image gave "MEN WALK ON MOON" and a follow-up in the same session "July 21, 1969". Images are dropped when the conversation is compressed or reset. Video is not available in interactive mode yet.

## Tools in chat

`-i --tools` (or menu item 9) gives the model the built-in tools (calculator, current_time, fetch_url; `--tools-config FILE` for others, `--yes-tools` to stop asking before each call). Tool results are appended to the session like any other message, so a tool round costs only the new tokens (checked 2026-12-09: four tool turns, each round read 17 to 40 new tokens). Tool results are encoded as plain text, so a web page cannot inject control tokens. There is no limit on tool rounds per message (`--max-rounds N` sets one if you want it); Ctrl-C while the model is writing stops the reply and skips its tool calls.

## Snapshots of the system prompt and tools

With a system prompt or tools, the state after that block (everything before the first user turn) is saved to `~/.cache/lmq/` (`--snap-dir DIR` to change, `--no-snap` to turn off; the newest 4 files are kept, tens to hundreds of MB each) and restored in the next session instead of being read again. A snapshot is keyed by the weight files, the context window, the KV format and the exact tokens of the block, so changing any of them reads the block afresh. Checked 2026-12-09 with the three built-in tools (392 tokens, 77 MB): first run reads the block and saves in 0.13 s; later runs restore it in 0.03 s instead of about 6 s; greedy output identical with and without the snapshot. The engine API is `lmq_session_save` / `lmq_session_load` (GPU engine, KV in memory).

## KV cache precision

`--kv-bits 8` (menu item 10) halves the memory of the conversation cache (about 11 KB instead of 22 KB per position), so 256K context fits the default budget. Accuracy check on 2300 tokens against llama.cpp: top-1 10/10, mean KL 0.0045 against 0.0038 with half precision. Default stays 16-bit until the 130K needle test passes with 8-bit.

## Loading screen

After the setup menu, a live feed shows memory (available and swap in use, with a warning when the machine is already swapping) and the load stage with a bar and elapsed time: reading the model files, compiling the GPU kernels, loading the tokenizer, loading the layers (n/40), reserving the expert cache, preparing the GPU buffers. When the model is ready the screen is cleared and replaced by the chat screen: a header with the model, context, KV precision and your settings, then the prompt. A 200 s load was observed once with 3 GB of swap in use (a normal load is 2 to 5 s), so the swap warning matters: close other apps first.

## The lmq-modelfile

The first `lmq chat` or `lmq serve` asks a few questions (model folder, context window, KV bits, memory budget, thinking, effort, temperature, reply length, tools, permissions, vision file, system prompt; the server asks for address and port) and saves the answers as a plain text file of `key value` lines. Lookup order: `--modelfile FILE`, `./lmq-modelfile`, `~/.config/lmq/lmq-modelfile`. With a file present, `lmq chat` opens an interactive chat and `lmq serve` starts the server with no further arguments.

- `lmq setup` asks the questions again (`--setup` does the same before a chat or serve).
- `--modelfile FILE` uses another file; if it does not exist yet and you are at a terminal, the questions are asked and saved there.
- `--no-modelfile` ignores any file; `--menu` shows the older per-run settings menu.
- Command-line flags (`--context`, `--temp`, `--effort`, `--port`, ...) override the file. A MODEL_DIR on the command line overrides `model_dir`.
- Keys: `model_dir context kv_bits ram_gb thinking effort temperature top_k top_p max_tokens tools permissions vision system host port`.

## Defaults

For `lmq chat`: thinking on, effort low, temperature 0.70, max reply 32768 tokens, context window 131072, memory budget default (about 46% of RAM), vision off, a short default system prompt (LM-Quant Chat, powered by the checkpoint's model name from its metadata, an assistant that is also a careful coding agent, about 150 tokens; `--system none` or `/system none` removes it, `--system TEXT` replaces it), KV cache 8-bit. Tools are on by default in interactive mode (`-i`; each call asks first; `--no-tools` turns them off) and off in one-shot mode (`--tools` turns them on). Every default can be changed in the setup menu or by flag (`--effort default|xhigh|high|low|off`, `--no-think`, `--max-tokens`, `--context`, `--kv-bits 16`, `--no-tools`). Open item: the 130K-token needle test has only been run with 16-bit KV; run it with the 8-bit default before relying on long-range recall.

## Terminal interface

In a terminal, `-i` runs the chat in the terminal's normal screen, so the whole conversation stays in the terminal's own scrollback: scroll up to the first message at any time, search it (Cmd-F) and copy from it. Only two things are drawn in place: a one-line progress indicator (reading the prompt, thinking, preparing a tool call) and, while waiting for your message, a status line (context used, speed, memory, thinking, effort, tool permissions) above the input line. `--no-tui` gives plain line-by-line mode, which is also used when input or output is piped.

Keys: Enter sends (an empty line is ignored), Ctrl-C clears the line while typing and stops a reply while the model is writing, Ctrl-D on an empty line quits, arrows / Home / End / Ctrl-A / Ctrl-E move, Ctrl-U / Ctrl-K / Ctrl-W delete, Up / Down walk the last 40 messages, pasted text may contain newlines (bracketed paste). Checked 2026-12-09 in a 100x24 pseudo-terminal: after three turns the welcome block and the first message were in the scrollback.

## Chat screen rendering (2026-12-09, `src/app/tui.c`)

The conversation is drawn as blocks: your message with a blue bar; the model's thinking collapsed to one line ("thought for 2.1 s · 32 tokens") or shown dimmed with `/thinking show`; the answer with light markdown (headings, bullet and numbered lists, **bold**, `inline code`, fenced code blocks in a framed gutter, quotes, word wrap); tool calls as cards (`◆ grep lmq_session_load ✓` with the first lines of the result) and approval cards (`? run_command make test  allow? [y]es / [n]o`, a single key); a dim line with tokens, speed and time after each answer. Reading-the-prompt and thinking progress and snapshot restores are shown on one transient line; speed, context and memory are on the status line above the input. A welcome block lists the model, workspace, tools, permission level and context. Checked in a 110x44 pseudo-terminal rendered with a virtual screen.

## Where the file tools may go

The workspace is the directory you start in (`--workspace DIR` to change it): relative paths and `run_command` start there. Besides the workspace, the file tools may use absolute paths under `/Users` by default (every user's home folder), so you can point the chat at another project without restarting. `--allow-dir DIR` (repeatable) replaces that list, `--workspace-only` removes it. Paths are resolved (symlinks included) before the check, and anything outside the allowed folders is refused. The welcome block and the system prompt list the allowed folders. Writing and running commands still follow the permission level.

## Sessions, links, progress (2026-12-09)

- **Sessions.** Every interactive chat gets an id (`YYYYMMDD-HHMMSS-xxxx`) and is saved after each turn to `~/.local/share/lmq/sessions/<id>.json` (messages, reasoning, tool calls and results; `LMQ_SESSIONS_DIR` overrides the folder, `--no-save` turns it off). On exit the chat prints the command to continue it. `--resume ID` (a unique start of the id is enough) shows the saved conversation and continues it; `--continue` resumes the most recent session of this workspace. In the chat: `/sessions` lists saved chats, `/session` shows this one, `/resume ID` switches to another at your next message. The model's state is not saved: the conversation is read again on the first message after a resume (the system prompt and tools come from their snapshot).
- **Thinking** is shown by default in grey italics; `/thinking hide` collapses it to one summary line.
- **Context use** is shown after every answer ("context 1.6% used") and on the status line above the input (tokens used of the window, speed, memory).
- **Working directory** is shown on its own line above the input (`▸ ~/ai/lm-quant`).
- **Clickable paths.** Paths in answers and in tool cards that name an existing file or folder (relative to the workspace, absolute, or `~/...`, with an optional `:line`) are terminal hyperlinks (OSC 8): Cmd-click opens them in iTerm2, Ghostty, WezTerm, kitty or the VS Code terminal. Apple's Terminal shows them as plain text.
- **Progress.** A spinner with elapsed seconds runs whenever the engine is busy without output: preparing a turn, reading the prompt (with percent and speed), thinking with hidden thinking, preparing or running a tool call, compressing the conversation.
