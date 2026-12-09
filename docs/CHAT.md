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

## Defaults (owner decision 2026-12-09)

For `lmq chat`: thinking on, effort low, temperature 0.70, max reply 32768 tokens, context window 131072, memory budget default (about 46% of RAM), vision off, a short default system prompt (LM-Quant Chat, powered by the checkpoint's model name from its metadata, an assistant that is also a careful coding agent, about 150 tokens; `--system none` or `/system none` removes it, `--system TEXT` replaces it), KV cache 8-bit. Tools are on by default in interactive mode (`-i`; each call asks first; `--no-tools` turns them off) and off in one-shot mode (`--tools` turns them on). Every default can be changed in the setup menu or by flag (`--effort default|xhigh|high|low|off`, `--no-think`, `--max-tokens`, `--context`, `--kv-bits 16`, `--no-tools`). Open item: the 130K-token needle test has only been run with 16-bit KV; run it with the 8-bit default before relying on long-range recall.

## Full-screen mode

In a terminal, `-i` runs a full-screen interface on the alternate screen (your shell history is restored on exit; `--no-tui` keeps the plain scrolling mode, which is also used when input or output is piped). Layout: a header bar (model, context used/total, tokens per second, memory), the conversation scrolling in the middle (thinking is shown dimmed and the `</think>` marker hidden), a status bar (thinking, effort, temperature, max reply, vision and key hints) and the input line at the bottom.

Keys: Enter sends (an empty line is ignored), Ctrl-C clears the line while typing and stops a reply while the model is writing, Ctrl-D on an empty line quits, arrows / Home / End / Ctrl-A / Ctrl-E move, Ctrl-U / Ctrl-K / Ctrl-W delete, Up / Down walk the last 40 messages, pasted text may contain newlines (bracketed paste). Slash commands (`/help`) work as before. The setup menu and the loading feed run first on the normal screen; the chat screen replaces them when the model is ready. Checked 2026-12-09 in a 100x30 pseudo-terminal rendered with a virtual screen: header, scrolling feed, status bar and input row in place, a tool call answered, Ctrl-C stopped a long reply, Ctrl-D restored the screen.

## Leaving the chat

Only the user ends a chat: `/quit`, or Ctrl-D on an empty input line. An empty Enter is ignored, `/exit` is not a command, Ctrl-C clears the line or stops a reply, and a failed turn (a message that does not fit the window, a read or render error) is reported and the chat continues; the next message re-reads the conversation, `/reset` starts a new one. When input is piped from a file instead of a terminal, the end of that file also ends the chat (there is no user to wait for). Cmd-D cannot be used: macOS terminals keep Command shortcuts for themselves (Cmd-D splits the window in Terminal and iTerm2) and never pass them to the program.

## Tools and permissions (2026-12-09)

Default chat tools (11): calculator, current_time; read_file (numbered lines, offset/limit), list_dir, glob, grep (ripgrep when installed - `brew install ripgrep`; it respects .gitignore and skips hidden files; a built-in POSIX-regex search is the fallback) - all limited to the workspace (the current directory, or `--workspace DIR`, symlinks resolved); write_file, edit_file (exact, unique match unless replace_all), run_command (zsh in the workspace, timeout, output head and tail); web_search through SearXNG (`--searxng URL`; `http://localhost:8888` is used automatically when it answers, `--no-search` turns it off); fetch_url (HTML to text with the page title, a note for pages that need JavaScript).

Permission levels (`--permissions ask|dangerous|yolo`, menu item 11, `/permissions` in chat, shown in the status bar):
- ask (default): every tool call asks first.
- dangerous: read-only tools inside the workspace (calculator, current_time, read_file, list_dir, glob, grep) run without asking; writing files, running commands, the network and configured/MCP tools ask.
- yolo: nothing asks (`--yes-tools` is the same). run_command can then do anything your user account can.

Checked 2026-12-09: `make test` (tool tests cover reads with offsets, writes and edits inside the workspace, refusals through `..` and symlinks, glob, grep, the shell with exit codes and timeouts); in chat the model found `lmq_session_save` with grep, read the lines around it, and answered a web question from SearXNG results.

## Chat screen rendering (2026-12-09, `src/app/tui.c`)

The conversation is drawn as blocks: your message with a blue bar; the model's thinking collapsed to one line ("thought for 2.1 s · 32 tokens") or shown dimmed with `/thinking show`; the answer with light markdown (headings, bullet and numbered lists, **bold**, `inline code`, fenced code blocks in a framed gutter, quotes, word wrap); tool calls as cards (`◆ grep lmq_session_load ✓` with the first lines of the result) and approval cards (`? run_command make test  allow? [y]es / [n]o`, a single key); a dim line with tokens, speed and time after each answer. Reading the prompt, thinking and writing progress, snapshot restores and speed go to the status bar and the header instead of the conversation. A welcome block lists the model, workspace, tools, permission level and context. Checked in a 110x44 pseudo-terminal rendered with a virtual screen.

## Where the file tools may go

The workspace is the directory you start in (`--workspace DIR` to change it): relative paths and `run_command` start there. Besides the workspace, the file tools may use absolute paths under `/Users` by default (every user's home folder), so you can point the chat at another project without restarting. `--allow-dir DIR` (repeatable) replaces that list, `--workspace-only` removes it. Paths are resolved (symlinks included) before the check, and anything outside the allowed folders is refused. The welcome block and the system prompt list the allowed folders. Writing and running commands still follow the permission level.
