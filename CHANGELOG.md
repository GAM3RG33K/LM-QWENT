# Changelog

All notable changes are listed here. Dates are YYYY-MM-DD.

## Unreleased

## 0.2.4 - 2026-12-12

### Added
- `--4bit` for the downloaders: `lmq setup --4bit`, `scripts/download_tui.py MODEL_DIR --4bit` and `scripts/verify_qwen4.py MODEL_DIR --download-only --4bit` fetch both 4-bit checkpoints (Unsloth `UD-IQ4_XS`, 32.0 GB, into `MODEL_DIR/standard-iq4xs`, and OpenUncensored `IQ4_XS`, 32.2 GB, into `MODEL_DIR/uncensored-iq4xs`, each with its vision projector) instead of the default 1-bit one; with `--uncensored` only the uncensored one. New downloader profiles `standard-iq4xs` and `uncensored-iq4xs` (pinned revision, size and SHA-256). The model loader also finds shards in a `UD-IQ4_XS` sub-folder, and `lmq setup` now sets the vision projector file for the uncensored checkpoints.
- Repetition control for every client. While the model thinks, a mild repeat penalty (1.08 over the last 512 tokens) is applied unless the request sets its own `repeat_penalty`, `repetition_penalty`, `presence_penalty` or `frequency_penalty` (then those apply to the whole reply). Thinking is also limited: by the request's `thinking_budget`, `thinking_token_budget`, `max_thinking_tokens`, `reasoning.max_tokens` or Anthropic `budget_tokens`, otherwise by effort (low 2,048, high 8,192, xhigh 24,576 tokens), never more than half of the reply budget. When the limit is reached, or the last tokens are one block repeated four times, the server closes the thinking block for the model and it goes on to the answer. Checked on the OpenUncensored model: a 150-token budget cut the thinking and the reply was a normal answer.

### Fixed
- `lmq launch opencode` could answer with another model. opencode 2.x serves its clients from a background service that never reads the config `lmq launch` points it to, and it also reuses the model you picked last, so a run answered from a cloud model while the local server sat idle. `lmq launch` now starts opencode with `--standalone` (a private service that uses our config), names `lmq/qwen4` with `--model`, and the config limits opencode to the lmq provider and uses it for the small title model too. Found in a test run whose answer came from `subq-savant-1.4-free`.
- `lmq launch` now warns when the client finished without sending a single request to the server, so an answer from another model cannot pass unnoticed.
- Other clients' thinking settings were ignored too. The server now also reads `reasoning: {effort | enabled}` (OpenRouter style) and `thinking: {type}` or a bare `thinking` string (z.ai / DeepSeek style) on chat requests, and on the Anthropic endpoint `thinking: {type: "enabled", budget_tokens}` (up to 4096 tokens = low, up to 24000 = high, more = xhigh) and `output_config.effort`. Before, only `thinking: disabled` was read there, so Claude Code could turn thinking off but never choose a level. Checked on the OpenUncensored model through both endpoints.
- Thinking could not be turned off from pi. The pi entry written by `lmq launch pi` set `supportsReasoningEffort` to false, so pi sent no thinking setting at all and the server fell back to its default (thinking on). The entry now sets `supportsReasoningEffort: true` and `thinkingFormat: "qwen"`, and the server accepts the top-level `enable_thinking` field that format sends. Existing installs: re-run `lmq launch pi`, or add those two keys to the `lmq` entry's `compat` in `~/.pi/agent/models.json`. Checked on the OpenUncensored model: `enable_thinking: false` (top-level or inside `chat_template_kwargs`) and `reasoning_effort: "none"` give 0 thinking characters; `enable_thinking: true` thinks.

## 0.2.3 - 2026-12-10

### Models
- The OpenUncensored `IQ1_M` fine-tune now loads and answers on the Metal engine. Its file mixes codecs the engine had no Metal kernels for; Q4_0, Q6_K, IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS are now wired in (the kernels were already in the Metal source), and IQ4_XS gets the block size its kernel divides by. `make test-mtl` against the file: every new codec matches the CPU path to about 1e-7 for single vectors and for the expert-indexed kernels, and to about 1e-6 for the matrix kernels; the one exception is the Q4_K matrix kernel on a 2048x2048 tensor (3.8e-3 against the CPU, the single-vector kernel on the same data is exact), which is still under investigation. Checked with one short prompt (coherent answer, about 9 tok/s decode on a short context); speed and accuracy against llama.cpp are not measured.

## 0.2.2 - 2026-12-10

### Fixes
- `lmq setup --auto`: the download screen now follows the current run's report (it used to lock onto an older run's report and freeze at its byte count while the download went on), and `--uncensored` looks for an existing model in `DIR/uncensored` (it looked in `DIR`, so a finished download was fetched and hashed again).

## 0.2.1 - 2026-12-10

### Setup
- `lmq setup` now checks the machine (Apple silicon, macOS, Xcode command-line tools, Python) and the disk space, with a breakdown of what is needed (model shards, vision projector, settings, warm-up snapshots, chat caches, headroom). `lmq setup --check` only reports; `lmq setup --auto` downloads and verifies the model (resumable, live progress screen), saves the lmq-modelfile and, with `--warm-up`, prepares the coding tools; it refuses a download that cannot fit unless `--force` is given.
- The README now lists what is set up (the downloader's two checkpoints only; other models or quantizations may not work), has install and update instructions for Homebrew, and current prefill and agent measurements.

## 0.2.0 - 2026-12-10

### Releases and updates
- Versioned releases: `VERSION` is the single source, `lmq --version` prints it with the commit, `make install PREFIX=...` installs the binary. Install with Homebrew (`brew install GAM3RG33K/tap/lmq`; the tap builds from the tagged source) and update with `lmq update` (it asks Homebrew; `lmq update --check` only reports) or `brew upgrade lmq`. `scripts/release.sh` tags a release and updates the tap; see docs/RELEASING.md.

### lmq-modelfile
- `lmq chat` and `lmq serve` ask once for the model folder and defaults, save them in an lmq-modelfile and need no arguments afterwards. `lmq setup` re-asks, `--modelfile FILE` selects a file, flags override the file. `lmq launch` reads the model folder and port from it.

### Downloader
- `scripts/download_tui.py --uncensored` fetches the OpenUncensored `IQ1_M` fine-tune (pinned revision, size and SHA-256, resumable) into `MODEL_DIR/uncensored`.

### Release policy
- Open for cloning and forking; pull requests and issues are not accepted. Issue and pull request templates and the code of conduct were removed.

### Server
- Sampling is random from run to run (the generator is seeded from the clock and the process id at start); `--seed N` or a request's `seed` repeats a run exactly. A seed now names the whole stream (before, seeding XORed into the running state, so the same seed twice did not repeat).
- Prompt-tail snapshots (`*.lmqtail`): the end of each prompt is kept on disk, so a restarted server or a resumed chat restores it and reads only what is new (the rolling checkpoint used to live and die with the process).
- `lmq warm-up` skips tools whose version and snapshot are unchanged (`--force` overrides); `lmq launch` warns when the tool's version differs from the warmed-up one, when no warm-up exists, or when its snapshot is gone.
- Live screens at a terminal: `lmq serve` and `lmq chat` show the model load (stage, bar, elapsed), and every long prompt being read (who sent it, tokens to read, how many came from the cache, bar, speed, ETA, elapsed) in the same style as `lmq warm-up`. Piped or logged output, `NO_COLOR` and `NO_PANEL=1` keep plain lines.
- `lmq warm-up`: reads the system prompt and tool list of every installed coding tool once and saves its snapshot (live progress screen, attach mode for a second invocation, `~/.cache/lmq/tools.txt` as the per-tool, per-model record; `serve` and `chat` note when a model folder has none). A tool whose prompt changed gets a new snapshot that replaces the old one.
- Tool calls stream while the model writes them (name first, then the arguments in pieces) on all three endpoints, so clients show a long `write` call growing instead of waiting for it to finish. The tool-call reader is `src/app/toolstream.c`, checked against the whole-text parser at many chunk sizes (`tests/unit/toolstream.c`).
- A client that disconnects during generation stops it within 8 tokens (a long buffered tool call used to run to the end and block the next request, which then timed out).
- The last reply is kept as the model wrote it when only its tokenization differs from the rebuilt prompt, instead of being read again.
- Snapshot grid: the session is saved every 4096 prompt tokens (3 GB cap, `LMQ_GRID_CAP_MB`), and a long prompt or a resumed chat restores the longest matching one.
- The server sends no CORS headers and, when bound to loopback, rejects requests whose Host header is not localhost (DNS-rebinding guard).
- `lmq serve`: OpenAI-compatible `/v1/chat/completions` with streaming, tool calls, reasoning content, usage with cached-token counts, stop sequences and per-request sampling and effort. One live session with prefix reuse, a rolling checkpoint and the shared system-prompt snapshot. Works with opencode and pi; see docs/SERVER.md.
- Anthropic Messages (`/v1/messages`) and OpenAI Responses (`/v1/responses`) endpoints.
- `lmq launch pi|opencode|claude|codex` starts the server and runs the agent against it.

## 0.1.0 - 2026-12-09

First public version.

### Engine
- Qwen4-35B-A3B (`qwen4exp`) inference from GGUF: hyper-connections, gated delta-net, gated attention with interleaved M-RoPE and a sparse top-k indexer, 256-expert MoE with a shared expert, per-layer n-gram embeddings.
- Metal engine: llama.cpp matrix kernels plus custom kernels for every layer op, batched prefill in 1024-token blocks, sparse attention on the GPU at any position, 16-bit and 8-bit KV cache.
- Expert streaming from the SSD through a budgeted cache; explicit memory budget (`--ram-fraction`, `--ram-gb`); optional OS page cache second level.
- Disk snapshots of the system-prompt and tools prefix.
- Vision projector (images, video frames) loaded only while encoding.
- Accuracy against llama.cpp: top-1 10/10, mean KL 0.0038 over 2,300 tokens.

### Chat (LM-QWENT Chat)
- Full-screen terminal UI: setup menu, loading feed, message blocks, collapsed thinking, markdown, tool and approval cards, status bar progress.
- Tools: read/write/edit files, list, glob and grep (ripgrep), shell, SearXNG web search, page fetch, calculator, time; permission levels ask / dangerous / yolo.
- Context compression at 90% of the window; commands for thinking, effort, sampling, system prompt, reset, vision, images.
- Defaults: 131,072-token context, 8-bit KV, thinking on with low effort, 32,768-token replies.
