# Changelog

All notable changes are listed here. Dates are YYYY-MM-DD.

## Unreleased

### Added
- `--prefill-block 1024|2048` for `lmq chat` and `lmq serve` (1024 by default): read long prompts in blocks of 2048 tokens. Every block reads each expert once, so doubling the block halves the SSD reads. The larger buffers borrow slots from the end of the expert cache only while a prompt longer than 1024 tokens is read and give them back empty afterwards, so generation keeps the whole cache. Measured on the 4-bit file with a 35,312-token prompt: prompt reading went from 130 to 160 tok/s (about 23% faster), SSD reads from 604 to 314 GB, peak footprint 7,973 MB against 7,959 MB, generation speed afterwards unchanged, both hidden notes found. The block stays at 1024 if the larger buffers would need more than a third of the cache. 4096 was faster still (173 tok/s) but its peak footprint reached 8,057 MB, over the 8 GB limit, so it is not offered.
- The lmq-modelfile has two new keys, `cache_route` (off, on or SKIP,MARGIN) and `prefill_block` (1024 or 2048), so `lmq chat`, `lmq serve` and `lmq launch` can use `--cache-route` and `--prefill-block` without arguments. Both are off by default. `lmq setup` asks about them.
- `--cache-route on|off|SKIP,MARGIN` for `lmq chat` and `lmq serve` (off by default): cache-aware routing while generating. When a chosen expert is not in memory and its routing weight is below SKIP (on = 0.15), the engine uses the best-ranked expert that is in memory and whose router score is within MARGIN (on = 1.5) of it, or else leaves the expert out (at most 2 changes per layer); the weights are recomputed for the final set. Measured on the 4-bit OpenUncensored IQ4_XS file: a 300-token story went from 7.6 to 9.4 tok/s to 18.5 to 18.7 tok/s (two runs each, back to back), SSD reads per run halved (33.8 to 16.7 GB); after a 10K-token prompt, decode went from 6.7 to 10.9 tok/s. Accuracy cost (`build/lmq-expertkl ... car:0.15,1.5`, 256 tokens teacher forced): top-1 agreement 85.5%, mean KL 0.099, perplexity 9.66 to 10.26, which is better than `--experts 6` (10.64) at a much larger speed gain.
- `--experts N` for `lmq chat` and `lmq serve`: route N experts per token instead of the checkpoint's 8. Fewer experts mean less GPU work and fewer SSD reads, at an accuracy cost. Measured on the 4-bit OpenUncensored IQ4_XS file (256 tokens of docs/ARCHITECTURE.md, teacher forced, `build/lmq-expertkl`): 6 experts agree with 8 on the top token at 87.5% of positions, mean KL 0.09, perplexity 9.66 to 10.64, 22% faster on that text and 7% faster in a 300-token story; 4 experts: 74.6%, mean KL 0.40, perplexity 12.62, 40% faster. The default stays at the checkpoint's count. Prompt snapshots made with another expert count are not reused.

### Changed
- Reading a prompt of 256 tokens or more no longer pushes the most-used expert slices out of the cache: slices read for the prompt go to a cold part of the cache (a quarter of it) that recycles itself, and are the first to go afterwards. Output is unchanged (identical text with and without it); decode after a 10K-token prompt on the 4-bit file went from 5.4 to 6.7 tok/s. `LMQ_SCAN_PREFILL=0` restores the old behaviour.

## 0.2.4 - 2026-12-12

What's new

- New --4bit option for the downloaders: lmq setup --4bit fetches both 4-bit models (standard and uncensored, about 32 GB each) instead of the 1-bit one. Add --uncensored to get only the uncensored one
- Replies that go round in circles, in answers and in tool calls, are now cut short and the model moves on
- Thinking now has a limit (set by the client or by the effort level) and a mild repeat penalty applies while the model thinks
- Thinking settings sent by more clients (OpenRouter, z.ai and Anthropic style, including Claude Code) are now respected
- Fixed: thinking could not be turned off from pi. If you already use pi, run lmq launch pi again
- Fixed: lmq launch opencode could answer with a different model than the local one
- lmq launch now warns when the client finished without sending any request to the server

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
