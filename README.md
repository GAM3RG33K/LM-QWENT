<p align="center"><img src="assets/logo.svg" alt="LM-QWENT" width="560"></p>

<p align="center">
  <b>Run a 35-billion-parameter model on a 16 GB MacBook Pro.</b><br>
  A from-scratch inference engine for Qwen4-35B-A3B in plain C, Objective-C and Metal,<br>
  with a coding-agent chat and a server that lets opencode, pi, Claude Code and Codex use it.
</p>

<p align="center">
  <img alt="platform" src="https://img.shields.io/badge/platform-Apple%20silicon-111?logo=apple&logoColor=white">
  <img alt="language" src="https://img.shields.io/badge/C%20%C2%B7%20Objective--C%20%C2%B7%20Metal-no%20Python%20at%20runtime-5b6cff">
  <img alt="decode" src="https://img.shields.io/badge/decode-~26%20tok%2Fs-3ee0ff">
  <img alt="context" src="https://img.shields.io/badge/context-131K%20default-b266ff">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-2ea44f">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#use-it-with-your-agent">Use with your agent</a> ·
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#documentation">Docs</a>
</p>

---

## At a glance

| | | | |
|:---:|:---:|:---:|:---:|
| **~26 tok/s** | **131K tokens** | **2.8 GB** | **10 / 10** |
| decode speed, M2 Pro | default context window | memory used at that speed | top-1 agreement with llama.cpp |

The model is Unsloth's 1-bit `UD-IQ1_S` build of Qwen4-35B-A3B, about 22 GB on disk. It never sits in memory whole. The engine keeps the 1.9 GB of weights every token needs on the GPU and streams the experts a token picks (8 of 256 per layer) from the SSD through a small cache, inside a memory budget you control (45 to 50% of RAM by default). Decode already runs at full speed with a 500 MB cache.

## What is in the box

| | |
|---|---|
| **Engine** | Metal kernels for the whole hybrid architecture: gated delta-net, gated attention with a sparse top-k indexer, hyper-connections, expert routing, 8-bit KV cache. Batched prefill, disk snapshots of the system prompt, an explicit memory ledger. |
| **Chat** | `lmq chat -i`: a terminal assistant with file, shell and web-search tools, three permission levels, saved sessions you can resume, context compression at 90%, clickable file links and thinking shown in grey. |
| **Server** | `lmq serve`: OpenAI chat completions, Anthropic Messages and OpenAI Responses over HTTP, with streaming, tool calls and prefix reuse. |
| **Launcher** | `lmq launch pi \| opencode \| claude \| codex`: starts the server, points the agent at it, stops it afterwards. |
| **Vision** | Images through the model's projector, loaded only while an image is read. |

## Quick start

You need an Apple silicon Mac, macOS with the Xcode command-line tools, and the two `UD-IQ1_S` GGUF shards of Qwen4-35B-A3B (about 22 GB) in one folder. Python 3 is only used by the test suite and the download helper.

**With Homebrew** (builds from the tagged source on your machine):

```sh
brew install GAM3RG33K/tap/lmq
python3 $(brew --prefix)/share/lmq/download_tui.py ~/models/qwen4    # the model, once
lmq chat
lmq update            # later: upgrades through Homebrew (lmq update --check only reports)
```

**From a checkout:**

```sh
python3 scripts/download_tui.py ~/models/qwen4     # optional: fetches the pinned shards and the vision projector, checks hashes
make build/lmq && make test
./build/lmq chat                          # first run asks a few questions and saves them; interactive chat with tools
```

The first `lmq chat` or `lmq serve` asks for the model folder and your defaults (context, memory budget, thinking, temperature, tools, permissions) and saves them in an **lmq-modelfile** (`~/.config/lmq/lmq-modelfile`). After that, `lmq chat` and `lmq serve` need no arguments. Edit the file by hand, run `lmq setup` to answer the questions again, or use `--modelfile my-file` for a different one (a `./lmq-modelfile` in the current folder is picked up automatically). Command-line flags always override the file.

To use an uncensored fine-tune instead (OpenUncensored `IQ1_M`, 21.8 GB, Apache-2.0, same architecture and size class), add `--uncensored` to the download command and point the chat at its folder:

```sh
python3 scripts/download_tui.py --uncensored ~/models/qwen4
./build/lmq chat --modelfile uncensored-modelfile     # a modelfile whose model_dir is ~/models/qwen4/uncensored
```

It is a community model that this project has not evaluated. Its tensor names and types match what the engine supports, but loading it on the engine has not been run yet.

Optional extras: `brew install ripgrep` (faster file search), a [SearXNG](https://docs.searxng.org/) instance on `localhost:8888` (web search), and the `mmproj-F16.gguf` projector for images (the download helper fetches it too).

The chat opens with a setup menu: thinking, effort, context window, memory budget, vision, system prompt, tools, KV precision and permissions. Inside the chat `/help` lists the commands and `/quit` or Ctrl-D leaves. See [docs/CHAT.md](docs/CHAT.md).

One-shot use:

```sh
./build/lmq chat "Explain the difference between a mutex and a semaphore."
```

## Use it with your agent

LM-QWENT can be the model behind the terminal agents you already use. `lmq launch` does the wiring:

```sh
./build/lmq warm-up                              # once: read each tool's system prompt ahead of time (optional, saves minutes)
./build/lmq launch pi --model ~/models/qwen4     # the folder is remembered after the first use
./build/lmq launch opencode
./build/lmq launch claude
./build/lmq launch codex
```

| Agent | API it speaks | How it is connected |
|---|---|---|
| [pi](https://pi.dev) | OpenAI chat completions | adds an `lmq` provider to `~/.pi/agent/models.json` (one-time backup) |
| [opencode](https://opencode.ai) | OpenAI chat completions | its own config file, selected by environment variable |
| Claude Code | Anthropic Messages | environment variables for that run only |
| Codex | OpenAI Responses | command-line config overrides and a one-model catalog for that run only |

Every agent sees the model in its model list; this was checked on all four. End-to-end chat was run with opencode and pi. The Claude Code and Codex endpoints are implemented to their public formats and still need a full session run. Agents send large prompts (6,000 to 19,000 tokens), which take 1 to 4 minutes to read the first time. Run `lmq warm-up` once (about 11 minutes for all four tools) and the first real session starts in seconds: it reads each installed tool's prompt ahead of time and saves the result. Details, endpoints and limits: [docs/SERVER.md](docs/SERVER.md).

## Results

Measured on an **Apple M2 Pro, 16 GB, macOS 26**, idle machine, `UD-IQ1_S`, Metal engine, greedy decoding unless noted. Methodology and history: [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

### Decode speed and memory

| Expert cache | Peak footprint | Decode (300 tokens) |
|---|---|---|
| 250 MB | 2.6 GB | 16-17 tok/s (SSD-bound) |
| **500 MB** | **2.8 GB** | **26.3 tok/s** |
| 1 GB | 3.3 GB | 27.2 tok/s |
| 3 GB | 5.4 GB | 26.6 tok/s |
| default (8 GB budget) | 7.8 GB | 25.3-26.6 tok/s |

### Long context

| Prompt | Prefill | Decode after it |
|---|---|---|
| 2,015 tokens | 24 s (84 tok/s) | ~25 tok/s |
| 8,514 tokens | 130 s (65 tok/s) | 14.2 tok/s |
| 26,422 tokens | 412 s (64 tok/s) | 13.7 tok/s |
| 130,601 tokens (needle test, recalled) | 2,620 s (50 tok/s) | 10.0 tok/s |

The 131,072-token window uses an 8-bit KV cache; 256K opens with the default budget. The 130K needle test was run with a 16-bit KV cache; it has not been repeated with 8-bit yet.

### Accuracy against llama.cpp

Same checkpoint, llama.cpp b12977, 2,300-token prompt, 10 positions including positions past the 2,048-token dense window.

| Configuration | Top-1 agreement | Mean KL |
|---|---|---|
| GPU engine, 16-bit KV | 10/10 | 0.0038 |
| GPU engine, 8-bit KV | 10/10 | 0.0045 |
| GPU vs this project's CPU engine (40 tokens) | 40/40 | < 0.0001 |

### How far it came

| Stage | Decode tok/s |
|---|---|
| first working CPU engine | 1.3 |
| integer dot-product kernels, parallel experts | 8.7 |
| optimized CPU engine | 13.3 |
| Metal engine | 25.6 |

### Agent behaviour

| Check | Result |
|---|---|
| system prompt and tools snapshot | restored in 0.03 s instead of about 6 s |
| tool round (calculator, grep, search) | reads only 17-40 new tokens |
| context compression at 90% | fact from the first message kept and recalled |
| image (640x488) | encoded in 4.6 s, read correctly |
| opencode through `lmq serve` (about 18,500-token prompt) | first request 403 s; same project in a new session 3.3 s; later turns 4-8 s |

### Compared with llama.cpp

- **Memory.** llama.cpp maps the whole 22 GB file and relies on the OS page cache. LM-QWENT reserves an explicit budget and streams experts with uncached reads, so the footprint is predictable (2.8 to 7.9 GB here) and the rest of the machine stays usable.
- **Prefill.** In the accuracy harness llama.cpp's CPU reference read the 2,300-token prompt in 48 s and LM-QWENT's GPU path in 32 s. That reference run used the CPU backend and was not tuned, so treat it as context, not as a benchmark of llama.cpp.
- **Not measured yet:** llama.cpp's Metal backend on the same machine, other quantizations, other chips.

## How it works

```
prompt -> tokenizer + chat template -> prefill in 1024-token blocks ┐
                                                                     ├─ 40 layers on the GPU:
token  -> embedding + per-layer n-gram embeddings ───────────────────┘    30 gated delta-net, 10 gated attention (+ sparse indexer)
                                                                           router -> top-8 of 256 experts + shared expert
                                                                           experts: expert cache  <-  SSD (uncached reads)
```

- **Memory ledger.** Every engine allocation, CPU or GPU, is charged to one budget (45 to 50% of RAM by default, `--ram-gb` to raise it). If the model, a session and the cache do not fit, loading refuses with a capacity message instead of swapping.
- **Expert streaming.** Experts are the bulk of the 22 GB. A token reads the eight it routes to; an LRU cache keeps the busy ones, and the OS page cache acts as an optional second level.
- **Long context.** Gated delta-net layers keep a fixed-size state; the ten attention layers use a sparse indexer that picks the top 512 blocks of 4 positions, so attention cost stays flat as context grows. The KV cache can be 8-bit.
- **Prefix reuse.** The state after the system prompt and tool definitions is snapshotted to disk, and a running session only reads the tokens that are new.

Source layout, module dependencies and the data flow of a chat turn: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | source tree, modules, data flow |
| [CHAT.md](docs/CHAT.md) | chat usage, commands, tools, permissions, defaults |
| [SERVER.md](docs/SERVER.md) | `lmq serve` and `lmq launch`, endpoints, agent set-up, limits |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | consolidated results and how to reproduce them |
| [PERFORMANCE.md](docs/PERFORMANCE.md) | the full optimization log |
| [DEVELOPMENT.md](docs/DEVELOPMENT.md) | test targets, reference comparisons, generators |
| [DESIGN-TOOLS.md](docs/DESIGN-TOOLS.md) | tool calls and context management design |
| [PLAN.md](docs/PLAN.md), [CHECKLIST.md](docs/CHECKLIST.md) | original plan and verification checklist (historical) |

## Limitations

- Built and tested for one checkpoint (Qwen4-35B-A3B, `UD-IQ1_S`) on one machine (M2 Pro, 16 GB). Other quantizations load if their codecs are implemented; unsupported codecs are refused at load time.
- The weights are 1-bit. Expect more mistakes than from a hosted frontier model, especially in long tool-using sessions. Long-range recall was checked with a needle test, not full benchmarks.
- Audio is not supported (the checkpoint has no audio encoder). Video works from the command line, not inside the interactive chat.
- `lmq serve` handles one request at a time and keeps one live session.
- In full-access (yolo) mode the shell tool can do anything your user account can. The default asks before every tool call.

## License and policy

MIT, copyright Harshvardhan Joshi 2026: see [LICENSE](LICENSE). Code and data derived from other projects, mainly llama.cpp and ggml, are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights are not part of this repository and carry their own licenses.

This repository is open for cloning and forking. It does not take pull requests or issues ([CONTRIBUTING.md](CONTRIBUTING.md)). Security reports: [SECURITY.md](SECURITY.md).
