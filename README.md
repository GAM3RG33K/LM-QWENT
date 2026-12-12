<p align="center"><img src="assets/logo.svg" alt="LM-QWENT" width="560"></p>

<p align="center">
  <b>Run a 35-billion-parameter model on a 16 GB MacBook Pro.</b><br>
  A from-scratch inference engine for Qwen4-35B-A3B in plain C, Objective-C and Metal,<br>
  with a coding-agent chat and a server that lets opencode, pi, Claude Code and Codex use it.
</p>

<p align="center">
  <a href="https://github.com/GAM3RG33K/LM-QWENT/tags"><img alt="latest version" src="https://img.shields.io/github/v/tag/GAM3RG33K/LM-QWENT?label=latest&sort=semver&color=5b6cff"></a>
  <img alt="install" src="https://img.shields.io/badge/brew%20install-GAM3RG33K%2Ftap%2Flmq-fbb040?logo=homebrew&logoColor=white">
  <img alt="platform" src="https://img.shields.io/badge/platform-Apple%20silicon-111?logo=apple&logoColor=white">
  <img alt="language" src="https://img.shields.io/badge/C%20%C2%B7%20Objective--C%20%C2%B7%20Metal-no%20Python%20at%20runtime-5b6cff">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-2ea44f">
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#use-it-with-your-agent">Agents</a> ·
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#updating">Updating</a> ·
  <a href="#documentation">Docs</a>
</p>

---

## At a glance

| | | | |
|:---:|:---:|:---:|:---:|
| **~26 tok/s** | **~150 tok/s** | **131K tokens** | **2.8 GB** |
| decode, short context, M2 Pro | prompt reading (prefill), long prompts | default context window | memory at full decode speed |

The model is Unsloth's 1-bit `UD-IQ1_S` build of Qwen4-35B-A3B, about 22 GB on disk. It never sits in memory whole. The engine keeps the 1.9 GB of weights every token needs on the GPU and streams the experts a token picks (8 of 256 per layer) from the SSD through a small cache, inside a memory budget you control (45 to 50% of RAM by default). Decode already runs at full speed with a 500 MB cache.

> **Latest release: [v0.2.5](https://github.com/GAM3RG33K/LM-QWENT/tags)** (2026-12-13): three optional speed settings, `--cache-route` (about twice the generation speed on the 4-bit model for a small accuracy cost), `--prefill-block 2048` (long prompts read about a quarter faster) and `--experts N`, plus generation right after a long prompt about 23% faster, and `lmq setup` asks about them. On top of 0.2.4 (replies that go round in circles are stopped, thinking can be turned off or limited from pi, opencode, Claude Code and Codex, `--4bit` downloads the 4-bit checkpoints), 0.2.3 (the OpenUncensored `IQ1_M` model runs, six more codecs on Metal) and 0.2.0 to 0.2.2: Homebrew install and `lmq update`, `lmq setup --auto` (checks the machine and the disk space, downloads and verifies the model, saves your settings), `lmq serve` for OpenAI, Anthropic and Responses clients, `lmq launch` for pi, opencode, Claude Code and Codex, `lmq warm-up`, streaming tool calls, prompt snapshots that survive restarts, and a prefill about 3.5 times faster than before. Full list: [CHANGELOG.md](CHANGELOG.md). Check your copy with `lmq --version`.

## What is in the box

| | |
|---|---|
| **Engine** | Metal kernels for the whole hybrid architecture: gated delta-net, gated attention with a sparse top-k indexer, hyper-connections, expert routing, 8-bit KV cache. Batched prefill, disk snapshots of the system prompt, an explicit memory ledger. |
| **Chat** | `lmq chat -i`: a terminal assistant with file, shell and web-search tools, three permission levels, saved sessions you can resume, context compression at 90%, clickable file links and thinking shown in grey. |
| **Server** | `lmq serve`: OpenAI chat completions, Anthropic Messages and OpenAI Responses over HTTP, with streaming, tool calls and prefix reuse. |
| **Launcher** | `lmq launch pi \| opencode \| claude \| codex`: starts the server, points the agent at it, stops it afterwards. `lmq warm-up` prepares each tool's system prompt ahead of time. |
| **Updates** | Homebrew install, `lmq update`, versioned releases ([CHANGELOG.md](CHANGELOG.md)). |
| **Vision** | Images through the model's projector, loaded only while an image is read. |

## Install

**Requirements:** an Apple silicon Mac (M1 or newer; developed and measured on an M2 Pro with 16 GB), macOS with the Xcode command-line tools (`xcode-select --install`), and about 25 GB of free disk for the model. Python 3 is only used by the download helper and the test suite.

**Homebrew (recommended).** The formula builds the tagged release from source on your machine in about 15 seconds:

```sh
brew install GAM3RG33K/tap/lmq
lmq --version
```

**From a checkout:**

```sh
git clone https://github.com/GAM3RG33K/LM-QWENT.git && cd LM-QWENT
make build/lmq && make test          # the binary is build/lmq
make install PREFIX=/usr/local       # optional: copies it to /usr/local/bin
```

**One command for everything.** `lmq setup --auto` checks the machine, checks the disk space, downloads and verifies the model, and saves the settings, with no questions asked; `lmq setup --auto --warm-up` also prepares the coding tools. `lmq setup --check` only reports. Plain `lmq setup` shows the same checks and then asks for the model folder and your defaults.

```sh
lmq setup --check                 # system checks and the disk-space breakdown, nothing changes
lmq setup --auto                  # download (about 22 GB, resumable), verify, save the lmq-modelfile
lmq setup --auto --warm-up        # the same, then read the system prompts of the installed tools (about 11 minutes)
```

The disk check lists what is needed and what is recommended, and refuses to start a download that cannot fit (override with `--force`):

| Item | Size |
|---|---|
| Model shards (`UD-IQ1_S`, 2 files) | 21.3 GB |
| Vision projector | 0.9 GB |
| Settings and tool configs | under 1 MB |
| Warm-up snapshots for four coding tools | about 1 GB |
| Chat sessions and snapshots (capped) | up to 3 GB |
| Headroom for swap and the system (recommended) | 4 GB |
| **Needed to install and warm up** | **about 23 GB** |
| **Recommended free space** | **about 30 GB** |

Not counted: the Xcode command-line tools (1.5 to 3 GB if missing; only needed to build from source, which includes the Homebrew install and `lmq update`), and a second model if you add `--uncensored` (about 22 GB more).

**The model by hand** (about 22 GB, downloaded once from Hugging Face; the helper pins the revision and checks size and SHA-256):

```sh
python3 $(brew --prefix)/share/lmq/download_tui.py ~/models/qwen4     # Homebrew install
python3 scripts/download_tui.py ~/models/qwen4                         # checkout
```

An uncensored fine-tune (OpenUncensored `IQ1_M`, 21.8 GB, Apache-2.0, same architecture and size class) is available with `--uncensored`; it lands in `~/models/qwen4/uncensored`. It is a community model this project has barely evaluated: it loads and answers on the engine (one short prompt, 2026-12-10), nothing more has been measured.

The default download is the 1-bit checkpoint. For better answers at a lower speed there are 4-bit (`IQ4_XS`) checkpoints: `lmq setup --auto --4bit` (or `scripts/download_tui.py ~/models/qwen4 --4bit`) fetches both the standard Unsloth `UD-IQ4_XS` (32.0 GB, lands in `~/models/qwen4/standard-iq4xs`) and the OpenUncensored `IQ4_XS` (32.2 GB, `~/models/qwen4/uncensored-iq4xs`), about 66 GB in all with the vision projectors; add `--uncensored` to fetch only the uncensored one. The saved lmq-modelfile points at the standard 4-bit folder (the uncensored one with `--uncensored`); each folder can also be used directly, e.g. `lmq chat ~/models/qwen4/standard-iq4xs -i`. Sizes and SHA-256 hashes are pinned like the 1-bit files, and downloads resume. Measured on a 16 GB M2 Pro: the uncensored `IQ4_XS` generates about 10 to 12 tok/s (the `IQ1_M` about 13) with a peak footprint near 8 GB.

**Uninstall:** `brew uninstall lmq` (and `brew untap GAM3RG33K/tap` if you like). The engine keeps its caches in `~/.cache/lmq` and its settings in `~/.config/lmq`; delete them by hand to remove everything.

## Updating

```sh
lmq update            # asks Homebrew for a newer lmq and upgrades it
lmq update --check    # only reports whether one is available
brew upgrade lmq      # the same upgrade without lmq
```

`lmq update` works for copies installed by Homebrew and downloads nothing itself. `brew update && brew outdated` also lists a new version. Release notes are in [CHANGELOG.md](CHANGELOG.md); how releases are made is in [docs/RELEASING.md](docs/RELEASING.md). A checkout is updated with `git pull && make build/lmq`.

## Quick start

```sh
lmq chat                 # first run asks for the model folder and your defaults, then opens an interactive chat with tools
lmq chat "Explain the difference between a mutex and a semaphore."     # one-shot
lmq serve                # an OpenAI / Anthropic / Responses server on http://127.0.0.1:8080 (see below)
```

The first `lmq chat` or `lmq serve` asks for the model folder and your defaults (context, memory budget, thinking, temperature, tools, permissions) and saves them in an **lmq-modelfile** (`~/.config/lmq/lmq-modelfile`). After that, `lmq chat` and `lmq serve` need no arguments. Edit the file by hand, run `lmq setup` to answer the questions again, or use `--modelfile my-file` for a different one (a `./lmq-modelfile` in the current folder is picked up automatically). Command-line flags always override the file.

Both commands show live progress screens at a terminal: the model load, and every long prompt being read (who sent it, tokens to read, how many came from the cache, speed, ETA). Inside the chat `/help` lists the commands and `/quit` or Ctrl-D leaves; see [docs/CHAT.md](docs/CHAT.md). Optional extras: `brew install ripgrep` (faster file search), a [SearXNG](https://docs.searxng.org/) instance on `localhost:8888` (web search), and the `mmproj-F16.gguf` projector for images (the download helper fetches it too).

## Use it with your agent

LM-QWENT can be the model behind the terminal agents you already use. `lmq launch` starts the server, points the agent at it and stops the server afterwards:

```sh
lmq warm-up                  # once, optional: read each installed tool's system prompt ahead of time (about 11 minutes for all four)
lmq launch pi                # the model folder is remembered after the first use
lmq launch opencode
lmq launch claude
lmq launch codex
```

| Agent | API it speaks | How it is connected |
|---|---|---|
| [pi](https://pi.dev) | OpenAI chat completions | adds an `lmq` provider to `~/.pi/agent/models.json` (one-time backup) |
| [opencode](https://opencode.ai) | OpenAI chat completions | its own config file, selected by environment variable |
| Claude Code | Anthropic Messages | environment variables for that run only |
| Codex | OpenAI Responses | command-line config overrides and a one-model catalog for that run only |

All four were run end to end on 2026-12-10: each was asked to write a roughly 250-word funny story and save it with its own file-writing tool, and each did (68 to 254 seconds per run on an M2 Pro; replies are 1-bit-model quality, see Limitations). Agents send large system prompts (6,000 to 19,000 tokens) that take 1 to 2 minutes to read the first time; `lmq warm-up` saves them so the first real session starts in seconds, and a changed prompt (a tool upgrade) is picked up automatically. Details, endpoints and limits: [docs/SERVER.md](docs/SERVER.md).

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

### Prompt reading (prefill) and long context

Prefill was reworked on 2026-12-10 (int8-KV attention kernels, key/value tiles shared across query heads, expert reads overlapped with GPU work, parallel token setup): the same engine now reads long prompts about 3.5 times faster.

| Prompt | Prefill before | Prefill now | Decode after it |
|---|---|---|---|
| 2,109 tokens | 36.6 s (58 tok/s) | **20 s (105 tok/s)** | ~25 tok/s |
| 5,073 tokens | 117 s (43 tok/s) | **30.8 s (165 tok/s)** | |
| 7,165 tokens | 160 s (45 tok/s, estimated) | **44 s (162 tok/s)** | |
| 18,404 tokens | about 290 s (estimated) | **120 s (154 tok/s)** | 13.1 tok/s |

Measured on an idle M2 Pro, thinking off, greedy, same prompts before and after; the two estimated rows scale the earlier rate. Older, slower-engine measurements are kept in [docs/PERFORMANCE.md](docs/PERFORMANCE.md): a 26,422-token prompt in 412 s (64 tok/s), and a 130,601-token needle test (a fact placed at the very start was recalled) in 2,620 s at 10.0 tok/s decode, run with a 16-bit KV cache before these changes and not repeated since. The 131,072-token window uses an 8-bit KV cache; 256K opens with the default budget.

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

Prefill of a 5,073-token prompt: 117 s at the start of 2026-12-10, 30.8 s at the end (43 to 165 tok/s).

### Agent behaviour

Cold means no saved snapshot; warm means the prompt was prepared by `lmq warm-up` or an earlier session.

| Tool (system prompt + tools) | Cold read | Warm start (after a restart) |
|---|---|---|
| pi (12,423 tokens) | 81 s | 3.8 to 6.6 s |
| opencode (18,477 tokens) | 124 s | 5.8 s |
| Claude Code (18,969 tokens) | 126 s | about 30 s (3 s with the prompt-end snapshot) |
| Codex (11,595 tokens) | 75 s | 6.8 s |

| Check | Result |
|---|---|
| second request of a session | reads only the new tokens (follow-up turns 1 to 8 s plus generation) |
| prompt restored after a server restart | 18,498-token prompt: 18,476 tokens restored in 0.35 s, 22 read in 5.4 s |
| tool calls | streamed while the model writes them (name first, then the arguments) on all three endpoints |
| context compression at 90% | fact from the first message kept and recalled |
| image (640x488) | encoded in 4.6 s, read correctly |

### Compared with llama.cpp

- **Memory.** llama.cpp maps the whole 22 GB file and relies on the OS page cache. LM-QWENT reserves an explicit budget and streams experts with uncached reads, so the footprint is predictable (2.8 to 7.9 GB here) and the rest of the machine stays usable.
- **Prefill.** In the accuracy harness llama.cpp's CPU reference read a 2,300-token prompt in 48 s; LM-QWENT's GPU path now reads a 2,109-token prompt in 20 s. That reference run used llama.cpp's CPU backend and was not tuned, so treat it as context, not as a benchmark of llama.cpp.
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
- **Prefix reuse.** The state after the system prompt and tool definitions, every 4,096 prompt tokens and the end of each prompt is snapshotted to disk; a running session only reads the tokens that are new, and a restarted server or a resumed chat restores the longest matching snapshot.

Source layout, module dependencies and the data flow of a chat turn: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | source tree, modules, data flow |
| [CHAT.md](docs/CHAT.md) | chat usage, commands, tools, permissions, defaults |
| [SERVER.md](docs/SERVER.md) | `lmq serve`, `lmq launch`, `lmq warm-up`, endpoints, snapshots, agent set-up, limits |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | consolidated results and how to reproduce them |
| [PERFORMANCE.md](docs/PERFORMANCE.md) | the full optimization log |
| [DEVELOPMENT.md](docs/DEVELOPMENT.md) | test targets, reference comparisons, generators |
| [RELEASING.md](docs/RELEASING.md) | versions, the Homebrew tap, how a release is made |
| [CHANGELOG.md](CHANGELOG.md) | what changed in each release |
| [DESIGN-TOOLS.md](docs/DESIGN-TOOLS.md) | tool calls and context management design |
| [PLAN.md](docs/PLAN.md), [CHECKLIST.md](docs/CHECKLIST.md) | original plan and verification checklist (historical) |

## Limitations

- **One model only.** The engine is written for the architecture of Qwen4-35B-A3B and nothing else: a different model (Llama, Mistral, other Qwen generations) will not load. The downloader sets up two checkpoints: the Unsloth `UD-IQ1_S` build, on which every measurement here was made, and the OpenUncensored `IQ1_M` fine-tune, which loads and answers on the engine (checked with one short prompt, about 9 tok/s decode; its speed and accuracy have not been measured beyond that). Another quantization of the same model loads only if all its tensor types are implemented (F32, F16, BF16, Q4_0 to Q8_0, Q2_K to Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4), and even then its speed, memory use and accuracy are untested: the memory plan, the SSD streaming and the snapshot sizes are tuned to `UD-IQ1_S`. Warm-up snapshots are tied to the model file, so a different model needs a new `lmq warm-up`.
- Built and tested on one machine (M2 Pro, 16 GB). Apple silicon only.
- The weights are 1-bit. Expect more mistakes than from a hosted frontier model: in the agent runs the stories were coherent, but Claude Code's final message quoted a first line that was not in the file it had written. Long-range recall was checked with a needle test, not full benchmarks.
- Generation runs at about 13 tok/s once the context is long (about 26 tok/s on short ones), so a long file-writing tool call takes tens of seconds; tool calls stream while they are written.
- A first long system prompt takes 1 to 2 minutes to read (`lmq warm-up` does it ahead of time). Reading it streams every expert once per layer, about 40 to 50 GB from the SSD per 7,000 tokens; reads are not a wear concern, writes (snapshots in `~/.cache/lmq`, capped at 3 GB) are small.
- `lmq serve` handles one request at a time and keeps one live session; other prompts are restored from disk snapshots in seconds.
- Audio is not supported (the checkpoint has no audio encoder). Video works from the command line, not inside the interactive chat.
- In full-access (yolo) mode the shell tool can do anything your user account can. The default asks before every tool call.

## License and policy

MIT, copyright Harshvardhan Joshi 2026: see [LICENSE](LICENSE). Code and data derived from other projects, mainly llama.cpp and ggml, are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights are not part of this repository and carry their own licenses.

This repository is open for cloning and forking. It does not take pull requests or issues ([CONTRIBUTING.md](CONTRIBUTING.md)). Security reports: [SECURITY.md](SECURITY.md).
