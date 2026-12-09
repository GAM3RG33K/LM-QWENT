<p align="center"><img src="assets/logo.svg" alt="LM-QWENT" width="520"></p>

<p align="center"><b>A local inference engine and coding-agent chat for Qwen4-35B-A3B on Apple silicon.</b><br>
Plain C, Objective-C and Metal. No Python, no frameworks, no cloud.</p>

---

LM-QWENT runs a 35-billion-parameter mixture-of-experts model (Unsloth's 1-bit `UD-IQ1_S` GGUF, about 22 GB) on a **16 GB MacBook Pro**. The whole model never sits in memory: the engine keeps the 1.6 GB of always-used weights on the GPU and streams the experts each token needs from the SSD through a small cache, inside a memory budget you choose (45 to 50% of RAM by default).

On top of the engine sits **LM-QWENT Chat**, a full-screen terminal assistant with file, shell and web-search tools, long-context support and image input.

## Highlights

- **~26 tok/s decode** on an M2 Pro, already at full speed with a 500 MB expert cache (2.8 GB total footprint).
- **131K-token context by default**, 256K with 8-bit KV; a fact at position 0 was recalled after 130,601 tokens.
- **Matches llama.cpp**: top-1 token agreement 10/10 at positions up to 2,300 tokens, mean KL divergence 0.0038.
- **Custom Metal kernels** for the hybrid architecture: gated delta-net, gated attention with a sparse top-k indexer on the GPU, hyper-connections, expert routing, 8-bit KV.
- **Agent chat**: read/edit/write files, grep and glob (ripgrep), shell commands, SearXNG web search, page fetch; three permission levels; context compression at 90%; disk snapshots of the system prompt so later sessions start instantly.
- **Vision**: images through the model's vision projector, loaded only while an image is read.

## Results

All numbers below were measured on an **Apple M2 Pro, 16 GB, macOS 26**, idle machine, `UD-IQ1_S` checkpoint, Metal engine, greedy decoding unless noted. Full methodology and history: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

### Decode speed and memory

| Expert cache | Peak footprint | Decode (300 tokens) |
|---|---|---|
| 250 MB | 2.6 GB | 16-17 tok/s (SSD-bound) |
| 500 MB | 2.8 GB | 26.3 tok/s |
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

### Accuracy against llama.cpp (b12977, same checkpoint, 2,300-token prompt, 10 positions incl. beyond the 2,048-token dense window)

| Configuration | Top-1 agreement | Mean KL |
|---|---|---|
| GPU engine, 16-bit KV | 10/10 | 0.0038 |
| GPU engine, 8-bit KV | 10/10 | 0.0045 |
| GPU vs our CPU engine (40 tokens) | 40/40 | < 0.0001 |

### How far it came (same machine, decode tok/s)

| Stage | tok/s |
|---|---|
| first working CPU engine | 1.3 |
| integer dot-product kernels, parallel experts | 8.7 |
| optimized CPU engine | 13.3 |
| Metal engine | 25.6 |

### Comparison notes

- **Memory.** llama.cpp maps the whole 22 GB file and relies on the OS page cache; LM-QWENT reserves an explicit budget and streams experts with uncached reads, so its footprint is predictable (2.8 to 7.9 GB here) and the rest of the machine stays usable.
- **Prefill.** In our accuracy harness, llama.cpp's CPU reference read the 2,300-token prompt in 48 s; LM-QWENT's GPU path took 32 s. That reference run was not tuned for speed (CPU backend), so treat it as context, not a benchmark of llama.cpp.
- Not measured yet: llama.cpp's Metal backend on the same machine, other quantizations, other chips.

### Chat behaviour

| Check | Result |
|---|---|
| system-prompt and tools snapshot restore | 0.03 s instead of ~6 s |
| tool round (calculator, grep, search) | reads only 17-40 new tokens |
| context compression at 90% | fact from the first message kept and recalled |
| image (640x488) | encoded in 4.6 s, read correctly ("MEN WALK ON MOON") |
| test suite (`make test`) | all suites pass |

## Quick start

Requirements: Apple silicon Mac, macOS with Xcode command-line tools, Python 3 (tests only), the `UD-IQ1_S` GGUF shards of Qwen4-35B-A3B (two files, about 22 GB) in one folder.

```sh
make build/lmq
make test
./build/lmq chat /path/to/UD-IQ1_S -i
```

Optional: `brew install ripgrep` for faster file search, a [SearXNG](https://docs.searxng.org/) instance on `localhost:8888` for web search, and the `mmproj-F16.gguf` projector for images.

The setup menu lets you change thinking, effort, context window, memory budget, vision, system prompt, tools, KV precision and tool permissions before the model loads. Inside the chat, `/help` lists the commands; `/quit` or Ctrl-D leaves. Details: [docs/CHAT.md](docs/CHAT.md).

Serve it to other agent CLIs (opencode, pi, anything that speaks the OpenAI chat-completions format) with `./build/lmq serve /path/to/UD-IQ1_S`; see [docs/SERVER.md](docs/SERVER.md).

One-shot use:

```sh
./build/lmq chat /path/to/UD-IQ1_S "Explain the difference between a mutex and a semaphore."
```

## How it works

```
prompt -> tokenizer + chat template -> prefill in 1024-token blocks ┐
                                                                     ├─ 40 layers on the GPU:
token  -> embedding + per-layer n-gram embeddings  ──────────────────┘   30 gated delta-net, 10 gated attention (+ sparse indexer)
                                                                           router -> top-8 of 256 experts + shared expert
                                                                           experts: expert cache  <-  SSD (uncached preads)
```

Source layout, module dependencies and the data flow of a chat turn are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | source tree, modules, data flow |
| [CHAT.md](docs/CHAT.md) | chat usage, commands, tools, permissions, defaults |
| [SERVER.md](docs/SERVER.md) | `lmq serve`, the OpenAI-compatible server, and how to use it with opencode and pi |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | consolidated results and how to reproduce them |
| [PERFORMANCE.md](docs/PERFORMANCE.md) | the full optimization log |
| [DEVELOPMENT.md](docs/DEVELOPMENT.md) | test targets, reference comparisons, generators |
| [DESIGN-TOOLS.md](docs/DESIGN-TOOLS.md) | tool calls and context management design |
| [PLAN.md](docs/PLAN.md), [CHECKLIST.md](docs/CHECKLIST.md) | original plan and verification checklist |

## Status and limitations

- Built and tested for one checkpoint (Qwen4-35B-A3B, `UD-IQ1_S`) on one machine (M2 Pro 16 GB). Other quantizations load if their codecs are implemented; unsupported codecs are refused at load time.
- Audio input is not supported (the checkpoint has no audio encoder). Video works from the command line, not yet inside the interactive chat.
- 1-bit weights cost some quality; long-range answers were checked with a needle test, not with full benchmarks.
- The shell tool can do anything your user account can in full-access mode; the default asks before every tool call.

## Using the code, security, license

LM-QWENT is open for cloning and forking; it does not take pull requests or issues ([CONTRIBUTING.md](CONTRIBUTING.md)). Security reports: [SECURITY.md](SECURITY.md). LM-QWENT is released under the [MIT License](LICENSE); third-party code and data are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights are not part of this repository and carry their own licenses.
