# Architecture and source layout

LM-QWENT (`lmq` binary) is a local C / Objective-C / Metal inference engine and chat agent for Qwen4-35B-A3B GGUF checkpoints on Apple silicon. Everything builds with the macOS SDK and `make`; there are no third-party runtime dependencies (ripgrep and a SearXNG instance are optional for the agent tools).

## Source tree

| Directory | What lives there | Depends on |
|---|---|---|
| `src/base/` | memory budget ledger (`budget`), debug hooks (`debug`), JSON (`json`) | nothing |
| `src/format/` | GGUF parsing (`gguf`), quantized codecs and their tables (`iquant`, `iq_tables.h`, `iq1_grid.h`) | base |
| `src/text/` | tokenizer and its Unicode tables, the Qwen4 chat template (`chat`), PLE n-gram hashing (`ngram`) | base, format |
| `src/compute/` | CPU kernels: matrix-vector and matrix-matrix products (`linear`), integer dot products (`qdot`), Qwen4 layer ops (`qwen4_ops`), expert routing (`routing`) | format |
| `src/model/` | the model: configuration (`qwen4`), attention with paged KV and the sparse indexer (`attn`, `kv`), gated delta-net (`gdn`), mixture of experts (`moe`), expert cache (`ecache`), model and session, prefill, snapshots (`model`) | everything above, gpu |
| `src/gpu/` | Metal runtime (`mtl.m`), encoders for the layer ops (`mtl_ops`), shaders (`shaders/*.metal`) embedded into `metal_src.h` | base, format, model headers |
| `src/vision/` | vision encoder (`vision`), image and video decoding (`image.m`) | format, compute |
| `src/agent/` | conversation and tool-call loop (`agent`), built-in tools (`tools`, `tools_net.m`), tool configuration (`tools_config`), MCP client (`mcp`), HTTP client (`http.m`) | base, text |
| `src/app/` | the `lmq` command (`main.c`): chat loop, compaction; full-screen chat renderer (`tui`); `serve.c` the OpenAI, Anthropic and Responses compatible HTTP server (docs/SERVER.md) with `toolstream` (tool-call streaming); `setup.c` machine and disk checks, model download, modelfile (`modelfile`); `launch.c` starts the server and a coding tool against it; `warmup.c` prepares the tools' prompt snapshots; `update.c` Homebrew upgrade; `sessions.c` saved chats; `sampler.c` (repeat penalty, loop guard) and `snapshots.c` shared helpers | all modules |

Headers are included by name (`#include "model.h"`); the Makefile adds every module directory to the include path (`INC`). A module only includes headers from the modules listed to its left.

## Other directories

| Directory | Purpose |
|---|---|
| `tests/unit/` | fast tests without model weights, run by `make test` |
| `tests/model/` | tests and tools that need the checkpoint (`make test-model`, `test-mtl`, `test-qdot`, `lmq-gpuparity`, ...) |
| `tests/reference/` | comparisons with llama.cpp / libmtmd (need `LLAMA_SRC` and `LLAMA_LIB`): tokenizer, chat template, logits, long context, vision |
| `tests/fixtures/` | fixture data and mock servers |
| `dev/` | early prototypes and probes kept for reference (Metal probe, BF16 projection check, IQ1 kernel, block replay) |
| `scripts/` | generators (IQ tables, Unicode tables, Metal source), route capture and replay, cache simulator, the watchdog for heavy runs |
| `docs/` | plan, checklist, benchmarks, performance log, development notes, research notes, review, chat guide, tool design, this file |
| `assets/` | logo |

## Data flow of one chat turn

1. `app/main.c` renders the conversation with `text/chat` and `text/tokenizer` (or appends only the new turn's tokens to the live session).
2. `model/model.c` prefills new tokens in blocks of 1024 (`gpu/mtl_ops` batched kernels; experts are streamed from the SSD through `model/ecache`), restoring a disk snapshot for the system prompt and tools when one exists.
3. Each generated token runs the 40 layers on the GPU (delta-net or attention, router, experts); `compute/routing` picks the experts on the host and the cache reads the missing slices.
4. The reply streams into `app/tui.c`; tool calls are parsed and run by `agent/agent.c` with the permission level from `app/main.c`, and their results are appended to the session.

## Build targets

`make` builds the probes; `make build/lmq` the chat binary; `make test` the unit tests. Model and reference targets are listed in the Makefile with their required variables.
