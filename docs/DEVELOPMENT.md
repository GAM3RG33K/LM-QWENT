# Development notes

Build every tool with `make` targets listed in the Makefile. Unit tests run with `make test` (no weights needed). Model tests need `MODEL_DIR` (the folder holding `UD-IQ1_S/`), and reference comparisons need a llama.cpp checkout and build (`LLAMA_SRC`, `LLAMA_LIB`, pinned to release b12977 / commit `1579b0254`).

| Target | Needs | What it checks |
|---|---|---|
| `make test` | nothing | unit tests: budget, JSON, n-grams, KV pages, routing, codecs, layer ops, MoE, delta-net, attention, tools, MCP, agent, expert cache, Metal probe, replay |
| `make test-mtl-ops` | Metal | every GPU layer op against the CPU path (incl. sparse attention and 8-bit KV) |
| `make test-mtl MODEL_DIR=...` | weights | GPU codecs against exact CPU results, bandwidth gate |
| `make test-model MODEL_DIR=...` | weights | model binding and a forward pass |
| `build/lmq-gpuparity MODEL_DIR 24 16 [prefill]` | weights | GPU against CPU engine logits |
| `build/lmq-longctx MODEL_DIR TEXT 2300 --gpu` | weights, llama.cpp | logits against llama.cpp at 10 positions up to 2300 tokens |
| `build/lmq-visionref ...`, `make test-vision ...` | weights, llama.cpp/libmtmd | vision encoder and image prompts against libmtmd |
| `make test-tokenizer`, `make test-chat` | llama.cpp | tokenizer and chat template against llama.cpp |

Heavy runs (long prompts, the 128K needle test) should go through `scripts/guarded_run.sh LOG MAX_MINUTES -- command`, which stops the run on low memory, swap growth, low disk, thermal throttling, a stalled log or a time limit. Benchmark only on an idle machine.

Regenerate generated sources with `scripts/gen_iq_tables.py`, `scripts/gen_unicode_tables.py`, and for the Metal kernels `scripts/gen_metal_source.py` followed by `scripts/embed_metal.py src/gpu/metal_src.h src/gpu/shaders/llama_mv.metal src/gpu/shaders/lmq.metal`.

## Replay expert reads

```sh
build/lmq-replay /path/to/fixed-block-pack /path/to/trace.txt 1048576 16
```

Each decimal integer in the trace identifies one block, in access order, one per line. Block zero starts at file offset zero. The example uses 1 MiB blocks and 16 cache slots. For expert traces, assign distinct block IDs across layers and preserve the actual access order. The pack must contain complete equal-size blocks. Ordinary safetensors files require conversion before replay. The program starts with an empty application cache, uses least-recently-used eviction, and reports elapsed time, cache hits, misses and requested read bytes as JSON. These measurements describe I/O only. Use real traces and representative block sizes for performance conclusions.

Keep checkpoints, derived packs, traces and session caches outside the checkout.

### Capture and replay Qwen4 routes

Use the [Apple Silicon llama.cpp b12977 release](https://github.com/ggml-org/llama.cpp/releases/tag/b12977), its matching source at commit `1579b0254`, and the verified Unsloth checkpoint below. Set `LLAMA_RELEASE`, `LLAMA_SOURCE` and `MODEL_DIR` to their absolute paths. The hook observes the eight selected expert IDs for each routed row. The capture runs text, image and tool-call prompts on a loopback server and writes the responses and routes to the model directory.

```sh
clang -dynamiclib -Wall -Wextra -Werror -I "$LLAMA_SOURCE/ggml/include" \
  scripts/qwen4_route_hook.c -L "$LLAMA_RELEASE" -lggml-base \
  -Wl,-rpath,"$LLAMA_RELEASE" -o "$MODEL_DIR/route-hook.dylib"
python3 scripts/capture_qwen4_routes.py "$MODEL_DIR" \
  --server "$LLAMA_RELEASE/llama-server" --hook "$MODEL_DIR/route-hook.dylib"
```

Set `ROUTES` to the capture directory printed above. The following requires Python 3.9+, NumPy and the matching checkout's `gguf-py`. It reads the gate, up and down slices directly from their GGUF offsets. This models serial expert reads in routed order. Each cold pass starts with an empty LRU cache. The warm pass retains that cache, and both passes use macOS `F_NOCACHE`.

```sh
PYTHONPATH="$LLAMA_SOURCE/gguf-py" python3 scripts/replay_qwen4_routes.py \
  "$MODEL_DIR/UD-IQ1_S" "$ROUTES/text.routes" "$ROUTES/image.routes" "$ROUTES/tool.routes" \
  --cache-mib 64 256
```

## Verify a Qwen4 expert projection

Run `make test-qwen4` with network access. It fetches about 4 MiB from a pinned official Qwen4 checkpoint and stages the first and last BF16 experts from the layer 0 down projection in a temporary directory. It compares Metal projections against double-precision CPU calculations using the original BF16 weights and a per-row INT8 conversion. It also verifies cache hits and read counts using both real expert blocks. The temporary weights are removed when the test exits.

The offline suite also checks Qwen4 n-gram row calculation with the official checkpoint's stored constants and verifies byte-for-byte RAM and SSD KV storage with rollback. These components are available in C. Integration with attention and generation is pending.

## Collect a full-checkpoint reference report

Run this when a drive has about **24.4 GB free**. It downloads 22.17 GB of pinned Unsloth UD-IQ1_S weights and vision files, with 2 GiB held back at preflight. Use Python 3.9 or newer and a Qwen4-compatible `llama-server` for the reference run.

```sh
./scripts/verify_qwen4.sh "/Volumes/MySSD/qwen4"
```

Rerun the same command with the same directory after freeing space or reconnecting. The downloader resumes from each `.part` file's length and checks the pinned SHA-256 before publishing the completed file. Use `--download-only` to stage files separately, then `--offline` to verify those files and run the reference in a later session. Use `--server /path/to/llama-server` to select a particular build.

Send back the printed `verification/<timestamp>/report.jsonl` and `reference.log` from that run. The JSON Lines report records downloads, verified hashes, runtime version, commands, answers and results. The reference log includes loader and timing diagnostics. These results establish text and image behavior for the reference runtime on the exact checkpoint. Custom engine inference, the 8 GB limit, real router traces, RAM versus SSD KV parity, MTP, video and tool calls still require their respective engine checks.

### Interactive downloader

```sh
./scripts/verify_qwen4.sh --tui "/Volumes/MySSD/qwen4"
```

Press **Space** to start, pause, or resume. **Q** stops the transfer and exits. Open the TUI again with the same directory to continue where you left off. The screen shows total and per-file progress, the latest error or status, and the location of the JSON Lines report. Once the files show as verified, run the shell launcher with the same directory and `--offline` to collect the text and image reference logs.
