# Implementation checklist

Original verification checklist written alongside [the plan](PLAN.md); it was not kept up to date item by item. Measured results are in [BENCHMARKS.md](BENCHMARKS.md) and [PERFORMANCE.md](PERFORMANCE.md).

## 1. Feasibility and budget

- [ ] Capture real routes for text, visual and tool workloads and publish a cold/warm SSD trace replay.
- [ ] Verify pre-admission, shared-buffer accounting and peak footprint under the decimal 8 GB ceiling, including pressure and refusal paths.
- [ ] Publish a precision-matched M2 Pro baseline and select cache size and I/O strategy from measured stalls.

## 2. Checkpoint loading

- [x] Verify revisions, hashes, tensor layout, precision and derivative capabilities. Evidence 2026-12-08, Apple M2 Pro, macOS 26.6.2: `python3 scripts/verify_qwen4.py <dir> --offline --download-only` matched the pinned byte counts and SHA-256 of both UD-IQ1_S shards and the F16 vision projector at Unsloth revision `252c8a4e` (exit 0, 11.6 s). The engine refuses a checkpoint whose tensor inventory, shapes or codecs differ at load (`lmq_qwen4_check_tensors`, `lmq_gguf_check_codecs`), and the projector loads and encodes images (item 6).
- [x] Round-trip packed tensor values and reject unsupported codecs or incomplete required tensors. Evidence 2026-12-08, Apple M2 Pro, macOS 26.6.2, Unsloth `252c8a4e` UD-IQ1_S: `make test-gguf GGML_LIB=<llama.cpp b12977 libggml-base.dylib> MODEL_DIR=<dir>` dequantizes 23 codecs bit-for-bit against ggml (random blocks plus 1,735 real rows), refuses unsupported codecs and missing, unknown, duplicate or mis-shaped tensors by name. Packed values are read and decoded, not re-encoded.

## 3. Single-token inference

- [x] Compare tokenizer, n-gram lookup, recurrent state, residuals and routed experts against reference fixtures. Evidence 2026-12-08, M2 Pro, llama.cpp b12977 (1579b0254) CPU reference: tokenizer identical to llama.cpp on 300,000 fuzz inputs and the chat renderer identical to the Jinja template on 43 fixtures (`make test-tokenizer test-chat`); recorded full-model sessions with llama.cpp-style activation rounding match layer 0 to about 1e-7 through the gated delta-net block, hyper-connection mixes, router logits and the PLE n-gram row gather (bit-exact); layer-by-layer with the reference's own inputs the local error is 1e-3 on average and 1e-7 on many layers; routes share 7.5 of 8 experts end to end (differences are near-ties).
- [ ] Compare sparse-index (top-block) selections with reference dumps. Indirect evidence only: logits agree with the reference beyond 2048 positions (item 4 long-context run), no index-level comparison yet.
- [x] Compare prompt and decode logits across chunk boundaries and record precision-specific tolerances. Evidence 2026-12-08, M2 Pro, same reference: teacher-forced top-1 agreement 31/35 to 96/100 positions over six prompts with float activations, every disagreement at a reference top1-top2 gap of 0.06 to 0.4 logits; generation positions 6/7 to 58/59; activation-rounding emulation lowers the local error tenfold. With integer-dot kernels (llama.cpp numerics) on 2300 tokens (reference chunks of 512, engine blocks of 64): top-1 10/10, mean KL 0.0026, worst 0.0233 at position 2049 (`build/lmq-longctx`, see item 4). Tolerances to use: float mode top-1 agreement above 85% with gaps below 0.5 logits; integer-dot mode mean KL below 0.05 and top-1 agreement at every checked position.

## 4. KV storage

- [x] Compare RAM and SSD logits across page boundaries and measure context and peak footprint. Evidence 2026-12-08, M2 Pro, llama.cpp b12977 reference, Unsloth `252c8a4e` UD-IQ1_S: `build/lmq-longctx <dir> <text> 2300` (built with `make build/lmq-longctx LLAMA_SRC=... LLAMA_LIB=...`) compares final logits at 10 positions (64, 1024, 2040, 2047, 2048, 2049, 2052, 2100, 2200, 2299) including all positions past 2048, where the sparse indexer engages. KV in RAM: top-1 10/10, mean KL 0.0026, peak footprint 4979 MB. KV spilled to an unlinked SSD file with 3 of 18 pages of 128 positions resident (`--kv-dir D --kv-resident 3`): the table is identical to the RAM run (every KL and max logit difference equal to the printed precision), peak footprint 4727 MB, 467 s for 2300 tokens against 400 s in RAM. Context window default 2048, 2300 verified.
- [x] Verify full-disk, cancellation, truncated-file and interrupted-session cleanup. Evidence 2026-12-08, M2 Pro: `make test` (tests/unit/kvpage.c) fills the disk model so a page write fails mid-run (the forward reports it, the retry succeeds and all 60 results equal the uninterrupted run), truncates the spill file (reported as a failure, no crash) and checks that no file is left in the spill directory. Interrupted session on the real model: `lmq chat --kv-dir D --kv-resident 2 --context 1000` killed with `kill -9` at 256 of 430 prompt tokens (two pages already written): D was empty during the run (the file is unlinked at creation) and after the kill, no process remained and free disk space was unchanged.

- [x] Compare the Metal engine with the CPU engine and llama.cpp. Evidence 2026-12-08, M2 Pro: kernel tests `make test-mtl test-mtl-ops` (every codec of this checkpoint against the exact CPU result: matrix-vector 4e-7, expert-indexed 4e-7, matrix-matrix 3e-4 half tiles, hyper-connection, delta-net, attention with M-RoPE positions and indexer keys, MoE: 1e-7 to 1e-6; batched versions 6e-4); `build/lmq-gpuparity MODEL_DIR 24 16` runs 40 tokens through both engines (top-1 40/40, worst KL 0.0000) and `... 48 8 prefill` a GPU prefill block (top-1 9/9, worst KL 0.035); `build/lmq-longctx ... --gpu` against llama.cpp over 2300 tokens (GPU prefill and decode below 2048 positions, CPU beyond): top-1 10/10, mean KL 0.0080.

## 5. Native MTP

- [ ] Validate head compatibility and auto/on/off admission.
- [ ] Force partial rejection in both KV modes and verify state, greedy output, sampling distribution and single execution of each tool call.
- [ ] Benchmark depths 1–3 against off and report verified throughput, acceptance, peak footprint and storage traffic.

## 6. Modalities and tools

- [x] Verify image outputs and visual-token order against the reference. Evidence 2026-12-08, M2 Pro, llama.cpp b12977 + libmtmd CPU: the vision encoder matches libmtmd embeddings (cosine at least 0.99997, identical token counts) for four image sizes including up- and downscaling (`make test-vision`); for a 640x488 image at 54 tokens, `build/lmq-visionref` feeds the reference's own chunk list (1 text token, 54 image tokens, 6 text tokens) to both engines: final top-1 agrees, KL 0.057, and the reference's final `n_past` 16 = 1 + max(9, 6) + 6 equals the engine's position count after skipping max(nx, ny) positions.
- [ ] Verify multi-frame video at the language-model level against the reference. Done so far: per-pair embeddings and the chunk layout (`<|vision_start|>` pair `<|vision_end|>`, n_pos max(nx, ny)) match libmtmd for 5 merged frames (cosine 0.999998 to 1.0); a real 8-frame clip gives a coherent description (`lmq chat --video`); no logit comparison with a video prompt yet.
- [x] Exercise reasoning settings and multi-turn templates. Evidence 2026-12-08, M2 Pro: 43 chat fixtures generated from the Jinja template (thinking on/off, reasoning effort, preserved thinking, system/developer roles, tool calls and results, multi-turn) render to identical text and token ids (`make test-chat`); real-model runs with thinking on and off and a tool round trip (calculator result 403 with session prefix reuse) completed with coherent output.
- [ ] Exercise SearXNG, bounded built-ins, stdio and HTTP MCP, including errors and timeouts.

## 7. Public release

- [ ] Confirm license and scan tracked files and release archives for weights and generated caches.
- [ ] Reproduce builds, benchmarks and memory tests on named chip/OS combinations and publish the compatibility matrix.

## 8. Optional voice

- [ ] Verify sequential local speech recognition, inference and synthesis within the memory budget.
