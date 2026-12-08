# Implementation checklist

See [the plan](PLAN.md) for scope. Feasibility tools are under development. Full-model gates remain open. Check an item only with dated reproducible evidence.

## 1. Feasibility and budget

- [ ] Capture real routes for text, visual and tool workloads and publish a cold/warm SSD trace replay.
- [ ] Verify pre-admission, shared-buffer accounting and peak footprint under the decimal 8 GB ceiling, including pressure and refusal paths.
- [ ] Publish a precision-matched M2 Pro baseline and select cache size and I/O strategy from measured stalls.

## 2. Checkpoint loading

- [ ] Verify revisions, hashes, tensor layout, precision and derivative capabilities.
- [x] Round-trip packed tensor values and reject unsupported codecs or incomplete required tensors. Evidence 2026-12-08, Apple M2 Pro, macOS 26.6.2, Unsloth `252c8a4e` UD-IQ1_S: `make test-gguf GGML_LIB=<llama.cpp b12977 libggml-base.dylib> MODEL_DIR=<dir>` dequantizes 23 codecs bit-for-bit against ggml (random blocks plus 1,735 real rows), refuses unsupported codecs and missing, unknown, duplicate or mis-shaped tensors by name. Packed values are read and decoded, not re-encoded.

## 3. Single-token inference

- [ ] Compare tokenizer, n-gram lookup, recurrent state, sparse indices, residuals and routed experts against reference fixtures.
- [ ] Compare prompt and decode logits across chunk boundaries and record precision-specific tolerances.

## 4. KV storage

- [ ] Compare RAM and SSD logits across page boundaries and measure context and peak footprint.
- [ ] Verify full-disk, cancellation, truncated-file and interrupted-session cleanup.

## 5. Native MTP

- [ ] Validate head compatibility and auto/on/off admission.
- [ ] Force partial rejection in both KV modes and verify state, greedy output, sampling distribution and single execution of each tool call.
- [ ] Benchmark depths 1–3 against off and report verified throughput, acceptance, peak footprint and storage traffic.

## 6. Modalities and tools

- [ ] Verify image and multi-frame video outputs and visual-token order against the reference.
- [ ] Exercise reasoning settings and multi-turn templates.
- [ ] Exercise SearXNG, bounded built-ins, stdio and HTTP MCP, including errors and timeouts.

## 7. Public release

- [ ] Confirm license and scan tracked files and release archives for weights and generated caches.
- [ ] Reproduce builds, benchmarks and memory tests on named chip/OS combinations and publish the compatibility matrix.

## 8. Optional voice

- [ ] Verify sequential local speech recognition, inference and synthesis within the memory budget.
