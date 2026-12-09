# LM-QWENT implementation plan

Original design plan (2026-12-08), kept for context. It describes intent, not current status: for what exists and what was measured, see [BENCHMARKS.md](BENCHMARKS.md), [PERFORMANCE.md](PERFORMANCE.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

## Product contract

Build an open-source local C inference engine with a thin macOS host bridge and custom Metal kernels. Target Apple Silicon MacBook Pros with 16 GB unified memory, starting validation on the 16 GiB M2 Pro with a 16-core GPU. Select kernels by reported capabilities and publish results per chip and OS. Prioritize model fidelity, then throughput within the memory ceiling. The reported phone figures of 520 prompt and 22 generated tokens/s are comparison targets only.

Support the Qwen4-35B-A3B architecture first. Preserve its tokenizer, positional behavior, routing, native attention history and all layers. Supply text, image and video inputs with text output. Optional sequential local speech recognition and synthesis are a separate milestone. Native speech inference would require a compatible audio architecture.

## 1. Establish feasibility and memory accounting

Use a single 8,000,000,000-byte limit across engine-owned CPU and GPU allocations. Count shared buffers once. Include mapped resident pages, Metal heaps, in-flight work, tokenizer, vision frames, recurrent/index state, KV, speculative verification, tool buffers and runtime overhead. Start with one active inference session. Reserve headroom based on observed allocator, framework and driver peaks. Preflight allocations and concurrency before dispatch. Reclaim expert pages and reduce chunk size under pressure. Return a capacity error if faithful execution cannot fit.

Use bounded explicit file reads and reusable buffers for the initial design. Measure process physical footprint and high-water marks independently of allocator counters. Report GPU allocation counters as diagnostics with overlap documented. The OS owns filesystem cache and some driver accounting. Do not claim a system-wide physical cap from application counters. Reject unvalidated workloads if their memory bounds cannot be established.

Replay captured expert routes from text, visual and tool workloads. Sweep cache sizes, prompt batches, warm/cold starts, buffered reads and Metal I/O. Record drive type, bytes read/token, expert hits, stalls, prompt tok/s, verified decode tok/s and p50/p95 inter-token latency. Compare a fixed model, precision and input across configurations. Choose caching and prefetch policies from measured reuse. One published 4-bit pack occupies 31.15 GiB and its bounded loader reported 3.1–3.8 decode tok/s on a 24 GiB M4. The initial development volume had about 21 GiB free. Accept external model and cache directories and preflight available space. [Published baseline](https://huggingface.co/mchen04/Qwen4-35B-A3B-4bit-MLX) · [Metal resource loading](https://developer.apple.com/documentation/metal/resource-loading)

## 2. Import and validate checkpoints

Pin revision, hashes, license, tensor shapes, tokenizer, chat template, processor, precision and optional heads. Offer model acquisition and packing independently of running inference. Repack losslessly into offset-addressable tensors, experts and embedding rows. Quantization requires explicit selection. Retain prequantized values when the encoding and kernels support them. Report missing modalities, precision, MTP compatibility and memory requirements before loading. Prefer a verified compatible abliterated derivative when available. Check modified checkpoints against their own reference. No retraining is required. Keep all downloaded and derived weights outside Git, LFS, CI artifacts and release archives.

## 3. Establish reference-correct inference

Use upstream inference as a development oracle. Compare tokenizer IDs, n-gram rows, intermediate tensors, routes and logits at fixed prompts. Declare tolerances per precision before evaluating optimized kernels. Implement 30 Gated DeltaNet and 10 sparse-attention layers, the learned sparse indexer, four gated residual branches, all 256 routed experts (eight selected per token) and the shared expert. Fetch selected cold experts from SSD and tile operations to device limits. Implement the layer-2 bigram/trigram lookup over the full SSD-backed n-gram table, including chunk boundaries. Tune prefill and decode independently. [Qwen model specification](https://huggingface.co/Qwen/Qwen4-35B-A3B)

## 4. Offer interchangeable KV storage

Expose `--kv-cache ram|ssd` (proposed default SSD) and `--cache-dir PATH`. RAM mode estimates admissible context under the same budget. SSD mode appends per-session attention blocks and gathers blocks selected by the checkpoint indexer into bounded buffers. Budget indexer history explicitly and page it as necessary. Keep fixed-size DeltaNet state resident when admitted. Preserve the same KV encoding and token history in both modes. Test page boundaries, long prompts, disk exhaustion, cancellations, short reads and cleanup after interrupted sessions. Report bytes read/written and largest verified context per device. The native 1,048,576-token context is a validation target.

## 5. Implement native multi-token prediction

Pin the matching MTP revision, including the December 7 head update. Support `--mtp auto|on|off` and `--mtp-draft-tokens N`. In auto mode enable a compatible head when budget and benchmarks support it. Explicit on reports an error if unavailable. The target model verifies every draft. Implement acceptance and correction for sampling. Stage KV, index history, recurrent state and n-gram history transactionally, commit the accepted prefix, and process correction tokens against committed state. Release only verified tokens and completed tool calls. Test greedy parity, sampled distributions and forced partial rejection in both KV modes. Sweep draft depths 1–3 against off, including visual and tool prompts. Record acceptance, useful tokens/s, speculative I/O and peak footprint. [Release and MTP measurements](https://huggingface.co/blog/qwen4)

## 6. Deliver modalities, reasoning and tools

Match reference image/video preprocessing, positional encodings and visual-token ordering. Decode video in bounded batches and verify cross-frame questions. Preserve checkpoint thinking controls, including reasoning effort off/low/high/xhigh and preserve_thinking. Use native templates for multi-turn tool use. Dispatch validated calls, return bounded results, and resume inference. Ship SearXNG web_search (configurable JSON-enabled endpoint), fetch_url, workspace-scoped read_file and search_files, and a calculator. Discover and call configured MCP tools over stdio and Streamable HTTP. Identify external service memory separately and bound all engine-side inputs and outputs. Exercise timeouts, malformed calls and real tool round trips. [SearXNG search](https://docs.searxng.org/dev/search_api.html) · [MCP transports](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)

## 7. Open-source release

Propose Apache-2.0 for engine code. Confirm licensing before publishing. Supply build instructions, deterministic weight-free fixtures, artifact exclusion checks and a reproducible benchmark CLI. Publish chip, macOS, storage, revision, precision, context, modality, KV and MTP settings with every result. Publish peak footprint, disk usage, prompt/decode rates and fidelity results. Label unmeasured devices explicitly. First release requires reference parity, verified memory compliance, native modalities, both cache modes, MTP and real tool calls. Broader device qualification and optional voice follow on their own evidence.
