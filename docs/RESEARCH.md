# Research notes (2026-12-09)

Two web-research passes by sub-agents. Sourcing is search-snippet level, so every figure is a lead to confirm, not a result. Nothing here is measured on this engine.

## A. MoE inference engines on memory-constrained machines

- **Expert caching and prefetch.** MoE-Infinity (request-level activation tracing drives cache and prefetch, https://arxiv.org/html/2401.14361v2); HOBBIT (mixed-precision loading of missing experts, layer-adaptive prefetch, multidimensional cache; prefetch alone gave only about 1.01 to 1.05x on Mixtral-8x7B, expert loading is over 80% of time, https://arxiv.org/html/2411.01433v2); Fiddler (run non-resident experts on the CPU instead of copying them, https://arxiv.org/html/2402.07033v3); Mixtral-Offloading (LRU plus speculative load).
- **Flash streaming.** Apple "LLM in a Flash": windowing and row-column bundling for larger reads (https://arxiv.org/html/2312.11514v2). flash-moe: pure C/Metal expert streaming from SSD (https://github.com/tayoun/flash-moe).
- **Quantization.** imatrix-weighted IQ1/IQ2 quants (https://github.com/ggerganov/llama.cpp/discussions/4327); keep attention and dense layers higher precision than experts. KV quantization: KIVI 2-bit with a full-precision recent window, 2.6x memory (https://arxiv.org/html/2402.02750v2); KVQuant 3-bit under 0.1 ppl loss (https://arxiv.org/pdf/2401.18079v3).
- **Prefix and state caching.** SGLang RadixAttention: large gain with short outputs and long shared prefixes (https://arxiv.org/pdf/2312.07104). Hybrid models need the recurrent state saved with the attention KV at turn boundaries.
- **MTP and speculation.** DeepSeek-V3 reports 85 to 90% second-token acceptance and about 1.8x tokens per second (https://arxiv.org/abs/2412.19437); with SSD-bound experts each drafted token can pull extra experts, so the economics need measuring.
- **Qwen3 configuration.** 128 experts, 8 active, global-batch load balancing (https://arxiv.org/pdf/2505.09388). Qwen3-Next: 3:1 gated DeltaNet to gated attention (https://www.alibabacloud.com/blog/qwen3-next-towards-ultimate-training-%26-inference-efficiency_602580).

Ranked ideas from the pass: routing-aware (frequency plus recency) expert cache; overlap reads with compute; mixed precision for missed experts; imatrix experts at 2 to 3 bit; KV quantization; prefix and state cache; MTP; CPU compute for missed experts; activation-trace prefetch; contiguous expert layout on SSD.

## B. Apple silicon and Metal

- **Bandwidth.** M2 Pro about 200 GB/s, M3 Pro about 150, M4 Pro 273, M4 Max 410 or 546, M5 153, M5 Pro 307, M5 Max 460 or 614 GB/s (https://lowendmac.com/2025/m5-vs-every-other-pro-max-ultra-apple-silicon-chip/). Decode is bandwidth-bound everywhere.
- **M5 neural accelerators / Metal 4 tensor ops.** Up to about 4x time-to-first-token (prefill) on M5, only 19 to 27% faster generation (https://machinelearning.apple.com/research/exploring-llms-mlx-m5). Not on M2 Pro.
- **Core ML / ANE.** fp16, static shapes, undocumented op support; poor fit for custom quantized decode (https://machinelearning.apple.com/research/core-ml-on-device-llama).
- **AMX / SME.** Accelerate routes some matmuls to AMX; custom SME kernels about 1.2x faster than Accelerate on M4 Pro (https://arxiv.org/html/2512.21473v1). Useful for CPU-side work only.
- **MLX quantized kernels.** Fused dequantize plus matmul (`qmv` for small M, `qmm` tiled); BM=16 tile variant for small batches (https://github.com/ml-explore/mlx/pull/3863).
- **Residency sets** (Metal 4, macOS 26): stage allocations, commit, request residency, attach to command buffers (https://developer.apple.com/documentation/metal/mtlresidencyset.md).
- **MTLIOCommandQueue**: direct storage to GPU resource loads, many concurrent requests (https://developer.apple.com/videos/play/wwdc2022/10104/). No bandwidth figure found; flash-moe measured `dispatch_io` slower than pread.
- **Indirect command buffers, argument buffers, command allocators**: reduce CPU encode cost (https://developer.apple.com/documentation/metal/indirect-command-encoding.md). Per-submit latency not documented.
- **Watchdog**: `kIOGPUCommandBufferCallbackErrorTimeout` reports; keep command buffers short.
- Reference decode: Llama-2-7B Q4_0 about 66 tok/s on a 400 GB/s M2 Max (https://github.com/ggerganov/llama.cpp/discussions/4167).

Not researched: MPS/MPSGraph, power and thermal behaviour, heaps and bytesNoCopy details.
