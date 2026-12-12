# Performance plan

Measured on Apple M2 Pro (16 GB, about 200 GB/s memory bandwidth), macOS 26.6.2, Unsloth `252c8a4e` UD-IQ1_S, engine commit `8ef0c50` or later, 2026-12-08. Reproduce with `lmq chat ... --max-tokens 40` (`LMQ_PROF=1` prints per-phase times) and the tools named in [the checklist](CHECKLIST.md).

## Where we are

| | Engine (CPU, integer dots) | llama.cpp b12977 CPU |
|---|---|---|
| Decode | 8.7 to 10 tok/s | 7 to 10 tok/s |
| Prefill, short text | about 7 tok/s | |
| Prefill, 2300 tokens | 5.8 tok/s (400 s) | 48 tok/s (48 s) |
| Peak footprint | 3.3 GB short, 5.0 GB at 2300 tokens | |

Per generated token (about 96 ms): gated delta-net blocks 33 ms, expert fetch from SSD 28, hyper-connection mixes 11, MoE compute 12, attention blocks 9, output head 3.

Bandwidth model: one token reads about 1.9 GB of weights (1.6 GB dense including the 286 MB output head, about 0.3 GB of expert slices). The CPU integer-dot kernels reach 85 to 110 GB/s on large matrices (21 ms per token at that rate); a well-tuned Metal kernel should reach 150 GB/s or more (13 ms). The ceilings are therefore about 45 tok/s on the CPU and about 75 tok/s on the GPU, against 10 today. The gap is structure, not arithmetic.

### Phase 0 results (2026-12-08, same machine, 300-token decode, temperature 0.7)

| Step | Decode tok/s |
|---|---|
| Start of this plan (integer dots, expert-parallel MoE) | 8.7 to 10 |
| Delta-net heads in parallel with vectorized dots (block 2.41 s to 1.23 s per 40 tokens) | 12.7 |
| Prefill blocks of 256 tokens, expert reads overlapped with resident experts | 13.3 (96.8% expert hits, 4.4 GB read, peak 4.4 GB) |

Prefill of a 430-token prompt: 32 s (13.3 tok/s). Per-layer time at steady state: dense half about 1.0 ms, MoE 0.7 ms, attention block 1.5 ms. The expert cache is not the limit once warm (96.8% hits); what remains is dispatch and single-thread serial work that the GPU path removes.

### GPU path results (2026-12-08, same machine; `lmq` now defaults to Metal, `--cpu` returns to the CPU engine)

| | Start of this document | CPU after Phase 0 | Metal |
|---|---|---|---|
| Decode, 200 tokens | 1.3 tok/s (original), 8.7 to 10 (integer dots) | 13.3 tok/s | 25.6 tok/s (21.8 before overlapping expert reads) |
| Image prompt (35 ids + 54 image tokens): prefill | 63.8 s | 18.3 s | 3.7 s |
| Video prompt (66 ids + 240 image slots): prefill | 204.6 s | not measured | 8.5 s |
| Generation during those runs | 1.3 tok/s | 3.2 | 26.5 to 26.7 tok/s |
| 2300-token prompt through the engine | 400 s | 264 s (integer dots, batched) | 76 s (GPU prefill below 2048 positions, CPU after) |
| Agreement with llama.cpp at 10 positions (top-1 / mean KL) | 10/10, 0.0026 | | 10/10, 0.0080 |

How it works: the weights and vectors are copied once into shared Metal buffers, the expert cache slab is a shared buffer, and the attention and delta-net state live in shared memory, so the CPU and GPU paths can alternate on the same state (positions beyond 2048 fall back to the CPU path). A token runs per layer as one command buffer for the dense half and the router, a host step that selects experts and starts parallel slice reads, and a second command buffer for the experts that starts with the resident ones while the missing slices load. Kernels are llama.cpp's matrix-vector, expert-indexed and matrix-matrix kernels (run-time compiled from flattened sources) plus the engine's own kernels for the hyper-connection mix, delta-net, attention and the combine steps.

What the profile says now (decode, per token): GPU busy about 26 ms of 39 ms, the rest is the host round trip per layer (route, slice reads, encoding) and command-buffer latency. Measured and rejected: busy-polling the command buffer (21.8 instead of 25.5 tok/s), encoding the next layer before committing the expert step (no gain). Remaining levers: routing on the GPU to remove the per-layer wait, concurrent dispatches with explicit barriers inside a command buffer, GPU attention beyond 2048 positions (the sparse indexer), larger prefill blocks with expert reads overlapped with compute.

Memory: the GPU engine keeps the working weights (1.9 GB) and the whole expert cache slab (about 5 GB) in shared buffers from the start, so the footprint reads 7.0 to 7.2 GB immediately (the CPU engine grows to 3.3 to 4.4 GB). Use `--expert-cache-mb` to trade hit rate for memory.

## Why the Metal path is slower than the CPU path

Micro-benchmark of `--gpu` against the CPU integer-dot path (weights registered, so no copies):

| Matrix | CPU | Metal hook |
|---|---|---|
| Q4_K 12288x2048 (14 MB) | 0.17 ms, 84 GB/s | 1.43 ms, 9.9 GB/s |
| Q5_K 512x2048 (0.7 MB) | 0.05 ms | 0.22 ms |
| Q4_K output head 248320x2048 (286 MB) | 3.1 ms, 92 GB/s | 18.8 ms, 15 GB/s |
| empty call | | 174 us per dispatch with a wait |

1. Every matrix-vector product is its own command buffer with a CPU wait: about 1200 per token at roughly 170 us each.
2. The kernels are naive (one simdgroup per row, scalar dequantization into float): 10 to 15 GB/s even on the 286 MB matrix, where dispatch cost does not matter.
3. The CPU path has since become 3 to 4 times faster, so the old comparison understates the gap.

Rule for the new GPU path: an operation moves to the GPU only after a micro-benchmark shows at least 120 GB/s on large matrices and under 10 us amortized dispatch cost; `--gpu` becomes the default only when a startup calibration shows it beating the CPU path.

## What the research says

- **Native Metal runtimes beat frameworks mostly through dispatch discipline.** BaseRT (arXiv 2607.00501, M4 Pro 273 GB/s) reports decode 84.1 tok/s on Qwen3-30B-A3B Q4 against 80.7 for llama.cpp and 83.1 for MLX, and prefill 738 against 407 and 415 at 128 tokens, from per-quantization GEMV and GEMM kernels with dequantization in the inner loop, fused operator sequences, a zero-allocation decode loop, per-chip threadgroup tuning, simdgroup-matrix tiled GEMM for prefill and a bounded prefill chunk. Gains are largest where per-token overhead dominates.
- **flash-moe** (pure C and Metal, Qwen3.5-397B on a 48 GB M3 Max, 4.36 tok/s measured; forks on M5 Max and a 16 GB M4 Mac mini) is the closest design to ours. Per layer it uses three command buffers: attention projections and delta-net on the GPU (1.22 ms), routing on the GPU then top-K on the CPU, parallel `pread` of the active experts (2.41 ms), then the expert forward on the GPU. Measured wins: dropping its own expert cache for the OS page cache (+38%), an FMA form of dequantization `fma(nibble, scale*x, bias*x)` (+12%), BLAS for the delta-net (attention 0.78 to 0.28 ms). Measured losses: speculative or predicted expert loading (-18% to -38%), `dispatch_io` (-70%), mmap of expert files (-5x), LZ4 expert compression (-13%), spin-polling GPU completion (-23%), a tensor-matmul path at batch 1 (-8%), MTP speculation (break-even). It also notes that SSD DMA and GPU compute cannot be profitably overlapped on unified memory.
- **llama.cpp's Metal backend** (MIT, in the reference tree under `ggml/src/ggml-metal/kernels`) already has the kernels we need: `mul_mv` for every codec we use, `mul_mv_id` for expert-indexed decode, `mul_mm` and `mul_mm_id` (with a `map0` kernel that groups tokens by expert so only real tiles launch) for prefill, `gated_delta_net.metal` and `ssm.metal` for the recurrent layers.
- **MLX** is a framework on top of the same Metal kernels (its `qmv` and `gather_qmm` for 4/6/8-bit affine formats); it has no GGUF IQ or K-quant formats and its lazy graph adds the overhead BaseRT measures. It is useful as a reference for kernel structure and as a throughput sanity check, not as a dependency. A fused gate/up/SwiGLU gather kernel is reported to add 5 to 8% on a 128-expert MoE.
- **Metal features:** residency sets (attach once to the queue instead of per command buffer), indirect command buffers (cut CPU encoding work), `bytesNoCopy` buffers over page-aligned memory (our mmap region and expert slab), `simdgroup_matrix` for prefill. The tensor-API and NAX paths target M5 and are not available on M2.

Sources: [BaseRT](https://arxiv.org/pdf/2607.00501), [flash-moe (Anemll fork)](https://github.com/Anemll/flash-moe), [flash-moe (original)](https://github.com/danveloper/flash-moe), [ZMLX](https://pypi.org/project/zmlx/0.7.0/), [Metal residency sets](https://developer.apple.com/documentation/metal/mtlresidencyset), the llama.cpp reference tree. Numbers from READMEs are the projects' own measurements.

## Plan

Every phase ends with the regression gates: `make test`, `build/lmq-longctx` (RAM and SSD KV, top-1 10/10, mean KL below 0.05), `build/lmq-visionref`, and a benchmark row in this file. Numerical changes are compared with the CPU path per kernel before they are wired in.

**Phase 0: remove CPU structure waste (target 96 to about 45 ms per token).**
- Delta-net block (33 ms, about 2 ms per layer against 0.2 ms of weight traffic): the state update and gating run serially on one thread. Split across the 32 heads, vectorize the delta rule and fuse the convolution and norms.
- Hyper-connection mixes and combines (11 ms): small matvecs each paying a dispatch; run them on one thread or fuse them into one pass.
- Expert fetch (28 ms): start the resident experts immediately and read the misses concurrently, reuse slots of different sizes (a uniform slot wastes memory for the smaller codecs), re-measure whether page cache beats our own cache for the cold tail (flash-moe saw +38%).
- Prefill block size from 64 to 256 or 512 so each expert is read once per block.

**Phase 1: GPU decode path (target at least 35 tok/s).**
- Persistent shared-memory buffers for activations and logits; hot weights registered once as no-copy buffers over the mmap region with a residency set; the expert cache slab allocated page-aligned and wrapped as one buffer so kernels index slots directly.
- Port the llama.cpp `mul_mv`, `mul_mv_id` and `gated_delta_net` kernels for the codecs in this checkpoint; write fused kernels for the hyper-connection mix and combine, RMS norms and the router with top-8; attention decode over the paged half-precision KV.
- One command buffer for the dense half of a layer, a single wait for the routed expert ids (or GPU-side routing with indirect dispatch), then the expert kernels; misses are read before they are encoded. About two waits per layer instead of about thirty.
- Microbenchmark gate per kernel before wiring (above), CPU/GPU parity per kernel (relative error under 1e-3 against the float path), then end-to-end.

**Phase 2: GPU prefill (target at least 100 tok/s).**
- `simdgroup_matrix` GEMM for dense layers, expert-grouped GEMM with a token-to-expert map for the MoE layers, chunks of 512 to 2048 tokens so the experts of a layer are streamed once per chunk (a long prompt is then bounded by SSD bandwidth, about 70 tok/s at 512 tokens and 3 GB/s, and higher with larger chunks).
- Attention over the sparse indexer on the GPU.

**Phase 3: overlap and tuning.** CPU threads handle expert reads, sampling and tokenization while the GPU computes; per-chip threadgroup tables; calibration at startup chooses CPU or GPU per operation.

Not planned: MTP speculation (a two-token verify costs about twice a single step here because dense and expert work is compute-bound; the head is 3 ms), Apple Neural Engine (no path for these quantization formats), MLX as a dependency.

### Memory budget sweep (2026-12-09, M2 Pro 16 GB, UD-IQ1_S, Metal engine, 300-token greedy decode, `--expert-cache-mb`)

| Expert cache | Footprint (peak) | Expert hits | SSD read | Decode |
|---|---|---|---|---|
| 1.0 GB | 3.1 GB | 83.5% | 20.1 GB | 13.9 tok/s |
| 1.5 GB | 3.6 GB | 90.4% | 12.4 GB | 18.2 tok/s |
| 2.0 GB | 4.1 GB | 93.7% | 8.4 GB | 21.4 tok/s |
| 3.0 GB | 5.2 GB | 96.8% | 4.5 GB | 25.1 tok/s |
| about 5 GB (default) | 7.0 GB | 97.2% | 3.9 GB | 24.6 to 25.6 tok/s |

The engine cap is now set at run time: `--ram-fraction 0.45..0.5` of physical memory (default stays 8 GB, 46.6% of 16 GB; the target range was fixed at 45 to 50% on 2026-12-09). The sweep shows what a smaller budget would cost: a 1.0 to 1.5 GB cache decodes at 14 to 18 tok/s; 3 GB reaches the plateau. Hit rates above were counted twice per hit; see the correction below. Speed is limited by SSD misses below about 3 GB, so cache efficiency (frequency-aware eviction, early prefetch of the next layer's experts) is the lever for small budgets.

### GPU-side routing: measured dead end (2026-12-09)
Per-layer host involvement costs 220 to 390 µs regardless of mechanism (microbenchmarks, M2 Pro): submit and wait 250 µs, polling a GPU-written flag 220 to 300 µs, host signal through a shared event 388 µs (GPU, then host, then GPU). A dependent dispatch inside one command buffer costs about 4 µs. A GPU kernel spinning on a flag the host writes never sees the write (no CPU to GPU coherence inside a running kernel), so a host-assisted miss path is not possible without events. With 3% of expert slices missing, almost every token has misses, so a host-free token needs all experts resident. Work kept on branch `wip/gpu-routing`. The remaining lever is GPU time itself (about 31 of 41 ms per token): expert kernels for the IQ codecs (48 to 73 GB/s against 133 to 190 for K-quants) and the delta-net layers.

### Correctness fixes after the engine review (2026-12-09)
- Cache hit counting: a hit seen in `prefetch_begin` was counted again by the following `get`. Fixed (the hit now marks the slot so the `get` does not count it again). The hit rates in the sweep table above are therefore overstated (roughly 72, 83, 88, 94, 95% for 1, 1.5, 2, 3, 5 GB); bytes read and tok/s are unaffected.
- GPU prefill: when the cache has fewer than 3 slots per used expert of a layer, a later batch of reads could evict slots an earlier batch had recorded but the GPU had not yet used. In that case each batch is now executed and finished before the next is read. Checked with a 60 MB cache: output identical to the 2 GB run (greedy, 60 tokens).
- The Metal engine now refuses at open, with the tensor name and `--cpu` as the way out, when a weight uses a codec it does not implement.

### Ledger headroom 1 GB to 250 MB (2026-12-09)
Measured peak footprint stays under the cap with the smaller guard: default cap (8.0 GB) peak 7780 MB with 18938 cache slots (previously 7030 MB, 16464 slots); `--ram-fraction 0.45` (7731 MB) peak 7507 MB. The extra 0.75 GB of cache is not used by the 300-token benchmark (16062 slots touched), so it gives no speed there; it matters when the cap or workload is larger. Benchmarks taken while a game was running on the same machine were 17 to 19 tok/s for both the old and new guard (versus 24.6 to 25.6 on an idle machine), so compare only runs taken on an idle machine.

### Cache policy replay (2026-12-09)
`LMQ_ROUTE_TRACE=file` records every decode layer step's experts; `scripts/cachesim.py` replays traces against policies (capacity counted in experts, 3 slices each; 1 GB of cache is about 1130 experts out of 10240). Two 400-token traces (a story and a coding prompt, temperature 0.7, 128320 expert requests each, 4900 and 6100 distinct experts):

| Cache (experts) | LRU | LFU | SLRU | pinned hot set + LRU | Belady (optimal) |
|---|---|---|---|---|---|
| 800 | 63.2 / 62.0% | 62.2 / 54.4% | 63.7 / 62.3% | 46.2 / 45.2% | 80.3 / 79.2% |
| 1130 | 72.3 / 71.2% | 72.1 / 63.6% | 73.7 / 72.3% | 57.8 / 56.9% | 86.2 / 84.4% |
| 1700 | 83.1 / 80.8% | 83.4 / 75.1% | 84.0 / 81.1% | 71.5 / 71.1% | 91.6 / 89.4% |
| 2500 | 91.0 / 87.2% | 91.4 / 85.0% | 91.5 / 87.6% | 84.4 / 82.9% | 94.9 / 92.9% |

(story / code). Cold start is included. Conclusions: a smarter eviction rule buys at most about 1.5 points over LRU, and a hot set learned from another prompt is worse than plain LRU, so frequency-aware eviction and pinning are not worth building. The gap to the optimal policy (10 to 13 points at 1 GB) can only be closed by predicting which experts the next layers will use (prefetch), which this trace cannot evaluate because it lacks hidden states, or by making each miss cheaper (fewer, larger reads; reads overlapped with compute; the OS page cache as a second level).

### OS page cache as a second level for expert misses (2026-12-09, `LMQ_PAGECACHE=1`)
Same 300-token greedy decode, `--expert-cache-mb 1000`, machine busy with a game (absolute numbers low; A/B interleaved): reads with `F_NOCACHE` (default) 12.7, 12.7, 13.5 tok/s; reads through the OS page cache 18.2 and 16.6 tok/s (+31 to +44%). Engine footprint is identical (3088 MB); the extra memory is reclaimable file cache outside the engine's ledger. Owner decision (2026-12-09): a user setting, default on: `--os-cache on|off` (off restores `F_NOCACHE`, keeping all expert memory inside the ledger).

### Long context on the Metal engine (2026-12-09)
Past 2048 positions the GPU attention kernel is out of range. Now only the attention block of the 10 attention layers runs on the CPU (batched prefill: token by token inside the block, causal; decode: between two GPU command buffers); delta-net layers, experts, router and head stay on the GPU. The CPU attention was single-threaded scalar double precision; it now uses float dots with four partial sums, KV head groups in parallel (when the KV is in RAM) and the indexer block scores split over 8 threads. Default `--context` is now 8192 (about 385 MB of KV, charged to the ledger).

2300-token check against llama.cpp (same reference logits as before, game running in the background): top-1 10/10, mean KL 0.0040 (was 0.0080 with a CPU tail; 0.0035 and 0.0040 with the first two hybrid versions); wall time 65 s (was 76 s with the CPU tail, 91 s and 103 s for the first hybrid versions); tail past 2048 about 13 tok/s prefill. A 2319-token prompt through `lmq chat --context 3072`: prefill 74.6 s (31 tok/s, was 104.9 s before the CPU attention speedup), then decode 8.9 tok/s with the expert cache still cold after prefill (40% hits over the run).

### Idle-machine re-measurement (2026-12-09, game closed; supersedes the cache sweep, the page-cache A/B and the 17 to 19 tok/s figures above)
Several earlier runs today were taken while a game was running on the same machine, which cut decode speed by a third or more and exaggerated SSD sensitivity. Same 300-token greedy decode, default context 8192, M2 Pro 16 GB, nothing else heavy running:

| Expert cache | Peak footprint | Expert hits | SSD read | Decode (os-cache on / off) |
|---|---|---|---|---|
| 250 MB | 2.6 GB | 0% | 71.6 GB | 16.2 / 17.2 tok/s |
| 500 MB | 2.8 GB | 53.2% | 33.4 GB | 26.3 / 26.2 |
| 750 MB | 3.1 GB | 63.7% | 25.9 GB | 26.8 / 26.7 |
| 1000 MB | 3.3 GB | 71.7% | 20.1 GB | 24.9 and 27.2 / 27.2 |
| 1500 MB | 3.9 GB | 82.5% | 12.4 GB | 27.6 (on) |
| 2000 MB | 4.4 GB | 88.2% | 8.4 GB | (off) 26.4 |
| 3000 MB | 5.4 GB | 93.7% | 4.5 GB | 26.6 (on) |
| default (18081 slots) | 7.8 GB | 94.6% | 3.9 GB | 25.3, 25.4 / 26.6 |

Decode is about 26 to 27 tok/s from a 500 MB expert cache upward, so the engine runs at full speed inside 3 GB; the SSD sustains about 3 GB/s of reads and only a cache below about 500 MB makes it the limit (16 to 17 tok/s). The OS page cache makes no measurable difference on an idle machine (the +31 to +44% seen earlier was under game load). Consequence for the 45 to 50% budget: expert cache beyond about 1 GB buys nothing for decode, so the remaining budget is better spent on context, prefill chunk size and prompt snapshots.

### Prefill (2026-12-09, idle machine, 2015-token prompt, all below 2048 positions)
Prefill block 256 to 1024 tokens (`LMQ_PREFILL_BLOCK`): each block streams every expert a layer needs, so fewer blocks mean fewer passes over the 22 GB of experts. A 2319-token prompt: 59.1 s (block 256, 39.5 GB read) -> 42.7 s (block 1024, 17.7 GB) -> 40.1 s (block 2048, 12.1 GB, peak footprint above the cap, not used). A 2015-token prompt that stays below 2048 positions: 24 s (84 tok/s) with block 1024, 19.8 s with block 2048. The 270 tokens past 2048 positions cost about 20 s of the 2319-token run (CPU attention, about 13 tok/s). The ledger now charges the real scratch size (`gpu_scratch_bytes`, about 0.4 GB at block 1024) instead of a fixed 256 MB; peak footprint 7886 MB. Half-precision matrix tiles gave no measurable gain (23.3 vs 23.8 s), so float32 tiles stay. GPU time of the 2015-token prefill: delta-net layers about 9 s (the recurrence is sequential per token), experts about 4.9 s; the remaining 6 to 10 s is SSD reads (12 GB), host routing and CPU gathers, not overlapped with the GPU. GPU parity (`lmq-gpuparity ... 48 8 prefill`): top-1 9/9, worst KL 0.0347.

Remaining levers: GPU attention with the indexer beyond 2048 positions (about 20 s per 270 tokens now), overlapping the next layer's expert reads with the current layer's compute (about 4 s of 24), a chunked parallel delta-net kernel for prefill (up to about 9 s of 24).

### 128K context: where it stands (2026-12-09, idle machine)
KV cache of the Metal engine is now half precision (llama.cpp's default; it was float32): 22 KB per position, so `--context 131072` opens with a 3.3 GB session reserve and about 2.5 GB left for the expert cache (footprint 4.9 GB); 262144 still does not fit (6.3 GB session). Accuracy against llama.cpp over 2300 tokens (GPU, half KV): top-1 10/10, mean KL 0.0046; 2300 tokens in 41 s. An 8514-token prompt at `--context 16384`: prefill 386 s (22 tok/s; about 100 tok/s below 2048 positions, about 18 tok/s beyond, where the CPU runs the 10 attention blocks), decode 11.1 tok/s at that length. At 18 tok/s a 128K prompt would take about 2 hours; the fix is attention with the sparse indexer on the GPU (indexer query prep, block scores, top-512 selection, gathered attention), which also restores decode speed at long context.

### Sparse attention on the GPU (2026-12-09)
Indexer layers now run the whole attention block on the GPU at any position: indexer query prep (`lmq_attn_idxq_n`), block scores (`lmq_idx_scores`), exact top-512 block selection by bisection on the score bits with the CPU's tie rule (`lmq_idx_topk`, equal scores prefer the lower block), and attention over the gathered positions (`lmq_attn_decode_sparse`). Selection is active whenever more than `top_pools` blocks are visible. `make test-mtl-ops`: single token, batched and mixed sequences match the CPU path to 2e-6 with a small indexer budget (top 6 of up to 30 blocks, 120 tokens). 2300 tokens against llama.cpp: top-1 10/10, mean KL 0.0038, 32 s (was 65 s with CPU attention past 2048). An 8514-token prompt (`--context 16384`): prefill 130 s (65 tok/s, was 386 s), decode 14.2 tok/s at that length. GPU time of that prefill: delta-net layers 70 s, experts 22 s, attention 3 s; the delta-net recurrence is now the bottleneck of long prefill.

### 26K-token prompt (2026-12-09, idle machine, `--context 40000`, GPU sparse attention)
A 26,422-token prompt (the repository's own source text, "Summarize this: ...") prefilled in 412.5 s (64 tok/s, the same rate as at 8.5K tokens, so the sparse path does not slow down with length so far), then decoded 100 tokens at 13.7 tok/s at that depth. The answer correctly identified the text as a C codebase for a local Qwen-family inference engine on Apple silicon with Metal. Peak footprint 7891 MB (cap 8.0 GB); the expert cache hit rate over the run was 11.8% (162 GB read from SSD during prefill, which streams all experts per 1024-token block). Extrapolation: a 128K prompt would prefill in about 35 to 40 minutes at this rate, then decode at roughly 10 to 14 tok/s; `--context 131072` opens with a 3.3 GB session reserve. Not yet verified: answer quality against llama.cpp beyond 2300 tokens, and decode speed beyond 26K.

### Memory cap above 8 GB (2026-12-09)
`--ram-gb N` sets the engine budget explicitly (2 GB up to the smaller of 75% of memory and Metal's recommended working set: 12.7 GB on this 16 GB M2 Pro; `--ram-fraction` keeps the 45 to 50% range and the default stays 8 GB). With `--ram-gb 12`, `--context 262144` opens (6.3 GB session reserve, footprint 6.1 GB at open, KV pages commit lazily) and generates at 20 tok/s on a short prompt. A larger budget does not speed up decode (the expert cache plateaus at about 0.5 GB); it only buys context length and larger snapshots. It leaves about 4 GB for macOS and other apps, so expect compression and swapping if a browser or IDE is open; the 45 to 50% default stays the recommended setting.

### 128K context heavy run (2026-12-09, M2 Pro 16 GB, idle machine, under `scripts/guarded_run.sh`)
Needle in a haystack: a 130,601-token prompt (one sentence "the vault access code is PELICAN-7421" at the very start, about 230 KB of unrelated source code after it, then the question), `--context 131072`, half-precision KV, default 8 GB cap, greedy. Prefill 2620 s (49.8 tok/s average; 65 tok/s at 17K tokens, 56 at 82K, 51 at 119K, so a gentle slowdown with depth), then decode 10.0 tok/s at that depth. The reply began "The user asks for the vault access code from the archive note at the very beginning. The note says: 'Archive note: the vault access code is PELICAN-7421. Remember..." (cut at the 40-token limit), so the fact from position 0 was retrieved after 130K tokens. Peak footprint 7899 MB (cap 8.0 GB). Watchdog: free memory never below 32%, swap 0.86 to 1.15 GB (flat), disk free 17 GB, no thermal limit, finished normally (rc 0) after 2629 s. SSD read during prefill: 688 GB (about 27 GB per 1024-token block), which is the cost of streaming all experts per block. GPU time: delta-net layers 1798 s of the 2620 s, i.e. the dense half of the delta-net layers dominates long prefill (about 14 ms per token over 30 layers).

### 8-bit KV cache (2026-12-09)
`--kv-bits 8` (menu item 10) stores keys and values as int8 with one half-precision scale per 32 values (page layout [K | V | K scales | V scales], 0.53x the bytes of half precision), in the Metal kernels (prep, dense decode, sparse decode, batched versions) and the CPU path. `make test-mtl-ops`: GPU against CPU on the same int8 cache 1e-6 (the same arithmetic); int8 cache against a float cache on random test data 1.0 to 1.4e-2 of output norm. Against llama.cpp over 2300 tokens (same reference logits): half-precision KV top-1 10/10, mean KL 0.0038; int8 KV top-1 10/10, mean KL 0.0045 (worst position 0.0181, top-5 overlap 4/5 at two positions). With int8 KV `--context 262144` opens under the default 8 GB cap (footprint 4.6 GB at open, about 2.4 GB left for the expert cache) and generates. Not yet measured: the 130K-token needle test with int8 KV, and decode speed at depth.

## 2026-12-10: prefill profile split by layer type, and int8 KV attention

The prefill profile (`LMQ_PROF=1`) used to count every dense command buffer under "gdn layers", attention layers included. Prefill dense buffers are now tagged by layer type, and the split changed the picture: on a 5073-token prompt (`--context 8192`, thinking off, M2 Pro, idle machine) the delta-net layers took 5.9 s of GPU time and the 10 attention layers 50.8 s, out of a 117 s prefill (43 tok/s). Skipping only the dense attention kernel (`LMQ_X`-style experiment, results discarded) took the 2109-token prompt from 37 s to 22 s, so the attention kernels, not the delta-net recurrence, were the bottleneck of prompts up to at least 5K tokens.

Cause: `lmq_attn_decode_n`, `lmq_attn_decode_sparse` and `lmq_attn_decode` read the int8 KV cache one element at a time through `lmq_kv_get`, which redoes the page division, the row offsets and the scale lookup per element. The int8 mode now works out each row's pointers once and reads 4 values per load with one scale per 32-value block (dot product of the query with a key row; value accumulation per row).

Result (same prompts, same machine): 2109 tokens 36.6 s -> 30.9 s (57.7 -> 68.2 tok/s), attention GPU time 15.05 s -> 6.80 s; 5073 tokens 116.5 s -> about 70 s (43.6 -> 72.9 tok/s), attention 50.9 s -> 22.4 s. GPU against CPU parity (`make test-mtl-ops`, int8 variants) unchanged at about 1e-6.

Where the remaining 70 s of the 5073-token prefill go: attention 22.4 s GPU, expert step 12.1 s GPU, expert reads from the SSD 12.2 s (the GPU is idle while they run), per-token setup on the CPU 7.0 s (embedding, n-gram and per-layer-embedding gathers), delta-net 5.9 s, host routing 2.6 s, and about 6 s of per-layer-embedding CPU work in the dense half.

### Same day, second step: key/value-sharing attention kernels for prefill blocks, parallel token setup

- `lmq_attn_decode_n_q8` and `lmq_attn_decode_sparse_q8`: for an int8 cache with 8 query heads per key/value head and head size 256 (this model), one threadgroup per (key/value head, token) reads each tile of 32 key and value rows once for all 8 query heads (one simdgroup per head, running softmax across tiles) instead of once per head. Used for blocks of 16 or more tokens; single-token decode keeps the old kernels (2 threadgroups would not fill the GPU). `LMQ_NO_TILED_ATTN=1` switches back. Parity (`make test-mtl-ops`, new D=256, 16 heads, int8 variants): batched 1.4e-06 against the CPU path, sparse block within the same 2.7e-04 the old kernels show.
- Token setup (embedding and per-layer-embedding table reads, two preads per token) runs on all cores with `dispatch_apply`, and the per-layer-embedding key and value projections of a block are one `lmq_matmat` each instead of two matvecs per token. Token setup 3.3 s -> 0.4 s per 2109 tokens; the greedy output is unchanged.
- Measured (idle M2 Pro, `--context 8192`, thinking off, greedy): 2109-token prompt 36.6 s (57.7 tok/s) at the start of the day's work -> 20.0 s (105 tok/s); 5073-token prompt 117.3 s (43.3 tok/s) -> 42.6 s (119 tok/s). In the 5073-token run the SSD reads of experts (11.6 s, GPU idle meanwhile) are now the biggest single block, ahead of attention.

### Same day, third step: expert reads overlapped with the GPU's dense half

A prefill block of 256 or more tokens routes to nearly every expert of every layer (each layer's experts are about 154 MB, read in full per block), and the reads used to start only after the dense half of the layer and host routing, so the GPU idled during them (11.6 to 17 s of a 42 to 61 s prefill). The reads of the whole layer's experts now start before the layer's dense half is encoded and are awaited just before the expert step; the expert cache must hold three layers' slices (it holds about 18,000 slots; a smaller cache keeps the old order), so an earlier expert step's slices are never evicted. `LMQ_NO_SPEC_READ=1` switches back.

Measured (idle M2 Pro, `--context 8192`, greedy, thinking off, output text identical): 5073-token prompt 41.9 s (121 tok/s) -> 30.8 s (165 tok/s), expert-read wall time 12.2 s -> 0.1 s; 7165-token prompt 61 s -> 44.3 s (162 tok/s). Peak footprint unchanged (7929 MB). SSD reads rise by about a quarter (52.7 GB against 42.4 GB for the 7165-token prompt) because every expert of the layer is read, used or not.

## 2026-12-12: profile of the 4-bit checkpoint (OpenUncensored IQ4_XS)

One run, M2 Pro 16 GB, macOS 26.6, `LMQ_PROF=1 lmq chat MODEL --max-tokens 300 --temp 0 --no-think "Write a short story about a lighthouse keeper."`, default budget, nothing else heavy running. Single run, so treat the split as approximate.

- Decode: 302 tokens in 27.0 s, 11.1 tok/s (89 ms per token). The default 1-bit file runs about 25 tok/s (39 ms per token).
- Where the time goes (decode): GPU busy 15.3 s (50 ms per token: delta-net layers 5.5 s, attention 2.3 s, expert step 6.3 s, head 1.2 s); host routing plus expert reads from the SSD 12.0 s (40 ms per token); the rest is waiting for the dense half and encoding. The 1-bit file spends about 26 ms of GPU time and about 13 ms on the host.
- Experts: 80% hits over the whole run (prefill included, where the cache starts cold), 35.1 GB read from the SSD, peak footprint 7,885 MB, all 5,412 cache slots used. Prefill of the 231-token prompt: 8 s, of which 5.4 s were expert reads.
- Reading: both halves grew. GPU time per token is about twice the 1-bit file's, and misses cost three times as much on the host side because each 4-bit expert slice is larger and the cache holds fewer experts. Untested ideas, in order: free memory for more cache slots (smaller `--context`, `--kv-bits 8`) and see whether the hit rate and decode speed move; start the next layer's expert reads while the GPU runs the current one; check the IQ4_XS expert kernel's bandwidth against the 133 to 190 GB/s of the K-quants.

### Same day: `--kv-bits 8` and early reads for the next layer on the 4-bit checkpoint (both measured, neither kept)

Same command and machine as the profile above, one run each, run back to back (a first `--kv-bits 8` run overlapped with a compile and was discarded).

| Run | tok/s | Expert hits | SSD read | Peak footprint |
|---|---|---|---|---|
| default (16-bit KV), earlier run | 11.1 | 80.0% | 35.1 GB | 7,885 MB |
| `--kv-bits 8` | 10.1 | 84.9% | 24.8 GB | 7,883 MB |
| `--kv-bits 8` + early reads for the next layer | 9.2 | 86.9% | 42.1 GB | 7,884 MB |

- `--kv-bits 8`: no gain. The footprint at load (6,193 MB) and the number of cache slots (5,412) did not change, so the cache is not sized by the KV format at this context. The hit rate differences between runs come from how much of the prompt was reused from a snapshot, so they are not comparable. At a 20-token prompt the KV cache is tiny anyway; a long-context run may differ.
- Early reads: before layer N+1 is routed, its router was applied to the input of layer N's MoE block on the CPU and the missing slices of the 8 best experts were read while the GPU ran layer N. The guess was right for 69% of the experts (64,496 of 93,912), the hit rate rose by two points, but the wrong 31% added 17 GB of SSD reads, and the GPU phases got slower (delta-net layers 6.0 to 8.3 s, expert step 5.5 to 7.1 s), probably because the reads compete for memory bandwidth. Net result: slower. The change was removed. An untried variant reads only the few most confident guesses; it would waste less, but the gain is bounded by the two points of hit rate seen here.
- Output text differed after about 360 characters between the runs with and without early reads (greedy). The only change that could cause it is the order in which resident and missing experts are summed, so it is rounding, not a different model.
- Where the time goes did not change: about half of decode is GPU work (delta-net layers, expert step), the other half host routing and SSD reads. The remaining untested levers are the IQ4_XS expert kernel's bandwidth and the delta-net layers.

### Same day: fewer routed experts per token (`--experts N`)

Idea from flash-moe, which runs a 35B-A3B 4-bit model with 6 experts on a 16 GB M4 Mac mini (11.5 tok/s reported). Accuracy with `build/lmq-expertkl MODEL docs/ARCHITECTURE.md K 256` (the same 256 tokens teacher forced with 8 experts and with K, Metal engine, OpenUncensored IQ4_XS):

| Experts | Top-1 agreement with 8 | Mean KL | Worst KL | Perplexity | tok/s (teacher forced) |
|---|---|---|---|---|---|
| 8 (checkpoint) | | | | 9.66 | 10.5 to 11.5 |
| 6 | 87.5% | 0.094 | 0.99 | 10.64 | 12.7 |
| 4 | 74.6% | 0.399 | 2.92 | 12.62 | 14.7 |

For scale: 8-bit KV against 16-bit KV is a mean KL of about 0.005 against llama.cpp, so 6 experts is a clearly visible change, not rounding. In the 300-token story (`lmq chat --experts 6`) decode went from 11.3 to 12.1 tok/s; that run read its prompt cold (snapshots made with 8 experts are not reused), so its cache hit rate was lower (79% against 85%) and the gain is understated. Kept as an option, not the default.

Needle test with fewer experts (same day, OpenUncensored IQ4_XS, `--context 40960 --no-think --temp 0`, under `scripts/guarded_run.sh`): 35,312 tokens of the engine's own source with two hidden notes at 10% and 60% of the text, then a question asking for both. Every run answered both correctly.

| Experts | Prefill | Decode after 35K tokens | Answer |
|---|---|---|---|
| 8 | 273.7 s (129 tok/s) | 7.74 tok/s | both notes |
| 6 | 267.7 s (132 tok/s) | 7.75 tok/s | both notes |
| 4 | 264.2 s (134 tok/s) | 8.50 tok/s | both notes |

Prefill barely changes because each 1,024-token block reads nearly every expert of a layer anyway (about 610 GB of SSD reads per run, hit rate 42 to 46%). At this length decode is dominated by attention over the long context, so fewer experts save little there. Retrieval survived 4 experts; the accuracy loss shows up in the token-level numbers above, not in this test.

### Same day: cache-aware routing (`--cache-route`) and a scan-resistant cache for prompt reading

Cache-aware routing: after the normal top-8 choice, a chosen expert whose slices are not in the cache and whose routing weight is below SKIP is swapped for the best-ranked resident expert whose router logit is within MARGIN of it, or dropped if there is none; at most 2 changes per layer, weights recomputed as the softmax over the final set. Decode only. The idea: most of the SSD wait per token is for a few experts with small weights, and a near-tie resident expert is almost as good. Accuracy (`build/lmq-expertkl MODEL docs/ARCHITECTURE.md car:SKIP,MARGIN 256`, OpenUncensored IQ4_XS, against normal routing):

| SKIP, MARGIN | Top-1 agreement | Mean KL | Perplexity (normal 9.66) | tok/s teacher forced (normal 10.3 to 10.5) | swapped / dropped of 10,240 layer-steps |
|---|---|---|---|---|---|
| 0.05, 0.5 | 93.8% | 0.017 | 9.70 | 9.9 | 129 / 31 |
| 0.10, 1.0 | 87.1% | 0.041 | 10.02 | 13.5 | 5,680 / 73 |
| 0.15, 1.5 (`on`) | 85.5% | 0.099 | 10.26 | 15.7 | 11,398 / 82 |
| for comparison: `--experts 6` | 87.5% | 0.094 | 10.64 | 12.7 | |

In `lmq chat` (300-token story, `--no-snap`, alternating runs on a machine with 3 GB of swap in use): normal 7.6 and 9.4 tok/s, `--cache-route on` 18.5 and 18.7 tok/s; expert hits 80% to 90%, SSD reads 33.8 to 16.7 GB. The text stays coherent. Swaps far outnumber drops: when a low-weight expert is missing there is nearly always a resident one close by.

Scan-resistant cache for prompts: the expert cache now has a hot and a cold list. While a prompt of 256 tokens or more is read, new slices go to the cold list, which holds at most a quarter of the slots (at least one layer's worth, 3 x 256 + 48) and recycles its own oldest; hits are not promoted. Afterwards, misses take cold slots first. `tests/unit/ecache.c` checks that a long scan leaves an earlier hot set resident. After a 9,970-token prompt (`--context 16384`), 200 generated tokens: 5.42 tok/s before, 6.67 tok/s with the cold list (identical output, it only changes which slices stay cached), 10.89 tok/s with `--cache-route on` as well. On by default; `LMQ_SCAN_PREFILL=0` turns it off.

### Same day: larger prompt blocks and 8-bit KV at 35K tokens

The needle prompt above (35,312 tokens, OpenUncensored IQ4_XS, `--context 40960 --no-think --temp 0`, 36 tokens generated), on an otherwise idle machine with 2.2 GB of swap in use. The block size is a build-time constant: `make build/lmq DEFS=-DLMQ_PREFILL_BLOCK=2048`.

| Build | Prefill | SSD read | Expert slots | Decode after | Peak footprint |
|---|---|---|---|---|---|
| 1,024-token blocks (default) | 266 s (132.6 tok/s) | 604 GB | 7,399 | 8.31 tok/s | 7,961 MB |
| 2,048-token blocks | 218 s (162.3 tok/s) | 314 GB | 6,654 | 7.70 tok/s | 7,992 MB |
| 4,096-token blocks | 201 s (176.2 tok/s) | 161 GB | 5,163 | 7.32 tok/s | 8,091 MB |
| 1,024 blocks, `--kv-bits 8` | 282 s (125.4 tok/s) | 604 GB | 7,399 | 8.33 tok/s | 7,961 MB |

All four answered both notes. Each block reads nearly every expert of each layer once, so doubling the block halves the SSD reads, but the block scratch buffers are allocated for the whole session and come out of the expert cache: 4,096-token blocks cost 2,236 slots (30%), which makes decode 12% slower and would hurt short chats that never use the larger blocks. Prefill is only 33% faster for 3.8 times fewer reads, so GPU compute now dominates prompt reading. The default stays at 1,024; a build for long-document work can raise it. 8-bit KV gives nothing at 35K either: the cache already fits, and the extra conversion makes prefill a little slower.

### 2026-12-13: cost of a speculative verify batch

Speculative decoding (Betelgeuse's DFlash2 draft, llama.cpp's n-gram drafts, MTP) only pays if checking K drafted tokens in one pass costs much less than K decode steps. `build/lmq-verifycost MODEL TEXT 16384 6` alternates one decode step with a K-token batch through the batched prompt path on real text (OpenUncensored IQ4_XS, M2 Pro 16 GB, 7,659 cache slots, positions 288 to 504, 6 rounds, idle machine with 2 GB of swap in use). The batch path computes no logits; the head adds about 4 ms per position.

| K | Decode step | SSD per step | K-token batch | SSD per batch | Batch / decode | Batch per token |
|---|---|---|---|---|---|---|
| 1 | 90 ms | 85 MB | 224 ms | 67 MB | 2.5 | 224 ms |
| 2 | 75 ms | 53 MB | 293 ms | 146 MB | 3.9 | 147 ms |
| 4 | 83 ms | 78 MB | 437 ms | 301 MB | 5.3 | 109 ms |
| 8 | 83 ms | 67 MB | 713 ms | 678 MB | 8.6 | 89 ms |
| 16 | 89 ms | 81 MB | 1,106 ms | 1,284 MB | 12.4 | 69 ms |

Two findings. SSD reads grow linearly with K, about 80 MB per token in a batch as in decode: consecutive tokens share few of their 8-of-256 experts per layer, so a batch saves no reads, and at 3 GB/s an 8-token batch spends at least 225 ms reading (2.7 decode steps) before any compute. And the batched path is slow for small K (224 ms for one token against 90 ms decode; most of it in the dense half, which is built for 1,024-token blocks). A draft would need about 9 of 8 tokens accepted to break even today, and even with a perfect small-batch kernel the reads alone need about 3 accepted tokens per 8-token check. Speculation stays off the plan unless the verify step only uses resident experts (as `--cache-route` does), which would no longer reproduce the target model exactly.

### 2026-12-13: `--prefill-block 2048` borrows expert-cache slots only while a prompt is read

The 35,312-token needle prompt again (OpenUncensored IQ4_XS, `--context 40960 --no-think --temp 0`, 36 tokens generated, 2.5 to 3.3 GB of swap in use, all runs the same session). Blocks larger than 1,024 tokens now keep their buffers (15 scratch buffers plus the per-block PLE rows) in slots lent from the end of the expert cache for the duration of a prompt longer than 1,024 tokens (`lmq_ecache_lend`, `lmq_ecache_unlend`); outside that, the cache has all its slots.

| Build | Prefill | SSD read | Slots lent | Decode after | Peak footprint |
|---|---|---|---|---|---|
| 1,024 (default) | 271 s (130.4 tok/s) | 604 GB | 0 | 6.38 tok/s | 7,959 MB |
| 2,048 | 221 s (159.9 tok/s) | 314 GB | 1,521 | 6.63 tok/s | 7,973 MB |
| 4,096, limit lifted to half the cache | 204 s (172.9 tok/s) | 160 GB | 3,042 | 7.34 tok/s | 8,057 MB |

Decode after the prompt is no slower than the default (the machine was busier than in the earlier table, hence the lower absolute numbers; the earlier build-time test cost 12% decode at 4,096 because it shrank the cache for the whole session). Both hidden notes were found in every run. The 4,096 run exceeded the 8 GB engine limit by 57 MB at peak even with the PLE rows moved into the lent region (8,091 MB before that change), for 8% more prefill speed than 2,048, so `--prefill-block` accepts 1024 or 2048 only. The remaining footprint above the default grows with the block size and is not yet accounted for.
