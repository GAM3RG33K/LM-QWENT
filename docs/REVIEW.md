# Engine review (2026-12-09, sub-agent, read-only; line numbers as of commit 959824b)

Estimates are not measurements unless taken from the sweep in PERFORMANCE.md. Items marked "verify" were not run.

## Risks found
1. Hit rates are overstated: `ecache.c:121` counts a hit in `prefetch_begin` and `lmq_ecache_get` counts it again (`ecache.c:70`), so reported 83.5 to 97.2% is roughly 72 to 95%. `bytes_read` is correct.
2. GPU prefill (`model.c:735-745`) records slot indices across batches of 16 experts and encodes afterwards. A cache with fewer than about 768 slots can evict an earlier batch's slots, giving silent wrong output. Needs an assert or clamp.
3. The 25% budget does not fit the code: fixed 1 GB headroom (`model.c:349`) plus a hard-coded 256 MB scratch (`model.c:367`) leave about 1.0 GB cache at 25% on 16 GB; `lmq_mtl_allocated_bytes()` exists but is unused.
4. GPU attention stops at 2048 positions (`model.c:625,776`, `mtl_ops.c:68,202`); beyond it decode falls back to the CPU engine (10 to 13 tok/s). Default context is 2048.
5. Metal supports 10 codecs; the checkpoint check accepts 23. Q6_K, Q3_K, Q2_K, IQ3_S, IQ4_XS fail at the first forward, not at open.
6. A prompt-prefix mismatch frees the session (`main.c:278-280`) and re-prefills in full (about 60 s for 2K tokens).
7. Startup compiles about 9.3K lines of Metal source each launch, zeroes the whole cache slab, and `find()` scans buffers linearly.

## Remove or replace
`probe.m`, `projection.m` and its python test, `iq1_kernel.m`, `replay.c` (turn into a cache-policy simulator), analyzer test binaries, the synchronous prefetch path, the non-batched MoE branches, `lmq_mtl_enc_moe_experts`, the always-true `g_mm_exact` switch (or enable half tiles after a KL check), unused kernels in `llama_mv.metal`.

## Ranked fixes
1. Measured-footprint ledger (smaller guard, real scratch): about +0.7 GB cache at 25%.
2. A/B the OS page cache as L2 for expert misses (drop `F_NOCACHE`); flash-moe measured +38%; needs an owner ruling on whether it counts against the RAM rule.
3. Packed expert slots plus scan-resistant eviction and a pinned hot set: about +1.5 to 3.5 tok/s at 1 to 2 GB.
4. Attention beyond 2048 positions per layer on the CPU while the rest stays on the GPU; raise default context to 8K.
5. Prefill: bigger chunks, overlap reads with compute, bypass the LRU: 2K prompt from about 60 s to 10 to 16 s.
6. Prefix and state snapshots (GDN state, PLE and n-gram history, positions): tool-turn first-token latency from about 60 s to under 1 s.
7. Dispatch fusion and concurrency (gate+up+SwiGLU, shared expert alongside routed): about +2 to 3 tok/s; first get the per-tag GPU time breakdown.
8. Open-time codec check and missing Metal codec entries.

## Research leads
Do: frequency-aware cache, prefix and state cache, page-cache L2, residency sets (one-hour test), prefill overlap. Conditional: MTP (re-measure on Metal), next-layer prefetch (measure predictor precision first), expert repack as an optional tool. Skip: Fiddler, mixed precision for misses, imatrix requantization, KV quantization below 16K, ANE, MLX, SME, M5 tensor paths, MTLIOCommandQueue, indirect command buffers.

## Budget split (decimal GB)
| | 16 GB, 25% (4.29) | 16 GB, 50% (8.59) | 32 GB, 25% (8.59) | 32 GB, 50% (17.2) |
|---|---|---|---|---|
| Hot weights (IQ1_S) | 1.9 | 1.9 | 1.9 | 1.9 |
| KV and state | 0.26 (4K) | 0.85 (16K) | 0.85 (16K) | 1.6 (32K) |
| Scratch | 0.15 | 0.9 | 0.9 | 1.5 |
| Misc | 0.1 | 0.1 | 0.1 | 0.15 |
| Prefix snapshots | 0.15 | 1.0 | 1.0 | 2.5 |
| Guard | 0.2 | 0.3 | 0.3 | 0.4 |
| Expert cache | 1.5 | 3.5 | 3.5 | 9.1 |
