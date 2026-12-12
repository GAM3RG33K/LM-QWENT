# Benchmarks

Consolidated measurements of LM-QWENT. Unless noted: Apple M2 Pro (10-core CPU, 16-core GPU, about 200 GB/s), 16 GB unified memory, macOS 26.6, internal SSD, Qwen4-35B-A3B `UD-IQ1_S` GGUF (Unsloth revision `252c8a4e`), Metal engine, greedy decoding, nothing else heavy running. Every row has a reproduction command; the dated raw logs and the full optimization history are in [PERFORMANCE.md](PERFORMANCE.md).

## Decode

`./build/lmq chat MODEL --max-tokens 300 --temp 0 --expert-cache-mb N "Write a short story about a lighthouse keeper."`

| Expert cache | Expert hits | SSD read | Peak footprint | tok/s |
|---|---|---|---|---|
| 250 MB | 0% | 71.6 GB | 2.6 GB | 16.2-17.2 |
| 500 MB | 53% | 33.4 GB | 2.8 GB | 26.2-26.3 |
| 750 MB | 64% | 25.9 GB | 3.1 GB | 26.7-26.8 |
| 1,000 MB | 72% | 20.1 GB | 3.3 GB | 24.9-27.2 |
| 1,500 MB | 83% | 12.4 GB | 3.9 GB | 27.6 |
| 3,000 MB | 94% | 4.5 GB | 5.4 GB | 26.6 |
| default (8 GB budget) | 95% | 3.9 GB | 7.8 GB | 25.3-26.6 |

Above about 500 MB of cache, decode is limited by GPU work and per-layer synchronisation, not by the SSD (which sustains about 3 GB/s here). The OS page cache as a second level (`--os-cache`) made no measurable difference on an idle machine.

## Prefill and long context

| Prompt (tokens) | Command | Prefill | Decode afterwards | Peak footprint |
|---|---|---|---|---|
| 2,015 | `--context 3072` | 24 s (84 tok/s) | about 25 tok/s | 7.9 GB |
| 8,514 | `--context 16384` | 130 s (65 tok/s) | 14.2 tok/s | 7.9 GB |
| 26,422 | `--context 40000` | 412 s (64 tok/s) | 13.7 tok/s | 7.9 GB |
| 130,601 | `--context 131072`, under `scripts/guarded_run.sh` | 2,620 s (50 tok/s) | 10.0 tok/s | 7.9 GB |

The 130,601-token run was a needle test: one sentence with a code at position 0, about 230 KB of unrelated source code after it, and a question at the end. The model answered with the code. Free memory never fell below 32%, swap stayed flat, no thermal throttling.

Prefill of long prompts is bounded by the delta-net layers (about 70% of GPU time at 130K) and by streaming every expert once per 1,024-token block (about 27 GB of SSD reads per block).

## Accuracy

`build/lmq-longctx MODEL text.txt 2300 --gpu` against llama.cpp b12977 (CPU reference, batch 512) on the same checkpoint; logits compared at positions 64, 1024, 2040, 2047, 2048, 2049, 2052, 2100, 2200 and 2299.

| Configuration | Top-1 agreement | Mean KL | Worst KL |
|---|---|---|---|
| GPU, 16-bit KV, sparse attention on the GPU | 10/10 | 0.0038 | 0.0172 |
| GPU, 8-bit KV | 10/10 | 0.0045 | 0.0181 |
| GPU, earlier version with CPU attention past 2,048 | 10/10 | 0.0080 | |
| CPU engine, integer dots | 10/10 | 0.0026 | 0.0233 |

Kernel-level: GPU against CPU for every layer op 1e-7 to 1e-6 (`make test-mtl-ops`, including sparse top-k attention and 8-bit KV); 40 tokens through both engines top-1 40/40 (`build/lmq-gpuparity`).

## Memory and context limits

| Setting | Result |
|---|---|
| `--context 131072`, 8-bit KV, default budget | opens at 6.2 GB, about 2.4 GB expert cache |
| `--context 262144`, 8-bit KV, default budget | opens at 4.6 GB and generates |
| `--context 262144`, 16-bit KV | needs `--ram-gb 12` |
| `--ram-fraction 0.45` (7.7 GB cap) | peak 7.5 GB |

## Engine history (decode tok/s, same machine)

| Change | tok/s |
|---|---|
| first CPU engine (float dots) | 1.3 |
| NEON float dot | 3.2 |
| integer dot kernels | 5.2 |
| expert-parallel MoE | 8.1 |
| parallel delta-net heads, prefill blocks | 13.3 |
| Metal engine (per-layer command buffers) | 21.8 |
| expert reads overlapped with resident experts | 25.6 |

## Chat

| Check | Result |
|---|---|
| snapshot of the system prompt and 11 tools (500 tokens) | saved in 0.16 s, restored in 0.03 s |
| tool rounds | 17-40 new tokens read per round, history never re-read |
| compression at 90% (`--context 4096`) | the summary kept a codeword from the first message; recalled afterwards |
| image 640x488 | 234 tokens, encoded in 4.6 s; answer "MEN WALK ON MOON", follow-up "July 21, 1969" |
| startup (warm) | model ready in 1.5 to 4.5 s |

## Larger quantization (IQ4_XS, 4-bit)

OpenUncensored `IQ4_XS` (32.2 GB, bartowski revision `e5f9144f`), same machine, Metal engine, thinking on, effort low. Measured 2026-12-12; these are single runs, not a sweep.

| Check | Result |
|---|---|
| load | ready in 8 s; footprint 6.2 GB at load, peak 7.9 GB |
| decode, `lmq chat` | 11.8 tok/s |
| decode through `lmq serve` | 9 to 10 tok/s |
| agent run through pi, opencode, Claude Code, Codex (warm snapshots) | 82 s, 141 s, 177 s, 106 s; the prompt was almost entirely reused from the snapshot (for example pi 11,808 of 11,948 tokens) |
| warm-up of the four tools | about 8 minutes in all |

Decode is slower than the 25 tok/s of `UD-IQ1_S` because the weights are larger. Accuracy against llama.cpp was not measured for this file.

## Comparison with llama.cpp

Only the accuracy harness ran llama.cpp on this machine. Its CPU reference read the 2,300-token prompt in 48 s; LM-QWENT's GPU path took 32 s for the same prompt and positions. That reference was configured for exact comparison, not speed, so this is not a llama.cpp benchmark. A fair comparison (llama.cpp Metal backend, same prompt and context, memory footprint) is still to do.

## Reproduce

Close heavy apps, check swap (`sysctl vm.swapusage`), then run the commands above. Heavy runs: `scripts/guarded_run.sh LOG 110 -- ./build/lmq chat ...`.
