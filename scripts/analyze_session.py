#!/usr/bin/env python3
"""Answer cache-sizing and timing questions from a recorded lmq-session directory,
without loading the model.

Usage: analyze_session.py SESSION_DIR [SESSION_DIR ...]

Reads routes_ours.csv (chosen experts per layer and position), expert_slices.csv
(bytes per expert slice from the checkpoint), ours_tokens.csv and ours_layer_times.csv.
Reports: expert reuse, a simulated LRU expert-cache hit rate and SSD bytes per token for
several cache sizes (all experts of all given sessions replayed in order), and per-layer
timing by layer kind. Pure Python 3, no third-party packages."""
import csv, sys, collections, statistics

def load_routes(d):
    seq = []
    with open(d + "/routes_ours.csv") as f:
        for r in csv.DictReader(f):
            seq.append((int(r["pos"]), int(r["layer"]), [int(r["e%d" % i]) for i in range(8)]))
    seq.sort()
    return seq

def load_sizes(d):
    sz = collections.defaultdict(int)
    with open(d + "/expert_slices.csv") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) < 40:                                # the MTP layer (40) is not run
                sz[int(r["layer"])] += int(r["bytes_per_expert"])  # gate + up + down together
    return sz

def simulate(sessions, cache_bytes, sizes):
    cache = collections.OrderedDict(); used = 0; hits = misses = read = 0; tokens = 0
    for seq in sessions:
        cache.clear(); used = 0   # a fresh session starts with a cold cache; set carry=True below to keep it
        last = None
        for pos, layer, experts in seq:
            if pos != last: tokens += 1; last = pos
            for e in experts:
                key = (layer, e)
                if key in cache:
                    cache.move_to_end(key); hits += 1
                else:
                    misses += 1; b = sizes[layer]; read += b
                    while used + b > cache_bytes and cache:
                        k, _ = cache.popitem(last=False); used -= sizes[k[0]]
                    if used + b <= cache_bytes: cache[key] = 1; used += b
    return hits, misses, read, tokens

def main():
    dirs = sys.argv[1:]
    if not dirs: print(__doc__); return 2
    sizes = load_sizes(dirs[0]); sessions = [load_routes(d) for d in dirs]
    total_expert = sum(sizes.values()) * 256
    print("experts: %.2f GB across %d layers; one token reads %.1f MB if nothing is cached" % (total_expert / 1e9, len(sizes), sum(sizes.values()) * 8 / 1e6))
    pairs = collections.Counter(); per_layer = collections.defaultdict(set)
    for seq in sessions:
        for pos, layer, ex in seq:
            for e in ex: pairs[(layer, e)] += 1; per_layer[layer].add(e)
    print("distinct (layer, expert) pairs touched: %d of %d (%.1f%%); mean distinct experts per layer %.0f of 256" % (len(pairs), 40 * 256, 100.0 * len(pairs) / (40 * 256), statistics.mean(len(v) for v in per_layer.values())))
    uses = sorted(pairs.values(), reverse=True); tot = sum(uses)
    for frac in (0.1, 0.25, 0.5):
        k = int(len(uses) * frac); print("  the busiest %d%% of touched experts account for %.0f%% of uses" % (int(frac * 100), 100.0 * sum(uses[:k]) / tot))
    print("\nsimulated LRU expert cache, cold start per session (a longer run warms up further):")
    print("  cache GB   hit rate   MB read per token")
    for gb in (0.25, 0.5, 1, 2, 3, 4, 5, 6, 7.4):
        h, m, r, t = simulate(sessions, gb * 1e9, sizes)
        print("  %7.2f   %7.1f%%   %10.1f" % (gb, 100.0 * h / max(1, h + m), r / max(1, t) / 1e6))
    for d in dirs:
        try:
            times = collections.defaultdict(list)
            with open(d + "/ours_layer_times.csv") as f:
                for r in csv.DictReader(f):
                    if int(r["pos"]) > 0: times[int(r["layer"])].append(float(r["ms"]))
            gdn = [statistics.mean(v) for l, v in times.items() if l % 4 != 3 and l < 40]; attn = [statistics.mean(v) for l, v in times.items() if l % 4 == 3 and l < 40]
            head = statistics.mean(times[40]) if 40 in times else 0
            print("\n%s: mean ms per layer after the first token: gdn layers %.1f, attention layers %.1f, output head %.1f; whole token about %.0f ms" % (d.rsplit("/", 1)[-1], statistics.mean(gdn), statistics.mean(attn), head, sum(statistics.mean(v) for l, v in times.items())))
        except FileNotFoundError:
            pass
    return 0

sys.exit(main())
