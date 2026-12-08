"""Replay Qwen4 routed gate/up/down expert reads directly from pinned GGUF."""
import argparse
from collections import OrderedDict
from contextlib import ExitStack
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import re
import time

from gguf import GGUFReader

EXPERTS = 256
# GGUF block 40 is the MTP head. The non-speculative reference graph routes 0–39.
LAYERS = 40
TOP_K = 8


def read_routes(path):
    rows = [tuple(map(int, line.split())) for line in path.read_text().splitlines()]
    if any(not row for row in rows):
        raise ValueError("empty route row")
    groups = [(layer, list(group)) for layer, group in itertools.groupby(rows, key=lambda row: row[0])]
    if not groups or len(groups) % LAYERS:
        raise ValueError("incomplete layer sequence")
    tokens = 0
    for start in range(0, len(groups), LAYERS):
        batch = groups[start:start + LAYERS]
        width = len(batch[0][1])
        for expected, (actual, layer_rows) in enumerate(batch):
            # The final graph layer may retain only the rows that produce output.
            expected_width = len(layer_rows) <= width if expected == LAYERS - 1 else len(layer_rows) == width
            if expected != actual or not expected_width:
                raise ValueError("inconsistent layer or token row count")
            for row in layer_rows:
                ids = row[1:]
                if not ids and expected == LAYERS - 1 and len(layer_rows) == 1:
                    continue
                if len(ids) != TOP_K or len(set(ids)) != TOP_K or min(ids) < 0 or max(ids) >= EXPERTS:
                    raise ValueError("invalid expert IDs")
        tokens += width
    return rows, tokens


def map_weights(directory, stack):
    weights = {}
    shards = sorted(directory.glob("Qwen4-35B-A3B-UD-IQ1_S-*-of-00002.gguf"))
    if len(shards) != 2:
        raise ValueError("expected both pinned shard names")
    for shard in shards:
        reader = GGUFReader(shard)
        file = stack.enter_context(shard.open("rb", buffering=0))
        fcntl.fcntl(file, fcntl.F_NOCACHE, 1)
        file_size = os.fstat(file.fileno()).st_size
        for tensor in reader.tensors:
            match = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", tensor.name)
            if not match or int(match[1]) >= LAYERS:
                continue
            layer, part = int(match[1]), match[2]
            shape = (512, 2048, EXPERTS) if part == "down" else (2048, 512, EXPERTS)
            length, offset = tensor.n_bytes, tensor.data_offset
            if (tuple(tensor.shape) != shape or not length or length % EXPERTS
                    or offset < reader.data_offset or offset + length > file_size
                    or (layer, part) in weights):
                raise ValueError(f"invalid tensor layout: {tensor.name}")
            weights[layer, part] = file.fileno(), offset, length // EXPERTS
    if len(weights) != LAYERS * 3:
        raise ValueError("missing required routed weight tensors")
    return [tuple(weights[layer, part] for part in ("gate", "up", "down")) for layer in range(LAYERS)]


def replay(rows, weights, cache, used, budget):
    started = time.perf_counter()
    hits = read_bytes = 0
    miss_times = []
    for layer, *ids in rows:
        parts = weights[layer]
        size = sum(length for _, _, length in parts)
        for expert in ids:
            key = layer, expert
            if key in cache:
                hits += 1
                cache.move_to_end(key)
                continue
            while used + size > budget:
                _, discarded = cache.popitem(last=False)
                used -= len(discarded)
                del discarded
            data = bytearray(size)
            view = memoryview(data)
            cursor = 0
            before = time.perf_counter()
            for fd, offset, length in parts:
                done = 0
                while done < length:
                    n = os.preadv(fd, [view[cursor + done:cursor + length]], offset + length * expert + done)
                    if not n:
                        raise ValueError("truncated expert data")
                    done += n
                cursor += length
            miss_times.append(time.perf_counter() - before)
            view.release()
            cache[key] = data
            used += size
            read_bytes += size
            del data
    elapsed = time.perf_counter() - started
    miss_times.sort()
    return used, {
        "hits": hits, "misses": len(miss_times), "read_bytes": read_bytes, "elapsed_seconds": elapsed,
        "p95_miss_ms": 1000 * miss_times[math.ceil(0.95 * len(miss_times)) - 1] if miss_times else 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("routes", type=Path, nargs="+")
    parser.add_argument("--cache-mib", type=int, nargs="+", default=[64, 256])
    args = parser.parse_args()
    if any(not 2 <= size <= 512 for size in args.cache_mib):
        parser.error("cache sizes must be between 2 and 512 MiB")
    with ExitStack() as stack:
        weights = map_weights(args.shards, stack)
        largest_expert = max(sum(length for _, _, length in parts) for parts in weights)
        if min(args.cache_mib) * 1024**2 < largest_expert:
            parser.error(f"cache must fit the largest expert ({largest_expert} bytes)")
        for path in args.routes:
            rows, tokens = read_routes(path)
            for mib in args.cache_mib:
                cache = OrderedDict()
                used = 0
                for phase in ("cold", "warm"):
                    used, result = replay(rows, weights, cache, used, mib * 1024**2)
                    print(json.dumps(dict(workload=path.stem, phase=phase, cache_mib=mib, tokens=tokens,
                                          bytes_per_token=result["read_bytes"] / tokens, **result)), flush=True)


if __name__ == "__main__":
    main()
