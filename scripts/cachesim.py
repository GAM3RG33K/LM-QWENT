#!/usr/bin/env python3
"""Replays expert route traces (LMQ_ROUTE_TRACE) against cache policies. Capacity is in experts (3 slices each).
usage: cachesim.py trace.bin [trace2.bin ...] [--caps 400,800,1130,1700,2500,3500]
Policies: lru, lfu, slru (protected 70%), pin+lru (hot set from the other trace pinned, rest LRU), belady (optimal bound)."""
import sys, struct, collections, heapq

def load(p):
    d = open(p, 'rb').read(); i = 0; toks = []; cur = []
    while i < len(d):
        l, n = d[i], d[i + 1]; ids = struct.unpack_from('<%dH' % n, d, i + 2); i += 2 + 2 * n
        if l == 0 and cur: toks.append(cur); cur = []
        cur.append((l, ids))
    if cur: toks.append(cur)
    return [(l << 8 | e) for t in toks for (l, ids) in t for e in ids]

def lru(seq, cap):
    c = collections.OrderedDict(); h = 0
    for k in seq:
        if k in c: h += 1; c.move_to_end(k)
        else:
            if len(c) >= cap: c.popitem(last=False)
            c[k] = 1
    return h

def lfu(seq, cap):
    cnt = collections.Counter(); c = set(); h = 0
    for k in seq:
        cnt[k] += 1
        if k in c: h += 1; continue
        if len(c) >= cap:
            v = min(c, key=lambda x: cnt[x])
            if cnt[v] > cnt[k]: continue      # do not admit a colder key
            c.discard(v)
        c.add(k)
    return h

def slru(seq, cap):
    prot_cap = int(cap * 0.7); prob = collections.OrderedDict(); prot = collections.OrderedDict(); h = 0
    for k in seq:
        if k in prot: h += 1; prot.move_to_end(k)
        elif k in prob:
            h += 1; del prob[k]; prot[k] = 1
            if len(prot) > prot_cap: o, _ = prot.popitem(last=False); prob[o] = 1
        else:
            prob[k] = 1
        while len(prob) + len(prot) > cap: prob.popitem(last=False) if prob else prot.popitem(last=False)
    return h

def pin_lru(seq, cap, hot):
    pin = set(hot[: cap // 2]); c = collections.OrderedDict(); h = 0; rest = cap - len(pin)
    for k in seq:
        if k in pin: h += 1; continue
        if k in c: h += 1; c.move_to_end(k)
        else:
            if len(c) >= max(rest, 1): c.popitem(last=False)
            c[k] = 1
    return h

def belady(seq, cap):
    nxt = {}; nexts = [0] * len(seq)
    for i in range(len(seq) - 1, -1, -1): nexts[i] = nxt.get(seq[i], 1 << 60); nxt[seq[i]] = i
    c = {}; heap = []; h = 0
    for i, k in enumerate(seq):
        if k in c: h += 1
        elif len(c) >= cap:
            while True:
                n, v = heapq.heappop(heap)
                if v in c and c[v] == -n: del c[v]; break
        c[k] = nexts[i]; heapq.heappush(heap, (-nexts[i], k))
    return h

args = sys.argv[1:]; caps = [400, 800, 1130, 1700, 2500, 3500]
if '--caps' in args: j = args.index('--caps'); caps = [int(x) for x in args[j + 1].split(',')]; del args[j:j + 2]
traces = [load(p) for p in args]
for ti, seq in enumerate(traces):
    others = [t for j, t in enumerate(traces) if j != ti]
    hot = [k for k, _ in collections.Counter(sum(others, [])).most_common()] if others else [k for k, _ in collections.Counter(seq).most_common()]
    print('trace %s: %d requests, %d distinct experts' % (args[ti].split('/')[-1], len(seq), len(set(seq))))
    print('%8s %8s %8s %8s %8s %8s' % ('experts', 'lru', 'lfu', 'slru', 'pin+lru', 'belady'))
    for cap in caps:
        r = [f(seq, cap) / len(seq) * 100 for f in (lru, lfu, slru)] + [pin_lru(seq, cap, hot) / len(seq) * 100, belady(seq, cap) / len(seq) * 100]
        print('%8d ' % cap + ' '.join('%7.1f%%' % x for x in r))
