#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trace_touch.py -- how many other faults can disturb a trace?  Read off the circuit, no decoding.  For the constant m of the law in noise_law.py.

A fault on a shortest line between the sides (trace_circuit.py) leaves a trace: events of the other kind.  Rates are sums of probabilities divided by p, averages over the places of all shortest lines, each
place counted as often as lines go through it and each trace with the probability of its fault.

  touch        faults that trigger at least one event of the trace, the fault itself included
  pure         those of them without events of the kind of the bit
  explained    pure ones that turn the trace into what a single other fault explains
  accidental   pure faults that leave, at a place of a line where nothing happened, one of the traces that a fault at this place can leave
  together     2 touch + (t - 1) accidental, t = (d + 1)/2: what can disturb two traces, or put another one at one of the t - 1 other places

    python -X utf8 -B trace_touch.py OUT.json
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "runs"), HERE]
import ladder as LA                                                                    # noqa: E402

P, PLAN = 1e-6, (("ours", "X", (3, 5, 7, 9, 11, 13, 15, 17, 21)), ("stim", "Z", (3, 5, 7, 9, 11, 13, 15, 17, 21)))


def rates(code, basis, d, T=None):
    pt = {"code": code, "d": d, "T": T or (d if code == "ours" else d + 1), "basis": basis, "p": P}
    if code == "ours":
        pt["unit"] = 0.5
    m = LA.Model(pt)
    g = m.graph
    mine, H = set(int(x) for x in g.detectors), []                                      # faults: rate, edge of the graph of the bit or -1, trace, has events of the kind of the bit
    for (q, pieces), e in zip(g.mechanisms, np.asarray(g.of_mechanism).tolist()):
        s = set()
        for a, _f in pieces:
            s ^= set(a)
        H.append((q / P, e, frozenset(s - mine), bool(s & mine)))
    n, near, ends = m.n, [[] for _ in range(m.n + 2)], list(zip(np.asarray(m.u).tolist(), np.asarray(m.v).tolist()))
    for a, b in ends:
        near[a].append(b)
        near[b].append(a)

    def lines(s):
        """steps from the side s, and the number of shortest lines from there"""
        D, N, L = {s: 0}, {s: 1.0}, [s]
        while L:
            new = []
            for a in L:
                for b in near[a]:
                    if b not in D:
                        D[b], N[b] = D[a] + 1, 0.0
                        new.append(b)
                    if D[b] == D[a] + 1:
                        N[b] += N[a]
            L = new
        return D, N
    (D0, N0), (D1, N1) = lines(n + 1), lines(n)
    use = [sum(N0[x] * N1[y] for x, y in ((a, b), (b, a)) if x in D0 and y in D1 and D0[x] + 1 + D1[y] == d) for a, b in ends]
    at, alone, whole, own = collections.defaultdict(list), collections.defaultdict(float), set(), collections.defaultdict(set)
    for i, (q, e, tr, bit) in enumerate(H):
        whole.add(tr)
        for x in tr:
            at[x].append(i)
        if not bit:
            alone[tr] += q
        elif e >= 0 and tr:
            own[e].add(tr)
    W, S = 0.0, collections.Counter()
    for q, e, tr, _bit in H:
        if e < 0 or not tr or not use[e]:
            continue
        w, hit = q * use[e], {i for x in tr for i in at[x]}
        W += w
        S["touch"] += w * sum(H[i][0] for i in hit)
        S["pure"] += w * sum(H[i][0] for i in hit if not H[i][3])
        S["explained"] += w * sum(H[i][0] for i in hit if not H[i][3] and H[i][2] != tr and (tr ^ H[i][2]) in whole)
    out = {k: v / W for k, v in S.items()}
    out["accidental"] = sum(use[e] * sum(alone.get(x, 0.0) for x in T) for e, T in own.items()) / sum(use)
    out["together"] = 2 * out["touch"] + ((d + 1) // 2 - 1) * out["accidental"]
    return out


if __name__ == "__main__":
    res = []
    for code, basis, sizes in PLAN:
        for d in sizes:
            res.append(dict({"code": code, "basis": basis, "d": d}, **rates(code, basis, d)))
            print(res[-1]["code"], basis, d, {k: round(v, 2) for k, v in res[-1].items() if isinstance(v, float)}, flush=True)
            json.dump(res, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
