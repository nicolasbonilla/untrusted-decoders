#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
row_check.py -- the conditions of the theorem on long codes, checked for strips of the surface code under circuit noise.

For a patch with m rows and T layers of detectors (circuit of tilted.py, which is that of stim):
 1. every mechanism triggers one or two detectors; two of them lie in the same column or in neighbouring ones; the pattern repeats after two columns away from the ends;
 2. a mechanism with one detector lies at one of the two ends, and it flips the answer exactly if this is the left one;
 3. a cell lies between column x and column x + 2, x odd; it shares these two columns with its neighbours, column x + 1 is its own, and the edges inside column x + 2 belong to
    the next cell.  The graph of n0 neighbouring cells is connected;
 4. the growth of D per period for two periodic patterns of events, and the ratio of the two numbers, at several strengths of the noise.  D is on no lattice if a ratio
    is irrational; an analytic function of p that is not constant is rational for countably many p at most.

    python row_check.py OUT.json
"""
import json
import sys

import numpy as np

import tilted


def layout(d, m, T, p):
    c, X = tilted.circuit(d, m, T, p)
    col = {t * len(X) + k: (q[0] // 2, q[1] // 2, t) for t in range(T) for k, q in enumerate(X)}       # column 1 .. d-1, row, layer
    return tilted.strip(d, m, T, p), col


def connected(nodes, edges):
    nodes = list(nodes)
    seen, todo = {nodes[0]}, [nodes[0]]
    near = {v: [] for v in nodes}
    for a, b in edges:
        near[a].append(b)
        near[b].append(a)
    while todo:
        for w in near[todo.pop()]:
            if w not in seen:
                seen.add(w)
                todo.append(w)
    return len(seen) == len(nodes)


def structure(d, m, T, p):
    mech, col = layout(d, m, T, p)
    ok = {"one_or_two": all(len(e[1]) in (1, 2) for e in mech)}
    two = [(col[e[1][0]], col[e[1][1]], e[0], e[2]) for e in mech if len(e[1]) == 2]
    one = [(col[e[1][0]], e[0], e[2]) for e in mech if len(e[1]) == 1]
    ok["neighbours"] = all(abs(a[0] - b[0]) <= 1 for a, b, _, _ in two)
    ok["two_keep_the_answer"] = all(o == 0 for _, _, _, o in two)
    ok["one_at_the_ends"] = all((v[0] == 1 and o == 1) or (v[0] == d - 1 and o == 0) for v, _, o in one) and {v[0] for v, _, _ in one} == {1, d - 1}
    # the pattern: mechanisms by the column of their left detector
    pat = {}
    for a, b, q, _ in two:
        a, b = sorted((a, b))
        pat.setdefault(a[0], set()).add(((0, a[1], a[2]), (b[0] - a[0], b[1], b[2]), round(q, 13)))
    first = next(x for x in range(1, d) if all(pat[y] == pat[y + 2] for y in range(x, d - 3 - x)))
    ok["same_from_column"] = first
    ok["same_up_to_column"] = max(y for y in range(first, d - 1) if y - 2 < first or pat[y] == pat[y - 2])
    # connected: n0 cells of two columns
    for n0 in range(1, 6):
        good = True
        for x in range(1, d - 2 * n0, 2):
            cols = set(range(x, x + 2 * n0 + 1))
            nodes = [v for v in col.values() if v[0] in cols]
            ed = [(a, b) for a, b, _, _ in two if a[0] in cols and b[0] in cols and not a[0] == b[0] == x + 2 * n0]
            good &= connected(nodes, ed)
        if good:
            ok["n0"] = n0
            break
    return ok


def growth(m, T, p, every, d1=41):
    """increase of ln(Z_0/Z_1) per cell when the events are those of one fault in every `every`-th cell on one row (0: no events)"""
    out = []
    for d in (d1, d1 + 8 * max(every, 1)):
        mech, col = layout(d, m, T, p)
        steps, _ = tilted.plan(mech)
        inv = {v: k for k, v in col.items()}
        ev = {}
        if every:
            # the fault joins the detectors (x, r, 0) and (x + 1, r', 0) with x = 3, 3 + 2 * every, ...
            x = 3
            while x + 1 <= d - 3:
                a = [inv[(x, r, 0)] for r in range(m + 1) if (x, r, 0) in inv][0]
                b = [inv[(x + 1, r, 0)] for r in range(m + 1) if (x + 1, r, 0) in inv][0]
                ev[a], ev[b] = 1, 1
                x += 2 * every
        last = {}
        for k, e in enumerate(mech):
            for v in e[1]:
                last[v] = k
        act, order = [], []
        for k, e in enumerate(mech):
            for v in e[1]:
                if v not in act:
                    act.append(v)
            for v in sorted(e[1], key=lambda v: -act.index(v)):
                if last[v] == k:
                    order.append(v)
                    act.remove(v)
        D = tilted.population(steps, 1, np.random.default_rng(1), events=np.array([[ev.get(v, 0) for v in order]]))[2][0]
        out.append(D)
    return (out[1] - out[0]) / (4 * max(every, 1))


def main(path):
    res = {"structure": [], "growth": []}
    for m, T in ((3, 2), (3, 3), (5, 2)):
        s = dict({"m": m, "T": T}, **structure(17, m, T, 0.003))
        res["structure"].append(s)
        print(s)
        for p in (0.0005, 0.001, 0.002, 0.005, 0.01):
            a, b, c = growth(m, T, p, 0), growth(m, T, p, 2), growth(m, T, p, 3)
            res["growth"].append({"m": m, "T": T, "p": p, "none": a, "every2": b, "every3": c, "ratio2": b / a, "ratio3": c / a})
            print("m=%d T=%d p=%g: per cell, no events %.6f, a fault in every second cell %.6f, in every third %.6f; ratios %.6f %.6f" % (m, T, p, a, b, c, b / a, c / a), flush=True)
    json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
