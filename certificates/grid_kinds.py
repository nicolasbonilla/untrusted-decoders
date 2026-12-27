#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grid_kinds.py -- the surroundings of the detectors of both kinds in computations with patches on a grid (patch_grid.py).

    python grid_kinds.py OUT.json TASK [TASK ...]          TASK: corner:5, long:7, random:5:3:2:20:1:9 (see plans())

Checked for every circuit that is read, for each kind of detectors:
(1) no error triggers more than two of them; the detectors are those of missing();
(2) two detectors whose displacement is one of the 12 of the memory are joined by an edge if and only if the edge crosses no closed gap (is_open), and there are no other edges;
(3) a detector with a missing place at such a displacement, across no closed gap, has an edge to a side, and no other detector has one.
The result: for each kind and each place against the gap (offset -1, 0, 1, 2 of the row or column, or far) the list of the surroundings: 12 probabilities and that of the edge to a side, in units of p/15.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import patch_grid as PG  # noqa: E402

VEC = {0: [(-1, -1, 0), (-1, 1, 0), (0, 0, -1)], 1: []}


def graph(d, rounds, plan, kinds=(0, 1)):
    """for each kind: places and {(place, place or "side"): k}"""
    p = 1.5e-6
    c = PG.circuit(d, rounds, *plan, p)
    at = {i: tuple(int(round(a)) for a in x) for i, x in c.get_detector_coordinates().items()}
    X = {i: ((x[0] // 2, x[1] // 2, x[2]), x[3]) for i, x in at.items()}
    G = {k: {} for k in kinds}
    for e in c.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened():
        if e.type != "error":
            continue
        q = e.args_copy()[0]
        D = [X[t.val] for t in e.targets_copy() if t.is_relative_detector_id()]
        for k in kinds:
            z = sorted(a for a, b in D if b == k)
            assert len(z) <= 2, "an error triggers more than two detectors of the kind: stop"
            if z:
                key = tuple(z) if len(z) == 2 else (z[0], "side")
                G[k][key] = G[k].get(key, 0.0) + q
    out = {}
    for k in kinds:
        K = {}
        for e, q in G[k].items():
            m = int(round(q * 15 / p))
            assert abs(q * 15 / p - m) < 0.02, "not a multiple of p/15: stop"
            K[e] = m
        out[k] = ({a for a, b in X.values() if b == k}, K)
    return out


def displacements(folder):
    """the 12 steps of the memory for both kinds, in the coordinates (column, row, layer)"""
    out = {}
    for k, name in ((0, "Z"), (1, "X")):
        U = [tuple(u) for u in json.load(open(os.path.join(folder, "kinds_stim_%s.json" % name), encoding="utf-8"))["displacements"]]
        out[k] = [(u[1], u[0], u[2]) for u in U]
    return out


def read(d, rounds, plan, V):
    out = {}
    for kind, (places, K) in graph(d, rounds, plan).items():
        there, lost = PG.missing(d, rounds, *plan, kind)
        assert places == there, "the detectors are not where they were thought: stop"
        near, side = {a: {} for a in places}, {a: 0 for a in places}
        for (a, b), k in K.items():
            if b == "side":
                side[a] = k
            else:
                near[a][tuple(y - x for x, y in zip(a, b))] = k
                near[b][tuple(x - y for x, y in zip(a, b))] = k
        for a in places:
            assert set(near[a]) <= set(V[kind]), "a displacement that the memory does not have: stop"
            open_side = False
            for u in V[kind]:
                b = tuple(x + y for x, y in zip(a, u))
                o = PG.is_open(d, plan[0], plan[1], kind, a, b)
                assert (b in places and o) == (u in near[a]), "an edge is missing, or one crosses a closed gap: stop"
                open_side |= b in lost and o
            assert open_side == (side[a] > 0), "an edge to a side without a missing place, or the other way round: stop"
        out[kind] = (near, side)
    return out


def place(d, kind, a):
    """offset of the row (kind 0) or column (kind 1) against the nearest gap: 0 and 1 lie next to it"""
    x = (a[1] if kind == 0 else a[0]) % (d + 1)
    return x - d if x >= d - 1 else x + 1 if x <= 1 else None


def plans(task):
    """the circuits of a task: corner:D (every history of a corner, every start and end in every basis), long:D (the histories alone), random:D:NX:NY:ROUNDS:FIRST:LAST"""
    import grid_corner as CO
    z = task.split(":")
    d = int(z[1])
    P = [(a, b) for a in (0, 1) for b in (0, 1)]
    if z[0] in ("corner", "long"):
        for i, w in enumerate(CO.long_walks(104)):
            yield d, len(w), CO.seams(w) + ({q: (i + j) % 2 for j, q in enumerate(P)}, {q: (i // 2 + j) % 2 for j, q in enumerate(P)})
    if z[0] == "corner":
        for w in CO.ends_of_plans():
            for m in range(16):
                basis = {q: m >> j & 1 for j, q in enumerate(P)}
                yield d, len(w), CO.seams(w) + (basis, basis)
    if z[0] == "random":
        nx, ny, rounds, first, last = map(int, z[2:])
        for seed in range(first, last + 1):
            yield d, rounds, PG.plan(nx, ny, rounds, seed)


def covered(tasks):
    """the numbers of histories of a corner, if the circuits of the tasks contain all of them"""
    import grid_corner as CO
    walks, short = CO.long_walks(104), CO.ends_of_plans()
    if any(z.startswith("corner") for z in tasks):
        seen = {tuple(w[i:i + 4]) for w in walks + short for i in range(len(w) - 3)}
        assert CO.inner() <= seen and set(CO.starts()) <= {tuple(w[1:3]) for w in short} and set(CO.starts()) <= {tuple(w[-2:-4:-1]) for w in short}, "a history is missing: stop"
        return {"inner histories": len(CO.inner()), "starts": len(CO.starts()), "bases": 16}
    return {}


def main(a):
    t, V = time.time(), displacements(os.environ.get("CERT", HERE))
    seen, n, D = {0: set(), 1: set()}, 0, 0
    for task in a[2:]:
        for d, rounds, plan in plans(task):
            PG.rules(rounds, *plan)
            n += 1
            for kind, (near, side) in read(d, rounds, plan, V).items():
                D += len(near)
                seen[kind].update((place(d, kind, z),) + tuple(near[z].get(v, 0) for v in V[kind]) + (side[z],) for z in near)
            if n % 20 == 0:
                print("%s: %d circuits, %d detectors, kinds %d and %d, %.0f s" % (task, n, D, len(seen[0]), len(seen[1]), time.time() - t), flush=True)
    out = {"displacements": V, "tasks": a[2:], "circuits": n, "detectors": D, **covered(a[2:]), "kinds": {k: sorted(seen[k], key=str) for k in seen}}
    json.dump(out, open(a[1], "w", encoding="utf-8"))
    print("%d circuits, %d detectors; kinds of surroundings with their place against the gap: Z %d, X %d; %.0f s" % (n, D, len(seen[0]), len(seen[1]), time.time() - t), flush=True)
    for k in (0, 1):
        print("  kind", k, {e: sum(f[0] == e for f in seen[k]) for e in (None, -1, 0, 1, 2)}, "without the place", len({f[1:] for f in seen[k]}))


if __name__ == "__main__":
    main(sys.argv)
