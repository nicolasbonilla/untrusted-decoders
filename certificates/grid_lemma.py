#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grid_lemma.py -- tests of two steps of the proof for computations on a grid (patch_grid.py), on random computations.

    python grid_lemma.py GRID_FOLDER P OUT.json D:J:NX:NY:ROUNDS:FIRST:LAST [...]      GRID_FOLDER holds the certificates (grid_0_across_P.json, grid_1_across_P.json) with the weights; joinings of J to J + 2 rounds

(1) THE LEMMA.  All parities of outcomes that are fixed without noise are found by linear algebra from noiseless runs, and stim tells which of them every single error flips.  In every window of d - 2 columns (rows for
    the X detectors) and J - 2 layers, all rows (columns) included, every set of errors that triggers nothing flips nothing: the parities can be written as differences of numbers given to the detectors, with one number
    for all sides.  Windows with one more column, or one more layer, are counted in which this fails.
(2) THE RULE.  For every way R of up to four steps between detectors in the graph of the computation, the lightest way that verify_grid.py puts in its place exists - steps between two missing places are left out, steps to
    a missing place are the edge to the side - and flips the same parities.
"""
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import patch_grid as PG  # noqa: E402
import verify_grid as VG  # noqa: E402


def types(c):
    """0 for a result of Z type, 1 for one of X type"""
    at, out = {}, []
    for i in c.flattened():
        a = i.gate_args_copy()
        if i.name == "QUBIT_COORDS":
            for t in i.targets_copy():
                at[t.value] = a
        elif i.name == "MR":
            for t in i.targets_copy():
                x = at[t.value]
                assert x[0] % 2 == 0 and x[1] % 2 == 0
                out.append(int(x[0] / 2 + x[1] / 2) % 2)
        elif i.name in ("M", "MX"):
            out += [int(i.name == "MX")] * len(i.targets_copy())
    return np.array(out)


def null_space(X):
    """basis of the vectors u with X u = 0 over two elements, for the rows of X (bool)"""
    X = X.copy()
    n, row, pivots = X.shape[1], 0, []
    P = np.packbits(X, axis=1)
    for j in range(n):
        b, m = j >> 3, 128 >> (j & 7)
        h = np.nonzero(P[row:, b] & m)[0]
        if not len(h):
            continue
        k = row + h[0]
        if k != row:
            P[[row, k]] = P[[k, row]]
        o = np.nonzero(P[:, b] & m)[0]
        o = o[o != row]
        P[o] ^= P[row]
        pivots.append(j)
        row += 1
        if row == len(P):
            break
    assert row < len(P), "too few runs: stop"
    X = np.unpackbits(P[:row], axis=1)[:, :n].astype(bool)
    free = [j for j in range(n) if j not in set(pivots)]
    U = np.zeros((len(free), n), bool)
    for i, j in enumerate(free):
        U[i, j] = True
        U[i, pivots] = X[:, j]
    return U


def complement(D, U):
    """rows of U that together with those of D are a basis of the space of U"""
    n = D.shape[1]
    basis, out = {}, []

    def add(x):
        x = int.from_bytes(np.packbits(x).tobytes(), "big")
        while x:
            h = x.bit_length()
            if h not in basis:
                basis[h] = x
                return True
            x ^= basis[h]
        return False
    for x in D:
        add(x)
    for x in U:
        if add(x):
            out.append(x)
    assert len(basis) == len(U), "a detector is not fixed without noise: stop"
    del n
    return out


def labelled(d, rounds, plan, seed):
    """for each kind of detectors: number of logical parities, places, {(place, place or "side"): label}"""
    import stim
    c0, c = PG.circuit(d, rounds, *plan, 0.0), PG.circuit(d, rounds, *plan, 1e-3)
    ty = types(c0)
    M = c0.num_measurements
    assert len(ty) == M
    X = c0.compile_sampler(seed=seed).sample(M + 64)
    X = X ^ X[0]
    D = np.zeros((c0.num_detectors, M), bool)                                                  # the detectors as sets of results
    count, i = 0, 0
    for e in c0.flattened():
        if e.name in ("M", "MX", "MR"):
            count += len(e.targets_copy())
        elif e.name == "DETECTOR":
            for t in e.targets_copy():
                D[i, count + t.value] ^= True
            i += 1
    number, names = 0, {}
    for kind in (0, 1):
        z = np.nonzero(ty == kind)[0]
        mine = D[:, z][D[:, z].any(1)]
        assert not (D[:, z].any(1) & D[:, ty != kind].any(1)).any(), "a detector of both types: stop"
        U = null_space(X[:, z])
        names[kind] = []
        for x in complement(mine, U):
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(int(z[j]) - M) for j in np.nonzero(x)[0]], number)
            names[kind].append(number)
            number += 1
    at = {i: tuple(int(round(a)) for a in x) for i, x in c.get_detector_coordinates().items()}
    G = {0: {}, 1: {}}
    for e in c.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened():
        if e.type != "error":
            continue
        T = e.targets_copy()
        for kind in (0, 1):
            P = sorted((at[t.val][0] // 2, at[t.val][1] // 2, at[t.val][2]) for t in T if t.is_relative_detector_id() and at[t.val][3] == kind)
            f = sum(1 << names[kind].index(t.val) for t in T if t.is_logical_observable_id() and t.val in names[kind])
            if not P:
                assert f == 0, "an error without events flips a parity: stop"
                continue
            k = tuple(P) if len(P) == 2 else (P[0], "side")
            assert G[kind].setdefault(k, f) == f, "two errors with the same events flip different parities: stop"
    return {k: (len(names[k]), {(x[0] // 2, x[1] // 2, x[2]) for x in at.values() if x[3] == k}, G[k]) for k in (0, 1)}


def consistent(places, near):
    """whether numbers can be given to the places, one to all sides, so that every edge between them has the difference as its label"""
    phi = {"side": 0}
    for a in ["side"] + sorted(places):
        if a == "side":
            line = []
            for b in places:
                f = near[b].get("side")
                if f is not None:
                    if b in phi and phi[b] != f:
                        return False
                    if b not in phi:
                        phi[b] = f
                        line.append(b)
        elif a not in phi:
            phi[a] = 0
            line = [a]
        else:
            continue
        while line:
            x = line.pop()
            for y, f in near[x].items():
                if y == "side" or y in places:
                    if y not in phi:
                        phi[y] = phi[x] ^ f
                        line.append(y)
                    elif phi[y] != phi[x] ^ f:
                        return False
    return True


def main(a):
    t, folder, p = time.time(), a[1], a[2]
    rules, out = {}, []
    for k in (0, 1):
        x = json.load(open(os.path.join(folder, "grid_%d_across_%s.json" % (k, p)), encoding="utf-8"))
        v = [tuple(u) for u in x["displacements"]]
        neg = [v.index(tuple(-q for q in u)) for u in v]
        cls, c = [None] * 12, 0
        for j in range(12):
            if cls[j] is None:
                cls[j] = cls[neg[j]] = c
                c += 1
        rules[k] = VG.Rule(v, cls, x["weights"], x["order"], k)
        rules[k].seq = {}
    for task in a[4:]:
        d, J, nx, ny, rounds, first, last = map(int, task.split(":"))
        total = {"d": d, "J": J, "grid": [nx, ny], "rounds": rounds, "computations": 0, "parities": [0, 0], "windows": 0, "wider": [0, 0], "longer": [0, 0], "ways": 0, "crossing": 0}
        n = d + 1
        for seed in range(first, last + 1):
            plan = longer_plan(nx, ny, rounds, seed, J)
            total["computations"] += 1
            for kind, (m, places, G) in labelled(d, rounds, plan, seed + 1).items():
                total["parities"][kind] += m
                near = {q: {} for q in places}
                for (x, y), f in G.items():
                    near[x][y] = f
                    if y != "side":
                        near[y][x] = f
                across, big = (0, nx * n) if kind == 0 else (1, ny * n)
                for w, h, what in ((d - 3, J - 3, "windows"), (d - 2, J - 3, "wider"), (d - 3, J - 2, "longer")):
                    for c0 in range(0, big - w):
                        for l0 in range(0, max(1, rounds + 1 - h)):
                            P = {q for q in places if c0 <= q[across] <= c0 + w and l0 <= q[2] <= l0 + h}
                            ok = consistent(P, near)
                            if what == "windows":
                                assert ok, ("the lemma fails", seed, kind, c0, l0)
                                total[what] += 1
                            else:
                                total[what][0] += 1
                                total[what][1] += not ok
                if d >= 7 and J >= 7:                                                          # the rule is used from these numbers on
                    _there, lost = PG.missing(d, rounds, *plan, kind)
                    random.seed(seed)
                    some = sorted(q for q in places if plan_near(q, d, kind))
                    for q in random.sample(some, min(len(some), 60)):
                        ways(rules[kind], q, near, lost, kind, d, total)
            print("%s seed %d: %s, %.0f s" % (task, seed, total, time.time() - t), flush=True)
        out.append(total)
        json.dump({"weights": "of the certificates for p = " + p, "tests": out}, open(a[3], "w", encoding="utf-8"), indent=1)


def plan_near(p, d, kind):
    """near a corner of four patches, or near a gap"""
    x = (p[1] if kind == 0 else p[0]) % (d + 1)
    return min(x, d - x) <= 2


def longer_plan(nx, ny, rounds, seed, J):
    """a random plan with joinings of J rounds or more"""
    R = random.Random(seed)
    P = [(a, b) for a in range(nx) for b in range(ny)]
    start, end = {q: R.randrange(2) for q in P}, {q: R.randrange(2) for q in P}
    H, V = {(a, b): [] for a in range(nx - 1) for b in range(ny)}, {(a, b): [] for a in range(nx) for b in range(ny - 1)}
    side, up = {q: set() for q in P}, {q: set() for q in P}
    S = [("H", q) for q in H] + [("V", q) for q in V]
    for _ in range(40 * len(S)):
        name, (a, b) = R.choice(S)
        L = R.randint(J, J + 2)
        if rounds - L < 2:
            continue
        f = R.randint(2, rounds - L)
        g = f + L - 1
        Q, mine, other, two = (H, side, up, ((a, b), (a + 1, b))) if name == "H" else (V, up, side, ((a, b), (a, b + 1)))
        if any(f <= g2 + 1 and f2 <= g + 1 for f2, g2 in Q[(a, b)]) or any(t in other[q] for q in two for t in range(f - 1, g + 2)):
            continue
        Q[(a, b)] = sorted(Q[(a, b)] + [(f, g)])
        for q in two:
            mine[q].update(range(f, g + 1))
    PG.rules(rounds, H, V, start, end, J)
    return H, V, start, end


def best_way(R, seq, e0):
    """the way itself that verify_grid.py puts in the place of seq"""
    g = R.groups(seq, e0)
    x, lo, hi, _k, _a = R.walks[seq]
    k = (x, lo, hi, e0 if g else None, g)
    if k not in R.seq:
        R.seq[k] = next(s for key, a, b, s in R.ways[x] if all(p >= q for p, q in zip(a, lo)) and all(p <= q for p, q in zip(b, hi)) and (not g or all(any(c <= p and q <= e for c, e in g) for p, q in R.crossings(s, e0))))
    return R.seq[k]


def ways(R, p, near, lost, kind, d, total):
    n = d + 1
    x = p[1] if kind == 0 else p[0]
    k = x % n
    v = R.v
    turn = lambda q, u: (q[0] + u[1], q[1] + u[0], q[2] + u[2])                                # displacements are (row, column, layer), places (column, row, layer)   # noqa: E731
    stack = [((), p, 0)]
    while stack:
        seq, q, f = stack.pop()
        if seq and q != p:
            e0 = next((e for e in (k - d, k + 1) if R.crossings(seq, e)), VG.FAR)               # offset of the start against the gap that is crossed: 0 and 1 lie next to it
            s = best_way(R, seq, e0)
            if s != seq:
                y, h = p, 0
                for j in s:
                    z = turn(y, v[j])
                    if y in near and z in near:
                        assert z in near[y], ("a step of the lighter way does not exist", p, seq, s)
                        h ^= near[y][z]
                    elif y in near or z in near:
                        w, o = (y, z) if y in near else (z, y)
                        assert o in lost, ("a place outside", p, seq, s)
                        assert "side" in near[w], ("no edge to a side", p, seq, s)
                        h ^= near[w]["side"]
                    y = z
                assert h == f, ("the lighter way flips something", p, seq, s)
            total["ways"] += 1
            total["crossing"] += any(R.crossings(seq, e) for e in (k - d, k + 1))
        if len(seq) < VG.K:
            for j in range(12):
                z = turn(q, v[j])
                if z in near[q]:
                    stack.append((seq + (j,), z, f ^ near[q][z]))


if __name__ == "__main__":
    main(sys.argv)
