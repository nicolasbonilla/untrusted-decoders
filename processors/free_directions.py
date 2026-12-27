"""Exact draws of the errors of matching in three simple memories, to see how P depends on the distance beyond the exponential.

    python free_directions.py CODE_FOLDER OUT.json WORKERS SECONDS [KIND ...]

A critical run is a line of faults from side to side.  The guess: P = A d^(n - 1/2) exp(-sigma d) with n the number of directions
in which the line can be moved: d^n places, and 1/sqrt(d) because the gap has to end within a fixed distance of the tie.
  chain   repetition code, perfect measurements: one line only (n = 0); P is a binomial sum
  sheet   repetition code of distance d, d rounds, bit flips and wrong measurements with the same p: square lattice (n = 1)
  tilted  rotated surface code, one kind of errors, perfect measurements: tilted square lattice (n = 1)
  block   rotated surface code, one kind of errors, d rounds with wrong measurements, the same p (n = 2)
CODE_FOLDER holds exact_draw.py (independent draws of critical runs, exact weights).
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

PLAN = {"sheet": {.01: (5, 7, 9, 11, 15, 21, 27, 33, 41), .02: (5, 7, 9, 11, 15, 21, 27, 33, 41), .03: (5, 7, 9, 11, 15, 21, 27, 33), .04: (5, 7, 9, 11, 15, 21, 27)},
        "tilted": {.01: (5, 7, 9, 11, 15, 21, 27, 33, 41), .02: (5, 7, 9, 11, 15, 21, 27, 33, 41), .03: (5, 7, 9, 11, 15, 21, 27, 33), .04: (5, 7, 9, 11, 15, 21, 27)},
        "block": {.0025: (5, 7, 9, 11, 13, 17, 21), .005: (5, 7, 9, 11, 13, 17, 21), .0075: (5, 7, 9, 11, 13, 17)}}
LINES = {}


def lattice(kind, d):
    """detectors, edges (u, v); side 1 is node n, side 0 is node n + 1"""
    if kind == "chain":
        n = d - 1
        at = lambda x: n + 1 if x < 0 else (n if x > d - 2 else x)                                                              # noqa: E731
        return n, [(at(x - 1), at(x)) for x in range(d)]
    if kind == "sheet":
        n = (d - 1) * d
        at = lambda x, t: n + 1 if x < 0 else (n if x > d - 2 else t * (d - 1) + x)                                             # noqa: E731
        return n, [(at(x - 1, t), at(x, t)) for t in range(d) for x in range(d)] + [(at(x, t), at(x, t + 1)) for t in range(d - 1) for x in range(d - 1)]
    # one kind of checks of the rotated code: corners (i + 1/2, j + 1/2), i = -1 .. d-1, j = 0 .. d-2, with i + j even; the qubit (i, j) joins the corner to its left with the one to its right
    spot = {}
    for j in range(d - 1):
        for i in range(-1, d):
            if (i + j) % 2 == 0:
                spot[i, j] = len(spot)
    layer, L = len(spot), 1 if kind == "tilted" else d
    n, E = layer * L, []
    for t in range(L):
        for i in range(d):
            for j in range(d):
                near = [(a, b) for a in (i - 1, i) for b in (j - 1, j) if (a + b) % 2 == 0]                                     # its two corners of this kind
                left, right = sorted(near, key=lambda q: q[1])
                E.append((n + 1 if left[1] < 0 else t * layer + spot[left], n if right[1] > d - 2 else t * layer + spot[right]))
        if t + 1 < L:
            E += [(t * layer + k, (t + 1) * layer + k) for k in range(layer)]
    return n, E


def places(kind, d):
    """ln of the number of places of a line of faults.  chain: one.  sheet: one for every round, d.  tilted: a line has to choose between two steps d times; the number of
    shortest lines from side to side, over 2^d, counts the places and what the two other sides forbid.  block, circuit (T = d rounds): the same times d."""
    if kind in ("chain", "sheet"):
        return 0.0 if kind == "chain" else math.log(d)
    if d not in LINES:
        n, E = lattice("tilted", d)
        near = {}
        for a, b in E:
            near.setdefault(a, []).append(b)
            near.setdefault(b, []).append(a)
        far, ways, line = {n + 1: 0}, {n + 1: 1}, [n + 1]
        while n not in far:
            new = []
            for a in line:
                for b in near[a]:
                    if b not in far:
                        far[b], ways[b] = far[a] + 1, 0
                        new.append(b)
                    if far[b] == far[a] + 1:
                        ways[b] += ways[a]
            line = new
        LINES[d] = math.log(ways[n]) - d * math.log(2)
    return LINES[d] + (0.0 if kind == "tilted" else math.log(d))


def edges(kind, d, p):
    """edges with their probabilities and weights; two qubits that join the same two nodes are one edge with probability 2 p (1 - p)"""
    n, E = lattice(kind, d)
    many = {}
    for a, b in E:
        q = many.get((a, b), 0.0)
        many[a, b] = q * (1 - p) + p * (1 - q)
    u, v = (np.array(q, dtype=np.int64) for q in zip(*many))
    q = np.array(list(many.values()))
    return n, u, v, q, np.log((1 - q) / q)


def work(a):
    folder, kind, p, d, seed, limit, most = a
    sys.path.insert(0, folder)
    import exact_draw as XD
    M = XD.Exact.__new__(XD.Exact)
    M.n, M.u, M.v, M.p, M.w = edges(kind, d, p)
    M.m = len(M.u)
    M.circuit = M.graph = None
    M.build()
    t = time.time()
    A, D = XD.Draw(M, 1e-3, seed, (.30, .34, .38, .42, .46, .5)), []                                                            # all runs with D <= 0 are drawn
    t1 = time.time()
    while time.time() - t1 < limit and A.kept < most:
        D.append(A.some(10000)[2])
    D = np.concatenate(D)
    tie, less = int((np.abs(D) < 1e-6).sum()), int((D < -1e-6).sum())
    if tie + less != len(D):
        raise SystemExit("a run with a positive gap was kept: stop")
    x = (less + tie / 2) / A.pairs                                                # ties count one half
    var = (less + tie / 4) / A.pairs - x ** 2
    return {"kind": kind, "p": p, "d": d, "P": A.walks.scale * x, "kept": A.kept, "ties": tie, "pairs": A.pairs, "states": A.walks.states, "tilt": A.walks.s, "seconds": [t1 - t, time.time() - t1],
            "lnP": math.log(A.walks.scale * x), "se": math.sqrt(var / A.pairs) / x}


def counted(folder, kind, p, d, runs, seed=5):
    """the same by counting, with plain matching"""
    import pymatching
    n, u, v, q, w = edges(kind, d, p)
    M = pymatching.Matching()
    for i, (a, b, x) in enumerate(zip(u.tolist(), v.tolist(), w.tolist())):
        a, b = min(a, b), max(a, b)
        if b == n + 1:
            M.add_boundary_edge(a, weight=x, fault_ids=i)
        else:
            M.add_edge(a, b, weight=x, fault_ids=i)
    rng, wrong, done = np.random.default_rng(seed), 0.0, 0
    while done < runs:
        F = rng.random((20000, len(u))) < q
        r, e = np.nonzero(F)
        S = (np.bincount(np.concatenate([r * (n + 2) + u[e], r * (n + 2) + v[e]]), minlength=20000 * (n + 2)).reshape(20000, n + 2)[:, :-1] & 1).astype(np.uint8)
        a = M.decode_batch(S) @ w
        S[:, -1] ^= 1
        b = M.decode_batch(S) @ w
        wrong += float((b < a - 1e-6).sum() + .5 * (np.abs(b - a) <= 1e-6).sum())
        done += 20000
    return wrong, done


def main():
    folder, out, workers, seconds = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    sys.path.insert(0, folder)
    if sys.argv[5:] == ["test"]:
        for kind, p, d, runs in (("sheet", .04, 5, 400000), ("tilted", .04, 7, 400000), ("block", .0075, 5, 400000)):
            k, n = counted(folder, kind, p, d, runs)
            r = work((folder, kind, p, d, 3, 20, 40000))
            print("%s p=%g d=%d: counted %.4e (%.1f), drawn %.4e (%d), difference %.1f standard errors" % (kind, p, d, k / n, k, r["P"], r["kept"], (r["P"] - k / n) / math.hypot(r["P"] * r["se"], k ** .5 / n)), flush=True)
        return
    kinds = sys.argv[5:] or list(PLAN)
    res = json.load(open(out)) if os.path.exists(out) else []
    have = {(r["kind"], r["p"], r["d"]) for r in res}
    jobs = [(folder, k, p, d, 7000 + 100 * i + d, seconds, 250000) for k in kinds for i, (p, D) in enumerate(PLAN[k].items()) for d in D if (k, p, d) not in have]
    jobs.sort(key=lambda j: j[3])
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(work, jobs):
            res.append(r)
            json.dump(res, open(out, "w"), indent=0)
            print("%-7s p %.4f d %2d: P %.4e se %.4f kept %d states %d tilt %.2f %.0f+%.0f s" % (r["kind"], r["p"], r["d"], r["P"], r["se"] or 0, r["kept"], r["states"], r["tilt"], *r["seconds"]), flush=True)


if __name__ == "__main__":
    main()
