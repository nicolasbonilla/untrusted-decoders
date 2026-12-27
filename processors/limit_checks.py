#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
limit_checks.py -- the exact odds of the two answers (runs/full_odds.py) against numbers that need no sweep.

  1  RECORDS   distance 3, three rounds: the probability of every record with either answer, from two Walsh transforms of the noise model; error of L of the sweep at three widths
  2  PAIRS     the limit of zero noise at distances 3 and 4, where two faults make an error: every pair of faults, nothing drawn.  What matching, the best decoder with one kind of
               detectors and the best decoder with both kinds get wrong, in units of p^2
  3  LINE      a line of d qubits, each with X, Y or Z at p/3: every one of the 4^d errors, against the closed forms of the Supplemental Material
  4  LINES     the shortest lines across the codes: what their faults leave in the other kind of detectors, and the loss of matching that follows for long codes at zero noise

    python limit_checks.py OUT.json CODE_FOLDER
"""
import json
import math
import os
import sys
import time
from collections import defaultdict, deque

import numpy as np

sys.path.insert(0, sys.argv[2])
import exact_draw as ED                                                              # noqa: E402
import full_odds as FO                                                               # noqa: E402

OUT = {}


def save():
    json.dump(OUT, open(sys.argv[1], "w", encoding="utf-8"), indent=1)


def records(pt):
    M = ED.Exact(pt)
    F = FO.Full(M, near=None)
    Q = FO.law_of_all(F)
    out = {"point": pt, "faults": int(F.N), "detectors": int(F.nd), "records": int(Q.shape[1]), "sum": float(Q.sum()), "best": float(np.minimum(Q[0], Q[1]).sum()), "widths": []}
    rng = np.random.default_rng(5)
    s = np.sort(rng.choice(Q.shape[1], size=60000, p=Q.sum(axis=0) / Q.sum()))
    L = np.log(Q[0, s] / Q[1, s])
    k = np.unique(s[np.abs(L) < 5])[:400]
    L = np.log(Q[0, k] / Q[1, k])
    dets = ((k[:, None] >> np.arange(F.nd)[None, :]) & 1).astype(np.uint8)
    for width in (8.0, 12.0, 16.0):
        G = FO.Full(M, pt)
        l, top = G.sums(dets, width, near=None)
        e = l - L
        out["widths"].append({"width": width, "records": len(k), "mean": float(e.mean()), "rms": float(math.sqrt((e ** 2).mean())), "largest": float(np.abs(e).max()), "states, median": float(np.median(top))})
        print("width %g: rms %.5f, largest %.4f" % (width, out["widths"][-1]["rms"], out["widths"][-1]["largest"]), flush=True)
    return out


def lose(keys, flip, wt, low_key, low_flip):
    """weight of the pairs that the best rule for these keys gets wrong; low_*: keys that fewer faults explain, with their answer"""
    o = np.argsort(keys, kind="stable")
    k, f, w = keys[o], flip[o], wt[o]
    first = np.concatenate([[True], k[1:] != k[:-1]])
    g = np.cumsum(first) - 1
    s = np.zeros((g[-1] + 1, 2))
    np.add.at(s, (g, f), w)
    u = k[first]
    j = np.searchsorted(low_key, u)
    j[j == len(low_key)] = 0
    known = low_key[j] == u
    return float(np.where(known, s[np.arange(len(u)), 1 - low_flip[j]], s.min(axis=1)).sum())


def pairs(code, basis, d, extra, unit, p=1e-7):
    pt = {"code": code, "d": d, "T": d + extra, "basis": basis, "p": p}
    if unit:
        pt["unit"] = unit
    M = ED.Exact(pt)
    F = FO.Full(M, near=None)
    g = M.graph
    eo, ef, eq = np.zeros(M.m, dtype=np.uint64), np.zeros(M.m, dtype=np.int64), np.zeros(M.m)
    for (q, pieces), e, rest, i in zip(g.mechanisms, g.of_mechanism, g.rest, F.of):
        if e >= 0:
            mine = [x for x in pieces if tuple(sorted(x[0])) not in set(tuple(sorted(r)) for r in rest)]
            s, f = set(), 0
            for a, x in mine:
                s ^= set(a)
                f ^= x
            eo[e], ef[e] = (np.bitwise_xor.reduce(F.dkey[sorted(s)]) if s else np.uint64(0)), f
            eq[e] += q
            assert f == F.flip[i]
    a, b = np.triu_indices(F.N, 1)
    w = F.p[a] * F.p[b] / p ** 2
    nof = F.key ^ np.where(F.flip == 1, F.fkey, np.uint64(0))
    low, lf = np.concatenate([[np.uint64(0)], nof]), np.concatenate([[0], F.flip])
    o = np.argsort(low, kind="stable")
    both = lose(nof[a] ^ nof[b], F.flip[a] ^ F.flip[b], w, low[o], lf[o])
    low, lf = np.concatenate([[np.uint64(0)], eo]), np.concatenate([[0], ef])
    o = np.argsort(low, kind="stable")
    low, lf = low[o], lf[o]
    ea, eb = np.triu_indices(M.m, 1)
    ew, ek, efl = eq[ea] * eq[eb] / p ** 2, eo[ea] ^ eo[eb], ef[ea] ^ ef[eb]
    one = lose(ek, efl, ew, low, lf)
    o = np.lexsort((-ew, ek))                                                        # matching: the likeliest pair of edges decides
    k, f, ww = ek[o], efl[o], ew[o]
    first = np.concatenate([[True], k[1:] != k[:-1]])
    gr = np.cumsum(first) - 1
    ans, u = f[first], k[first]
    j = np.searchsorted(low, u)
    j[j == len(low)] = 0
    known = low[j] == u
    ans = np.where(known, lf[j], ans)
    M_ = float(ww[f != ans[gr]].sum())
    return {"code": code, "basis": basis, "d": d, "T": d + extra, "faults": int(F.N), "edges": int(M.m), "matching": M_, "best, one kind": one, "best": both, "ratio": M_ / both}


def line(d, p):
    """all 4^d errors of a line of d qubits: bits compared between neighbours, phases seen one by one"""
    n = np.arange(1 << d)
    size = np.array([bin(x).count("1") for x in n])
    # b: set of flipped bits (X or Y), f: set of flipped phases (Z or Y)
    lp = math.log(p / 3), math.log(1 - p)
    PM = PB = 0.0
    full = (1 << d) - 1
    for f in n:
        w = np.exp(lp[0] * size[n | f] + lp[1] * (d - size[n | f]))                    # probability of (b, f) for every b
        other = w[full ^ n]
        PB += np.minimum(w, other).sum() / 2
        PM += w[size > d // 2].sum()
    t = (d + 1) // 2
    return {"d": d, "p": p, "matching": float(PM), "best": float(PB), "matching, closed": math.comb(d, t) * (2 * p / 3) ** t, "best, closed": (1 + t) * math.comb(d, t) * (p / 3) ** t, "ratio": float(PM / PB), "ratio, closed": 2 ** t / (1 + t)}


def split(pt):
    """probability of every edge, and the part of it that leaves no trace in the other kind of detectors"""
    M = ED.Exact(pt)
    g = M.graph
    tot, pure = np.zeros(M.m), np.zeros(M.m)
    for (q, _pieces), e, rest in zip(g.mechanisms, g.of_mechanism, g.rest):
        if e >= 0:
            tot[e] += q
            pure[e] += 0 if rest else q
    return M, tot, pure


def shortest(M, weights):
    """sum over the shortest lines from side to side of the product of the weights of their edges"""
    n, adj = int(M.n), defaultdict(list)
    for e in range(M.m):
        adj[int(M.u[e])].append((int(M.v[e]), e))
        adj[int(M.v[e])].append((int(M.u[e]), e))
    top = max(int(M.u.max()), int(M.v.max())) + 1
    sides = list(range(n, top))
    assert len(sides) == 2

    def far(s):
        dist, q = {s: 0}, deque([s])
        while q:
            a = q.popleft()
            if a in sides and a != s:
                continue
            for b, _e in adj[a]:
                if b not in dist:
                    dist[b] = dist[a] + 1
                    q.append(b)
        return dist
    A, B = far(sides[1]), far(sides[0])
    L, out = A[sides[0]], []
    for w in weights:
        z = np.zeros(top)
        z[sides[1]] = 1
        for a in sorted((x for x in A if A[x] + B.get(x, 99) == L), key=lambda x: A[x]):
            if a == sides[0]:
                continue
            for b, e in adj[a]:
                if b in B and A.get(b, -1) == A[a] + 1 and A[b] + B[b] == L:
                    z[b] += z[a] * w[e]
        out.append(z[sides[0]])
    return L, out


if __name__ == "__main__":
    t0 = time.time()
    OUT["line"] = [line(d, 1e-6) for d in (3, 5, 7, 9)]
    for r in OUT["line"]:
        print("line d=%d: ratio %.6f, closed %.6f; best over closed %.6f" % (r["d"], r["ratio"], r["ratio, closed"], r["best"] / r["best, closed"]), flush=True)
    save()
    OUT["pairs"] = [pairs(c, b, d, x, u) for c, b, x, u, ds in (("stim", "Z", 1, None, (3, 4)), ("stim", "X", 1, None, (3, 4)), ("ours", "X", 0, .5, (3,))) for d in ds]
    for r in OUT["pairs"]:
        print("%s %s d=%d: matching %.2f, one kind %.2f, both %.2f, ratio %.4f" % (r["code"], r["basis"], r["d"], r["matching"], r["best, one kind"], r["best"], r["ratio"]), flush=True)
    save()
    OUT["shortest"] = []
    for name, base, extra, sizes in (("stim Z", {"code": "stim", "basis": "Z"}, 1, (3, 5, 7, 9, 11, 13, 15)), ("stim X", {"code": "stim", "basis": "X"}, 1, (3, 5, 7, 9, 11)), ("ours X", {"code": "ours", "basis": "X", "unit": .5}, 0, (3, 5, 7, 9, 11, 13))):
        last = {}
        for d in sizes:
            M, tot, pure = split(dict(base, d=d, T=d + extra, p=1e-6))
            L, (a, b) = shortest(M, (np.sqrt(tot), np.sqrt(pure)))
            q = float(a / b)                                                          # every place of a line gives matching the overlap 2 sqrt(q), the best decoder 2 sqrt(q f)
            OUT["shortest"].append({"name": name, "d": d, "length": L, "loss": q, "per step": q / last[d - 2] if d - 2 in last else None, "share without a trace, by probability": float(pure.sum() / tot.sum()), "mean over the edges": float(np.mean(pure / tot))})
            last[d] = q
            print("%s d=%d: length %d, loss of the shortest lines %.4g, per step %s; without a trace %.3f" % (name, d, L, q, OUT["shortest"][-1]["per step"], OUT["shortest"][-1]["share without a trace, by probability"]), flush=True)
        save()
    OUT["records"] = [records({"code": "ours", "d": 3, "T": 3, "basis": "X", "p": 0.004, "unit": 0.5})]
    print("best %.7g, %.0f s" % (OUT["records"][0]["best"], time.time() - t0), flush=True)
    save()
