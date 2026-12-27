#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rule_any_failures.py -- the worst decoder behind two checks against correlated matching (rule_any.py), on the test of the published decoders (SI1000, 0.15 %, 120 rounds), from the failures of matching alone.

A record that matching gets wrong with the answer a has a mirror image, the same events with the right answer a, which is exp(l) times as likely; l = ln(odds of a over the other answer).  So the errors of the worst decoder behind
the two checks over those of matching are the mean, over the failures of matching, of
    1               if the outer check insists on a (|D| > G), or if the inner judge does,
    exp(l)          if the inner judge insists on the other answer,
    1 + exp(l)      if the run is open to both.
The inner judge is the sign of L, the odds from all explanations, where |J| <= 4, and the sign of the joint gap J elsewhere.  L was calculated for a part of the failures that was chosen by chance; `two_ways` of share_read.py puts the
others in, with J (and the first sweep, where there was one) as the control.  The yardstick is the number of errors of correlated matching in ordinary runs of the same circuit.

    python rule_any_failures.py OUT.json FAILURES_share.json ... -- COUNTED_share.json ...            (COUNTED: files with the errors of correlated matching in all runs)
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import share_read as SR                                                              # noqa: E402

NEAR, CAP, REPS = 4.0, 12.0, 400
GRID = np.arange(0.0, 3.01, 0.1)


def terms(z, G, g):
    """for every failure of matching what it adds to the errors of the worst decoder (g > 0), or to those of the inner judge alone (g = 0)"""
    J, D = (np.asarray(z[k], dtype=float) for k in ("J", "D"))
    s = np.where(np.asarray(z["matching"]) == 0, 1.0, -1.0)

    def f(x, k):                                                                     # x: the logarithm of the odds for the bit 0
        l, X = np.minimum(s[k] * x, CAP), s[k] * np.where(np.abs(J[k]) <= NEAR, x, J[k])                        # noqa: E741
        shut = np.where(X > 0, 1.0, np.exp(l))
        open_ = (1.0 if g > 0 else 0.5) * (1 + np.exp(l))
        return np.where(np.abs(D[k]) > G, 1.0, np.where(np.abs(X) <= g + 1e-9, open_, shut))
    return SR.two_ways(z, f, lambda zero, L, k: np.zeros(len(k)))[0][:, 0]


def point(Z, P, R, G):
    """Z: files of failures; P, R: (errors, runs) of matching and of correlated matching in ordinary runs"""
    V = np.stack([np.concatenate([terms(z, G, g) for z in Z]) for g in GRID])       # one row for every margin of the grid
    n = V.shape[1]
    w = np.concatenate([np.ones((1, n)), np.random.default_rng(3).poisson(1.0, size=(REPS, n))])
    M = (w @ V.T) / w.sum(axis=1, keepdims=True)                                     # over the errors of matching, for every margin
    yard = R[0] / R[1] / (P[0] / P[1])
    ye = yard * math.sqrt(1 / R[0] + 1 / P[0])                                       # the two counts taken as independent: a little too large
    y = np.concatenate([[yard], np.random.default_rng(4).normal(yard, ye, REPS)])
    g0 = 2 * np.log((y - math.exp(-G / 2)) / M[:, 0])
    at = lambda m, g: np.array([np.interp(b, GRID[1:], a[1:]) for a, b in zip(m, np.broadcast_to(g, len(m)))])  # noqa: E731
    even, one = at(M, g0) / y, at(M, 1.0)
    two = lambda x: [float(x[0]), float(x[1:].std())]                                # noqa: E731
    return {"correlated over matching": [yard, ye], "judge over matching": two(M[:, 0]), "margin": two(g0), "odds": float(math.exp(g0[0])), "worst over correlated": two(even), "g1 over matching": two(one), "g1 over correlated": two(one / y),
            "lead": float((y[0] - math.exp(-G / 2)) / M[0, 0])}


def main(out, *files):
    k = files.index("--")
    F, C = {}, {}
    for f in files[:k]:
        for i, r in enumerate(json.load(open(f, encoding="utf-8"))["points"]):
            if r["code"] == "si1000" and r["from"] == "count" and r.get("fair"):
                z = dict(np.load(f.replace(".json", "_%d.npz" % i), allow_pickle=False))
                z, gone = SR.whole(SR.aligned(r, z))
                assert gone is None, "runs without odds"
                F.setdefault(r["d"], []).append(z)
    for f in files[k + 1:]:
        for r in json.load(open(f, encoding="utf-8"))["points"]:
            if r["code"] == "si1000" and r.get("correlated_wrong") is not None:
                C.setdefault(r["d"], []).append((r["wrong"], r["correlated_wrong"], r["runs"]))
    rows = []
    for d, Z in sorted(F.items()):
        a = np.array(C[d], dtype=float).sum(axis=0)
        q = {"d": d, "failures": sum(len(z["J"]) for z in Z), "with odds": int(sum(((np.asarray(z["weight"]) > 0) & ~np.isnan(np.asarray(z["L"], dtype=float))).sum() for z in Z)), "yardstick": {"matching": a[0], "correlated": a[1], "runs": a[2]}}
        for G in (9.0, 13.0):
            q["G%g" % G] = point(Z, (a[0], a[2]), (a[1], a[2]), G)
        rows.append(q)
        for G in ("G9", "G13"):
            x = q[G]
            print("d = %2d, %d failures, %d with odds, %s: correlated over matching %.4f(%.4f), judge %.4f(%.4f), margin %.2f(%.2f), odds %.2f: worst over correlated %.3f(%.3f); at the margin 1 %.3f(%.3f), over matching %.4f(%.4f)"
                  % (d, q["failures"], q["with odds"], G, *x["correlated over matching"], *x["judge over matching"], *x["margin"], x["odds"], *x["worst over correlated"], *x["g1 over correlated"], *x["g1 over matching"]))
    json.dump({"what": "the worst decoder behind two checks against correlated matching on the test of the published decoders, from the failures of matching (rule_any_failures.py)", "rows": rows}, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
