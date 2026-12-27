#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rates_up.py -- how steep the bound is in the rates: the sum of the list if all faults are r times likelier than the check assumes, its weights unchanged, over the sum for the assumed rates.

Pairs of the list are drawn as for the critical runs (exact_draw.py); each counts prod over its faults of r times prod over its other edges of (1 - r p)/(1 - p).  The mean is the quotient of the two sums.

    python rates_up.py OUT.json CODE:DISTANCE:NOISE:MARGIN ...       (CODE: ours = circuit A, stim = circuit B; several minutes; d = 17 needs 2 GB)
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get("UNTRUSTED_RUNS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"))
import exact_draw as ED                                                                                                    # noqa: E402

R = (1.05, 1.06, 1.1, 1.2, 1.5, 2.0)


def steep(code, d, p, G, pairs=60000, seconds=100, seed=5):
    pt = {"code": code, "d": d, "T": d if code == "ours" else d + 1, "basis": "X" if code == "ours" else "Z", "p": p}
    if code == "ours":
        pt["unit"] = 0.5                                                                                                   # weights in steps of one half, as everywhere in circuit A
    M = ED.Exact(pt)
    A = ED.Walks(M, G)
    rng = np.random.default_rng(seed)
    n, faults, logs, t = 0, [], [], time.time()
    while n < pairs and time.time() - t < seconds:
        row, edge, bit = A.draw(200000, rng)[:3]
        if not len(row):
            continue
        m, pe = int(row.max()) + 1, M.p[edge]
        faults.append(np.bincount(row, weights=bit, minlength=m))
        logs.append([np.bincount(row, weights=np.where(bit == 1, np.log(r), np.log1p(-np.minimum(r * pe, .999)) - np.log1p(-pe)), minlength=m) for r in R])
        n += m
    F, E = np.concatenate(faults), np.exp(np.concatenate([np.array(x) for x in logs], axis=1))
    return {"code": code, "basis": pt["basis"], "d": d, "T": pt["T"], "p": p, "margin": G, "pairs": int(n), "faults": float(F.mean()), "faults.sd": float(F.std()),
            "factor": {"%g" % r: float(e.mean()) for r, e in zip(R, E)}, "factor.se": {"%g" % r: float(e.std() / n ** .5) for r, e in zip(R, E)}}


def main(a):
    out = json.load(open(a[0], encoding="utf-8")) if os.path.exists(a[0]) else []
    have = {(r["code"], r["d"], r["p"], r["margin"]) for r in out}
    for x in a[1:]:
        code, d, p, G = x.split(":")
        if (code, int(d), float(p), float(G)) in have:
            continue
        r = steep(code, int(d), float(p), float(G))
        out.append(r)
        json.dump(sorted(out, key=lambda r: (r["code"], r["p"], r["d"])), open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)
        print("%s d=%d p=%g: %d pairs, %.2f faults on the path; %s" % (r["code"], r["d"], r["p"], r["pairs"], r["faults"], ", ".join("%s times the rates: %.3g(%.1g)" % (k, r["factor"][k], r["factor.se"][k]) for k in r["factor"])), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
