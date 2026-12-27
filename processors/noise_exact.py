#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
noise_exact.py -- distance 3, nothing drawn: what a decoder loses that sees one kind of events, at noise from almost zero to 2 %, from the probability of every record with either answer.  The test of the
form q = 1 - exp(-m p) of noise_law.py.

Two faults make an error here.  The best decoder gets a run right that the best decoder with one kind of events gets wrong only if both faults left a trace and both traces can still be read, so that

    1 - P(best) / P(best with one kind of events) = (1 - phi)^2 exp(-m p) .

For each circuit and noise: errors of the best decoder ("best"), of the best one that sees only the events of the kind of the bit ("one kind"), of matching (lightest explanation, half of the ties), and m of
this point, -log[share(p) / share(1e-6)] / p.

    PYTHONUTF8=1 python -X utf8 -W ignore -B noise_exact.py OUT.json CODE_FOLDER             all circuits, half a minute to a minute and a half for each point
    python noise_exact.py OUT.json --join LINES.jsonl ...                                  the same from lines that were written before
"""
import json
import math
import os
import sys
import time

import numpy as np

PLAN = (("ours", "X", 3), ("ours", "Z", 3), ("ours", "X", 2), ("stim", "Z", 3), ("stim", "X", 3))
NOISE = (1e-6, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.012, 0.02)


def point(code, basis, T, p):
    import exact_draw as ED
    import full_odds as FO
    t0 = time.time()
    pt = {"code": code, "d": 3, "T": T, "basis": basis, "p": p}
    if code == "ours":
        pt["unit"] = .5
    M = ED.Exact(pt)
    F = FO.Full(M, near=None)
    node = [int(x) for x in M.graph.detectors]
    n = len(node)
    C = np.full((2, 1 << n), np.inf)                                                 # lightest explanation of every set of events of the kind of the bit, with either answer
    C[0, 0] = 0
    idx = np.arange(1 << n)
    for a, b, w in zip(M.u.tolist(), M.v.tolist(), M.w.tolist()):
        m = sum(1 << x for x in (a, b) if x < n)
        f = int(n in (a, b))
        C = np.minimum(C, C[np.array([[f], [1 - f]]), (idx ^ m)[None, :]] + w)
    Q = FO.law_of_all(F).astype(np.float32 if F.nd > 26 else np.float64)
    best, total = float(np.minimum(Q[0], Q[1]).sum(dtype=np.float64)), float(Q.sum(dtype=np.float64))
    k = np.zeros(Q.shape[1], dtype=np.int32)
    for j, x in enumerate(node):
        s = np.arange(Q.shape[1], dtype=np.int32)
        s >>= x
        s &= 1
        s <<= j
        k += s
        del s
    q = np.stack([np.bincount(k, weights=Q[a], minlength=1 << n) for a in (0, 1)])
    D = C[1] - C[0]                                                                  # above 0: answer 0 is lighter
    PM = float((q[1] * ((D > 1e-9) + .5 * (abs(D) <= 1e-9)) + q[0] * ((D < -1e-9) + .5 * (abs(D) <= 1e-9))).sum())
    return {"code": code, "basis": basis, "d": 3, "T": T, "p": p, "detectors": int(F.nd), "faults": int(F.N), "best": best, "one kind": float(np.minimum(q[0], q[1]).sum()), "matching": PM,
            "loss": PM / best, "sum": total, "s": round(time.time() - t0, 1)}


def finish(rows, out):
    rows.sort(key=lambda r: (r["code"], r["basis"], r["T"], r["p"]))
    zero = {(r["code"], r["basis"], r["T"]): 1 - r["best"] / r["one kind"] for r in rows if r["p"] < 1e-5}
    for r in rows:
        r["share"] = 1 - r["best"] / r["one kind"]
        z = zero.get((r["code"], r["basis"], r["T"]))
        if r["p"] > 1e-5 and z:
            r["m"] = -math.log(r["share"] / z) / r["p"]
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    res = []
    if sys.argv[2] == "--join":
        res = [json.loads(z) for f in sys.argv[3:] for z in open(f, encoding="utf-8")]
        finish(res, sys.argv[1])
    else:
        sys.path.insert(0, sys.argv[2])
        for c, b, rounds in PLAN:
            for noise in NOISE:
                res.append(point(c, b, rounds, noise))
                print(res[-1], flush=True)
                finish(res, sys.argv[1])
    for r in res:
        if "m" in r:
            print("%s %s T=%d p=%g: one kind over best %.4f, share %.4f, m %.1f" % (r["code"], r["basis"], r["T"], r["p"], r["one kind"] / r["best"], r["share"], r["m"]))
