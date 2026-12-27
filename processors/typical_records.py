#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
typical_records.py -- how likely is the record of an ordinary run?  For Theorem 1 of the paper: a test that asks N questions says nothing below about 1/N if nearly all records are rarer than that.

    python typical_records.py OUT.json CODE_FOLDER CODE:D:P:RUNS:WIDTH ...

For runs sampled from the circuit (basis X, d rounds) the probability mu(y) of the whole record is the sum over all explanations with either answer, from the sweep of full_odds.py, times the
probability of no fault.  T_m is the mean of |pi_0 - pi_1| over the runs with mu(y) <= m: the error that can be hidden in records that are rarer than m.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[2])
import exact_draw as ED                                                               # noqa: E402
import full_odds as FO                                                                # noqa: E402

LEVELS = [10, 12, 14, 16, 18, 20, 25, 30, 40]


def point(code, d, p, n, width, seed=11):
    pt = {"code": code, "d": d, "T": d, "basis": "X", "p": p, "unit": 0.5 if code == "ours" else 0.0}
    F = FO.Full(ED.Exact(pt), pt)
    M = F.M if hasattr(F, "M") else ED.Exact(pt)
    base = float(np.log1p(-F.p).sum())
    dets, _obs = M.circuit.compile_detector_sampler(seed=seed).sample(n, separate_observables=True)
    A, B, O, _flip = F.start(dets)
    ln, gap, t = [], [], time.time()
    for i in range(n):
        Z = []
        for a in F.ready(dets[i], A[i], B[i], O[i], None, 9.0):
            bad, size = 1, 1 << 13
            while bad and size <= 1 << 21:
                z, _k, bad = FO._sweep(*a, width, size)
                size *= 8
            Z.append(z if not bad else np.nan)
        ln.append(float(np.logaddexp(*Z) + base)), gap.append(float(abs(Z[0] - Z[1])))
    ln, gap = np.array(ln), np.array(gap)
    ok = np.isfinite(ln)
    x = ln[ok] / np.log(10)
    r = {"code": code, "d": d, "T": d, "basis": "X", "p": p, "runs": n, "without room": int((~ok).sum()), "width": width, "seed": seed, "seconds": time.time() - t, "log10 no fault": base / float(np.log(10)),
         "events per run": float(dets.sum(1).mean()), "log10 median": float(np.median(x)), "log10 90 % below": float(np.quantile(x, .9)), "log10 99 % below": float(np.quantile(x, .99)), "log10 largest": float(x.max()),
         "T": {str(m): float((np.tanh(gap[ok] / 2) * (x <= -m)).mean()) for m in LEVELS}}
    print("%s d=%d p=%g: %d runs (%d without room), %.1f s each; events per run %.1f; log10 of the probability of the record: median %.1f, 90 %% below %.1f, 99 %% below %.1f, largest %.1f; T_m %s" % (
        code, d, p, n, r["without room"], r["seconds"] / n, r["events per run"], r["log10 median"], r["log10 90 % below"], r["log10 99 % below"], r["log10 largest"], " ".join("1e-%s:%.3f" % q for q in r["T"].items())), flush=True)
    return r


if __name__ == "__main__":
    out = []
    for q in sys.argv[3:]:
        c, d, p, n, w = q.split(":")
        out.append(point(c, int(d), float(p), int(n), float(w)))
        json.dump({"points": out}, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
