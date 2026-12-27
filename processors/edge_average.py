#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
edge_average.py -- the square-root law with nothing fitted and no units.  A check opens the shots whose odds against the lightest answer are at most
Gamma to one.  Among the shots at the EDGE of the margin the lightest answer is right x times as often as wrong; among ALL open shots y times.
x is what the last opened shot costs (harm for benefit), y is what an open shot costs on average.  Every code: 1 <= y <= x.  Law of large codes: y = sqrt(x).
Both numbers are counts; the scale of the weights does not matter.  Long experiments: per place, through U, B, M of price_places.py.

    python edge_average.py KEY OUT        (from runs/output)
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_final as F                                                                                 # noqa: E402

GS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
HALF = 0.5


def ub(D, g, n):
    lo, hi = float((D < -g).sum() + 0.5 * (D == -g).sum()) / n, float((D < g).sum() + 0.5 * (D == g).sum()) / n
    c = 1 - (hi - lo)
    if c <= 0 or 1 - 2 * lo / c <= 0:
        return None
    return -math.log(c), -0.5 * math.log(1 - 2 * lo / c)


def point(D, g):
    n = len(D)
    P = float((D < 0).sum() + 0.5 * (D == 0).sum()) / n
    if P >= 0.49 or P == 0:
        return None
    M = -0.5 * math.log(1 - 2 * P)
    a, b, c = ub(D, g - HALF, n), ub(D, g + HALF, n), ub(D, g, n)
    if a is None or b is None or c is None:
        return None
    dH, dG = (b[0] + b[1]) - (a[0] + a[1]), a[1] - b[1]
    H, G = c[0] + c[1] - M, M - c[1]
    if min(dH, dG, H, G) <= 0:
        return None
    return dH / dG, H / G


def main(argv):
    key, out = argv[1], []
    rng = np.random.default_rng(1)
    for (dev, circuit, d, T), v in F.files(key).items():
        D = [x for x in (load(f) for f, load in v) if x is not None]
        if not D:
            continue
        D = np.concatenate(D).astype(np.float64)
        n = len(D)
        P = float((D < 0).sum() + 0.5 * (D == 0).sum()) / n
        if P * n < 200 or P > 0.45:
            continue
        # errors from ten blocks (delete one block at a time)
        perm = rng.permutation(n)
        blocks = np.array_split(perm, 10)
        rec = {"device": dev, "circuit": circuit, "d": d, "T": T, "shots": n, "P": P, "points": []}
        for g in GS:
            q = point(D, g)
            if q is None:
                continue
            lnx, lny = math.log(q[0]), math.log(q[1])
            jk = []
            for b in blocks:
                m = np.ones(n, dtype=bool)
                m[b] = False
                r = point(D[m], g)
                if r is not None:
                    jk.append((math.log(r[0]), math.log(r[1])))
            jk = np.array(jk)
            if len(jk) < 10:
                continue
            e = np.sqrt(0.9 * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
            rec["points"].append({"g": g, "edge": lnx, "edge_error": float(e[0]), "average": lny, "average_error": float(e[1])})
        out.append(rec)
    json.dump({"weights": key, "half_width": HALF, "groups": out}, open(argv[2], "w", encoding="utf-8"), indent=1)
    for lo, hi, dev in ((5, 21, "Google 2024"), (5, 5, "Google 2022"), (5, 5, "IBM"), (5, 21, "simulation"), (3, 3, "Google 2024"), (3, 3, "Google 2022"), (3, 3, "IBM")):
        line = "%-12s d %d-%d: " % (dev, lo, hi)
        for g in (1.0, 2.0, 3.0, 4.0, 5.0):
            pts = [p for r in out if r["device"].startswith(dev) and lo <= r["d"] <= hi for p in r["points"] if p["g"] == g and p["edge_error"] < 0.35 * abs(p["edge"]) and p["average_error"] < 0.2]
            if len(pts) < 2:
                continue
            w = np.array([1 / (p["average_error"] ** 2 + 0.25 * p["edge_error"] ** 2) for p in pts])
            r = np.array([p["average"] - 0.5 * p["edge"] for p in pts])
            m = float((w * r).sum() / w.sum())
            line += " g=%d: average/root of edge %.3f+-%.3f (edge %.1f, %d sets)" % (g, math.exp(m), math.exp(m) / math.sqrt(w.sum()), math.exp(float(np.median([p["edge"] for p in pts]))), len(pts))
        print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv)
