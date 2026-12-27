#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trust_frontier.py -- what a liar can spoil against what nobody can mend, in units of the error of matching, per unit of time; no parameter.

For the margin g:  spoilt(g) = -ln(1 - P(D <= g)),  P(D <= g): the worst decoder behind the check is wrong;
                   lost(g)   = -ln(1 - 2 P(D < -g) / P(|D| > g)) / 2,  errors in shots whose every place is closed: no decoder may mend them;
                   own       = -ln(1 - 2 P(D < 0)) / 2,  errors of matching.
The square-root law says   (spoilt / own) (lost / own) = 1   for every g, for every code, noise, distance and duration.

    python trust_frontier.py OUT      (from runs/output)
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_law as L                                                                                   # noqa: E402

G = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]


def rates(D):
    n = len(D)
    le = lambda x: float((D < x).sum() + 0.5 * (D == x).sum()) / n
    P = le(0.0)
    own = -0.5 * math.log(1 - 2 * P)
    r = {"shots": n, "P": P, "spoilt": [], "lost": [], "errors_beyond": []}
    for g in G:
        W, B = le(g), le(-g)
        closed = 1 - (W - B)
        r["spoilt"].append(-math.log(max(1 - W, 1e-12)) / own)
        r["lost"].append(-0.5 * math.log(max(1 - 2 * B / closed, 1e-12)) / own if B else None)
        r["errors_beyond"].append(int(round(B * n)))
    return r


def unseen():
    out = {}
    for f in sorted(glob.glob("law-syc-fast/syc5_*.npz") + glob.glob("law-syc-fast2/syc5_*.npz")):
        m = re.search(r"syc_d(\d)_\d_\d_[XZ]_(\d+)_", f)
        z = np.load(f, allow_pickle=False)
        obs, c0, c1 = z["obs"].astype(int), z["cost_0"].astype(float), z["cost_1"].astype(float)
        out.setdefault("processor of 2022, d=5, %s cycles" % m.group(2), []).append(np.where(obs == 0, c1 - c0, c0 - c1))
    return {(k, "conditional"): v for k, v in out.items()}


def main(a):
    res = []
    allg = dict(L.groups())
    allg.update(unseen())
    for (name, key), D in allg.items():
        r = rates(np.concatenate(D))
        r.update(name=name, weights=key)
        res.append(r)
    json.dump({"margins": G, "groups": res}, open(a[1], "w", encoding="utf-8"), indent=1)
    good = [r for r in res if r["P"] * r["shots"] >= 300]
    for title, sel in (("distance 5 and more", [r for r in good if "d=3" not in r["name"]]), ("distance 3", [r for r in good if "d=3" in r["name"]])):
        print("==", title, len(sel), "groups;  spoilt x lost (in units of matching's error, per unit of time)")
        for i, g in enumerate(G):
            if g not in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
                continue
            q = [(r["spoilt"][i] * r["lost"][i], r["spoilt"][i], r["lost"][i]) for r in sel if r["lost"][i] and r["errors_beyond"][i] >= 50]
            v = np.array([x[0] for x in q])
            print("   margin %.1f  %3d groups  spoilt median %.2f  lost median %.2f  product: median %.3f, nine tenths %.3f to %.3f" % (g, len(q), np.median([x[1] for x in q]), np.median([x[2] for x in q]), np.median(v), *np.percentile(v, [5, 95])))
    for n in ("processor A, d=7, 13 cycles", "processor A, d=7, 70 cycles", "processor A, d=5, 50 cycles", "processor of 2022, d=5, 9 cycles", "processor of 2022, d=5, 25 cycles", "simulated, 0.5 %, d=9, 50 cycles", "simulated, 0.6 %, d=13"):
        for r in res:
            if r["name"] == n and r["weights"] == "conditional":
                print("%-36s" % n, " ".join("%.2f*%.2f=%.2f" % (r["spoilt"][i], r["lost"][i], r["spoilt"][i] * r["lost"][i]) for i in (3, 5, 7, 9, 11) if r["lost"][i]))


if __name__ == "__main__":
    main(sys.argv)
