#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
limit_again.py -- two checks of the exact odds in the experiments with margins (jobs law-lim-*), for the Supplemental Material.

    python limit_again.py OUT.json RUNS FOLDER [FOLDER ...]

layers   among the runs that got L, in layers of |J|: how many, and in how many the sign of L is not that of J (J: joint gap; beyond |J| = 2.5 only random shares got L)
prices   RUNS runs of every point with |J| <= 4 again, with the best prices of the linear programme in the place of those of the growing regions that the jobs used (widths 9, 11, 13, ... until two agree within 0.05, as there):
         difference of L from the stored one; runs in which either of the two did not get so far are counted apart.  Needs numba.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"))
LAYERS = ((0, 2.5), (2.5, 4), (4, 6), (6, 8), (8, 99))


def layers(files):
    n, k = np.zeros(len(LAYERS), int), np.zeros(len(LAYERS), int)
    for f in files:
        z = np.load(f, allow_pickle=False)
        J, L = np.abs(z["J"]), z["L"]
        has, other = np.isfinite(L), np.sign(L) != np.sign(z["J"])
        for i, (a, b) in enumerate(LAYERS):
            q = has & (J > a) & (J <= b)
            n[i] += q.sum(); k[i] += (q & other).sum()
    return [{"|J|": list(b), "with L": int(x), "other sign": int(y)} for b, x, y in zip(LAYERS, n, k)]


def prices(files, runs):
    import exact_draw as ED
    import full_odds as FO
    rng, out = np.random.default_rng(20261226), []
    for f in files:
        z = np.load(f, allow_pickle=False)
        pt = json.loads(str(z["point"]))
        if pt["G"] > 3 or (pt["d"] >= 15):
            continue
        k = np.flatnonzero(np.isfinite(z["L"]) & (np.abs(z["J"]) <= 4))
        q = rng.choice(k, min(runs, len(k)), replace=False)
        F = FO.Full(ED.Exact(pt), pt)
        F.programme = True
        dets = np.unpackbits(z["dets"][q], axis=1)[:, :int(z["detectors"])]
        got = F.limit(dets)
        old = z["L"][q].astype(float)
        new = np.asarray(got[0], dtype=float)
        # the stored one has the sign of the truth, the new one that of the answer 0: compare with the better of the two signs
        new = np.where(np.abs(new - old) <= np.abs(new + old), new, -new)
        d = np.abs(new - old)
        good = (z["E"][q] <= .05) & (np.asarray(got[1]) <= .05)
        part = 1 / (1 + np.exp(np.abs(old))), 1 / (1 + np.exp(np.abs(new)))             # what the run adds to the error rate of the best possible decoder
        r = {"code": pt["code"], "d": pt["d"], "p": pt["p"], "runs": len(q), "both within 0.05": int(good.sum()), "rms": float(np.sqrt((d[good] ** 2).mean())), "largest": float(d[good].max()), "rms, all": float(np.sqrt((d ** 2).mean())), "largest, all": float(d.max()),
             "best, new over old": float(part[1].sum() / part[0].sum()), "far": [[float(a), float(b), float(e), float(f)] for a, b, e, f, x in zip(old, new, z["E"][q], got[1], d) if x > .3]}
        print({k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
        out.append(r)
    return out


if __name__ == "__main__":
    two = [f for a in sys.argv[3:] for f in sorted(glob.glob(os.path.join(a, "*_two_*.npz")))]
    opened = [f for a in sys.argv[3:] for f in sorted(glob.glob(os.path.join(a, "*_open_*.npz")))]
    res = {"files": len(two), "layers": layers(two)}
    for r in res["layers"]:
        print(r)
    if int(sys.argv[2]):
        res["prices"] = prices(opened, int(sys.argv[2]))
    json.dump(res, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
