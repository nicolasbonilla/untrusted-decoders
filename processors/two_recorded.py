#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
two_recorded.py -- two checks on recorded runs of a processor: D from matching with the weights of the deposited noise model (outer check, margin G), J the joint gap of both kinds of events (inner check, margin g).
Where |D| > G the answer of matching stands; elsewhere, where |J| > g, the answer that J prefers; what is open to both is left to the decoder.

    python two_recorded.py OUT.json FOLDER_OR_FILE.npz ...          (files of runs/device_odds.py)

For every group of files (distance, cycles, kind of noise model): errors of matching, of the sign of J, of the exact odds and of the deposited decoders, alone and behind the two checks, and those of the worst and of the
all-knowing decoder there.  Standard errors: the runs are independent, so they are those of a share.
"""
import glob
import json
import os
import sys

import numpy as np

import device_odds_read as DO

MARGINS = ((9.0, 3.0), (9.0, 1.0), (6.0, 3.0), (6.0, 1.0), (99.0, 3.0), (99.0, 1.0), (3.0, 99.0), (1.0, 99.0))


def behind(D, J, right, G, g):
    """errors behind the two checks: (worst, all-knowing, {decoder: errors}, share of open runs); right: {decoder: its answer is right}"""
    shutD, shutJ = np.abs(D) > G, np.abs(J) > g
    free = ~shutD & ~shutJ
    fixed = float((np.where(shutD, DO.wrong(D), DO.wrong(J)) * ~free).sum())
    return fixed + int(free.sum()), fixed, {k: fixed + float(((1.0 - v) * free).sum()) for k, v in right.items()}, float(free.mean())


def main(a):
    files = sorted(sum([glob.glob(os.path.join(x, "*_dev_*.npz")) if os.path.isdir(x) else [x] for x in a[1:]], []))
    groups = {}
    for f in files:
        r = DO.load(f)
        groups.setdefault((r["d"], r["cycles"], r["tag"]), []).append(r)
    out = []
    for (d, c, tag), R in sorted(groups.items()):
        x = DO.join(R)
        D, J, L, n = x["D"], x["J"], x["L"], len(x["D"])
        own = np.where(np.isnan(L), J, L)                                              # the exact odds, the sign of J where they were not asked
        right = {"odds": 1.0 - DO.wrong(own), "joint": 1.0 - DO.wrong(J)}
        right.update({k: v.astype(float) for k, v in x["said"].items()})
        r = {"d": d, "cycles": c, "tag": tag, "runs": n, "matching": float(DO.wrong(D).sum()), "alone": {k: float((1.0 - v).sum()) for k, v in right.items()}, "behind": {}}
        for G, g in MARGINS:
            w, b, z, o = behind(D, J, right, G, g)
            r["behind"]["G%g g%g" % (G, g)] = {"worst": w, "all-knowing": b, "open": o, "decoders": z}
        out.append(r)
        q = r["behind"]["G9 g3"]
        print("d=%d, %d cycles, %s: %d runs; matching %.0f, sign of J %.0f, odds %.0f" % (d, c, tag, n, r["matching"], r["alone"]["joint"], r["alone"]["odds"]))
        for k, q in r["behind"].items():
            print("    %-8s open %.2f %%, worst %.0f (%.2f of matching, %.2f of J), all-knowing %.0f, %s" % (k, 100 * q["open"], q["worst"], q["worst"] / r["matching"], q["worst"] / r["alone"]["joint"], q["all-knowing"],
                                                                                                             {k: round(v) for k, v in q["decoders"].items()}))
    json.dump(out, open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
