#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fourth_processor_tables.py -- tables for the test on the smaller processor of 2024 (standard circuit, 35 samples in time) and the same runs with a second set of weights.
Definitions as in fourth_processor.py: per place M = -ln S(0) / 2, H, G; W/P = 1 + H/M, B/P = 1 - G/M, y = H/G, x = dH/dG.  Guesses Z1 to Z4: log, entry 298.

usage: python -X utf8 -B fourth_processor_tables.py OUT.json FOLDER [FOLDER ...]
"""
import collections
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fourth_processor as FP                                                 # noqa: E402

GS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0)


def read(f, table):
    z = np.load(f, allow_pickle=False)
    a0, gap, ob = z["a0_" + table].astype(np.int8), z["gap_" + table].astype(np.float64), z["obs"].astype(np.int8)
    return np.where(a0 == ob, gap, -gap)


def edge(D, g, rng):
    q = FP.edge(D, g, rng)
    return None if q is None else (q[0][0], q[1][0], q[2], q[0][1], q[1][1])   # ln y - ln x / 2, its error, x, slope 2 ln y / g, its error


def main(a):
    out, folders = a[0], a[1:]
    files, res = collections.defaultdict(list), {}
    for d in folders:
        for f in sorted(glob.glob(os.path.join(d, "g72*_g72_*.npz"))):
            m = re.search(r"_g72_(\d\d)_d(\d)_at_q\d+_\d+_[XZ]_(\d+)\.npz", f)
            files[m.group(1), int(m.group(2)), int(m.group(3))].append(f)
    n = collections.Counter()
    for d in folders:
        for f in glob.glob(os.path.join(d, "*_conditional.json")):
            x = json.load(open(f, encoding="utf-8"))
            for e in x["experiments"]:
                n["experiments", e["d"]] += 1
                n["shots", e["d"]] += e["shots"]
            res.setdefault("not read", []).extend(q[0] for q in x["not_done"])
    res["files"] = {"%s d%d" % k: v for k, v in sorted(n.items())}
    five = sorted({k for k in files if k[1] == 5}, key=lambda k: (k[2], k[0]))
    Ts, Ss = sorted({k[2] for k in five}), sorted({k[0] for k in five})
    for table in ("conditional", "plain"):
        rng = np.random.default_rng(5)
        C, E = {}, {}
        for k in five:
            D = np.concatenate([read(f, table) for f in files[k]])
            C[k] = np.array([FP.costs(D, g) for g in GS])                       # (margins, 3): H, G, M
            E[k] = {g: edge(D, g, rng) for g in (1.0, 2.0, 3.0, 4.0, 5.0)}
            C[k, "n"] = (len(D), float((D < 0).sum() + .5 * (D == 0).sum()))
        def pooled(keys, g, i, j):                                              # noqa: E306
            p = [E[k][g] for k in keys if E[k][g] is not None]
            w = np.array([1 / q[j] ** 2 for q in p])
            return float((w * np.array([q[i] for q in p])).sum() / w.sum()), float(w.sum() ** -.5), float(np.median([q[2] for q in p]))
        def bargain(keys):                                                      # noqa: E306
            H, G, M = np.sum([C[k] for k in keys], axis=0).T
            return H / M, G / M
        r = {"errors": sum(C[k, "n"][1] for k in five), "shots": sum(C[k, "n"][0] for k in five)}
        r["law"] = {"%g" % g: [math.exp(m), math.exp(m) * e, x] for g in (1.0, 2.0, 3.0, 4.0, 5.0) for m, e, x in [pooled(five, g, 0, 1)]}
        r["by length"] = {}
        for T in Ts:
            keys = [k for k in five if k[2] == T]
            h, q = bargain(keys)
            r["by length"][T] = {"shots": sum(C[k, "n"][0] for k in keys), "errors": sum(C[k, "n"][1] for k in keys), "slope": pooled(keys, 3.0, 3, 4)[:2],
                                 "law": {"%g" % g: [math.exp(m), math.exp(m) * e, x] for g in (1.0, 2.0, 3.0, 4.0, 5.0) for m, e, x in [pooled(keys, g, 0, 1)]},
                                 "W/P": (1 + h).tolist(), "B/P": (1 - q).tolist()}
        r["by sample"] = {}
        for s in Ss:
            keys = [k for k in five if k[0] == s]
            h, q = bargain(keys)
            r["by sample"][s] = {"shots": sum(C[k, "n"][0] for k in keys), "errors": sum(C[k, "n"][1] for k in keys), "slope": pooled(keys, 3.0, 3, 4)[:2],
                                 "error per cycle": float(np.mean([FP.per_cycle(C[k, "n"][1] / C[k, "n"][0], k[2]) for k in keys])),
                                 "law": {"%g" % g: [math.exp(m), math.exp(m) * e, x] for g in (1.0, 2.0, 3.0, 4.0, 5.0) for m, e, x in [pooled(keys, g, 0, 1)]},
                                 "W/P": (1 + h).tolist(), "B/P": (1 - q).tolist()}
        h, q = bargain(five)
        r["W/P"], r["B/P"], r["sqrt(WB)/P"] = (1 + h).tolist(), (1 - q).tolist(), np.sqrt((1 + h) * (1 - q)).tolist()
        H, G, _ = np.sum([C[k] for k in five], axis=0).T
        g = np.array(GS)
        xs = np.diff(H) / np.diff(G)                                            # odds at the edge between two margins
        r["x between margins"] = xs.tolist()
        mid = (g[1:] + g[:-1]) / 2
        r["at equal x"] = {}
        for x in (4.0, 9.0):
            gx = float(np.interp(math.log(x), np.log(xs), mid))
            r["at equal x"]["%g" % x] = {"g": gx, "sqrt(WB)/P": float(np.interp(gx, g, r["sqrt(WB)/P"])), "W/P": float(np.exp(np.interp(gx, g, np.log(r["W/P"])))), "B/P": float(np.exp(np.interp(gx, g, np.log(r["B/P"]))))}
        res[table] = r
    a, b = res["conditional"], res["plain"]
    i3 = GS.index(3.0)
    box = {"1": (.95, 1.04), "2": (.95, 1.04), "3": (.92, 1.01), "4": (.88, .99)}
    z1 = {x: b["at equal x"][x]["sqrt(WB)/P"] / a["at equal x"][x]["sqrt(WB)/P"] for x in ("4", "9")}
    R = a["by sample"].values()
    mean = np.array([.5 * math.log(q["W/P"][i3] * q["B/P"][i3]) for q in R])
    half = np.array([.5 * math.log(q["W/P"][i3] / q["B/P"][i3]) for q in R])
    res["margins"] = GS
    res["scores"] = {"Z1": [all(.97 <= q <= 1.03 for q in z1.values()), z1, "fails" if any(not .94 <= q <= 1.06 for q in z1.values()) else ""],
                     "Z2": [all(lo <= b["law"][g][0] <= hi for g, (lo, hi) in box.items()), b["law"]],
                     "Z3": [1.05 <= b["errors"] / a["errors"] <= 1.30, b["errors"] / a["errors"]],
                     "Z4": [bool(mean.std(ddof=1) < half.std(ddof=1) / 3), [float(mean.std(ddof=1)), float(half.std(ddof=1)), float(mean.mean()), float(half.mean())]]}
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    print(res["files"], res["not read"])
    for t in ("conditional", "plain"):
        r = res[t]
        print(t, r["shots"], r["errors"], {g: [round(x, 4) for x in q] for g, q in r["law"].items()}, "slopes", {T: [round(x, 4) for x in q["slope"]] for T, q in r["by length"].items()})
        print("   W/P", np.round(r["W/P"], 3).tolist(), "\n   B/P", np.round(r["B/P"], 3).tolist(), "\n   sqrt(WB)/P", np.round(r["sqrt(WB)/P"], 4).tolist(), "\n   equal x", r["at equal x"])
    for k, q in res["scores"].items():
        print(k, json.dumps(q))


if __name__ == "__main__":
    main(sys.argv[1:])
