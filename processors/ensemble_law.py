#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ensemble_law.py -- the square-root law with another judge: D = mean signed difference of an ensemble of matchings (run law-ens) instead of
the difference of two weights.  Counts only.  Guesses EL1 to EL4: log, 2026-12-24, entry 276, written before this program was run.

usage: python -I -X utf8 -B ensemble_law.py FOLDER OUT.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edge_average as EA                                                     # noqa: E402

GS = (1.0, 2.0, 3.0, 4.0, 5.0)


def curve(D, g):
    n = len(D)
    lo, hi = float((D < -g).sum() + .5 * (D == -g).sum()) / n, float((D < g).sum() + .5 * (D == g).sum()) / n
    return hi, lo                                                            # worst, best


def study(D, rng):
    n, P = len(D), curve(D, 0.0)[0]
    blocks, r = np.array_split(rng.permutation(n), 10), {"shots": n, "errors": float(P * n), "points": []}

    def two(E, g):
        q = EA.point(E, g)
        return None if q is None else (math.log(q[0]), math.log(q[1]))
    for g in GS:
        q = two(D, g)
        if q is None:
            continue
        jk = np.array([x for x in (two(np.delete(D, b), g) for b in blocks) if x is not None])
        v = np.array([q[1] - q[0] / 2, 2 * q[1] / g])                         # ln(y / sqrt x) and the slope from harm and benefit
        w = np.stack([jk[:, 1] - jk[:, 0] / 2, 2 * jk[:, 1] / g], axis=1)
        e = np.sqrt(0.9 * ((w - w.mean(axis=0)) ** 2).sum(axis=0))
        W, B = curve(D, g)
        r["points"].append({"g": g, "edge": math.exp(q[0]), "average": math.exp(q[1]), "log ratio": float(v[0]), "log ratio error": float(e[0]), "slope": float(v[1]), "slope error": float(e[1]), "worst": W * n, "best": B * n})
    return r


def main(a):
    rng, G = np.random.default_rng(11), {}
    for f in sorted(glob.glob(os.path.join(a[0], "en[lqr]_d[57]_at_*.npz"))):
        z, name = np.load(f, allow_pickle=False), os.path.basename(f)[:-4].split("_", 1)[1]
        sign = 1.0 - 2.0 * z["obs"].astype(np.float64)
        G.setdefault("d%s_c%s" % (name[1], name.split("_")[-1]), []).append((sign * z["base"].astype(np.float64), sign[None] * z["m0.7"].astype(np.float32)))
    out = {}
    for k, v in sorted(G.items()):
        base, M = np.concatenate([x[0] for x in v]), np.concatenate([x[1] for x in v], axis=1)
        out[k] = {"matching": study(base, rng), "members": {}}
        for m in (1, 3, 9, 17, 33, 65):
            if m <= len(M) and (m == len(M) or k == "d5_c13"):
                out[k]["members"][str(m)] = study(M[:m].mean(axis=0).astype(np.float64), rng)
        # the margin of the ensemble at which its worst decoder errs as often as behind matching at g = 3
        D, W3, B3 = np.sort(M.mean(axis=0).astype(np.float64)), *[x * len(base) for x in curve(base, 3.0)]
        g = float(D[min(int(round(W3)), len(D) - 1)])
        out[k]["equal worst"] = {"margin": g, "worst": W3, "best behind matching": B3, "best behind the ensemble": curve(D, g)[1] * len(D)}
        out[k]["equal worst"]["ratio"] = out[k]["equal worst"]["best behind the ensemble"] / B3
        for w, r in [("matching", out[k]["matching"])] + [("%s members" % m, r) for m, r in out[k]["members"].items()]:
            print("%-7s %-11s errors %7.0f " % (k, w, r["errors"]), "  ".join("g=%g: x %5.1f y/rt %.3f(%.0f) a %.3f(%.0f)" % (p["g"], p["edge"], math.exp(p["log ratio"]), 1e3 * p["log ratio error"], p["slope"], 1e3 * p["slope error"]) for p in r["points"][:4]))
        print("        equal worst error:", {q: round(x, 3) for q, x in out[k]["equal worst"].items()})
    pool = {}
    for which in ("matching", "ensemble"):
        for g in GS:
            pts = [p for k in out for p in (out[k]["matching"] if which == "matching" else out[k]["members"][max(out[k]["members"], key=int)])["points"] if p["g"] == g]
            w = np.array([1 / p["log ratio error"] ** 2 for p in pts])
            m = float((w * [p["log ratio"] for p in pts]).sum() / w.sum())
            pool["%s g=%g" % (which, g)] = [math.exp(m), math.exp(m) * float(w.sum() ** -.5)]
    print("POOLED y / sqrt(x):", {k: "%.3f(%.0f)" % (v[0], 1e3 * v[1]) for k, v in pool.items()})
    e = {g: pool["ensemble g=%d" % g][0] for g in (1, 2, 3, 4)}
    s = {k: ([p["slope"] for p in out[k]["members"][max(out[k]["members"], key=int)]["points"] if p["g"] == 3][0], [p["slope"] for p in out[k]["matching"]["points"] if p["g"] == 3][0]) for k in out}
    m5 = [(int(m), [p for p in r["points"] if p["g"] == 3][0]) for m, r in sorted(out["d5_c13"]["members"].items(), key=lambda q: int(q[0]))]
    G4 = {
        "EL1": (all(.92 <= x <= 1.04 for x in e.values()), e),
        "EL2": (all(.80 <= x <= .90 and x - y >= .05 for x, y in s.values()), s),
        "EL3": (all(p[1]["slope"] < q[1]["slope"] for p, q in zip(m5, m5[1:])) and all(.90 <= math.exp(p[1]["log ratio"]) <= 1.06 for p in m5), [(m, round(p["slope"], 3), round(math.exp(p["log ratio"]), 3)) for m, p in m5]),
        "EL4": (all(.65 <= out[k]["equal worst"]["ratio"] <= .90 for k in out), {k: round(out[k]["equal worst"]["ratio"], 3) for k in out}),
        "AGAINST (HOLDS = met)": (any(abs(e[g] - 1) > .15 for g in (1, 2, 3)), e)}
    for k, (ok, x) in G4.items():
        print("  %-22s %s  %s" % (k, "HOLDS" if ok else "FAILS", x))
    json.dump({"groups": out, "pooled": pool, "guesses": {k: [bool(ok), x] for k, (ok, x) in G4.items()}}, open(a[1], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
