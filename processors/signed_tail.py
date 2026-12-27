#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
signed_tail.py -- two numbers per margin that multiply from place to place, for any law of the odds, with ties, without a slope:
    G(x) = Pr(|D| > x),      F(x) = E[ sign D ; |D| > x ],
because |D| > x if and only if every place has |D_i| > x, and the sign is the product of the signs.  They hold everything:
    right behind the check for every decoder (1 - W) = (G + F)/2,   errors nobody may mend B = (G - F)/2,   errors of matching P = (1 - F(0))/2.
So -ln G and -ln F are straight lines in the number of cycles, and short experiments predict long ones.  Test: for every device, circuit and
distance the lines are fitted WITHOUT the longest experiment (offset and rate, weighted), and predict its P, W and B.

    python signed_tail.py KEY OUT        (from runs/output)
"""
import collections
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_final as F                                                                                 # noqa: E402

GS = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def tails(D, g):
    n = len(D)
    if g == 0:
        s = np.sign(D)
        f = float(s.mean())
        return (1.0, 0.0), (f, math.sqrt(max(1 - f * f, 1e-12) / n))
    m = np.abs(D) > g
    q = float(m.mean())
    s = np.where(m, np.sign(D), 0.0)
    f = float(s.mean())
    return (q, math.sqrt(q * (1 - q) / n)), (f, math.sqrt(max(q - f * f, 1e-12) / n))


def line(T, y, e, T0):
    """weighted straight line; value and error at T0; chi2 and degrees of freedom of the points used"""
    A = np.stack([np.ones(len(T)), T], axis=1) / e[:, None]
    C = np.linalg.inv(A.T @ A)
    b = C @ (A.T @ (y / e))
    v = np.array([1.0, T0])
    r = (y - b[0] - b[1] * T) / e
    return float(v @ b), float(math.sqrt(v @ C @ v)), float((r * r).sum()), len(T) - 2, b.tolist()


def main(argv):
    key = argv[1]
    G = collections.OrderedDict()
    for (dev, circuit, d, T), v in F.files(key).items():
        if dev.startswith("simulation"):
            continue
        D = [x for x in (load(f) for f, load in v) if x is not None]
        if D:
            G.setdefault((dev, circuit, d), {})[T] = np.concatenate(D).astype(np.float64)
    out = []
    for k, runs in G.items():
        Ts = sorted(t for t in runs if (runs[t] < 0).mean() < 0.45)
        if len(Ts) < 4:
            continue
        rec = {"device": k[0], "circuit": k[1], "d": k[2], "T": Ts, "shots": [len(runs[t]) for t in Ts], "margins": {}}
        T0, use = Ts[-1], Ts[:-1]
        for g in GS:
            a = {t: tails(runs[t], g) for t in Ts}
            r = {}
            for i, name in ((0, "G"), (1, "F")):
                if g == 0 and name == "G":
                    r["G"] = {"predicted": 0.0, "error": 0.0, "measured": 0.0, "measured_error": 0.0}
                    continue
                y = np.array([-math.log(max(a[t][i][0], 1e-9)) for t in use])
                e = np.array([a[t][i][1] / max(a[t][i][0], 1e-9) for t in use])
                p, pe, chi, dof, b = line(np.array(use, float), y, e, T0)
                r[name] = {"predicted": p, "error": pe, "chi2": chi, "dof": dof, "offset": b[0], "rate": b[1], "measured": -math.log(max(a[T0][i][0], 1e-9)), "measured_error": a[T0][i][1] / max(a[T0][i][0], 1e-9)}
            gp, fp, gm, fm = math.exp(-r["G"]["predicted"]), math.exp(-r["F"]["predicted"]), a[T0][0][0], a[T0][1][0]
            r["worst"] = {"predicted": 1 - (gp + fp) / 2, "measured": 1 - (gm + fm) / 2}
            r["beyond"] = {"predicted": (gp - fp) / 2, "measured": (gm - fm) / 2}
            rec["margins"]["%g" % g] = r
        out.append(rec)
        print("%-12s %-15s d=%d  lengths %s -> %d cycles" % (k[0], k[1], k[2], ",".join(map(str, use)), T0))
        print("    chi2/dof " + "  ".join("g%s G %.1f F %.1f" % (g, r["G"]["chi2"] / max(r["G"]["dof"], 1) if "chi2" in r["G"] else 0, r["F"]["chi2"] / max(r["F"]["dof"], 1)) for g, r in rec["margins"].items()))
        print("    worst decoder, predicted/measured: " + "  ".join("g%s %.4f/%.4f" % (g, r["worst"]["predicted"], r["worst"]["measured"]) for g, r in rec["margins"].items()))
        print("    beyond repair, predicted/measured: " + "  ".join("g%s %.4f/%.4f" % (g, r["beyond"]["predicted"], r["beyond"]["measured"]) for g, r in rec["margins"].items()))
    json.dump({"weights": key, "margins": GS, "groups": out}, open(argv[2], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
