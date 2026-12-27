#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tie_device.py -- the law of tie_law.py on recorded runs of a processor: what the joint gap J and matching (gap D) lose to the exact odds L of a noise model, counted, and from the runs in which they
are undecided.  And the mean of two gaps: errors of (M1 + M2)/2 over the geometric mean of the errors of M1 and M2, against exp(-v/32), v the variance of M1 - M2 where the mean is a tie.

    python tie_device.py OUT.json NAME=FILES[,FILES...] ...  [--pair NAME1 NAME2]        FILES: patterns of the files *_dev_*.npz (device_odds.py, device_learn.py); a pair must hold the same runs
"""
import glob
import json
import math
import sys

import numpy as np

half = lambda x: (x < 0) + .5 * (x == 0)                                          # noqa: E731


def load(pattern):
    out = {k: [] for k in ("D", "J", "L", "run", "file")}
    for i, f in enumerate(sorted(g for p in pattern.split(",") for g in glob.glob(p) if not g.endswith("_noise.npz"))):
        z = np.load(f, allow_pickle=False)
        s = 1.0 - 2.0 * z["truth"]
        if half(s * z["J"]).mean() > .5:                                          # sign of the truth: +
            s = -s
        for k in ("D", "J", "L"):
            out[k].append(s * z[k].astype(float))
        out["run"].append(z["run"]); out["file"].append(np.full(len(s), i))
    a = {k: np.concatenate(v) for k, v in out.items()}
    a["odds"] = ~np.isnan(a["L"])                                                 # infinite: one answer had no explanation left within the width of the sweep; the other answer is given
    a["L"] = np.where(a["odds"], np.clip(a["L"], -30, 30), a["J"])
    return a


def boot(f, n, times=200):
    r = np.random.default_rng(5)
    x = [f(r.integers(n, size=n)) for _ in range(times)]
    return float(np.std(x))


def one(a):
    L, n = a["L"], len(a["L"])
    e = half(L)
    q = {"runs": n, "with odds": int(a["odds"].sum()), "errors": {"L": float(e.sum()), "J": float(half(a["J"]).sum()), "D": float(half(a["D"]).sum())}}
    u = np.abs(L)
    for name, h in (("J", .5), ("D", .5)):
        M, x = a[name], half(a[name])
        t = np.abs(M) <= h
        w = np.cosh(M[t] / 2) / np.cosh(L[t] / 2)
        q[name] = {"counted": float(x.sum() / e.sum()), "counted.se": float(x.sum() / e.sum() * math.sqrt(((x / x.sum() - e / e.sum()) ** 2).sum())),
                   "ties": int(t.sum()), "loss": float(1 / w.mean()), "se": float(w.std() / math.sqrt(t.sum()) / w.mean() ** 2)}
    s = (u > .5) & (u < 4)                                                        # the unit of the odds on the machine: logarithm of the measured odds per unit of L
    a_ = 1.0
    for _ in range(60):
        p = 1 / (1 + np.exp(a_ * u[s]))
        a_ += ((p - (L[s] < 0)) * u[s]).sum() / (p * (1 - p) * u[s] ** 2).sum()
    q["unit"] = float(a_)
    return q


def pair(a, b, h=1.0):
    assert (a["run"] == b["run"]).all() and (a["file"] == b["file"]).all()
    x, y = a["L"], b["L"]
    e1, e2, em = half(x), half(y), half(x + y)
    gain = em.sum() / math.sqrt(e1.sum() * e2.sum())
    t = np.abs(x + y) / 2 <= h
    v = float(((x - y)[t] ** 2).mean() - (x - y)[t].mean() ** 2)
    return {"runs": len(x), "errors": [float(e1.sum()), float(e2.sum())], "mean": float(em.sum()), "gain": float(gain), "gain.se": float(gain * math.sqrt(((em / em.sum() - e1 / (2 * e1.sum()) - e2 / (2 * e2.sum())) ** 2).sum())),
            "ties": int(t.sum()), "variance": v, "law": math.exp(-v / 32)}


def main():
    args = sys.argv[2:]
    pairs = []
    while "--pair" in args:
        i = args.index("--pair")
        pairs.append(args[i + 1:i + 3])
        del args[i:i + 3]
    S = {x.split("=", 1)[0]: load(x.split("=", 1)[1]) for x in args}
    out = {"sets": {k: one(a) for k, a in S.items()}, "pairs": {"%s + %s" % (p, q): pair(S[p], S[q]) for p, q in pairs}}
    for k, r in out["sets"].items():
        print("%-26s %d runs, errors L %.0f J %.0f D %.0f | J: %.3f(%.0f) counted, %.3f(%.0f) from %d ties | D: %.3f(%.0f) counted, %.3f(%.0f) from %d ties | unit %.2f" % (
            k, r["runs"], r["errors"]["L"], r["errors"]["J"], r["errors"]["D"], r["J"]["counted"], 1e3 * r["J"]["counted.se"], r["J"]["loss"], 1e3 * r["J"]["se"], r["J"]["ties"],
            r["D"]["counted"], 1e3 * r["D"]["counted.se"], r["D"]["loss"], 1e3 * r["D"]["se"], r["D"]["ties"], r["unit"]))
    for k, r in out["pairs"].items():
        print("%-26s errors %s, mean of the two %.0f: %.4f(%.0f), law %.4f (v = %.2f, %d ties)" % (k, r["errors"], r["mean"], r["gain"], 1e4 * r["gain.se"], r["law"], r["variance"], r["ties"]))
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
