#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tie_law.py -- what a decoder loses to the best possible one, from the runs in which its gap is a tie.

Give every record of events the weight g = sqrt(Pr(record, answer 0) Pr(record, answer 1)).  With the exact odds L the two answers have the probabilities g e^{L/2} and g e^{-L/2}.  Let a decoder have the
gap M = L + N, in units in which its odds are e^M, and suppose that near the tie (i) g has the same density at every L and (ii) the law of N does not depend on L.  Then the best decoder errs with
probability  int G e^{-|L|/2} dL = 4 G  and the decoder with  E_N int G e^{-L sign(L + N)/2} dL = 4 G E[cosh(N/2)]:

     P_M / P_best = E[cosh(N/2)]                       = exp(s^2/8) if N is normal with variance s^2.                                    (1)

Where the gap has the value m the law of L is that of m - N, so the same number is a mean over the runs of any narrow band of the gap, whatever their truth is:

     P_best / P_M = E[ cosh(M/2) / cosh(L/2) | M = m ]     for every m, and so for the runs in which the decoder is undecided, m = 0.    (2)

(iii) The odds of the answer at M = m are e^m E[e^{-N/2}] / E[e^{N/2}] = e^m if N is symmetric: the gap stays calibrated, however large its noise is.
(v) 1/cosh(x/2) >= exp(-x^2/8) and Jensen's inequality turn (2) into P_M / P_best <= exp(S^2/8), S^2 the mean square of L at a tie, as the ties occur ("S2"; "s2" has the weight g).  No law of the noise is
needed: a decoder that is right to S = 0.62 in the logarithm of the odds at its ties loses at most 5 %.
(iv) The mean of two gaps with normal noise has the noise (N1 + N2)/2, so  P_mean / sqrt(P_1 P_2) = exp(-v/32), v the variance of M1 - M2: the gain needs no knowledge of the best decoder.

This program tests (2) for J, for its two parts D and T (inner.py: J = (T + D)/2), and (iv) for these two, on every stored set of critical runs with exact odds.  Weights of the runs as in limit_read.py.

    python tie_law.py OUT.json VALUES.json[,VALUES.json...] FILE_two_0.npz ...        VALUES: output of limit_read.py for the same files (losses with all runs); "-": made here
"""
import json
import math
import sys

import numpy as np

import limit_read as LR

PARTS, BANDS = 20, ((0, .5), (.5, 1), (1, 2), (2, 3), (3, 4))


def gather(paths):
    pts = {}
    for path in paths:
        z = np.load(path, allow_pickle=False)
        if "L" not in z.files:
            continue
        pt = json.loads(str(z["point"]))
        pts.setdefault((pt["code"], pt["basis"], pt["p"], pt["d"], pt["T"]), []).append((pt["G"], {k: z[k] for k in ("D", "J", "T", "L", "V", "pairs", "scale")}, path))
    return pts


def mean(y, x):
    return float((y * x).sum() / y.sum()) if len(y) else float("nan")


def at_tie(M, L, w, h, part):
    """quantity (2) and the moments of L where |M| <= h"""
    s = np.abs(M) <= h
    x, y, b = L[s], w[s], part[s]
    if s.sum() < 50:
        return None
    sech = 1 / np.cosh(np.clip(x, -120, 120) / 2)
    q = sech * np.cosh(M[s] / 2)
    m = mean(y, q)
    jk = [mean(y[b != k], q[b != k]) for k in range(PARTS)]
    se = math.sqrt((PARTS - 1) / PARTS * sum((k - m) ** 2 for k in jk))
    g = y * sech
    s2, s4 = mean(g, x ** 2), mean(g, x ** 4)
    return {"runs": int(s.sum()), "loss": 1 / m, "se": se / m ** 2, "s2": s2, "kurtosis": s4 / s2 ** 2, "normal": math.exp(s2 / 8), "S2": mean(y, x ** 2)}


def band(M, L, w, lo, hi):
    """the same number from another band of the gap"""
    s = (np.abs(M) > lo) & (np.abs(M) <= hi)
    return 1 / mean(w[s], np.cosh(M[s] / 2) / np.cosh(np.clip(L[s], -120, 120) / 2)) if s.sum() >= 50 else None


def slope(M, L, w, lo, hi):
    """logarithm of the odds per unit of M, from the exact odds: runs with lo < |M| <= hi"""
    s = (np.abs(M) > lo) & (np.abs(M) <= hi)
    if s.sum() < 50:
        return None
    y, x = w[s], np.sign(M[s]) * L[s]
    right = (y / (1 + np.exp(-np.clip(x, -60, 60)))).sum()
    return float(math.log(right / (y.sum() - right)) / mean(y, np.abs(M[s])))


def show(X):
    return " ".join("%.2f" % x if x else "--" for x in X)


def main():
    out_path, values, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    if values == "-":
        V = LR.read(paths)
    else:
        V = [r for f in values.split(",") for r in json.load(open(f, encoding="utf-8"))]
    V = {(r["code"], r["basis"], r["p"], r["d"], r["T"]): r for r in V}
    res = []
    for key, files in sorted(gather(paths).items()):
        code, basis, p, d, T = key
        a = {k: np.concatenate([z[k] for _g, z, _f in files]).astype(np.float64) for k in ("D", "J", "T", "L", "V")}
        E = np.zeros(len(a["D"]))
        for G, z, _f in files:
            E += np.where(a["D"] <= G + 1e-6, float(z["pairs"]) / float(z["scale"]), 0.0)
        top = max(G for G, _z, _f in files)
        q = (a["V"] > 0) & (np.abs(a["D"]) <= top + 1e-6)
        D, J, T_ = a["D"][q], a["J"][q], a["T"][q]
        L, w = np.where(np.isfinite(a["L"][q]), a["L"][q], J), (a["V"] / E)[q]
        part = np.random.default_rng(3).integers(PARTS, size=len(D))
        r = V.get(key)
        if r is None:
            continue
        v, e = r["value"], r["se"]
        row = {"code": code, "basis": basis, "p": p, "d": d, "T": T, "joint": {"loss": v["J"], "se": e["J"], "tie": at_tie(J, L, w, .5, part), "slope": [slope(J, L, w, lo, hi) for lo, hi in ((0, 1), (1, 2), (2, 3))], "bands": [band(J, L, w, lo, hi) for lo, hi in BANDS]},
               "matching": {"loss": v["P"], "se": e["P"], "tie": at_tie(D, L, w, .26, part), "bands": [band(D, L, w, lo, hi) for lo, hi in BANDS]}}
        # the two halves of J: errors of the sign of T from the same runs; the law of the mean
        c = 1 / (1 + np.exp(-np.clip(L, -60, 60)))                                               # the truth has the sign +
        rate = lambda M: float((w * c * (LR.half(M) + np.exp(-np.clip(L, -60, 60)) * LR.half(-M))).sum())       # noqa: E731, B023
        PT, PD, PJ, PL = rate(T_), rate(D), rate(J), rate(L)
        s = np.abs(J) <= .5
        x = (T_ - D)[s]
        var = mean(w[s], x ** 2)                                                                  # by symmetry the mean of T - D is zero if both truths are counted
        row["mean of two"] = {"T over best, inside": PT / PL, "D over best, inside": PD / PL, "J over best, inside": PJ / PL, "gain": PJ / math.sqrt(PT * PD), "variance": var, "law": math.exp(-var / 32)}
        res.append(row)
        t = row["joint"]["tie"]
        print("%s %s %.4g %% d=%2d | J: %.3f(%.0f), from ties %.3f(%.0f) %+5.1f %%; normal %.3f, s2 %.2f, S2 %.2f, kurt %.1f; bands %s; slopes %s | D: %.2f, ties %s, bands %s | gain %.3f, law %.3f"
              % (code, basis, 100 * p, d, v["J"], 1e3 * e["J"], t["loss"], 1e3 * t["se"], 100 * (t["loss"] / v["J"] - 1), t["normal"], t["s2"], t["S2"], t["kurtosis"], show(row["joint"]["bands"]), show(row["joint"]["slope"]), v["P"],
                 "%.2f" % row["matching"]["tie"]["loss"] if row["matching"]["tie"] else "--", show(row["matching"]["bands"]), row["mean of two"]["gain"], row["mean of two"]["law"]), flush=True)
    off = np.array([r["joint"]["tie"]["loss"] / r["joint"]["loss"] - 1 for r in res])
    print("J: %d points, root mean square %.1f %%, largest %.1f %%" % (len(off), 100 * math.sqrt((off ** 2).mean()), 100 * np.abs(off).max()))
    off = np.array([(r["d"], r["matching"]["tie"]["loss"] / r["matching"]["loss"] - 1) for r in res if r["matching"]["tie"]])
    for lo, hi in ((0, 9), (11, 99)):
        q = off[(off[:, 0] >= lo) & (off[:, 0] <= hi), 1]
        if len(q):
            print("D, d = %d to %d: %d points, root mean square %.1f %%, %.1f to %.1f %%" % (off[(off[:, 0] >= lo), 0].min(), min(hi, off[:, 0].max()), len(q), 100 * math.sqrt((q ** 2).mean()), 100 * q.min(), 100 * q.max()))
    json.dump(res, open(out_path, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
