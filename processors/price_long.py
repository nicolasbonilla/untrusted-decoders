#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
price_long.py -- one number for an experiment of any length.  A long experiment is a row of nearly independent places; place i has a difference D_i of
weights, wrong with odds exp(-a |D_i|).  The answer is one bit, so the difference of the whole experiment is  D = (product of signs) min_i |D_i|.
With the law of one place, C(x) = (errors per place) exp(-a x / 2)  for the errors with |D_i| > x, and M = -ln(1 - 2 P) / 2 the expected number of
errors of matching in the whole experiment (P: its error rate):

    P(wrong | |D| = x) = [1 - tanh(a x / 2) exp(-2 M exp(-a x / 2))] / 2                 (calibration of the difference; the only free number is a)
    expected number of places spoilt by the worst decoder behind margin g / M = exp(a g / 2)                              (price per unit of time)

The number a is fitted on the shots with an even number, the price is measured on the others.

    python price_long.py OUT      (from runs/output)
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_law as L                                                                                   # noqa: E402

G = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]


def curve(a, M, x):
    return (1 - np.tanh(a * x / 2) * np.exp(-2 * M * np.exp(-a * x / 2))) / 2


def fit(x, y, M, long=True):
    order = np.argsort(x)
    x, y = x[order], y[order]
    m = min(400, max(20, len(x) // 200))
    ix = np.array_split(np.arange(len(x)), m)
    X = np.array([x[i].mean() for i in ix])
    N = np.array([len(i) for i in ix], float)
    Y = np.array([y[i].sum() for i in ix], float)

    def cost(a):
        q = np.clip(curve(a, M if long else 0.0, X), 1e-12, 1 - 1e-12)
        return -np.sum(Y * np.log(q) + (N - Y) * np.log(1 - q))
    A = np.linspace(0.2, 2.0, 91)
    for _ in range(3):
        c = [cost(a) for a in A]
        i = int(np.argmin(c))
        best = A[i]
        A = np.linspace(best - (A[1] - A[0]), best + (A[1] - A[0]), 41)
    h = 0.01
    curv = (cost(best + h) - 2 * cost(best) + cost(best - h)) / h ** 2
    q = np.clip(curve(best, M if long else 0.0, X), 1e-12, 1 - 1e-12)
    dev = np.where(Y > 0, Y * np.log(np.maximum(Y, 1e-9) / (N * q)), 0) + np.where(N > Y, (N - Y) * np.log(np.maximum(N - Y, 1e-9) / (N * (1 - q))), 0)
    return float(best), 1 / math.sqrt(max(curv, 1e-9)), float(2 * dev.sum() / (m - 1))


def analyse(D):
    even, odd = D[::2], D[1::2]
    wrong = lambda v: float((v < 0).sum() + 0.5 * (v == 0).sum()) / len(v)
    Pe, P = wrong(even), wrong(odd)
    y = (even < 0) + 0.5 * (even == 0)
    a, sa, chi = fit(np.abs(even), y, -0.5 * math.log(max(1 - 2 * Pe, 1e-9)))
    a1, _, chi1 = fit(np.abs(even), y, 0.0, long=False)
    n, M = len(odd), -0.5 * math.log(max(1 - 2 * P, 1e-9))
    r = {"shots": int(len(D)), "P": P, "slope": a, "slope_error": sa, "misfit": chi, "global_slope": a1, "global_misfit": chi1, "price": {}, "law": {}, "error": {}}
    for g in G:
        W = float((odd < g).sum() + 0.5 * (odd == g).sum()) / n
        V = -math.log(max(1 - W, 1e-9))
        r["price"][str(g)], r["law"][str(g)] = V / M, math.exp(a * g / 2)
        dVdW, dMdP = 1 / (1 - W), 1 / max(1 - 2 * P, 1e-9)
        dp, dw = dVdW / V - dMdP / M, dVdW / V
        r["error"][str(g)] = (V / M) * math.sqrt((dp ** 2 * P + dw ** 2 * max(W - P, 0)) / n)
    return r


def main(a):
    res = []
    print("%-42s %-5s %6s  %s  price per unit of time / exp(a g / 2)" % ("", "w", "P", "local slope (misfit) global slope (misfit)"))
    for (name, key), D in L.groups().items():
        D = np.concatenate(D)
        r = analyse(D)
        r.update(name=name, weights=key)
        res.append(r)
        print("%-42s %-5s %6.4f  %5.3f(%2.0f) (%6.1f)  %5.3f (%6.1f) " % (name, key[:5], r["P"], r["slope"], 1000 * r["slope_error"], r["misfit"], r["global_slope"], r["global_misfit"]), " ".join("%5.2f/%5.2f" % (r["price"][str(g)], r["law"][str(g)]) for g in (0.5, 1.0, 2.0, 3.0, 4.0)))
    json.dump({"margins": G, "groups": res}, open(a[1], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
