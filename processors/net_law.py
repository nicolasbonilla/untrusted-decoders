#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
net_law.py -- where does a decoder err that no check holds?  Its errors in runs in which matching is right, by the gap D of matching.

Seen in the critical runs of law-drawn-1, -2, -4 (December 26, 2026): the share of the runs with the gap D that a released network loses falls like q0 exp(-beta D), with one beta for D from 0 to 20.  The number of runs
with the gap D grows like exp(D / 2) near a tie (that is the square-root law), later more slowly, like the bell with variance 2 m around m that Eq. (probit) of the paper has: P = Phi(-sqrt(m / 2)).  So

    errors / errors of matching = (errors at D < 0) + q0 / P * integral of exp(-beta D) N(D; m, 2 m) dD ,     and most of them lie at D = m (1 - 2 beta), where matching is sure, if beta < 1/2.

    python net_law.py OUT.json drawn_read.json [G p d]...       fits q0 and beta for every decoder and point; for the triples also what lies below the gap G
Fit: expected numbers of errors in bins of one unit of D (Poisson likelihood; the weight of an error in a bin from the drawn runs).
"""
import json
import math
import sys

import numpy as np
from scipy.stats import norm


def bell(P):
    z = -norm.ppf(P)
    m = 2 * z * z
    return m, lambda D: np.exp(-(D - m) ** 2 / (4 * m)) / math.sqrt(4 * math.pi * m) / P


def fit(by, P, top):
    """by: {floor(D): (errors per unit of D over P, standard error)}; returns q0, beta, their covariance (ln q0, beta), chi^2, degrees of freedom"""
    m, f = bell(P)
    k = np.array([k for k in range(0, int(top)) if k in by])
    D, v, e = k + .5, np.array([by[i][0] for i in k]), np.array([by[i][1] for i in k])
    F, ok = f(D), v > 0
    if ok.sum() < 3:
        return None
    unit = np.where(ok, e ** 2 / np.where(ok, v, 1), np.nan)                          # what one error in this bin weighs
    unit = np.interp(D, D[ok], unit[ok])
    y, a, b = v / unit, math.log(v[ok][0] / F[ok][0]), .3
    for _ in range(200):
        x = np.exp(a - b * D) * F / unit
        H = np.array([[x.sum(), -(x * D).sum()], [-(x * D).sum(), (x * D * D).sum()]])
        s = np.linalg.solve(H, [(y - x).sum(), -((y - x) * D).sum()])
        a, b = a + s[0], b + s[1]
        if abs(s).max() < 1e-10:
            break
    return math.exp(a), b, np.linalg.inv(H).tolist(), float(((y - x) ** 2 / np.maximum(x, .5)).sum()), int(len(k) - 2)


def whole(P, q0, beta, G=None, lo=0.0):
    """errors at lo < D < G over those of matching"""
    _m, f = bell(P)
    t = np.linspace(lo, 500 if G is None else G, 4001)
    return float(np.trapezoid(np.minimum(q0 * np.exp(-beta * t), 1) * f(t), t))


def main():
    points = json.load(open(sys.argv[2], encoding="utf-8"))["points"]
    ask = [tuple(float(x) for x in sys.argv[i:i + 3]) for i in range(3, len(sys.argv), 3)]
    out = []
    for r in points:
        m, _f = bell(r["P"])
        for n, x in r["decoders"].items():
            if n == "plain" or x["up to"] < 8:
                continue
            by = {int(a): (v, e) for a, v, e in x["by D"]}
            z = fit(by, r["P"], x["up to"])
            if z is None:
                continue
            q0, b, C, chi, dof = z
            left = sum(v for a, (v, _e) in by.items() if a < 0)
            rng = np.random.default_rng(1)
            L = np.linalg.cholesky(np.array(C) + 1e-15 * np.eye(2))
            some = [whole(r["P"], math.exp(math.log(q0) + u), b + v) for u, v in (L @ rng.standard_normal((2, 200))).T]
            rec = {"code": r["code"], "basis": r["basis"], "p": r["p"], "d": r["d"], "decoder": n, "P": r["P"], "m": m, "up to": x["up to"], "q0": q0, "beta": b, "beta.se": math.sqrt(C[1][1]), "chi2": chi, "dof": dof,
                   "D<0": left, "0<D<up to, found": sum(v for a, (v, _e) in by.items() if a >= 0), "0<D<up to, law": whole(r["P"], q0, b, x["up to"]), "whole": left + whole(r["P"], q0, b),
                   "whole.range": [left + float(np.quantile(some, .16)), left + float(np.quantile(some, .84))], "most at D": m * (1 - 2 * b)}
            for G, p, d in ask:
                if abs(p - r["p"]) < 1e-9 and d == r["d"]:
                    rec["below %g" % G] = left + whole(r["P"], q0, b, G)
            out.append(rec)
    out.sort(key=lambda r: (r["code"], r["decoder"], r["p"], r["d"]))
    for r in out:
        print("%s %-10s %.2f %% d=%2d: q0 %.3f, beta %.3f(%.0f), chi2 %.0f for %d; whole %.3g (%.3g-%.3g), most at D = %.0f%s" % (
            r["code"], r["decoder"], 100 * r["p"], r["d"], r["q0"], r["beta"], 1e3 * r["beta.se"], r["chi2"], r["dof"], r["whole"], *r["whole.range"], r["most at D"], "".join("; %s: %.3g" % (k, v) for k, v in r.items() if k.startswith("below"))))
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
