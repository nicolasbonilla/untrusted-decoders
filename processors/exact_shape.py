#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exact_shape.py -- the shape of the doubts from exact odds: how distance irons h out, and the curve of one more qubit against its closed form.

Reads the sums of the runs law-exact-s and law-exact-c (runs/exact_odds.py): for every draw of the error rates P, W and B at the margins 0.5, 1, 1.5, 2, 3, 4, 5, 6.
  h      W - P = int e^(x/2) h dx and P - B = int e^(-x/2) h dx over the open runs; between two margins the geometric mean of the two estimates of a constant h, divided by the mean of
         h over 0 <= x <= 1; mean and standard deviation over the draws
  curve  P_+(p) = (1 - p) B + p W at the margin (1 - p)/p, divided by the closed form (1 - p) Phi(-z - t) + p Phi(-z + t), z = |Phi^-1(P)|, t = ln[(1 - p)/p] / 2z: largest deviation
The same for the strips of 13 to 81 columns under circuit noise (theory/long_codes.jsonl, right table).

usage: python exact_shape.py OUT.json surface_exact.json color_exact.json long_codes.jsonl
"""
import json
import math
import sys
from statistics import NormalDist

N = NormalDist()
Phi = lambda x: .5 * math.erfc(-x / math.sqrt(2))                                  # noqa: E731


def shape(P, W, B, m):
    a, b, g0, out = P, P, 0.0, []
    for g, w, c in zip(m, W, B):
        up, dn = (w - a) / (2 * (math.exp(g / 2) - math.exp(g0 / 2))), (b - c) / (2 * (math.exp(-g0 / 2) - math.exp(-g / 2)))
        out.append(math.sqrt(max(up, 0.0) * max(dn, 0.0)))
        a, b, g0 = w, c, g
    k = m.index(1.0) + 1
    unit = sum(h * (g - g0) for h, g, g0 in zip(out[:k], m[:k], [0.0] + m[:k - 1]))
    return [h / unit if unit else None for h in out]


def curve(P, W, B, m):
    z, q = -N.inv_cdf(P), []
    for g, w, b in zip(m, W, B):
        p, t = 1 / (1 + math.exp(g)), g / (2 * z)
        q.append(abs(((1 - p) * b + p * w) / ((1 - p) * Phi(-z - t) + p * Phi(-z + t)) - 1))
    return max(q[:m.index(3.0) + 1]), max(q)


def main(a):
    out = []
    for f in a[2:4]:
        x = json.load(open(f, encoding="utf-8"))
        m = x["margins"]
        for r in x["points"]:
            H, Q = [], []
            for dr in r["draws"]:
                n = sum(b[0] for b in dr["blocks"])
                P = sum(b[1] for b in dr["blocks"]) / n
                W, B = ([sum(b[i][j] for b in dr["blocks"]) / n for j in range(len(m))] for i in (2, 3))
                H.append(shape(P, W, B, m))
                Q.append(curve(P, W, B, m))
            H = [h for h in H if h[0] is not None]
            mean = [sum(h[j] for h in H) / len(H) if H else None for j in range(len(m))]                 # none: no doubt below one at all
            sd = [math.sqrt(sum((h[j] - mean[j]) ** 2 for h in H) / max(1, len(H) - 1)) if H else None for j in range(len(m))]
            out.append({"code": r["code"], "d": r["d"], "p": r["p"], "equal rates": not r["spread"], "draws": len(r["draws"]), "h": mean, "h.sd": sd, "curve off, up to e^3": max(q[0] for q in Q), "curve off": max(q[1] for q in Q)})
            print("%-8s d=%2d %.2f %s  h %s   curve off by at most %.3f up to e^3, %.3f up to e^6" % (r["code"], r["d"], r["p"], "equal " if not r["spread"] else "random", " ".join("%6.2f" % h for h in mean) if H else "-",
                                                                                                     max(q[0] for q in Q), max(q[1] for q in Q)))
    rows = [json.loads(z) for z in open(a[4], encoding="utf-8")]
    for r in rows:
        if r["check"] == "true":
            h = shape(1.0, r["W/P"], r["B/P"], r["margins"])
            out.append({"code": "strip", "d": r["d"], "rows": r["m"], "layers": r["T"], "p": r["p"], "h": h})
            print("strip    d=%2d rows %d layers %d p %g  h %s" % (r["d"], r["m"], r["T"], r["p"], " ".join("%6.2f" % q for q in h)))
    json.dump({"margins": m, "points": out}, open(a[1], "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
