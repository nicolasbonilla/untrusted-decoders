#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
price_places.py -- the price of an untrusted decoder, place by place, read from experiments of any length (Theorem S6).

A long experiment is a row of independent places and its answer is one bit.  Behind a check with margin g let U be the expected number of open places
and B the expected number of closed places that are wrong.  Exactly, for independent places with small numbers each,
    Pr(|D| > g) = exp(-U),     Pr(D < -g | |D| > g) = (1 - exp(-2 B)) / 2,     Pr(D < 0) = (1 - exp(-2 M)) / 2,
so that U(g), B(g) and M (errors of matching) are read from three counts.  Price of an untrusted decoder: (U + B) / M;  errors nobody may mend: B / M.
Square-root law:  (U + B) / M = exp(a g / 2),   B / M = exp(-a g / 2),   product one.   The slope a comes from the other half of the shots, through
    Pr(wrong | |D| = x) = [1 - tanh(a x / 2) exp(-2 M exp(-a x / 2))] / 2 .

    python price_places.py OUT      (from runs/output)
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_long as L                                                                                  # noqa: E402
import price_law as PL                                                                                  # noqa: E402
import trust_frontier as TF                                                                             # noqa: E402

G = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]


def places(D, G=G):
    n = len(D)
    le = lambda x: float((D < x).sum() + 0.5 * (D == x).sum()) / n
    P = le(0.0)
    M = -0.5 * math.log(1 - 2 * P)
    price, lost, err = [], [], []
    for g in G:
        W, B = le(g), le(-g)
        c = 1 - (W - B)
        u, b = -math.log(c), -0.5 * math.log(max(1 - 2 * B / c, 1e-12))
        price.append((u + b) / M)
        lost.append(b / M)
        # error of the price: counts of open-and-right-at-g (n1), wrong inside (n2), wrong beyond (n3) are independent; numerical derivatives
        k = [W - P, P - B, B]                                                         # (right and open, wrong and open, wrong beyond)

        def f(k):
            p = k[1] + k[2]
            m = -0.5 * math.log(max(1 - 2 * p, 1e-12))
            cc = 1 - k[0] - k[1]
            return (-math.log(max(cc, 1e-12)) - 0.5 * math.log(max(1 - 2 * k[2] / max(cc, 1e-12), 1e-12))) / m
        v = 0.0
        for i in range(3):
            if k[i] <= 0:
                continue
            s = math.sqrt(k[i] / n)
            h = k[:]
            h[i] += s
            v += (f(h) - f(k)) ** 2
        err.append(math.sqrt(v))
    return P, M, price, lost, err


def main(a):
    res = []
    groups = dict(PL.groups())
    groups.update(TF.unseen())
    for (name, key), D in groups.items():
        D = np.concatenate(D)
        even, odd = D[::2], D[1::2]
        Pe = places(even, [1.0])[0]
        slope, se, chi = L.fit(np.abs(even), (even < 0) + 0.5 * (even == 0), -0.5 * math.log(1 - 2 * Pe))
        P, M, price, lost, err = places(odd)
        res.append({"name": name, "weights": key, "shots": len(D), "P": P, "M": M, "slope": slope, "slope_error": se, "misfit": chi, "price": price, "lost": lost, "price_error": err})
    json.dump({"margins": G, "groups": res}, open(a[1], "w", encoding="utf-8"), indent=1)
    good = [r for r in res if r["P"] * r["shots"] >= 300]
    for title, sel in (("processor A at d = 5, 7; simulations d >= 5", [r for r in good if "d=3" not in r["name"] and "processor B" not in r["name"] and "2022" not in r["name"]]),
                       ("processor of 2022, d = 5", [r for r in good if "2022, d=5" in r["name"]]),
                       ("processor B, d = 5", [r for r in good if "processor B, d=5" in r["name"]]),
                       ("distance 3, all processors", [r for r in good if "d=3" in r["name"]])):
        print("==", title, len(sel), "groups; slopes %.3f to %.3f" % (min(r["slope"] for r in sel), max(r["slope"] for r in sel)))
        for g in (0.5, 1.0, 2.0, 3.0, 4.0):
            i = G.index(g)
            v = np.array([r["price"][i] / math.exp(r["slope"] * g / 2) for r in sel])
            z = np.array([r["price"][i] * r["lost"][i] for r in sel])
            print("   margin %.1f  price / law: median %.3f, nine tenths %.3f to %.3f    price x lost: median %.3f, nine tenths %.3f to %.3f" % (g, np.median(v), *np.percentile(v, [5, 95]), np.median(z), *np.percentile(z, [5, 95])))
    for n in ("processor A, d=7, 10 cycles", "processor A, d=7, 70 cycles", "processor A, d=5, 50 cycles", "processor of 2022, d=5, 5 cycles", "processor of 2022, d=5, 15 cycles", "processor of 2022, d=5, 25 cycles"):
        for r in res:
            if r["name"] == n and r["weights"] == "conditional":
                print("%-36s P %.3f slope %.3f" % (n, r["P"], r["slope"]), " ".join("%.2f(%2.0f)/%.2f" % (r["price"][G.index(g)], 100 * r["price_error"][G.index(g)], math.exp(r["slope"] * g / 2)) for g in (0.5, 1.0, 2.0, 3.0, 4.0)))


if __name__ == "__main__":
    main(sys.argv)
