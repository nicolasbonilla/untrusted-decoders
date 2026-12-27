#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
probit_law.py -- the closed form of the price for a code of any size.  If the log-odds of a place follow the normal law with the mirror symmetry
(variance = 2 mean / a), then with z = |Phi^-1(P)|, P the error of the decoder at a place, and G = a g the log-odds of the margin,
    Phi^-1(W) = -z + G / (2 z)          errors of a liar behind the check,
    Phi^-1(B) = -z - G / (2 z)          errors that nobody may mend:
on the scale of standard deviations the liar and the perfect adviser stand symmetrically about the decoder, at a distance G / (2 z).  For large z the
price tends to exp(+-G/2), the square-root law.  Tests: (1) exact odds, a = 1: nothing fitted at all (theory/bound/price_exact*.jsonl);
(2) processors and simulations: one number a for each group, from harm / benefit; a place is n cycles.

    python probit_law.py OUT         (from processors)
"""
import json
import math
import sys
from statistics import NormalDist, median

N = NormalDist()


def law(P, G):
    z = -N.inv_cdf(P)
    return N.cdf(-z + G / (2 * z)), N.cdf(-z - G / (2 * z))


def slope(P, g, ratio):
    """a from harm / benefit at one margin, under the law"""
    lo, hi = 0.05, 3.0
    for _ in range(60):
        a = (lo + hi) / 2
        W, B = law(P, a * g)
        if (W - P) / (P - B) < ratio:
            lo = a
        else:
            hi = a
    return a


def main(out):
    res = {"exact": [], "groups": []}
    print("EXACT ODDS, nothing fitted: price measured / law; lost measured / law")
    for f, name in (("../theory/bound/price_exact.jsonl", "surface"), ("../theory/bound/price_exact_color.jsonl", "color")):
        for z in open(f, encoding="utf-8"):
            r = json.loads(z)
            if name == "surface":
                e = r.get("exact") or {}
                P, price, lost = e.get("wrong"), e.get("price"), e.get("beyond")
            else:
                P, price, lost = r["wrong"], r["price"], r["lost"]
            if not P:
                continue
            row = {"code": name, "d": r["d"], "p": r["p"], "spread": r.get("spread"), "P": P, "price": {}, "lost": {}}
            for g in price:
                W, B = law(P, float(g))
                row["price"][g] = price[g] / (W / P)
                row["lost"][g] = lost[g] / (B / P)
            res["exact"].append(row)
            print("%-8s d=%2d p=%.3f spread %s P %.2e  price %s | lost %s" % (name, r["d"], r["p"], r.get("spread"), P, " ".join("%.2f" % row["price"][g] for g in ("1.0", "2.0", "3.0", "4.0", "6.0") if g in row["price"]),
                                                                     " ".join("%.2f" % row["lost"][g] for g in ("1.0", "2.0", "3.0", "4.0", "6.0") if g in row["lost"])))
    F = json.load(open("price_final_conditional.json", encoding="utf-8"))
    G = F["margins"]
    i3 = G.index(3.0)
    per = lambda x, T, n: 0.5 * (1 - math.exp(-2 * x * n / T))
    print("DEVICES AND SIMULATIONS: a from harm/benefit at margin 3; medians of measured / law")
    for n in (1.0, 2.0, 4.0, "d"):
        for lab, sel in (("Google 2024 d5-7", lambda r: r["device"] == "Google 2024" and r["d"] >= 5), ("Google 2022 d5", lambda r: r["device"] == "Google 2022" and r["d"] == 5),
                         ("IBM d5", lambda r: r["device"] == "IBM" and r["d"] == 5), ("simulation d5-21", lambda r: r["device"].startswith("sim"))):
            acc = {g: ([], []) for g in G}
            aa = []
            for r in F["groups"]:
                if "slope" not in r or r["P"] > 0.45 or not sel(r):
                    continue
                k = r["d"] if n == "d" else n
                P = per(r["M"], r["T"], k)
                p3, l3 = r["price"][i3], r["lost"][i3]
                if not p3 or not l3 or l3 >= 1:
                    continue
                a = slope(P, 3.0, (p3 - 1) / (1 - l3))
                aa.append(a)
                for g, p, l in zip(G, r["price"], r["lost"]):
                    if p and l:
                        W, B = law(P, a * g)
                        acc[g][0].append(p * P / W); acc[g][1].append(l * P / B)
                if n == 1.0:
                    res["groups"].append({"device": r["device"], "circuit": r["circuit"], "d": r["d"], "T": r["T"], "P": r["P"], "a": a})
            print("place = %s cycles  %-17s a %.3f  price %s | lost %s" % (n, lab, median(aa), " ".join("%.3f" % median(acc[g][0]) for g in (1.0, 2.0, 3.0, 4.0, 5.0)), " ".join("%.3f" % median(acc[g][1]) for g in (1.0, 2.0, 3.0, 4.0, 5.0))))
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
