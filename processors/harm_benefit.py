#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
harm_benefit.py -- harm = errors that a liar behind the check can add (W - P), benefit = errors that a perfect adviser could remove (P - B).
For one answer bit and the odds D of the right answer: harm = Pr(0 < D < g), benefit = Pr(-g < D < 0), and the mirror symmetry
f(-x) = exp(-a x) f(x) gives  1 <= harm/benefit <= exp(a g)  always, and exp(a g / 2) (the geometric mean) when the even part of the law is
flat over the margin.  Test without any fit: s(g) = 2 ln(harm/benefit) / g must not depend on g.  Per place, as in Theorem S6.

    python harm_benefit.py OUT        (from processors)
"""
import json
import math
import sys
from statistics import median

F = json.load(open("price_final_conditional.json", encoding="utf-8"))
G = F["margins"]
rows = []
for r in F["groups"]:
    if "slope" not in r or r["P"] > 0.45:
        continue
    s, e = [], []
    for p, l, dp, g in zip(r["price"], r["lost"], r["price_error"], G):
        if not p or l is None or p <= 1 or l >= 1:
            s.append(None); e.append(None); continue
        R = (p - 1) / (1 - l)
        s.append(2 * math.log(R) / g)
        # error: harm counts of about N * harm, benefit likewise
        n_h, n_b = (p - 1) * r["M"] * r["shots"], (1 - l) * r["M"] * r["shots"]
        e.append(2 / g * math.sqrt(1 / n_h + 1 / n_b))
    rows.append({k: r[k] for k in ("device", "circuit", "d", "T", "P", "M", "slope", "shots")} | {"s": s, "s_error": e})
json.dump({"margins": G, "groups": rows}, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
show = [G.index(g) for g in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)]
print("s(g) = 2 ln(harm/benefit)/g at g = 0.5 1 2 3 4 5; fitted slope")
for r in sorted(rows, key=lambda r: (r["d"] < 5, r["device"], r["circuit"], r["d"], r["T"])):
    if r["d"] >= 5:
        print("%-16s %-15s d=%2d T=%2d P %.3f  %s   slope %.3f" % (r["device"], r["circuit"], r["d"], r["T"], r["P"], " ".join("%.3f" % r["s"][i] if r["s"][i] else "  -  " for i in show), r["slope"]))
for lo, hi in ((3, 3), (5, 5), (7, 21)):
    R = [r for r in rows if lo <= r["d"] <= hi]
    print("d %d-%d: median of s(g)/s(1): %s   spread (max-min over g=1..4)/mean, median %.3f" % (lo, hi, " ".join("%.3f" % median(r["s"][i] / r["s"][show[1]] for r in R if r["s"][i] and r["s"][show[1]]) for i in show),
          median((max(r["s"][i] for i in show[1:5] if r["s"][i]) - min(r["s"][i] for i in show[1:5] if r["s"][i])) / r["slope"] for r in R)))
