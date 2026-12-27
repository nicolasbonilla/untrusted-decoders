#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
now_read.py -- one check and two checks at the noise of present machines (0.3 to 0.5 %), from ordinary simulated runs (now_count.py): plain ratios of counts.

For every file: errors of matching P and of the sign of the joint gap P_J (inside |D| <= 9; outside matching decides), correlated matching; one check with margin 3: W, B, sqrt(WB)/P; two checks with the margins 9 and 3 and
9 and 1: the worst decoder over matching, and the sum of the two prices e^(g/2) P_J + e^(-G/2) P that Eq. (12) of the paper gives; the rule: the worst decoder at odds of r^2.  Standard errors: jackknife over 40 parts.

    python now_read.py OUT.json FILE.npz ...
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rule_margin as RM                                                             # noqa: E402

G, PARTS = 9.0, 40


def jack(f, parts):
    """value and standard error of a function of sums; parts: a dictionary of arrays with one entry for each part"""
    whole = f({k: v.sum() for k, v in parts.items()})
    y = np.array([f({k: v.sum() - v[i] for k, v in parts.items()}) for i in range(PARTS)])
    return [float(whole), float(math.sqrt((PARTS - 1) / PARTS * ((y - y.mean()) ** 2).sum()))]


def point(f):
    z = np.load(f)
    pt, (runs, P, far, corr, _far) = json.loads(str(z["point"])), z["table"].sum(axis=0)
    s = np.where(z["bit"] == 0, 1.0, -1.0)
    D, J, part = s * z["D"], s * z["J"], np.arange(len(z["D"])) % PARTS
    add = lambda w: np.bincount(part, weights=1.0 * w, minlength=PARTS)                                                                                     # noqa: E731
    c = {"P": add(RM.wrong(D)) + far / PARTS, "J": add(RM.wrong(J)) + far / PARTS, "W": add(D <= 3 + 1e-6) + far / PARTS, "B": add(D < -3 - 1e-6) + far / PARTS,
         "W3": add(J <= 3 + 1e-6) + far / PARTS, "W1": add(J <= 1 + 1e-6) + far / PARTS, "C": add(z["with"] != z["bit"]) + _far / PARTS}
    e = lambda g: (lambda q: (math.exp(g / 2) * q["J"] + math.exp(-G / 2) * q["P"]) / q["P"])                                                               # noqa: E731
    r = {"code": pt["code"], "d": pt["d"], "T": pt["T"], "p": pt["p"], "runs": int(runs), "matching": float(P), "correlated": float(corr), "joint": float(c["J"].sum()),
         "J over P": jack(lambda q: q["J"] / q["P"], c), "correlated over P": jack(lambda q: q["C"] / q["P"], c), "root": jack(lambda q: math.sqrt(q["W"] * q["B"]) / q["P"], c),
         "W over P": jack(lambda q: q["W"] / q["P"], c), "P over B": jack(lambda q: q["P"] / q["B"], c),
         "two 3": jack(lambda q: q["W3"] / q["P"], c), "two 1": jack(lambda q: q["W1"] / q["P"], c), "sum 3": e(3.0)({k: v.sum() for k, v in c.items()}), "sum 1": e(1.0)({k: v.sum() for k, v in c.items()}),
         "sum over two 3": jack(lambda q: e(3.0)(q) * q["P"] / q["W3"], c)}
    m = RM.counted_runs(D, J, {}, G, far=far, P=P)
    r.update({"lead": m["lead"], "lead se": m.get("lead se"), "g0": m["g0"], "rule": {k: [m["worst"][k], m["worst se"][k]] for k in m["worst"]}})
    return r


def main(a):
    out = [point(f) for f in a[1:]]
    order = {"stim": 0, "ours": 1, "si1000": 2}
    out.sort(key=lambda r: (order[r["code"]], r["p"], r["d"]))
    json.dump(out, open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)
    for r in out:
        t = r["rule"].get("2", r["rule"].get(2))
        print("%-6s %.1f%% d %2d %7d runs, matching %6.1f; J/P %.3f; one check root %.3f(%.3f) W %.2f B %.2f; two 9,3 %.3f(%.3f) sum %.3f ratio %.3f(%.3f); two 9,1 %.3f(%.3f); r %.2f g0 %.2f rule %.3f(%.3f)" % (
            r["code"], 100 * r["p"], r["d"], r["runs"], r["matching"], r["J over P"][0], *r["root"], r["W over P"][0], r["P over B"][0], *r["two 3"], r["sum 3"], *r["sum over two 3"], *r["two 1"], r["lead"], r["g0"], *t))


if __name__ == "__main__":
    main(sys.argv[1:])
