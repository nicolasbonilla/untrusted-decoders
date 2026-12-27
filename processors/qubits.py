#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qubits.py -- what a decoder loses, in qubits: the distance and the number of qubits at which it reaches a wanted error rate, circuit A.

Error per round: P(d) / d for a memory experiment with d rounds, that is, for one kind of logical error, as everywhere in the paper but in the rule of thumb.  Matching: P from the exact draws
at odd distances (draw_read.json).  The others: P of matching, divided by its loss and multiplied by theirs (limit_worth.json, the search from search_read.json), both losses over the best possible decoder.  Between
two distances the logarithms run on a straight line; beyond the last distance with exact odds the losses follow their exponentials (loss_law.json, and the straight lines of search_read.json).  The distance is
treated as a continuous number, and a code of distance d has 2 d^2 - 1 qubits, measuring ones included.  "inside": no loss was extrapolated.  Standard errors: all points moved at random by theirs, 400 times.
"one check": any decoder behind the check with margin 3, that is W of draw_read.json (runs with a gap of 3 are open); "two checks": any decoder behind both, margins 9 and 3 (two_read.json); never extrapolated.

    python qubits.py OUT.json draw_read.json limit_worth.json loss_law.json search_read.json two_read.json
"""
import json
import math
import random
import sys

NAMES = ("matching", "correlated", "joint", "search", "best")
ANY = ("one check", "two checks")
TARGETS = (8, 9, 10, 11, 12, 13, 14)                                                 # 10^-8 to 10^-14 per round
TIMES = 400


def line(x, y, d):
    """straight pieces through the points"""
    for a, b, u, v in zip(x, x[1:], y, y[1:]):
        if a <= d <= b:
            return u + (v - u) * (d - a) / (b - a)
    raise ValueError(d)


def solve(f, goal, lo, hi):
    if f(lo) < goal or f(hi) > goal:
        return None
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(m) > goal else (lo, m)
    return (lo + hi) / 2


def table(M, w, law, t, s, behind, R=None):
    """distance for every target and decoder; R: move the points by their errors"""
    g = (lambda x, e: x + e * R.gauss(0, 1)) if R else (lambda x, e: x)
    lnP, last = ([m[0] for m in M], [g(m[1], m[2]) for m in M]), w[-1][0]
    loss = {n: (([d for d, _r in w], [g(math.log(r[n]), r[n + ".se"] / r[n]) for _d, r in w]), g(law[n]["kappa"], law[n]["kappa.se"]), law[n]["d0"]) for n in ("matching", "correlated", "joint")}
    loss["search"] = (([a for a, _b, _c in t], [g(b, c) for _a, b, c in t]), g(s["kappa"], s["kappa.se"]), s["d0"])

    def ln_loss(n, d):
        x, k, d0 = loss[n]
        end = x[0][-1]                                                                 # the search was not run at the largest distance of every row
        return line(*x, d) if d <= end else line(*x, end) + k * (d - end)              # continued with the slope of the exponential from the last point

    def rate(n):
        if n == "matching":
            return lambda d: line(*lnP, d) - math.log(d)
        return lambda d: line(*lnP, d) - math.log(d) - ln_loss("matching", d) + (0.0 if n == "best" else ln_loss(n, d))
    got = {(k, n): solve(rate(n), -k * math.log(10), M[0][0], M[-1][0]) for k in TARGETS for n in NAMES}
    for n, x in behind.items():                                                      # errors of the worst decoder over those of matching
        y = [a[0] for a in x], [g(math.log(a[1]), a[2] / a[1]) for a in x]
        for k in TARGETS:
            got[k, n] = solve(lambda d: line(*lnP, d) - math.log(d) + line(*y, d), -k * math.log(10), x[0][0], x[-1][0])
    return got, last


def main(out, draws, worth, laws, search, two):
    load = lambda f: json.load(open(f, encoding="utf-8"))                            # noqa: E731
    D, W, L, T, res = load(draws)["points"], load(worth), {(r["code"], r["p"]): r for r in load(laws)["rows"]}, load(search), []
    Z = load(two)
    size, spread = lambda d: 2 * d * d - 1, lambda x: math.sqrt(sum((a - sum(x) / len(x)) ** 2 for a in x) / (len(x) - 1))        # noqa: E731
    for p in (.0005, .001):
        a = (sorted((q["d"], q["lnP"], q["se.lnP"]) for q in D if q["code"] == "ours" and q["basis"] == "X" and q["p"] == p and not q.get("spoil")),
             sorted((r["d"], r) for r in W if r["code"] == "ours" and r["p"] == p), L["ours", p],
             sorted((r["d"], math.log(r["over the best"]["tesseract-long-beam"][0]), r["over the best"]["tesseract-long-beam"][1]) for r in T["rows"] if r["code"] == "ours" and r["p"] == p),
             next(r for r in T["lines"] if r["code"] == "ours" and r["p"] == p),
             {"one check": sorted((q["d"], q["W.open"][i], q["se"]["W.open"][i]) for q in D if q["code"] == "ours" and q["basis"] == "X" and q["p"] == p and not q.get("spoil") for i in [q["margins"].index(3.0)]),
              "two checks": sorted((r["d"], r["value"]["G9 g3 worst"], r["se"]["G9 g3 worst"]) for r in Z if r["code"] == "ours" and r["p"] == p and r["d"] % 2)})
        R = random.Random(5)
        (X, last), Y = table(*a), [table(*a, R)[0] for _ in range(TIMES)]
        for k in TARGETS:
            if any(X[k, n] is None for n in NAMES):
                continue
            U = [y for y in Y if all(y[k, n] for n in NAMES)]
            q = {n: size(X[k, n]) for n in NAMES}
            res.append({"code": "ours", "p": p, "target": k, "last distance with exact odds": last, "distance": {n: [X[k, n], spread([y[k, n] for y in U])] for n in NAMES}, "qubits": q,
                        "inside": {n: n == "matching" or X[k, n] <= (a[3][-1][0] if n == "search" else last) for n in NAMES}, "saved by the best": {n: [1 - q["best"] / q[n], spread([1 - size(y[k, "best"]) / size(y[k, n]) for y in U])] for n in NAMES[:-1]}})
            r = res[-1]
            for n in ANY:
                if X[k, n]:
                    r["distance"][n], q[n], r["inside"][n] = [X[k, n], spread([y[k, n] for y in Y if y[k, n]])], size(X[k, n]), True
            r["over matching"] = {n: q[n] / q["matching"] - 1 for n in q}
            print("p %.2f %% target 1e-%d:" % (100 * p, k), ", ".join("%s d %.2f(%.0f) n %.0f%s" % (n, r["distance"][n][0], 100 * r["distance"][n][1], q[n], "" if r["inside"][n] else "*") for n in NAMES + ANY if n in q),
                  "| the best saves", ", ".join("%.1f(%.1f) %% of %s" % (100 * r["saved by the best"][n][0], 100 * r["saved by the best"][n][1], n) for n in NAMES[:-1]), "| over matching", ", ".join("%s %+.0f %%" % (n, 100 * r["over matching"][n]) for n in ANY if n in q))
    json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:7])
