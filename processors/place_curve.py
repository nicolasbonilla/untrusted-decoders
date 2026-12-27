#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
place_curve.py -- what one more qubit is worth, for places of d cycles, from the histograms in doubts.jsonl.gz.

A run of c cycles is a row of n = c / d places (Theorem S6).  With K = Pr(|D| > g) and S = E[sign D; |D| > g] of the runs, a place has k = K^(1/n) and s = S^(1/n), and its three errors are
    W = 1 - (k + s) / 2,   P = (1 - s(0)) / 2,   B = (k - s) / 2 .
With one more qubit of the error rate p it errs with P+(p) = min over g of (1 - p) B(g) + p W(g).  The law makes this 2 sqrt(p (1 - p)) P, and a normal law of the doubts gives Eq. (probit),
which knows P alone.  Several experiments: mean over the places.  Nothing is fitted.  Standard errors: 100 Poisson draws of all counts.

usage: python place_curve.py OUT.json
"""
import collections
import json
import math
import random
import sys

import law_from_doubts as L

PS, CUT = (.4, .3, .2, .1, .05), .45
CIRCLE = [2 * math.sqrt(p * (1 - p)) for p in PS]


def phi(x):
    return .5 * math.erfc(-x / math.sqrt(2))


def z_of(P):
    lo, hi = 0.0, 40.0
    for _ in range(80):
        z = (lo + hi) / 2
        lo, hi = (z, hi) if phi(-z) > P else (lo, z)
    return z


def closed(P):
    z = z_of(P)
    t = [math.log((1 - p) / p) / (2 * z) for p in PS]
    return [(1 - p) * phi(-z - a) + p * phi(-z + a) for p, a in zip(PS, t)]


def place(right, wrong, n):
    """P and [(W, B)] of a place at the margins 0, 1/4, 1/2, ... as long as five wrong runs are closed"""
    N = sum(right) + sum(wrong)
    r, w = sum(right) - right[0], sum(wrong) - wrong[0]
    out, P = [], .5 * (1 - ((r - w) / N) ** (1 / n))
    for i in range(0, max(len(right), len(wrong))):
        if i:
            r, w = r - (right[i] if i < len(right) else 0), w - (wrong[i] if i < len(wrong) else 0)
        if w < 5 or r <= w:
            break
        k, s = ((r + w) / N) ** (1 / n), ((r - w) / N) ** (1 / n)
        out.append((1 - .5 * (k + s), .5 * (k - s)))
    return P, out


def curve(sets):
    """sets: (right, wrong, places in a run, runs): measured curve and closed form over the half circle, and the mean error of a place"""
    a, b, c, C = [0.0] * len(PS), [0.0] * len(PS), 0.0, 0.0
    for right, wrong, n, runs in sets:
        P, v = place(right, wrong, n)
        f, m = closed(P), runs * n
        for i, p in enumerate(PS):
            a[i] += m * min([(1 - p) * B + p * W for W, B in v] + [p])
            b[i] += m * f[i]
        c, C = c + m * P, C + m
    return [x / c / o for x, o in zip(a, CIRCLE)], [x / c / o for x, o in zip(b, CIRCLE)], c / C


def points(sets):
    """(p, P+(p) / P) at the margins 1 to 5: p = 1 / (1 + x), x the odds of a place at the edge of the margin (half width 1/2)"""
    out, v = [], [(runs * n, place(r, w, n)) for r, w, n, runs in sets]
    c = sum(m * P for m, (P, _q) in v)
    for g in range(1, 6):
        if all(len(q) > 4 * g + 2 for _m, (_P, q) in v):
            (W0, B0), (W, B), (W1, B1) = [[sum(m * q[i][k] for m, (_P, q) in v) for k in (0, 1)] for i in (4 * g - 2, 4 * g, 4 * g + 2)]
            if W1 > W0 and B0 > B1:
                p = 1 / (1 + (W1 - W0) / (B0 - B1))
                out.append((p, ((1 - p) * B + p * W) / c))
    return out


def factors(sets, g=3):
    """(W / P, B / P) of a place behind the check with the margin g, mean over the places"""
    v = [(runs * n, place(r, w, n)) for r, w, n, runs in sets]
    c = sum(m * P for m, (P, _q) in v)
    return [sum(m * q[int(round(4 * g))][k] for m, (_P, q) in v) / c for k in (0, 1)]


def poisson(m, rng):
    if m > 40:
        return max(0, round(rng.gauss(m, math.sqrt(m))))
    x, t, q = 0, math.exp(-m), rng.random()
    while q > t:
        x, q = x + 1, q * rng.random()
    return x


def result(sets, rng, draws=100):
    a, b, P = curve(sets)
    D = []
    for _ in range(draws):
        q = curve([([poisson(x, rng) for x in r], [poisson(x, rng) for x in w], n, m) for r, w, n, m in sets])
        D.append(q[0] + [x / y for x, y in zip(q[0], q[1])])
    se = [math.sqrt(sum((d[i] - sum(e[i] for e in D) / draws) ** 2 for d in D) / (draws - 1)) for i in range(2 * len(PS))]
    k = len(PS)
    return {"sets": len(sets), "runs": sum(s[3] for s in sets), "P": P, "P of the sets": [min(place(*s[:3])[0] for s in sets), max(place(*s[:3])[0] for s in sets)], "ratio": a, "se": se[:k], "form": b, "over": [x / y for x, y in zip(a, b)], "over.se": se[k:]}


def main(dst):
    out, rng = {"p": PS, "conditional": {}, "plain": {}, "samples": [], "length": {}, "points": []}, random.Random(5)
    S = {w: L.sets(w == "plain") for w in ("conditional", "plain")}
    fam = {w: collections.OrderedDict() for w in S}
    for w in S:
        for (rec, d), G in S[w].items():
            if d < 5:
                continue
            for (kind, cyc, sample), (r, x, runs) in G.items():
                err = sum(x) - x[0] + (r[0] + x[0]) / 2
                if err < 200 or err > CUT * runs:
                    continue
                q = (r, x, cyc / d, runs)
                names = ["%s d%d" % (rec, d)] + (["%s %s d%d" % (rec, kind, d)] if rec == "2024 dynamic" else [])
                for k in names:
                    fam[w].setdefault(k, []).append(q)
                if rec == "2024 test" and w == "conditional":
                    fam[w].setdefault("sample %02d" % sample, []).append(q)
                elif w == "conditional":
                    out["points"].append({"record": rec, "circuit": kind, "d": d, "cycles": cyc, "points": points([q])})
        for k, v in fam[w].items():
            if k.startswith("sample"):
                a, b, P = curve(v)
                out["samples"].append({"P": P, "ratio": a, "form": b, "over": [x / y for x, y in zip(a, b)], "points": points(v)})
                continue
            r = out[w][k] = result(v, rng)
            print("%-12s %-24s %3d sets  P %.4f (%.4f-%.4f)  over the half circle %s | Eq. (probit) %s | quotient %s" % ((w, k, r["sets"], r["P"]) + tuple(r["P of the sets"]) + (
                " ".join("%.3f(%s)" % (a, ("%.3f" % e)[-3:]) for a, e in zip(r["ratio"], r["se"])), " ".join("%.3f" % a for a in r["form"]), " ".join("%.3f(%s)" % (a, ("%.3f" % e)[-3:]) for a, e in zip(r["over"], r["over.se"])))))
    for f in (.5, 1.0, 2.0):                                                   # places of 2 d, d and d / 2 cycles
        out["length"]["%g" % f] = {k: (lambda q: [x / y for x, y in zip(q[0], q[1])])(curve([(r, x, n * f, m) for r, x, n, m in v])) for k, v in fam["conditional"].items() if not k.startswith("sample")}
    T = {w: [(s, c, (r, x, c / 5, runs)) for (_k, c, s), (r, x, runs) in S[w][("2024 test", 5)].items()] for w in S}         # the test: factors at the margin 3 by length, by sample and in all
    out["test, margin 3"] = {"all": factors([q for _s, _c, q in T["conditional"]]), "all, plain": factors([q for _s, _c, q in T["plain"]]),
                             "by length": {str(c): factors([q for _s, a, q in T["conditional"] if a == c]) for c in sorted({c for _s, c, _q in T["conditional"]})},
                             "by sample": {str(s): factors([q for a, _c, q in T["conditional"] if a == s]) for s in sorted({s for s, _c, _q in T["conditional"]})}}
    json.dump(out, open(dst, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
