#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
concavity.py -- how far ln F is from a concave function, F(t) = Pr(D <= t).

Theorem S1(iii): if ln F(t) is within eps_d of a concave function for |t| <= x0 d, eps_d -> 0, and the probabilities fall exponentially at a rate that is smooth at the tie, then W/P -> sqrt(Gamma)
and B/P -> 1/sqrt(Gamma) for every fixed margin.  Here eps is measured: F(g) = W, F(0) = P, F(-g) = B at the margins that were computed, the least concave function above ln F at these points
(upper hull), and eps = half of the largest distance.  It is given for margins up to e^3 and up to e^6.

  exact odds of square codes (law-exact-s, law-exact-c), every draw of the error rates and the mean over the draws; strips of 9 to 81 columns under circuit noise (theory/long_codes.jsonl);
  the processors (doubts.jsonl.gz): W, P and B of a place of d cycles at the margins 0.5, 1, 1.5, ... on the scale of the weights, up to 4 and up to 8.  "noise": the median of eps after the
  counts of every bin were changed by their own statistical error, 20 times; an eps of this size says nothing.

  "kink": the other condition of Theorem S1(iii).  If the exponent I had the slopes -1/2 - delta and -1/2 + delta on the two sides of the tie, then for every x < x0
      delta x <= ln nu + j(x),   j(x) = [(1+m) ln(1+m) + (1-m) ln(1-m)]/2,  m = x/w,  w = ln[(1-p)/p],
  where nu^d is the sum over the logical paths in units of a shortest one; the best x gives cosh(delta w) = nu.  Rotated surface code, bit flips, perfect checks: walks that never turn back on the same
  edge have the growth nu = e^(-k)/b, cosh k = (1 + 3 b^2)/(4 b), b = 2 sqrt(p(1-p)).  The two inequalities behind it (one path from below, all paths from above) are tested on the code of distance 3 by
  adding up all 512 sets of faults.

usage: python concavity.py OUT.json surface_exact.json color_exact.json long_codes.jsonl
"""
import collections
import json
import math
import random
import sys

import law_from_doubts as L


def distance(P, W, B, m, top):
    """half of the largest distance between ln F and its concave hull, at the points -g, 0, g with g <= top"""
    k = [i for i, g in enumerate(m) if g <= top and B[i] > 0]
    x = [-m[i] for i in reversed(k)] + [0.0] + [m[i] for i in k]
    y = [math.log(B[i]) for i in reversed(k)] + [math.log(P)] + [math.log(W[i]) for i in k]
    hull = []
    for q in zip(x, y):
        while len(hull) > 1 and (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0]) <= (q[1] - hull[-2][1]) * (hull[-1][0] - hull[-2][0]):
            hull.pop()
        hull.append(q)
    gap, j = 0.0, 0
    for a, b in zip(x, y):
        while hull[j + 1][0] < a:
            j += 1
        (x0, y0), (x1, y1) = hull[j], hull[j + 1]
        gap = max(gap, y0 + (y1 - y0) * (a - x0) / (x1 - x0) - b)
    return gap / 2


def rates(blocks, m):
    n = sum(b[0] for b in blocks)
    return sum(b[1] for b in blocks) / n, *([sum(b[i][j] for b in blocks) / n for j in range(len(m))] for i in (2, 3))


def place(groups, d, gs, rng=None):
    """P, W and B of a place of d cycles from the histograms of the doubts, as in doubt_shape.py"""
    H, G, M, C = [0.0] * len(gs), [0.0] * len(gs), 0.0, 0.0
    for (_, cyc, _), (r, w) in groups.items():
        if rng:
            r, w = ([max(0, int(round(k + rng.gauss(0, 1) * math.sqrt(k)))) for k in c] for c in (r, w))
        n = sum(r) + sum(w)
        try:
            q = [L.costs(r, w, g) for g in gs]
        except (ValueError, ZeroDivisionError):
            continue
        for i, (h, b, m) in enumerate(q):
            H[i], G[i] = H[i] + n * h, G[i] + n * b
        M, C = M + n * q[0][2], C + n * cyc / d
    one = lambda q: .5 * (1 - math.exp(-2 * q / C))                                                                                             # noqa: E731
    return one(M), [one(M + h) for h in H[1:]], [one(M - b) for b in G[1:]]


def processors():
    sets, gs, rng, out = collections.OrderedDict(), [i * .5 for i in range(17)], random.Random(1), []
    for r in L.experiments():
        if r["record"].endswith("stability") or sum(r["wrong"]) > .45 * r["shots"]:           # more than 45 % errors: left out everywhere (Appendix B)
            continue
        g = sets.setdefault((r["record"], r["d"]), {}).setdefault((r.get("circuit") or "", r["cycles"], r.get("basis", "")), [[0], [0]])
        g[0], g[1] = L.add(g[0], r["right"]), L.add(g[1], r["wrong"])
    for (rec, d), groups in sets.items():
        q, z = place(groups, d, gs), [place(groups, d, gs, rng) for _ in range(20)]
        e = {"%g" % top: {"eps": distance(*q, gs[1:], top), "noise": sorted(distance(*c, gs[1:], top) for c in z)[10]} for top in (4.0, 8.0)}
        out.append({"code": "processor", "record": rec, "d": d, "eps": e})
        print("%-16s d=%d   |D| up to 4: %.4f (noise %.4f)   up to 8: %.4f (noise %.4f)" % (rec, d, e["4"]["eps"], e["4"]["noise"], e["8"]["eps"], e["8"]["noise"]))
    return out


def kink():
    out = []
    for p in (.01, .003, .001, 1e-4, 1e-6):
        b, w = 2 * math.sqrt(p * (1 - p)), math.log((1 - p) / p)
        nu = math.exp(-math.acosh((1 + 3 * b * b) / (4 * b))) / b
        at = {"%g" % m: (math.log(nu) + .5 * ((1 + m) * math.log(1 + m) + (1 - m) * math.log(1 - m))) / (m * w) for m in (.6, .7, .8)}
        out.append({"p": p, "nu": nu, "w": w, "delta": math.acosh(nu) / w, "delta at x/w": at})
        print("kink: p %g  nu %.4f  delta <= %.4f, from x = 0.7 w %.4f" % (p, nu, out[-1]["delta"], at["0.7"]))
    return out


def small_code(d=3, draws=40):
    """rotated surface code of distance 3, bit flips with random rates: the overlap E exp(-t D) against its best path and against the sum over all paths"""
    chk = {(r, c): q for r in range(-1, d) for c in range(d - 1) if (r + c) % 2 == 0
           for q in [[(a, b) for a in (r, r + 1) for b in (c, c + 1) if 0 <= a < d and 0 <= b < d]] if len(q) > 1}
    on = {q: [k for k, v in chk.items() if q in v] for q in [(a, b) for a in range(d) for b in range(d)]}
    edges = [(v[0], v[1]) if len(v) == 2 else (v[0], "L" if q[1] == 0 else "R") for q, v in on.items()]
    paths, rng, low, high = set(), random.Random(2), 9.0, 9.0

    def walk(v, seen, used):
        for i, e in enumerate(edges):
            if v in e and i not in used:
                u = e[1] if e[0] == v else e[0]
                if u == "R":
                    paths.add(frozenset(used | {i}))
                elif u not in seen:
                    walk(u, seen | {u}, used | {i})
    walk("L", {"L"}, frozenset())
    for _ in range(draws):
        p, P = [rng.uniform(.01, .3) for _ in edges], {}
        for s in range(1 << len(edges)):
            pr, syn = 1.0, collections.Counter()
            for i, e in enumerate(edges):
                pr *= p[i] if s >> i & 1 else 1 - p[i]
                if s >> i & 1:
                    syn.update(e)
            P.setdefault(tuple(syn[v] % 2 for v in chk), [0.0, 0.0])[syn["L"] % 2] += pr
        for t in (.1, .3, .5, .7, .9):
            z = sum(a ** (1 - t) * b ** t + b ** (1 - t) * a ** t for a, b in P.values())
            f = [q ** t * (1 - q) ** (1 - t) + q ** (1 - t) * (1 - q) ** t for q in p]
            one = [math.prod(f[i] for i in g) for g in paths]
            low, high = min(low, z / max(one)), min(high, sum(one) / z)
    print("distance 3, %d paths: overlap over best path >= %.3f, sum over paths over overlap >= %.3f: %s" % (len(paths), low, high, "PASS" if min(low, high) >= 1 else "FAIL"))
    return {"paths": len(paths), "overlap / best path": low, "sum over paths / overlap": high}


def main(a):
    out = []
    for f in a[2:4]:
        x = json.load(open(f, encoding="utf-8"))
        m = x["margins"]
        for r in x["points"]:
            q = {}
            for top in (3.0, 6.0):
                one = sorted(distance(*rates(d["blocks"], m), m, top) for d in r["draws"])
                R = [rates(d["blocks"], m) for d in r["draws"]]
                mean = (sum(z[0] for z in R) / len(R), *([sum(z[i][j] for z in R) / len(R) for j in range(len(m))] for i in (1, 2)))
                q["%g" % top] = {"median": one[len(one) // 2], "largest": one[-1], "mean code": distance(*mean, m, top)}
            out.append({"code": r["code"], "d": r["d"], "p": r["p"], "equal rates": not r["spread"], "draws": len(r["draws"]), "eps": q})
            print("%-8s d=%2d %.2f %-6s %3d draws   up to e^3: %.4f %.4f %.4f   up to e^6: %.4f %.4f %.4f   (median, largest, all draws together)" % (
                (r["code"], r["d"], r["p"], "equal" if not r["spread"] else "random", len(r["draws"])) + tuple(q[t][k] for t in ("3", "6") for k in ("median", "largest", "mean code"))))
    for r in (json.loads(z) for z in open(a[4], encoding="utf-8")):
        q = {"%g" % top: distance(1.0, r["W/P"], r["B/P"], r["margins"], top) for top in (3.0, 6.0)}
        out.append({"code": "strip", "check": r["check"], "d": r["d"], "rows": r["m"], "layers": r["T"], "p": r["p"], "eps": q})
        if r["d"] in (9, 81):
            print("strip %-8s d=%2d rows %d layers %d p %g   up to e^3: %.4f   up to e^6: %.4f" % (r["check"], r["d"], r["m"], r["T"], r["p"], q["3"], q["6"]))
    out += processors()
    json.dump({"points": out, "kink": kink(), "test": small_code()}, open(a[1], "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
