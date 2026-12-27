#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exact_read.py -- reads the exact odds with many draws of the error rates (runs/exact_odds.py) and compares the worst and the best decoder behind the check
with the closed form  W = Phi(-z + g/2z),  B = Phi(-z - g/2z),  z = |Phi^-1(P)|,  which has no free number.  Written before any result was opened (LOG 290 holds the guesses).

    python exact_read.py OUT.json surface_exact.json color_exact.json
    python exact_read.py --self-test

For every point (code, distance, rate, spread) and every draw of the rates: P, W, B from all runs; ratios W and B over the closed form for the same P; standard errors from
leaving out one block of runs at a time.  "off" of a draw = the largest |ratio - 1| over the margins 1 to 6; with "off.W" and "off.B" apart.
"""
import json
import math
import sys
from statistics import NormalDist, median

N = NormalDist()
USE = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]


def ratios(n, q, w, b, G):
    """P, and W, B over the closed form at every margin"""
    P = q / n
    if not 0 < P < 0.5:
        return None
    z = -N.inv_cdf(P)
    return [P] + [w[i] / n / N.cdf(-z + g / (2 * z)) for i, g in enumerate(G)] + [b[i] / n / N.cdf(-z - g / (2 * z)) for i, g in enumerate(G)] + [w[i] * b[i] / q ** 2 for i in range(len(G))]


def one_draw(blocks, G):
    m = len(G)
    tot = [sum(x[0] for x in blocks), sum(x[1] for x in blocks), [sum(x[2][i] for x in blocks) for i in range(m)], [sum(x[3][i] for x in blocks) for i in range(m)]]
    r = ratios(*tot, G)
    if r is None:
        return None
    k = len(blocks)
    if k > 1:
        J = [ratios(tot[0] - x[0], tot[1] - x[1], [a - c for a, c in zip(tot[2], x[2])], [a - c for a, c in zip(tot[3], x[3])], G) for x in blocks]
        J = [y for y in J if y is not None]
        mean = [sum(c) / len(J) for c in zip(*J)]
        se = [math.sqrt((len(J) - 1) / len(J) * sum((y[i] - mean[i]) ** 2 for y in J)) for i in range(len(r))]
    else:
        se = [float("nan")] * len(r)
    cut = lambda v: {"P": v[0], "W": v[1:1 + m], "B": v[1 + m:1 + 2 * m], "WB": v[1 + 2 * m:]}                                              # noqa: E731
    out = cut(r)
    out["se"] = cut(se)
    out["runs"] = tot[0]
    ix = [G.index(g) for g in USE]
    for a in "WB":
        i = max(ix, key=lambda i: abs(out[a][i] - 1))
        out["off." + a], out["off.%s.se" % a] = abs(out[a][i] - 1), out["se"][a][i]
    a = max("WB", key=lambda a: out["off." + a])
    out["off"], out["off.se"] = out["off." + a], out["off.%s.se" % a]
    return out


def read(files):
    pts = []
    for f in files:
        x = json.load(open(f, encoding="utf-8"))
        G = x["margins"]
        for p in x["points"]:
            D = [one_draw(z["blocks"], G) for z in p["draws"] if z["blocks"]]
            D = [z for z in D if z is not None]
            if not D:
                continue
            m = len(G)
            mean = lambda f: sum(f(z) for z in D) / len(D)                                                                                     # noqa: E731
            sd = lambda f: (math.sqrt(sum((f(z) - mean(f)) ** 2 for z in D) / (len(D) - 1)) if len(D) > 1 else None)                           # noqa: E731
            r = {"code": p["code"], "d": p["d"], "p": p["p"], "spread": p["spread"], "draws": len(D), "runs": sum(z["runs"] for z in D), "margins": G, "complete": x.get("complete")}
            r["P"], r["P.min"], r["P.max"] = mean(lambda z: z["P"]), min(z["P"] for z in D), max(z["P"] for z in D)
            for a in ("W", "B", "WB"):
                r[a] = [mean(lambda z, i=i: z[a][i]) for i in range(m)]
                r[a + ".sd"] = [sd(lambda z, i=i: z[a][i]) for i in range(m)]
                r[a + ".se"] = [math.sqrt(sum(z["se"][a][i] ** 2 for z in D)) / len(D) for i in range(m)]
                r[a + ".max"] = [max(z[a][i] for z in D) for i in range(m)]
            for a in ("off", "off.W", "off.B"):
                v = sorted(z[a] for z in D)
                r[a + ".median"], r[a + ".max"] = median(v), v[-1]
                r[a + ".max.se"] = max(D, key=lambda z: z[a])[a + ".se"]
            r["each"] = [{k: z[k] for k in ("P", "off", "off.W", "off.B", "off.se", "off.W.se", "off.B.se")} for z in D]
            pts.append(r)
    pts.sort(key=lambda r: (r["code"], r["spread"] == 0, -r["p"], r["d"]))
    return pts


def judge(pts):
    """the guesses EX1 to EX5 of LOG 290, word by word"""
    P = {(r["code"], r["p"], r["spread"] > 0, r["d"]): r for r in pts}
    s = {}
    chains = {}
    for (c, p, rnd, d), r in P.items():
        if rnd:
            chains.setdefault((c, p), []).append((d, r["off.median"]))
    steps = [((c, p, a[0], b[0]), round(a[1], 4), round(b[1], 4), b[1] < a[1]) for (c, p), v in sorted(chains.items()) for v in [sorted(v)] for a, b in zip(v, v[1:])]
    s["EX1 the median over the draws falls with every step"] = {"steps": steps, "holds": bool(steps) and all(x[3] for x in steps)}
    r = P.get(("surface", 0.05, True, 13))
    if r:
        s["EX2 surface, 5 %, d = 13: no draw off by more than 10 % in W and 25 % in B"] = {"W": r["off.W.max"], "B": r["off.B.max"], "holds": r["off.W.max"] <= 0.10 and r["off.B.max"] <= 0.25}
    v = {k[:2]: r["off.B.max"] for k, r in P.items() if k[2] and k[3] == 5}
    s["EX3 d = 5: single draws off by more than 50 % in B"] = {"largest": {"%s %g" % k: x for k, x in v.items()}, "holds": any(x > 0.5 for x in v.values())}
    v = {k[:2]: (P[k]["off.median"], P[(k[0], k[1], True, 5)]["off.median"]) for k in P if not k[2] and k[3] == 5 and (k[0], k[1], True, 5) in P}
    r = P.get(("surface", 0.05, False, 17))
    s["EX4 equal rates: at d = 5 worse than the median of the draws, at d = 17 (surface, 5 %) below 15 % in W"] = {
        "d = 5, equal and median": {"%s %g" % k: x for k, x in v.items()}, "d = 17, W": r and r["off.W.median"], "holds": bool(v) and all(a > b for a, b in v.values()) and bool(r) and r["off.W.median"] < 0.15}
    r = P.get(("surface", 0.05, True, 13))
    small = max((max(x["WB.max"]) for k, x in P.items() if k[2] and k[3] == 5), default=0)
    if r:
        big = max(r["WB.max"][i] for i, g in enumerate(r["margins"]) if g >= 2)
        s["EX5 WB/P^2 above one in single draws at d = 5; at 5 %, d = 13 below 1.03 from margin 2 on"] = {"d = 5": small, "d = 13": big, "holds": small > 1 and big < 1.03}
    bad = []
    for (c, p), v in chains.items():
        v = dict(v)
        if 5 in v and 13 in v and not v[13] < v[5]:
            bad.append("%s %g: the median does not fall from d = 5 to 13" % (c, p))
    r = P.get(("surface", 0.05, False, 17))
    if r and r["off.W.median"] > 0.30:
        bad.append("equal rates are off by more than 30 % in W at d = 17")
    s["against the law"] = bad
    return s


def self_test():
    """a true bell: for D normal with mean s^2/2 and width s (s = 2z) the closed form is exact; the reader must find ratios of one, and a wrong width must be seen"""
    import random
    G = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]
    R = random.Random(5)

    def blocks(wide, n=4000, k=12):
        out = []
        for _ in range(k):
            q = 0.0
            w, b = [0.0] * 8, [0.0] * 8
            for _ in range(n):
                x = abs(R.gauss(wide * wide / 2, wide))
                e = 1 / (1 + math.exp(x))
                q += e
                for i, g in enumerate(G):
                    w[i] += 1.0 if x <= g else e
                    b[i] += 0.0 if x <= g else e
            out.append([n, q, w, b, 0.0])
        return out
    ok = True
    for wide in (3.0, 4.5):
        z = one_draw(blocks(wide), G)
        t = [(z[a][i] - 1) / z["se"][a][i] for a in "WB" for i in range(8)]
        print("width %.1f: P %.5f (exact %.5f), largest deviation %.2f standard errors, off %.3f(%.3f)" % (wide, z["P"], N.cdf(-wide / 2), max(map(abs, t)), z["off"], z["off.se"]))
        ok &= max(map(abs, t)) < 4 and abs(z["P"] / N.cdf(-wide / 2) - 1) < 0.05
    mixed = [[a[0] + b[0], a[1] + b[1], [x + y for x, y in zip(a[2], b[2])], [x + y for x, y in zip(a[3], b[3])], 0] for a, b in zip(blocks(2.0), blocks(6.0))]
    z = one_draw(mixed, G)
    print("a mixture of two bells: off %.3f(%.3f)" % (z["off"], z["off.se"]))
    ok &= z["off"] > 5 * z["off.se"]
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "--self-test":
        sys.exit(self_test())
    pts = read(sys.argv[2:])
    g = judge(pts)
    json.dump({"points": pts, "guesses": g}, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
    for r in pts:
        ix = [r["margins"].index(x) for x in (1.0, 2.0, 4.0, 6.0)]
        print("%-7s d%-2d %.3g %s draws %2d runs %.2g P %.2e | W %s | B %s | off median %.3f max %.3f(%.3f) | W %.3f %.3f | B %.3f %.3f" % (
            r["code"], r["d"], r["p"], "random" if r["spread"] else "equal ", r["draws"], r["runs"], r["P"], " ".join("%.3f" % r["W"][i] for i in ix), " ".join("%.3f" % r["B"][i] for i in ix),
            r["off.median"], r["off.max"], r["off.max.se"], r["off.W.median"], r["off.W.max"], r["off.B.median"], r["off.B.max"]))
    for k, x in g.items():
        print(k, "->", json.dumps(x)[:900])
