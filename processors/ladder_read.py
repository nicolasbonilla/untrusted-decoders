#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ladder_read.py -- reads the histograms of runs/ladder.py (the doubt D of whole surface codes under circuit noise at very small error rates) and scores the guesses
LD1 to LD6 of the log.  Written before any result of the jobs law-ladder-* was opened.

    python ladder_read.py OUT.json FILE_ladder.json ...

For every point: P; W/P, B/P, sqrt(WB)/P for the margins; y / sqrt(x) (odds of all open runs over the root of the odds at the edge, window of one half on both sides); the tilt t* at
which the law of D has mean zero, a = 2 t*, and the variance of the tilted law; the proven sum for the same experiment (theory/bound/finite_ways.jsonl) over the error of the worst decoder.
Standard errors: leaving out one group of ladders at a time.

Doubts that are equal to the margin.  For the law (W, B, sqrt(WB)/P, y/sqrt(x)) one half of them counts on either side: if D is a multiple of a unit c, the whole ones would give
exp(a (g + c) / 2) in the place of exp(a g / 2), a matter of the lattice and not of the law.  The worst decoder itself (circuit A, "W.whole", against the proven sum) takes them all.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runs"))
import ladder as LA  # noqa: E402

G = LA.MARGINS


def tilted(x, f):
    """tilt at which the mean of D is zero, and the variance there"""
    lf = np.log(np.maximum(f, 1e-300))

    def mean(t):
        q = lf - t * x
        q = np.exp(q - q.max())
        q /= q.sum()
        m = float((q * x).sum())
        return m, float((q * (x - m) ** 2).sum())
    a, b = 0.0, 1.0
    for _ in range(60):
        c = (a + b) / 2
        a, b = (c, b) if mean(c)[0] > 0 else (a, c)
    return a, mean(a)[1]


def values(H, tilts, at):
    x, f = LA.law(H, tilts, at)
    v = LA.numbers(H, tilts, False, at)
    worst = LA.numbers(H, tilts, True, at)[2:2 + len(G)]
    k = len(G)
    W, B = v[2:2 + k], v[2 + k:2 + 2 * k]
    small = f[np.abs(x) < 1e-9].sum() / math.exp(v[0])
    up = np.array([f[(x > g - 0.5 - 1e-9) & (x < g + 0.5 + 1e-9)].sum() for g in G])
    dn = np.array([f[(x < -g + 0.5 + 1e-9) & (x > -g - 0.5 - 1e-9)].sum() for g in G])
    with np.errstate(divide="ignore", invalid="ignore"):
        y = (W - 1) / (1 - B)
        root = y / np.sqrt(up / dn)
    t, var = tilted(x, f)
    return np.concatenate([[v[0], small, 2 * t, var], W, B, np.sqrt(W * B), root, worst])


def read(files):
    bound = {}
    for z in open(os.path.join(HERE, "..", "theory", "bound", "finite_ways.jsonl"), encoding="utf-8"):
        r = json.loads(z)
        for g, y in r["correlated"].items():
            if isinstance(y, dict):
                bound[r["d"], r["basis"], r["p"], float(g)] = y["paths"] + y["rest"]
    out, points = [], {}
    for name in files:                                                               # the same point in several jobs (other seeds): all parts together
        x = json.load(open(name, encoding="utf-8"))
        for pt in x["points"]:
            if pt["parts"]:
                k = tuple(str(pt.get(a)) for a in ("code", "d", "m", "T", "basis", "p", "unit", "tilts"))
                q = points.setdefault(k, dict(pt, parts=[], complete=True))
                q["parts"] += pt["parts"]
                q["complete"] &= x["complete"]
    seeds = [q["seed"] for pt in points.values() for q in pt["parts"]]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("two parts with the same seed: stop")
    if True:
        for pt in points.values():
            H, t, at = LA.together(pt["parts"]), pt["tilts"], LA.means(pt["parts"])
            v = values(H.sum(axis=0), t, at)
            J = np.array([values(H.sum(axis=0) - h, t, at) for h in H])
            se = np.sqrt((len(J) - 1) / len(J) * ((J - J.mean(axis=0)) ** 2).sum(axis=0))
            k = len(G)
            cut = lambda v: {"lnP": v[0], "tie": v[1], "a": v[2], "var": v[3], "W": v[4:4 + k].tolist(), "B": v[4 + k:4 + 2 * k].tolist(), "mean": v[4 + 2 * k:4 + 3 * k].tolist(),      # noqa: E731
                             "root": v[4 + 3 * k:4 + 4 * k].tolist(), "W.whole": v[4 + 4 * k:4 + 5 * k].tolist()}
            r = {a: pt.get(a) for a in ("code", "d", "T", "basis", "p", "unit")}
            r.update(margins=G, P=math.exp(v[0]), groups=len(H), sets=int(sum(q["steps"] for q in pt["parts"]) * pt["ladders"] * len(t)), complete=pt["complete"], **cut(v), se=cut(se))
            r["exchanged"] = np.mean([q["exchanged"] for q in pt["parts"]], axis=0).round(2).tolist()
            r["core_seconds"] = sum(q["seconds"] for q in pt["parts"])
            r["lnP of the halves"] = [LA.numbers(LA.together(pt["parts"], k).sum(axis=0), t, False, at)[0] if all(np.sum(q["H"][k]) > 0 for q in pt["parts"]) else None for k in (0, 1)]
            near = np.sum([q["near"] for q in pt["parts"]], axis=0)
            r["near a tie: edges of the critical path, faults on it, all faults"] = (near[1:] / max(1, near[0])).round(2).tolist()
            if pt["code"] == "ours":
                r["bound"] = {}
                for i, g in enumerate(G):
                    b = bound.get((pt["d"], pt["basis"], pt["p"], g)) if pt["T"] == pt["d"] else None
                    if b:
                        r["bound"]["%g" % g] = [b, b / (r["W.whole"][i] * r["P"])]
            out.append(r)
    out.sort(key=lambda r: (r["code"], r["p"], r["d"]))
    return out


def judge(R):
    i = {g: G.index(g) for g in G}
    by = {(r["code"], r["p"], r["d"]): r for r in R}
    s = {}
    q = [((r["code"], r["p"], r["d"], g), r["root"][i[g]], r["se"]["root"][i[g]]) for r in R if r["d"] >= 9 for g in (1.0, 2.0, 3.0, 4.0)]
    lim = {1.0: (0.90, 1.10), 2.0: (0.90, 1.10), 3.0: (0.90, 1.10), 4.0: (0.88, 1.15)}
    bad = [z for z in q if not lim[z[0][3]][0] <= z[1] <= lim[z[0][3]][1]]
    s["LD1 y/sqrt(x) at d >= 9: 0.90-1.10 at g = 1, 2, 3 and 0.88-1.15 at g = 4"] = {"of": len(q), "outside": bad, "range": [min(z[1] for z in q), max(z[1] for z in q)] if q else None, "holds": bool(q) and not bad}
    q = [((r["code"], r["p"], r["d"], g), r["mean"][i[g]]) for r in R if r["d"] >= 13 and 0.001 <= r["p"] <= 0.003 for g in (1.0, 2.0, 3.0, 4.0)]
    bad = [z for z in q if abs(z[1] - 1) > (0.08 if z[0][3] <= 3 else 0.15)]
    s["LD2a sqrt(WB)/P at d = 13, 17, noise 0.1 to 0.3 %: within 8 % of one up to g = 3, within 15 % at g = 4"] = {"of": len(q), "outside": bad, "holds": bool(q) and not bad}
    fall = {c: [(d, by[c, 0.001, d]["mean"][i[4.0]]) for d in (7, 17) if (c, 0.001, d) in by] for c in ("ours", "stim")}
    s["LD2b its distance from one at g = 4 is smaller at d = 17 than at d = 7 (0.1 %)"] = {"values": fall, "holds": all(len(v) == 2 and abs(v[1][1] - 1) < abs(v[0][1] - 1) for v in fall.values())}
    a = [((r["code"], r["d"]), r["a"], r["se"]["a"]) for r in R if r["p"] == 0.001 and r["d"] >= 9]
    grow = {c: (by[c, 0.001, 17]["var"] - by[c, 0.001, 9]["var"]) / 8 for c in ("ours", "stim") if (c, 0.001, 17) in by and (c, 0.001, 9) in by}
    s["LD3a slope a at 0.1 %, d >= 9: 0.84-0.92 (list of faults 0.863)"] = {"values": a, "holds": bool(a) and all(0.84 <= z[1] <= 0.92 for z in a)}
    s["LD3b square of the width grows by 20 to 45 per unit of distance at 0.1 % (list of faults 30.3)"] = {"values": grow, "holds": bool(grow) and all(20 <= z <= 45 for z in grow.values())}
    q = [((p, d), by["ours", p, d]["W"][i[3.0]] / by["stim", p, d]["W"][i[3.0]]) for (c, p, d) in by if c == "ours" and ("stim", p, d) in by and d >= 7]
    s["LD4 the two circuits agree in W/P at g = 3 within 10 % (d >= 7)"] = {"values": q, "holds": bool(q) and all(abs(z[1] - 1) <= 0.10 for z in q)}
    want = {(0.001, 13): (3.9, 5.2), (0.001, 17): (6.5, 12), (0.001, 21): (10, 28), (0.0015, 17): (14, 27), (0.002, 17): (45, 100), (0.0005, 9): (1.6, 2.6), (0.0005, 11): (1.8, 3.4), (0.0005, 13): (2.1, 4.5)}
    v = {k: by["ours", k[0], k[1]].get("bound", {}).get("3", [None, None])[1] for k in want if ("ours", k[0], k[1]) in by}
    s["LD5 the proven sum over the worst decoder at g = 3"] = {"values": {"%g %d" % k: x for k, x in v.items()}, "limits": {"%g %d" % k: want[k] for k in v},
                                                              "holds": bool([x for x in v.values() if x]) and all(want[k][0] <= x <= want[k][1] for k, x in v.items() if x)}
    low = [(r["d"], r["p"], g, z[1]) for r in R for g, z in r.get("bound", {}).items() if z[1] < 1 - 3 * (r["se"]["W.whole"][G.index(float(g))] / r["W.whole"][G.index(float(g))] + r["se"]["lnP"])]
    s["the sum lies below the error of the worst decoder somewhere (must be empty)"] = low
    q = [((r["d"],), r["W"][i[3.0]]) for r in R if r["code"] == "ours" and r["p"] == 0.001 and r["d"] >= 9]
    s["LD6 W/P at g = 3, circuit A, 0.1 %, d = 9 to 21: 3.3-4.5"] = {"values": q, "holds": bool(q) and all(3.3 <= z[1] <= 4.5 for z in q)}
    bad = [(r["code"], r["p"], r["d"], g, r["root"][i[g]]) for r in R if r["d"] >= 13 for g in (1.0, 2.0, 3.0) if abs(r["root"][i[g]] - 1) > 0.15]
    s["against the law: y/sqrt(x) off by more than 15 % at g <= 3, d >= 13"] = bad
    return s


if __name__ == "__main__":
    R = read(sys.argv[2:])
    S = judge(R)
    json.dump({"points": R, "guesses": S}, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
    j = [G.index(g) for g in (1.0, 2.0, 3.0, 4.0, 6.0)]
    for r in R:
        h = r["lnP of the halves"]
        print("%s d=%d T=%d %s p=%g: P %.3g(%.1f%%)%s a %.3f(%.3f) var %.0f(%.0f) | W/P %s | sqrt(WB)/P %s | y/sqrt(x) %s%s | exchanged %.2f, %d sets, %.0f core s" % (
            r["code"], r["d"], r["T"], r["basis"], r["p"], r["P"], 100 * r["se"]["lnP"], "" if None in h else ", second half over first %.2f" % math.exp(h[1] - h[0]), r["a"], r["se"]["a"], r["var"], r["se"]["var"], " ".join("%.2f(%.2f)" % (r["W"][k], r["se"]["W"][k]) for k in j),
            " ".join("%.3f(%.3f)" % (r["mean"][k], r["se"]["mean"][k]) for k in j), " ".join("%.3f(%.3f)" % (r["root"][k], r["se"]["root"][k]) for k in j),
            "" if "3" not in r.get("bound", {}) else " | bound over worst at 3: %.2f" % r["bound"]["3"][1], min(r["exchanged"]), r["sets"], r["core_seconds"]))
    for k, x in S.items():
        print(k, "->", json.dumps(x)[:1100])
