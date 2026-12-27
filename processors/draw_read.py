#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
draw_read.py -- reads the independent draws of runs/exact_draw.py (runs with a doubt D <= G, from the list of the proof) and scores the guesses XD1 to XD5 of the log, entry 331.
Written before any result of the jobs law-draw-* was opened.

    python draw_read.py OUT.json FILE_exact.json ...

One pair drawn in step 1 stands for the probability `scale` / pairs, so every probability below is a number of runs times this unit, with the error of a count.  For every point: P (one half of the
ties); W/P, B/P, sqrt(WB)/P, y / sqrt(x) as in ladder_read.py (one half of the doubts equal to the margin, window of one half on both sides), and the first three again as the check is defined, "W.open",
"B.open", "mean.open", with every doubt equal to the margin open: W = Pr(D <= g), B = Pr(D < -g); the worst decoder itself, with
limits of 99.9 %; the part of the drawn runs that is kept, which is W(G) over the sum of the proof; and the closed form for finite codes, which takes B from W and P alone:
P = Phi(-z), W = Phi(-z + t), B = Phi(-z - t).
"""
import json
import math
import os
import sys

import numpy as np
from scipy.stats import chi2, norm

HERE = os.path.dirname(os.path.abspath(__file__))
G = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def together(files):
    points = {}
    for name in files:
        x = json.load(open(name, encoding="utf-8"))
        for pt in x["points"]:
            if pt["parts"]:
                k = tuple(str(pt.get(a)) for a in ("code", "d", "T", "basis", "p", "unit", "spoil", "G"))
                points.setdefault(k, dict(pt, parts=[]))["parts"] += pt["parts"]
    seeds = [q["seed"] for pt in points.values() for q in pt["parts"]]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("two parts with the same seed: stop")
    return list(points.values())


def share(x, lo, hi):
    """1 for the bins inside (lo, hi), one half for a bin on an end"""
    return np.where((x > lo) & (x < hi), 1.0, np.where((x == lo) | (x == hi), 0.5, 0.0))


def limits(n, one, level=0.999):
    """two-sided limits for one x (the mean of a count of n)"""
    a = (1 - level) / 2
    return [one * (chi2.ppf(a, 2 * n) / 2 if n else 0.0), one * chi2.ppf(1 - a, 2 * n + 2) / 2]


def point(pt):
    parts = pt["parts"]
    if len({(round(q["scale"], 300), q["tilt"], q["states"]) for q in parts}) != 1:
        s = [q["scale"] for q in parts]
        if max(s) > min(s) * (1 + 1e-9):
            raise SystemExit("the parts of one point have different lists: stop")
    pairs, scale = sum(q["pairs"] for q in parts), parts[0]["scale"]
    one = scale / pairs
    H = {}
    for q in parts:
        for b, n in zip(q["bins"], q["n"]):
            H[b] = H.get(b, 0) + n
    x = np.array(sorted(H))
    n = np.array([H[b] for b in x.tolist()], dtype=float)
    x = x / 32.0
    low, far = float(x.min()) - 1, pt["G"]
    ref = share(x, low, 0.0)
    P = float((n * ref).sum())
    rel = lambda *terms: float(math.sqrt((n * sum(c * f / float((n * f).sum()) for c, f in terms) ** 2).sum()))  # noqa: E731   relative error of a product of powers of sums over the runs
    r = {a: pt.get(a) for a in ("code", "d", "T", "basis", "p", "unit", "spoil", "G")}
    z = -norm.isf(one * P) if False else float(norm.isf(one * P))
    r.update(P=one * P, counted=P, lnP=math.log(one * P), pairs=pairs, runs=sum(q["runs"] for q in parts), kept=sum(q["kept"] for q in parts), tilt=parts[0]["tilt"], states=parts[0]["states"],
             core_seconds=sum(sum(q["seconds"]) for q in parts), margins=G)
    if int(n.sum()) != r["kept"]:
        raise SystemExit("the runs of the histogram are not those kept: stop")
    r["se.lnP"] = rel((1.0, ref))
    r["part of the drawn runs that is kept"] = r["kept"] / r["runs"]
    W, B, mean, root, se, whole, form = [], [], [], [], {"W": [], "B": [], "mean": [], "root": [], "W.open": [], "B.open": [], "mean.open": []}, [], []
    Wo, Bo, mo = [], [], []
    for g in G:
        w, b = share(x, low, g), share(x, low, -g)
        up, dn = share(x, g - 0.5, g + 0.5), share(x, -g - 0.5, -g + 0.5)
        sw, sb = float((n * w).sum()), float((n * b).sum())
        W.append(sw / P), B.append(sb / P), mean.append(math.sqrt(sw * sb) / P)
        se["W"].append(sw / P * rel((1.0, w), (-1.0, ref))), se["B"].append(sb / P * rel((1.0, b), (-1.0, ref)))
        se["mean"].append(mean[-1] * rel((0.5, w), (0.5, b), (-1.0, ref)))
        y = float((n * (w - ref)).sum() / (n * (ref - b)).sum())
        root.append(y / math.sqrt(float((n * up).sum() / (n * dn).sum())))
        se["root"].append(root[-1] * rel((1.0, w - ref), (-1.0, ref - b), (-0.5, up), (0.5, dn)))
        w, b = (x <= g).astype(float), (x < -g).astype(float)                          # the check as it is defined: a doubt equal to the margin is open
        Wo.append(float((n * w).sum()) / P), Bo.append(float((n * b).sum()) / P), mo.append(math.sqrt(Wo[-1] * Bo[-1]))
        se["W.open"].append(Wo[-1] * rel((1.0, w), (-1.0, ref))), se["B.open"].append(Bo[-1] * rel((1.0, b), (-1.0, ref))), se["mean.open"].append(mo[-1] * rel((0.5, w), (0.5, b), (-1.0, ref)))
        k = int(round(float(n[x <= g].sum())))
        whole.append([one * k] + limits(k, one))
        r["kept at %g" % g] = k
        t = z - float(norm.isf(one * sw))                                             # W = Phi(-z + t)
        form.append(math.sqrt(sw / P * float(norm.sf(z + t)) / (one * P)))
    r.update({"W": W, "B": B, "mean": mean, "root": root, "W.open": Wo, "B.open": Bo, "mean.open": mo, "se": se, "worst": whole, "closed form of the mean": form})
    return r


def judge(R, ladder, proven):
    i = {g: G.index(g) for g in G}
    key = lambda r: (r["code"], r["p"], r["d"], r["T"], r["basis"])  # noqa: E731
    lad = {key(r): r for r in ladder if not r.get("spoil")}
    mg = ladder[0]["margins"]
    s = {}
    q = []
    for r in R:
        l = lad.get(key(r))
        if l and r["p"] < 0.003:
            q.append((key(r)[:3], r["lnP"] - l["lnP"], math.hypot(r["se.lnP"], l["se"]["lnP"])))
    z = [(k, round(a / b, 2)) for k, a, b in q]
    c = sum(x * x for _k, x in z) / max(1, len(z))
    s["XD1 ln P of both methods within 3.5 standard errors, chi2 per point below 1.6"] = {"of": len(z), "chi2 per point": c, "deviations": z, "holds": bool(z) and all(abs(x) < 3.5 for _k, x in z) and c < 1.6}
    q = [(key(r)[:3], r["W"][i[3.0]] / lad[key(r)]["W"][mg.index(3.0)] - 1, math.hypot(r["se"]["W"][i[3.0]] / r["W"][i[3.0]], lad[key(r)]["se"]["W"][mg.index(3.0)] / lad[key(r)]["W"][mg.index(3.0)])) for r in R if key(r) in lad and r["d"] >= 13 and r["p"] < 0.003]
    s["XD2 W/P at g = 3 within 2.5 % of the ladder, d >= 13"] = {"values": q, "holds": bool(q) and all(abs(v) <= 0.025 for _k, v, _e in q)}
    q = [(key(r)[:3], g, round(r["mean"][i[g]], 4), round(r["se"]["mean"][i[g]], 4)) for r in R if r["d"] >= 13 for g in (1.0, 2.0, 3.0)]
    bad = [v for v in q if not (0.975 if v[0][0] == "ours" else 0.965) <= v[2] <= 1.005]
    s["XD3 sqrt(WB)/P at g = 1, 2, 3 between 0.975 (A) or 0.965 (B) and 1.005, d >= 13"] = {"of": len(q), "outside": bad, "holds": bool(q) and not bad}
    by = {key(r)[:3]: r for r in R}
    v = {d: [by["ours", 0.001, d]["P"], by["ours", 0.001, d]["W"][i[3.0]]] for d in (25, 31) if ("ours", 0.001, d) in by}
    lim = {25: (1.9e-13, 2.5e-13), 31: (2.4e-16, 3.6e-16)}
    s["XD4 circuit A, 0.1 %: P 1.9-2.5e-13 at d = 25, 2.4-3.6e-16 at d = 31, W/P at g = 3 3.75 to 3.95"] = {"values": v, "holds": len(v) == 2 and all(lim[d][0] <= x[0] <= lim[d][1] and 3.75 <= x[1] <= 3.95 for d, x in v.items())}
    v = {}
    for d in (25, 31):
        r, b = by.get(("ours", 0.001, d)), proven.get(("ours", 0.001, d))
        if r and b:
            v[d] = b / r["worst"][i[3.0]][0]
    lim = {25: (22, 30), 31: (50, 90)}
    s["XD5 the proven sum over W at g = 3: 22 to 30 at d = 25, 50 to 90 at d = 31"] = {"values": v, "holds": len(v) == 2 and all(lim[d][0] <= x <= lim[d][1] for d, x in v.items())}
    q = [(key(r)[:3], g, round(r["mean"][i[g]] / r["closed form of the mean"][i[g]] - 1, 4), round(r["se"]["mean"][i[g]] / r["mean"][i[g]], 4)) for r in R for g in (1.0, 2.0, 3.0)]
    far = [v for v in q if v[0][2] >= 13]
    s["seen afterwards: sqrt(WB)/P over the closed form that knows P and W only"] = {"largest": max(q, key=lambda v: abs(v[2])) if q else None, "largest, d >= 13": max(far, key=lambda v: abs(v[2])) if far else None,
                                                                                       "chi2 per value, d >= 13": sum((v[2] / v[3]) ** 2 for v in far) / max(1, len(far))}
    return s


def proven_sums():
    """the sum over all paths at g = 3 of the same experiments (dangerous_ways.py), circuit A"""
    out = {}
    for z in open(os.path.join(HERE, "..", "theory", "bound", "finite_ways.jsonl"), encoding="utf-8"):
        r = json.loads(z)
        y = r["correlated"].get("3") or r["correlated"].get("3.0")
        if isinstance(y, dict) and r["basis"] == "X" and r.get("T", r["d"]) == r["d"]:
            out["ours", r["p"], r["d"]] = y["paths"] + y["rest"]
    return out


if __name__ == "__main__":
    R = sorted([point(pt) for pt in together(sys.argv[2:])], key=lambda r: (r["code"], r["p"], r["d"]))
    L = json.load(open(os.path.join(HERE, "ladder_read.json"), encoding="utf-8"))["points"]
    proven = proven_sums()
    S = judge(R, L, proven)
    for r in R:
        b = proven.get((r["code"], r["p"], r["d"]))
        if b and r["code"] == "ours" and r["T"] == r["d"] and r["basis"] == "X":
            r["proven sum at g = 3 over W"] = b / r["worst"][G.index(3.0)][0]
    json.dump({"points": R, "guesses": S}, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
    j = [G.index(g) for g in (1.0, 2.0, 3.0)]
    for r in R:
        w = r["worst"][G.index(3.0)]
        print("%s d=%d T=%d %s p=%g: P %.4g(%.2f%%) | W/P %s | sqrt(WB)/P %s, closed form %s | y/sqrt(x) %s | worst per round at 3: %.3g (%.3g to %.3g)%s | kept %d of %d runs, %.0f core s" % (
            r["code"], r["d"], r["T"], r["basis"], r["p"], r["P"], 100 * r["se.lnP"], " ".join("%.3f(%.3f)" % (r["W"][k], r["se"]["W"][k]) for k in j), " ".join("%.4f(%.4f)" % (r["mean"][k], r["se"]["mean"][k]) for k in j),
            " ".join("%.4f" % r["closed form of the mean"][k] for k in j), " ".join("%.3f(%.3f)" % (r["root"][k], r["se"]["root"][k]) for k in j), w[0] / r["T"], w[1] / r["T"], w[2] / r["T"],
            " | proven sum over it %.2f" % r["proven sum at g = 3 over W"] if "proven sum at g = 3 over W" in r else "", r["kept"], r["runs"], r["core_seconds"]))
    for k, x in S.items():
        print(k, "->", json.dumps(x)[:900])
