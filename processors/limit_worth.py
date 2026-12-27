#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
limit_worth.py -- what the distance to the best possible decoder is worth (limit_read.json of limit_read.py).

For every point (circuit, basis, noise p, distance d):

  worth in noise   x(decoder): matching at the noise x p makes as many errors as the decoder at p.  ln P of matching as a function of ln p is the parabola through the points of the same circuit,
                   basis and distance at the other noise rates (a straight line if there are only two); the ladder of processors/ladder_read.json stands in where there is only one
  share            s(decoder) = ln(P_matching / P_decoder) / ln(P_matching / P_best), the part of the way to the limit in ln P
  no trace         the share phi of faults without a trace that belongs to P_best / P_matching (trace_law.py)
  the odds         are they the odds?  chi^2 of the counts of wrong signs in bins of |L|, over all bins with at least five expected errors and five expected right answers

Published counts beside ours: arXiv:2612.06400, Table VIII (circuit B, basis Z, 0.2 %).

SHARE.json (share_read.py on the jobs law-sh-*) holds P_best / P_matching from the failures of matching alone: no margin cuts anything off there, and the sums are the corrected ones.  Where it has a point, its value is taken
for P_best and P_matching / P_best, and the errors of the other decoders over those of matching stay those of the critical runs ("cut": what LIMIT_READ had said for P_best over the new value).  Points that only SHARE has are
added without the other decoders.

    python limit_worth.py OUT.json LIMIT_READ.json [LADDER_READ.json [SHARE.json]]
"""
import json
import math
import sys

import numpy as np

import trace_law as TL

# errors of the near-exact decoder, runs, errors of matching and of matching with correlations over it
PUBLISHED = {5: (968, 2.0e6, 2.13, 1.55), 7: (3474, 4.8e7, 3.82, 1.84), 9: (1041, 1.0e8, 6.68, 2.06), 11: (1672, 1.34e9, 13.8, 2.65), 13: (214, 1.25e9, 21.9, 2.83), 15: (39, 1.84e9, 39.0, 3.4)}
DECODERS = {"best": None, "correlated": "correlated", "joint": "J"}


def curve(pairs):
    """ln P of matching against ln p; returns the function and its slope"""
    x, y = np.log([a for a, _ in pairs]), np.log([b for _, b in pairs])
    c = np.polyfit(x, y, min(2, len(pairs) - 1))
    return lambda u: np.polyval(c, u), lambda u: np.polyval(np.polyder(c), u)


def worth(f, p, ratio):
    lo, hi, aim = math.log(p / 8), math.log(p * 1.3), f(math.log(p)) - math.log(ratio)
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(m) < aim else (lo, m)
    return math.exp(lo) / p, lo


def main():
    R = json.load(open(sys.argv[2], encoding="utf-8"))
    ladder = {}
    share = {}
    if len(sys.argv) > 4:
        for r in json.load(open(sys.argv[4], encoding="utf-8"))["rows"]:
            if r["code"] in ("ours", "stim") and "best over matching" in r:
                share[r["code"], "X" if r["code"] == "ours" else "Z", r["p"], r["d"]] = r
    if len(sys.argv) > 3:
        for r in json.load(open(sys.argv[3], encoding="utf-8"))["points"]:
            ladder.setdefault((r["code"], r["d"]), []).append((r["p"], r["P"]))
    for r in R:                                                                      # the failures of matching instead of the critical runs, where they have been looked at
        q = share.pop((r["code"], r["basis"], r["p"], r["d"]), None)
        if q:
            v, s, (x, dx), (P, dP) = r["value"], r["se"], q["best over matching"], q["matching"]
            old = dict(v)
            r["cut"] = old["best"] / (P * x)
            for k in ("correlated", "J"):
                v[k], s[k] = old[k] / old["P"] / x, math.hypot(s[k] / old[k], dx / x) * old[k] / old["P"] / x
            v["best"], s["best"], v["P"], s["P"] = P * x, P * x * math.hypot(dx / x, dP / P), 1 / x, dx / x ** 2
            r["from failures"] = True
    own = {}
    for r in R:
        own.setdefault((r["code"], r["basis"], r["d"]), []).append((r["p"], r["value"]["best"] * r["value"]["P"]))
    out = []
    for r in R:
        v, s, k = r["value"], r["se"], (r["code"], r["basis"], r["d"])
        pts = sorted(own[k])
        source = "own"
        if len(pts) < 2 and (k[0], k[2]) in ladder:
            pts, source = sorted(ladder[k[0], k[2]]), "ladder"
        x = {"code": r["code"], "basis": r["basis"], "p": r["p"], "d": r["d"], "T": r["T"], "runs": r["runs"], "with the odds": r["with the odds"], "best": v["best"], "best.se": s["best"], "curve": source,
             "matching": v["P"], "matching.se": s["P"], "correlated": v["correlated"], "correlated.se": s["correlated"], "joint": v["J"], "joint.se": s["J"], "beyond": 1 - v["best inside"],
             "phi": TL.solve(r["d"], 1 / v["P"]), "phi.se": abs(TL.solve(r["d"], 1 / (v["P"] - s["P"])) - TL.solve(r["d"], 1 / (v["P"] + s["P"]))) / 2}
        for name, key in DECODERS.items():                                           # the share needs no curve
            if key:
                a, b = math.log(v["P"] / v[key]), math.log(v["P"])
                x["share." + name], x["share.%s.se" % name] = a / b, math.hypot(s[key] / v[key] / b, s["P"] / v["P"] * (1 / b - a / b ** 2))
        if len(pts) >= 2:
            f, g = curve(pts)
            for name, key in DECODERS.items():
                ratio = v["P"] / (v[key] if key else 1.0)
                err = math.hypot(s["P"] / v["P"], (s[key] / v[key]) if key else 0.0)
                w, at = worth(f, r["p"], ratio)
                x["noise." + name], x["noise.%s.se" % name] = w, w * err / g(at)
        for k in ("cut", "from failures"):
            if k in r:
                x[k] = r[k]
        q = [(n, w, e, sd) for _a, _b, n, w, e, sd in r["law of the truth"] if e >= 5 and n - e >= 5]
        x["truth.bins"], x["truth.chi2"] = len(q), sum(((w - e) / sd) ** 2 for n, w, e, sd in q)
        if r["code"] == "stim" and r["basis"] == "Z" and abs(r["p"] - .002) < 1e-9 and r["d"] in PUBLISHED:
            k_, n_, a, b = PUBLISHED[r["d"]]
            x["published"], x["published.se"] = k_ / n_, math.sqrt(k_) / n_
            x["published.sigma"] = (v["best"] - k_ / n_) / math.hypot(s["best"], math.sqrt(k_) / n_)
            x["published.matching"], x["published.correlated"] = a, b
        out.append(x)
    for (code, basis, p, d), r in share.items():
        (x, dx), (P, dP) = r["best over matching"], r["matching"]
        out.append({"code": code, "basis": basis, "p": p, "d": d, "T": d if code == "ours" else d + 1, "runs": sum(q["looked at"] for q in r["points"]), "with the odds": sum(q["odds"] for q in r["points"]), "best": P * x,
                    "best.se": P * x * math.hypot(dx / x, dP / P), "matching": 1 / x, "matching.se": dx / x ** 2, "phi": TL.solve(d, x), "phi.se": abs(TL.solve(d, x + dx) - TL.solve(d, x - dx)) / 2, "truth.bins": 0, "truth.chi2": 0.0,
                    "from failures": True, "only": True})
        if code == "stim" and abs(p - .002) < 1e-9 and d in PUBLISHED:
            k_, n_, a, b = PUBLISHED[d]
            out[-1].update({"published": k_ / n_, "published.se": math.sqrt(k_) / n_, "published.sigma": (P * x - k_ / n_) / math.hypot(out[-1]["best.se"], math.sqrt(k_) / n_), "published.matching": a, "published.correlated": b})
    out.sort(key=lambda x: (x["code"], x["basis"], x["p"], x["d"]))
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
    t = lambda x, k, n=3: "%.*f(%.0f)" % (n, x[k], 10 ** n * x[k + ".se"]) if k in x else "--"
    for x in out:
        print("%s %s %g %% d=%d: best %.4g(%.1f%%); over it: matching %s, correlated %s, joint %s; noise: %s %s %s; share: %s %s; phi %s; truth %.1f in %d bins%s" % (
            x["code"], x["basis"], 100 * x["p"], x["d"], x["best"], 100 * x["best.se"] / x["best"], t(x, "matching", 2), t(x, "correlated"), t(x, "joint"), t(x, "noise.best"), t(x, "noise.correlated"), t(x, "noise.joint"), t(x, "share.correlated"),
            t(x, "share.joint"), t(x, "phi"), x["truth.chi2"], x["truth.bins"], "; published %.4g, %.1f sigma" % (x["published"], x["published.sigma"]) if "published" in x else ""))
    b, c = sum(x["truth.bins"] for x in out), sum(x["truth.chi2"] for x in out)
    print("truth against L: chi^2 %.1f in %d bins" % (c, b))
    q = [x["published.sigma"] for x in out if "published" in x]
    if q:
        print("published near-exact rates: chi^2 %.2f for %d points" % (sum(a * a for a in q), len(q)))


if __name__ == "__main__":
    main()
