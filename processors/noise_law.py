#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
noise_law.py -- what matching loses against the best possible decoder at any noise: the law of the trace (trace_law.py) with one more constant.

Near zero noise the best decoder errs where matching does (t = (d + 1)/2 faults on a shortest line) and at most one of the t faults has left a trace in the other kind of events.  At noise p a trace beyond
the first can also be explained by something else that happened nearby.  Let q be the probability of this; then a run with y > 1 traces is still lost with probability q^(y - 1), and

    P(best) / P(matching) = phi^t + [ (phi + (1 - phi) q)^t - phi^t ] / q ,        q = 1 - exp(-m p) .

phi is the share of faults without a trace at zero noise (measured at p = 1e-6 for d = 5 to 9; for larger d read off the shortest paths, trace_circuit.py, less 0.25/d); m, one constant for every distance and
noise, is fitted.  From one distance to the next (t to t + 1) the loss grows, for long codes, by the factor 1 / [1 - (1 - phi) exp(-m p)]: the most by which any decoder can have a larger suppression factor
Lambda than matching.  Second law, for matching with correlations in circuit B: its errors over those of the best decoder are c^t, whatever the noise up to 0.2 %.

    python noise_law.py OUT.json [LIMIT_WORTH.json]

Without the second file: the fit to what was known on 25 December 2026, 20:30 UTC (13 published points, arXiv:2612.06400, circuit B, 0.2 to 0.77 %; the first eight of our own, circuit A, 0.05 to 0.3 %), and the
numbers that follow for the points of the jobs law-lim-*.  With it: the same against the new points.
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trace_law as TL                                                                                                    # noqa: E402

FIRST = {(0.0005, 5): (2.618, 1.913), (0.0005, 7): (5.502, 2.185), (0.001, 5): (2.500, 1.589), (0.001, 7): (5.293, 1.874), (0.002, 5): (2.329, 1.438), (0.002, 7): (4.378, 1.697), (0.003, 5): (2.187, 1.378), (0.003, 7): (3.824, 1.617)}
CORRELATED = {0.002: {5: 1.55, 7: 1.84, 9: 2.06, 11: 2.65, 13: 2.83, 15: 3.4}, 0.005: {5: 1.35, 7: 1.56, 9: 1.82, 11: 2.04}, 0.0077: {5: 1.31, 7: 1.58, 9: 1.70}}          # published, over the best decoder
PLAN = {"ours": {0.0005: (5, 7, 9, 11, 13, 15), 0.001: (5, 7, 9, 11, 13, 15), 0.002: (5, 7, 9, 11)}, "stim": {0.0005: (5, 7, 9, 11, 13, 15), 0.001: (5, 7, 9, 11, 13), 0.002: (5, 7, 9, 11, 13, 15)}}
BASIS, SYSTEMATIC, LESS = {"ours": "X", "stim": "Z"}, 0.015, 0.25                                                              # 1.5 % is added to every error in the fits: the law is not exact


def left(d, phi, q):
    """P(best) / P(matching)"""
    t = (d + 1) // 2
    return phi ** t + (((phi + (1 - phi) * q) ** t - phi ** t) / q if q > 1e-12 else t * (1 - phi) * phi ** (t - 1))


def loss(d, phi, m, p):
    return 1 / left(d, phi, 1 - math.exp(-m * p))


def step(phi, m, p):
    """the factor by which the loss grows from t to t + 1 in long codes"""
    return 1 / (1 - (1 - phi) * math.exp(-m * p))


def power(rows):
    """c of  loss = c^t  from (loss, t, relative error), and its error"""
    w = sum(t * t / s ** 2 for _x, t, s in rows)
    return math.exp(sum(math.log(x) * t / s ** 2 for x, t, s in rows) / w), 1 / math.sqrt(w)


def zero():
    """{(circuit, d): (loss at zero noise, its error)}"""
    out = {}
    for name in ("limit_zero.json", "limit_zero_far.json"):
        f = os.path.join(HERE, name)
        if os.path.exists(f):
            for r in json.load(open(f, encoding="utf-8")):
                if r["d"] % 2 and BASIS[r["code"]] == r["basis"]:
                    out[r["code"], r["d"]] = r["value"]["P"], r["se"]["P"]
    return out


def fit(points, Z):
    """m, and the shares at zero noise of the distances that were measured there (within their errors)"""
    keys = sorted({(c, d) for c, _p, d, _x, _s in points})
    paths = {(r["code"], r["d"]): r["phi"] - LESS / r["d"] for r in json.load(open(os.path.join(HERE, "trace_circuit.json"), encoding="utf-8")) if BASIS[r["code"]] == r["basis"]}
    free = [k for k in keys if k in Z]
    share = lambda k, th: th[1 + free.index(k)] if k in free else paths[k]                                                  # noqa: E731

    def chi(th):
        if not all(0 < x < 1 for x in th[1:]):
            return 1e9
        s = sum((math.log(1 / left(k[1], x, 0.0)) - math.log(Z[k][0])) ** 2 / (Z[k][1] / Z[k][0]) ** 2 for k, x in zip(free, th[1:]))
        return s + sum((math.log(x) - math.log(loss(d, share((c, d), th), math.exp(th[0]), p))) ** 2 / (e ** 2 + SYSTEMATIC ** 2) for c, p, d, x, e in points)
    r = min((minimize(chi, [math.log(a)] + [TL.solve(k[1], 1 / Z[k][0]) for k in free], method="Nelder-Mead", options={"maxiter": 80000, "maxfev": 80000, "xatol": 1e-8, "fatol": 1e-8}) for a in (60, 90)), key=lambda r: r.fun)
    h = 1e-3
    curv = (chi(np.r_[r.x[0] + h, r.x[1:]]) - 2 * r.fun + chi(np.r_[r.x[0] - h, r.x[1:]])) / h ** 2
    m = math.exp(r.x[0])
    off = {(c, p, d): math.log(x / loss(d, share((c, d), r.x), m, p)) for c, p, d, x, e in points}
    phi = {**{k: v for k, v in paths.items()}, **{k: r.x[1 + i] for i, k in enumerate(free)}}
    return {"m": m, "m.se": m * math.sqrt(2 / curv), "chi2": r.fun, "numbers": len(points) + len(free), "parameters": 1 + len(free), "rms": float(np.sqrt(np.mean(np.square(list(off.values()))))),
            "largest": max(map(abs, off.values())), "off": off, "phi": phi}


def main():
    Z = zero()
    known = [("stim", p, d, q, math.sqrt(1 / n + 1 / (n * q))) for p, D in TL.PUBLISHED.items() for d, (n, q) in D.items()] + [("ours", p, d, x[0], .005) for (p, d), x in FIRST.items()]
    F = fit(known, {k: v for k, v in Z.items() if k[1] <= 9})
    print("known points: m = %.1f(%.1f), chi2 %.1f for %d numbers and %d parameters, rms %.3f, largest %.3f" % (F["m"], F["m.se"], F["chi2"], F["numbers"], F["parameters"], F["rms"], F["largest"]))
    for c in PLAN:
        z = [x for x in known if x[0] == c]
        q = fit(z, {k: v for k, v in Z.items() if k[1] <= 9})
        print("   circuit %s alone: m = %.1f(%.1f), rms %.3f" % (c, q["m"], q["m.se"], q["rms"]))
    c, _e = power([(v, (d + 1) // 2, math.sqrt(2 / TL.PUBLISHED[0.002][d][0])) for d, v in CORRELATED[0.002].items()])
    print("matching with correlations, circuit B at 0.2 %%: c = %.4f; %s" % (c, ", ".join("d=%d %.2f (%.2f)" % (d, c ** ((d + 1) // 2), v) for d, v in CORRELATED[0.002].items())))
    out = {"m": F["m"], "m.se": F["m.se"], "chi2": F["chi2"], "numbers": F["numbers"], "parameters": F["parameters"], "rms": F["rms"], "largest": F["largest"], "c": c,
           "phi": {"%s %d" % k: v for k, v in F["phi"].items()}, "known": [{"code": a, "p": p, "d": d, "loss": x, "se": x * e, "law": loss(d, F["phi"][a, d], F["m"], p)} for a, p, d, x, e in known],
           "expected": [{"code": a, "p": p, "d": d, "law": loss(d, F["phi"][a, d], F["m"], p), "correlated": c ** ((d + 1) // 2) if a == "stim" else None} for a, P in PLAN.items() for p, D in P.items() for d in D]}
    long = {(r["code"]): r["phi"] for r in json.load(open(os.path.join(HERE, "trace_circuit.json"), encoding="utf-8")) if BASIS[r["code"]] == r["basis"] and r["d"] == 25}
    out["phi of long codes"], out["step"] = long, [{"code": a, "p": p, "step": step(long[a], F["m"], p)} for a in PLAN for p in (1e-6, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0077, 0.01)]
    for a in PLAN:
        print("  growth from t to t + 1 in long codes, circuit %s (phi %.3f): " % (a, long[a]) + ", ".join("%g %%: %.2f" % (100 * r["p"], r["step"]) for r in out["step"] if r["code"] == a))
    for a in PLAN:
        for p in PLAN[a]:
            print("  expected, circuit %s, %g %%: " % (a, 100 * p) + ", ".join("d=%d %.2f" % (r["d"], r["law"]) for r in out["expected"] if (r["code"], r["p"]) == (a, p)))
    if len(sys.argv) > 2:
        X = [r for r in json.load(open(sys.argv[2], encoding="utf-8")) if r["d"] % 2 and r["p"] <= 0.0025 and r["d"] >= 5]
        law = {(r["code"], r["p"], r["d"]): r for r in out["expected"]}
        out["found"] = []
        for r in X:
            q = law.get((r["code"], r["p"], r["d"]))
            if q:
                out["found"].append(dict(q, loss=r["matching"], se=r["matching.se"], off=r["matching"] / q["law"] - 1, **({"found correlated": r["correlated"], "off correlated": r["correlated"] / q["correlated"] - 1} if q["correlated"] else {})))
                print("  %s %g d=%d: loss %.2f(%.2f), law %.2f, off %+.1f %%" % (r["code"], r["p"], r["d"], r["matching"], r["matching.se"], q["law"], 100 * out["found"][-1]["off"]) + ("; correlated %.3f, law %.3f" % (r["correlated"], q["correlated"]) if q["correlated"] else ""))
        new = [(r["code"], r["p"], r["d"], r["matching"], r["matching.se"] / r["matching"]) for r in X]
        for p in (0.0005, 0.001, 0.002):
            q = [(r["correlated"], (r["d"] + 1) // 2, math.hypot(r["correlated.se"] / r["correlated"], SYSTEMATIC)) for r in X if r["code"] == "stim" and r["p"] == p]
            if q:
                out.setdefault("c of each noise", {})["%g" % p] = power(q)
                print("  matching with correlations, circuit B at %g %%: c = %.4f(%.4f)" % ((100 * p,) + power(q)))
        for name, z in [("all", new)] + [(a, [x for x in new if x[0] == a]) for a in PLAN] + [("small", [x for x in new if x[2] <= 7]), ("large", [x for x in new if x[2] >= 9])]:
            if len(z) >= 3:
                q = fit(z, Z)
                out["new fit " + name] = {k: q[k] for k in ("m", "m.se", "chi2", "numbers", "parameters", "rms", "largest")}
                print("  new points alone, %s: m = %.1f(%.1f), rms %.3f, largest %.3f" % (name, q["m"], q["m.se"], q["rms"], q["largest"]))
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
