#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trace_sites.py -- what matching loses against the best possible decoder, from counts on the circuit alone: no decoding and nothing fitted.

A run in which matching errs has t = (d + 1)/2 faults on a shortest line between the sides; the other t - 1 places of the line make the other explanation, which is lighter by one fault.  A fault leaves a trace
in the other kind of detectors with probability 1 - phi.  The trace can be read if no other fault has touched it, with probability exp(-S p).  At each of the t - 1 other places something else has left
such a trace with probability 1 - exp(-A p).  Every trace has to be paid for by the explanation that has no fault at its place.  So with Y traces that can be read and Z accidental ones the truth needs t + Z
faults and the other explanation t - 1 + Y, and the best decoder is lost only if Y <= Z + 1:

    P(best) / P(matching) = Pr(Y <= Z + 1) ,     Y ~ Bin(t, (1 - phi) exp(-S p)) ,   Z ~ Bin(t - 1, 1 - exp(-A p)) .

At p -> 0 this is the law of the trace (trace_law.py).  S p is the total rate of the faults that share an event with the trace of a fault on a shortest line, A p that of the faults that leave a trace where
nothing happened (trace_touch.py).  phi: from the loss at p = 1e-6 where it was measured (d = 5, 7, 9), otherwise the count on the shortest lines (trace_circuit.py) less 0.25/d.

    python trace_sites.py OUT.json [LIMIT_WORTH.json]
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import noise_law as NL                                                                                                    # noqa: E402
import trace_law as TL                                                                                                    # noqa: E402


def left(d, phi, S, A, p):
    """P(best) / P(matching)"""
    t = (d + 1) // 2
    r, a = (1 - phi) * math.exp(-S * p), 1 - math.exp(-A * p)
    y = [math.comb(t, k) * r ** k * (1 - r) ** (t - k) for k in range(t + 1)]
    z = [math.comb(t - 1, k) * a ** k * (1 - a) ** (t - 1 - k) for k in range(t)]
    return sum(y[i] * z[j] for i in range(t + 1) for j in range(t) if i <= j + 1)


def step(phi, S, A, p):
    """by how much the loss grows from t to t + 1 in long codes"""
    r, a = (1 - phi) * math.exp(-S * p), 1 - math.exp(-A * p)
    return 1 / (math.sqrt((1 - r) * (1 - a)) + math.sqrt(r * a)) ** 2


def free(points, phi, count):
    """factors in front of the two counts, fitted; and the rms deviation"""
    from scipy.optimize import minimize
    chi = lambda th: sum(math.log(x * left(d, phi[c, d], th[0] * count[c, d]["touch"], th[1] * count[c, d]["accidental"], p)) ** 2 for c, p, d, x in points)      # noqa: E731
    r = minimize(chi, [1, 1], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9})
    return [float(x) for x in r.x] + [math.sqrt(r.fun / len(points))]


def load(name):
    return json.load(open(os.path.join(HERE, name), encoding="utf-8"))


def main():
    count = {(r["code"], r["d"]): r for r in load("trace_touch.json") if NL.BASIS[r["code"]] == r["basis"]}
    paths = {(r["code"], r["d"]): r["phi"] - NL.LESS / r["d"] for r in load("trace_circuit.json") if NL.BASIS[r["code"]] == r["basis"]}
    zero = {k: v for k, v in NL.zero().items() if k[1] <= 9}                          # what was known on 25 December 2026
    phi = {**paths, **{k: TL.solve(k[1], 1 / v[0]) for k, v in zero.items()}}

    def law(c, p, d, f=None):
        return 1 / left(d, (f or phi)[c, d], count[c, d]["touch"], count[c, d]["accidental"], p)
    known = [("stim", p, d, q, q * math.sqrt(1 / n + 1 / (n * q))) for p, D in TL.PUBLISHED.items() for d, (n, q) in D.items()] + [("ours", p, d, x[0], .005 * x[0]) for (p, d), x in NL.FIRST.items()]
    out = {"known": [], "expected": [], "step": [], "found": []}
    for c, p, d, x, e in known:
        out["known"].append({"code": c, "p": p, "d": d, "loss": x, "se": e, "sites": law(c, p, d), "all counted": law(c, p, d, paths)})
    rms = lambda key, R: math.sqrt(sum(math.log(r["loss"] / r[key]) ** 2 for r in R) / len(R))                                # noqa: E731
    out["rms"], out["rms, all counted"] = rms("sites", out["known"]), rms("all counted", out["known"])
    out["largest"] = max(abs(r["loss"] / r["sites"] - 1) for r in out["known"])
    pts = [(r["code"], r["p"], r["d"], r["loss"]) for r in out["known"]]
    out["factors"] = free(pts, phi, count)
    for name, (x, y) in {"touch alone": (1, 0), "accidental alone": (0, 1)}.items():
        out["rms, " + name] = math.sqrt(sum(math.log(q * left(d, phi[c, d], x * count[c, d]["touch"], y * count[c, d]["accidental"], p)) ** 2 for c, p, d, q in pts) / len(pts))
    print("free factors: %.2f %.2f, rms %.3f; touch alone rms %.3f, accidental alone %.3f" % (*out["factors"], out["rms, touch alone"], out["rms, accidental alone"]))
    print("known points: rms %.3f, largest %.3f; phi from the count too: rms %.3f" % (out["rms"], out["largest"], out["rms, all counted"]))
    for r in out["known"]:
        print("  %s %g d=%d: %.2f(%.2f), sites %.2f (%+.1f %%), all counted %.2f" % (r["code"], r["p"], r["d"], r["loss"], r["se"], r["sites"], 100 * (r["loss"] / r["sites"] - 1), r["all counted"]))
    for c, P in NL.PLAN.items():
        for p, D in P.items():
            for d in D:
                out["expected"].append({"code": c, "p": p, "d": d, "sites": law(c, p, d), "all counted": law(c, p, d, paths)})
            print("  expected, circuit %s, %g %%: " % (c, 100 * p) + ", ".join("d=%d %.2f" % (r["d"], r["sites"]) for r in out["expected"] if (r["code"], r["p"]) == (c, p)))
    for c in NL.PLAN:
        d = max(x for q, x in count if q == c)
        for p in (1e-6, .0005, .001, .002, .003, .005, .0077, .01):
            out["step"].append({"code": c, "p": p, "d": d, "step": step(phi[c, d], count[c, d]["touch"], count[c, d]["accidental"], p)})
        print("  growth from t to t + 1 in long codes, circuit %s (counts of d = %d): " % (c, d) + ", ".join("%g %%: %.2f" % (100 * r["p"], r["step"]) for r in out["step"] if r["code"] == c))
    if len(sys.argv) > 2:
        want = {(r["code"], r["p"], r["d"]): r for r in out["expected"]}
        for r in json.load(open(sys.argv[2], encoding="utf-8")):
            q = want.get((r["code"], r["p"], r["d"]))
            if q:
                out["found"].append(dict(q, loss=r["matching"], se=r["matching.se"], off=r["matching"] / q["sites"] - 1))
                print("  %s %g d=%d: loss %.2f(%.2f), sites %.2f, off %+.1f %%" % (r["code"], r["p"], r["d"], r["matching"], r["matching.se"], q["sites"], 100 * out["found"][-1]["off"]))
        if out["found"]:
            out["rms, new"] = rms("sites", out["found"])
            out["factors, new"] = free([(r["code"], r["p"], r["d"], r["loss"]) for r in out["found"]], phi, count)
            far = [r for r in out["found"] if r["d"] >= 13]
            one = {(r["code"], r["p"], r["d"]): r["law"] for r in load("noise_law.json")["expected"]}
            if far:
                out["rms, d >= 13"] = [rms("sites", far), math.sqrt(sum(math.log(r["loss"] / one[r["code"], r["p"], r["d"]]) ** 2 for r in far) / len(far))]
                print("  d >= 13: rms %.3f, of the law with one constant %.3f" % tuple(out["rms, d >= 13"]))
            print("  free factors for the new points: %.2f %.2f, rms %.3f" % tuple(out["factors, new"]))
            print("  new points: rms %.3f, largest %.3f" % (out["rms, new"], max(abs(r["off"]) for r in out["found"])))
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
