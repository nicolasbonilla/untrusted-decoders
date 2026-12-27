#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bound_read.py -- the worst decoder behind the check, sampled (job law-margin, margin_sample.py), against the computed bounds for the same circuits.

Guesses of entries 264 (M1 to M4) and 266 (PL4) of the log.  'ways': theory/dangerous_ways.py (a piece of a path costs no more than the lightest way between its ends);
'edge': theory/dangerous_paths.py (... than one edge).  Both with whole effects.  A sampled number counts ties as open.

usage: python -I -X utf8 -B bound_read.py OUT.json
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.dirname(HERE)


def bounds(name):
    out = {}
    f = os.path.join(UP, "theory", "bound", name)
    if os.path.exists(f):
        for z in open(f, encoding="utf-8"):
            r = json.loads(z)
            if r["correlated"]:
                out[r["d"], r["basis"], r["p"]] = {float(g): v["paths"] + v["rest"] for g, v in r["correlated"].items() if isinstance(v, dict)}
    return out


def main(argv):
    x = json.load(open(os.path.join(UP, "runs", "output", "law-margin", "mg_margin.json"), encoding="utf-8"))
    G, new, old, rows = x["margins"], bounds("finite_ways.jsonl"), bounds("finite_whole.jsonl"), []
    print("margins", G)
    for r in sorted(x["points"], key=lambda r: (r["p"], r["basis"], r["d"])):
        k, n = (r["d"], r["basis"], r["p"]), r["shots"]
        half = r["wrong"] + r["ties"] / 2                                              # 'wrong' are the shots without a tie
        assert r["worst"][0] == r["wrong"] + r["ties"]
        row = {"d": r["d"], "T": r["T"], "basis": r["basis"], "p": r["p"], "shots": n, "wrong": r["wrong"], "ties": r["ties"], "worst": dict(zip(map(str, G), r["worst"])), "bound": {}, "ratio": {}, "sigma": {}}
        for name, B in (("ways", new.get(k)), ("edge", old.get(k))):
            if B:
                row["bound"][name] = {str(g): B[float(g)] for g in G if float(g) in B}
                row["ratio"][name] = {str(g): B[float(g)] * n / w for g, w in zip(G, r["worst"]) if float(g) in B and w}
                row["sigma"][name] = {str(g): (w - B[float(g)] * n) / math.sqrt(max(w, 1)) for g, w in zip(G, r["worst"]) if float(g) in B}
        row["price"] = {str(g): w / max(half, 1e-9) for g, w in zip(G, r["worst"])}
        rows.append(row)
        g3 = str(G[[float(g) for g in G].index(3.0)])
        g0 = str(G[[float(g) for g in G].index(0.0)])
        say = "d=%2d %s p=%.2f%% %9d shots: wrong %5d ties %4d worst g=0 %5d g=3 %6d" % (r["d"], r["basis"], 100 * r["p"], n, r["wrong"], r["ties"], row["worst"][g0], row["worst"][g3])
        for name in ("ways", "edge"):
            if name in row["bound"]:
                say += " | %s: bound g=3 %.3g, over sampled %.2f (g=0 %.2f)" % (name, row["bound"][name][g3], row["ratio"][name].get(g3, float("nan")), row["ratio"][name].get(g0, float("nan")))
        print(say)
    json.dump({"margins": G, "points": rows}, open(argv[0], "w"), indent=1)
    worst = max((s, r["d"], r["basis"], r["p"], name, g) for r in rows for name in r["sigma"] for g, s in r["sigma"][name].items())
    print("M1 largest (sampled - bound) / sigma over all points, margins and both bounds: %.1f at %r -> %s" % (worst[0], worst[1:], "holds" if worst[0] <= 0 else "ABOVE THE BOUND" if worst[0] > 3 else "above by less than three sigma"))
    P = [r for r in rows if r["p"] == 0.001 and r["basis"] == "X"]
    for d, lo, hi in ((5, 2, 3.5), (7, 5, 8), (9, 10, 18), (11, 18, 40)):
        for r in P:
            if r["d"] == d:
                for name in ("edge", "ways"):
                    if name in r["ratio"]:
                        q = r["ratio"][name]["3.0" if "3.0" in r["ratio"][name] else "3"]
                        print("M2 d=%d %s: bound over sampled %.2f in [%g, %g]: %s" % (d, name, q, lo, hi, "holds" if lo <= q <= hi else "FAILS"))
    for r in rows:
        if r["d"] >= 5:
            m = r["wrong"] + r["ties"] / 2
            w = r["worst"]["3.0" if "3.0" in r["worst"] else "3"]
            print("M3 d=%d %s p=%.2f%%: worst g=3 over matching (ties half) %.2f(%.0f%%) %s%s" % (r["d"], r["basis"], 100 * r["p"], w / m, 100 / math.sqrt(m), "in" if 4.5 <= w / m <= 7 else "OUT of", " [4.5, 7]")
                  + ("; PL4 [3.9, 5.5] %s" % ("holds" if 3.9 <= w / m <= 5.5 else "FAILS") if r["p"] == 0.002 and r["d"] >= 9 else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
