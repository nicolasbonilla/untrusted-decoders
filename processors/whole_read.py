#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
whole_read.py -- all errors of a released network that no check holds, counted on ordinary runs (runs/whole_count.py), over the errors of matching.

    python whole_read.py OUT.json drawn_read.json net_law.json WHOLE.json ...

The errors of matching are too few to be counted at most of these points; their rate P comes from the exact draws (drawn_read.json).  Runs with D >= G were not asked in: every ratio is a lower limit of the whole one, and is
compared with what the law of net_law.py says below the same G.  Also here: where the errors lie, beta from the count alone, and the guesses WC1 to WC5 of the log.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import net_law as NL                                                                 # noqa: E402


def main():
    out, drawn, laws = sys.argv[1], json.load(open(sys.argv[2], encoding="utf-8"))["points"], json.load(open(sys.argv[3], encoding="utf-8"))
    rate = {(r["code"], r["p"], r["d"], r["basis"]): r["P"] for r in drawn}
    law = {(r["code"], r["p"], r["d"], r["basis"], r["decoder"]): r for r in laws}
    rows = []
    for f in sys.argv[4:]:
        for r in json.load(open(f, encoding="utf-8"))["points"]:
            key = (r["code"], r["p"], r["d"], r["basis"])
            P, n = rate.get(key), r["runs"]
            counted = r["matching"] / n
            rec = {"code": r["code"], "p": r["p"], "d": r["d"], "basis": r["basis"], "G": r["G"], "runs": n, "P": P or counted, "P counted": [counted, math.sqrt(max(r["matching"], 1)) / n], "matching": r["matching"],
                   "P from": "exact draws" if P else "count", "decoders": {}}
            P = rec["P"]
            seen = sum(m for _x, _y, m in r["seen"])
            rec["runs below G"] = seen / n
            for name, t in r["decoders"].items():
                x = [(a / 2 + .25, m, s, v) for a, w, m, s, v in t if w == 1]        # the bin holds D from a/2 to a/2 + 1/2 (signed)
                lost, var = sum(q[2] for q in x), sum(q[3] for q in x)
                by = {}
                for D, _m, s, v in x:
                    b = by.setdefault(int(math.floor(D)), [0.0, 0.0])
                    b[0], b[1] = b[0] + s / n / P, b[1] + v / (n * P) ** 2
                e = {"wrong runs": sum(q[1] for q in x), "errors": [lost, math.sqrt(var)], "ratio": [lost / n / P, math.sqrt(var) / n / P],
                     "beyond 8": [sum(q[2] for q in x if q[0] > 8) / max(lost, 1e-9)], "beyond 20": [sum(q[2] for q in x if q[0] > 20) / max(lost, 1e-9)],
                     "by D": sorted([k, v[0], math.sqrt(v[1])] for k, v in by.items())}
                z = NL.fit({k: (v[0], math.sqrt(v[1])) for k, v in by.items() if k >= 0}, P, r["G"])
                if z:
                    e["beta"], e["beta.se"], e["chi2"], e["dof"] = z[1], math.sqrt(z[2][1][1]), z[3], z[4]
                y = law.get(key + (name,))
                if y:
                    e["law"] = y["D<0"] + NL.whole(y["P"], y["q0"], y["beta"], r["G"])
                    e["law, whole"] = y["whole"]
                rec["decoders"][name] = e
            rows.append(rec)
    at = {(r["p"], r["d"]): r for r in rows if r["code"] == "ours" and "fast" in r["decoders"]}
    v = lambda p, d: at[p, d]["decoders"]["fast"]["ratio"] if (p, d) in at else None        # noqa: E731
    W = {}
    def guess(k, want):
        W[k] = [{"p": p, "d": d, "from": lo, "to": hi, "found": v(p, d), "holds": None if v(p, d) is None else bool(lo <= v(p, d)[0] <= hi)} for p, d, lo, hi in want]
    guess("WC1", [(.001, 9, 1.5, 2.3), (.001, 11, 3.5, 7), (.001, 13, 5, 12)])
    guess("WC2", [(.001, 17, 10, 55)])
    guess("WC3", [(.0005, 9, 20, 100), (.0005, 13, 80, 800)])
    guess("WC4", [(.002, 9, 1.0, 1.5), (.002, 13, 1.5, 6)])
    a, b = at.get((.001, 11)), at.get((.001, 13))
    if a and b:
        x = [q["decoders"]["fast"]["errors"][0] / q["runs"] for q in (a, b)]
        s = math.hypot(*(q["decoders"]["fast"]["errors"][1] / q["decoders"]["fast"]["errors"][0] for q in (a, b)))
        W["WC5"] = {"error rate of matching falls by": a["P"] / b["P"], "of Fast by": [x[0] / x[1], s * x[0] / x[1]], "at most": 6, "holds": bool(x[0] / x[1] < 6)}
    json.dump({"rows": rows, "guesses": W}, open(out, "w", encoding="utf-8"), indent=1)
    for r in rows:
        print("%.2f %% d=%2d G=%g: %.3g runs (below G %.2g), matching %d errors, rate %.3g, counted %.3g(%.1g)" % (100 * r["p"], r["d"], r["G"], r["runs"], r["runs below G"], r["matching"], r["P"], *r["P counted"]))
        for n, e in r["decoders"].items():
            print("    %-10s %d wrong runs, errors over matching %.3g(%.2g); beyond D = 8: %.2f, beyond 20: %.2f%s%s" % (n, e["wrong runs"], *e["ratio"], e["beyond 8"][0], e["beyond 20"][0],
                  "; beta %.3f(%.0f), chi2 %.0f for %d" % (e["beta"], 1e3 * e["beta.se"], e["chi2"], e["dof"]) if "beta" in e else "", "; law %.3g" % e["law"] if "law" in e else ""))
    print(json.dumps(W)[:1500])


if __name__ == "__main__":
    main()
