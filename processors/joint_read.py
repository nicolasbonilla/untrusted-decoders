#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
joint_read.py -- the check for the joint measurement of two logical qubits by lattice surgery: puts the critical runs of joint_measurement.py together.

One row for each point: the outcome Z1 Z2 ("what": "outcome"), the bit of one of the two patches ("patch"), or a patch that is never joined, watched for d rounds ("memory").  For margins g:
W/P (worst decoder behind the check over matching), P/B (matching over a decoder that is told the right answer), sqrt(WB)/P, and correlated matching behind the check over matching.
"list": the sum over the list of the proof, which no decoder behind the check can pass; the drawn runs know it for the margin G, and for a smaller margin g it falls by exp(-tilt (G - g)).
"both": two checks, margin G for D outside and g = 1, 2, 3 for the gap J of correlated matching inside: the worst decoder, the one that is told the right answer, correlated matching, and
the sign of J, over the errors of matching in the same runs.

    python joint_read.py OUT.json RESULT_joint.json [...]
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get("UNTRUSTED_RUNS", ""), os.path.join(HERE, "..", "runs"), os.path.join(HERE, "..", "runs")):
    if _p and os.path.isfile(os.path.join(_p, "joint_measurement.py")):
        sys.path.insert(0, _p)
        break
import joint_measurement as JM  # noqa: E402


def main(out, files):
    rows, plain = {}, {}
    for f in files:
        for r in json.load(open(f, encoding="utf-8")):
            if "runs" in r:                                                                  # ordinary runs, for the comparison
                plain.setdefault((r["p"], r["d"]), []).append(r)
                continue
            rows.setdefault(("memory" if r.get("memory") else "patch" if r.get("bit") else "outcome", r["p"], r["d"], r["G"]), []).append(r)
    res = []
    for (what, p, d, G), rs in sorted(rows.items()):
        q = JM.reading(rs)
        s = rs[0]
        if any(abs(r["scale"] - s["scale"]) > 1e-12 * s["scale"] or r["tilt"] != s["tilt"] for r in rs):      # two machines may differ in the last binary digit of a sum
            raise SystemExit("two lists for one point: stop")
        q.update({"what": what, "runs": sum(r["kept"] for r in rs), "list": [s["scale"] * math.exp(-s["tilt"] * (G - g)) for g in q["margins"]], "states": s["states"], "seconds": max(r["seconds"] for r in rs)})
        P = q["failures of matching"]
        W, B = [sum(r["W"][i] for r in rs) for i in range(len(q["margins"]))], [sum(r["B"][i] for r in rs) for i in range(len(q["margins"]))]
        q["W/P.se"] = [w / P * math.sqrt(max(1 / P - 1 / w, 0)) for w in W]                      # the errors of matching are a part of the open runs or of B
        q["P/B.se"] = [P / b * math.sqrt(max(1 / b - 1 / P, 0)) if b else None for b in B]
        if "both" in s:
            ratio = lambda n: (n / P, math.sqrt(max(n, 1) * (1 + n / P)) / P)                    # noqa: E731    two counts from the same runs; taken as independent, which is too careful
            b = [r["both"] for r in rs]
            q["both"] = {"margins": b[0]["margins"], "J": ratio(sum(x["J"] for x in b)), "far": ratio(sum(x["far"] for x in b)),
                         **{name: [ratio(sum(x[k][i] for x in b)) for i in range(len(b[0]["margins"]))] for name, k in (("worst", "W"), ("best", "B"), ("correlated", "correlated"))}}
        res.append(q)
    memory = {(r["p"], r["d"]): r for r in res if r["what"] == "memory" and "both" not in r}
    for r in res:
        m = memory.get((r["p"], r["d"]))
        if m and r["what"] != "memory":
            x = r["P"] / m["P"]
            r["P over memory"], r["P over memory.se"] = x, x * math.hypot(r["P.se"] / r["P"], m["P.se"] / m["P"])
    for (p, d), rs in plain.items():
        c = JM.reading(rs)
        for r in res:
            if r["what"] == "outcome" and "both" not in r and (r["p"], r["d"]) == (p, d):
                r["counted"] = {"runs": sum(x["runs"] for x in rs), "failures": c["failures of matching"], "P": c["P"], "P.se": c["P.se"], "sigma": (r["P"] - c["P"]) / math.hypot(r["P.se"], c["P.se"])}
                print("counted at d %d, %g: P %.4g(%.1g), drawn %.4g(%.1g): %.1f standard errors" % (d, p, c["P"], c["P.se"], r["P"], r["P.se"], r["counted"]["sigma"]))
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    for r in res:
        i = [r["margins"].index(g) for g in (1.0, 2.0, 3.0)]
        print("%-8s %-6g d %-3d P %.4g(%.1g) over memory %s | W/P %s | P/B %s | mean %s | correlated behind, g=3 %.3f | list, g=3 %.3g" % (r["what"], r["p"], r["d"], r["P"], r["P.se"], "%.2f" % r["P over memory"] if "P over memory" in r else "-",
              " ".join("%.2f" % r["W/P"][k] for k in i), " ".join("%.2f" % r["P/B"][k] for k in i), " ".join("%.3f(%.3f)" % (r["mean"][k], r["mean.se"][k]) for k in i), r["correlated/P"][i[2]], r["list"][i[2]]))
        if "both" in r:
            b = r["both"]
            print("         two checks, %g outside: sign of J %.3f(%.3f), beyond the margin %.4f | worst at g = 1, 2, 3 %s | told the answer %s | correlated %s" % (r["G"], *b["J"], b["far"][0], " ".join("%.3f(%.3f)" % x for x in b["worst"]),
                  " ".join("%.3f" % x[0] for x in b["best"]), " ".join("%.3f" % x[0] for x in b["correlated"])))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
