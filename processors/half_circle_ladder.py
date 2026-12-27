#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
half_circle_ladder.py -- what one more qubit is worth (half_circle_read.py), for whole surface codes at very small error rates: the same files as ladder_read.py, the law f of the doubt D.
For a bit that shows the right answer and is flipped with probability p:  E(p) = min over the margins of (1 - p) Pr(D < -g) + p Pr(D <= g), over all margins between two values of |D|.
Law of large codes: E(p) = 2 sqrt(p (1 - p)) P.  Finite codes: closed form of half_circle_read.py from P alone.  Written before any of the results was opened; guesses HL1 to HL3 of the log.

    python -X utf8 -B half_circle_ladder.py OUT.json FILE_ladder.json ...
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "runs"))
import half_circle_read as HC                                                 # noqa: E402
import ladder as LA                                                           # noqa: E402

PS = HC.PS


def curve(x, f):
    """E(p) / P / (half circle), and P (relative scale of f); half of the ties count as errors of the reference"""
    i = np.argsort(x)
    x, f = x[i], f[i]
    tie = np.abs(x) < 1e-9
    P = f[x < -1e-9].sum() + .5 * f[tie].sum()
    v = np.unique(np.round(np.abs(x), 9))
    v = v[v < 12]
    g = (v[1:] + v[:-1]) / 2
    c = np.concatenate([[0.0], np.cumsum(f)])
    W, B = c[np.searchsorted(x, g, "right")] / P, c[np.searchsorted(x, -g, "left")] / P
    return np.array([min(1.0, ((1 - p) * B + p * W).min()) for p in PS]) / HC.CIRCLE


def main(a):
    points, out = {}, []
    for name in a[1:]:
        x = json.load(open(name, encoding="utf-8"))
        for pt in x["points"]:
            if pt["parts"]:
                k = tuple(str(pt.get(b)) for b in ("code", "d", "m", "T", "basis", "p", "unit", "tilts"))
                points.setdefault(k, dict(pt, parts=[]))["parts"] += pt["parts"]
    for pt in points.values():
        H, t, at = LA.together(pt["parts"]), pt["tilts"], LA.means(pt["parts"])
        r = curve(*LA.law(H.sum(axis=0), t, at))
        J = np.array([curve(*LA.law(H.sum(axis=0) - h, t, at)) for h in H])
        P = math.exp(LA.numbers(H.sum(axis=0), t, False, at)[0])
        out.append({"code": pt["code"], "d": pt["d"], "T": pt["T"], "p": pt["p"], "P": P, "ratio": r.tolist(), "error": np.sqrt((len(J) - 1) / len(J) * ((J - J.mean(axis=0)) ** 2).sum(axis=0)).tolist(),
                    "form": HC.form(P).tolist()})
    out.sort(key=lambda r: (r["code"], r["p"], r["d"]))
    s = {}
    q = [r for r in out if r["d"] >= 13 and r["p"] <= .0015]
    lim = ((1, .04), (2, .04), (3, .05), (4, .07))
    s["HL1 noise up to 0.15 %, d >= 13: half circle within 4, 4, 5, 7 % at p = 0.3, 0.2, 0.1, 0.05"] = [bool(q) and all(abs(r["ratio"][i] - 1) <= l for r in q for i, l in lim), [[r["code"], r["p"], r["d"]] + [round(x, 3) for x in r["ratio"]] for r in q]]
    q = [r for r in out if r["d"] >= 11 and r["p"] >= .002]
    s["HL2 noise 0.2 and 0.3 %, d >= 11: between 0.98 of the closed form and 1.03 at p = 0.3, 0.2, 0.1"] = [bool(q) and all(.98 * r["form"][i] <= r["ratio"][i] <= 1.03 for r in q for i in (1, 2, 3)),
                                                                                                          [[r["code"], r["p"], r["d"]] + [round(a / b, 3) for a, b in zip(r["ratio"], r["form"])] for r in q]]
    by = {(r["code"], r["p"], r["d"]): r["ratio"][4] for r in out}
    v = {c: [by[c, .001, d] for d in (7, 17)] for c in ("ours", "stim") if (c, .001, 7) in by and (c, .001, 17) in by}
    s["HL3 at 0.1 % and p = 0.05 the distance from the half circle is smaller at d = 17 than at d = 7"] = [bool(v) and all(abs(b - 1) < abs(a - 1) for a, b in v.values()), v]
    json.dump({"p": PS, "points": out, "scores": s}, open(a[0], "w", encoding="utf-8"), indent=1)
    for r in out:
        print("%s d=%d T=%d p=%g P %.3g  over the half circle %s   over the closed form %s" % (r["code"], r["d"], r["T"], r["p"], r["P"], " ".join("%.3f(%.3f)" % z for z in zip(r["ratio"], r["error"])),
                                                                                                 " ".join("%.3f" % (a / b) for a, b in zip(r["ratio"], r["form"]))))
    for k, x in s.items():
        print(k, "->", "YES" if x[0] else "NO", json.dumps(x[1])[:1500])


if __name__ == "__main__":
    main(sys.argv[1:])
