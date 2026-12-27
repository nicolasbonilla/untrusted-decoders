#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ladder_spoiled.py -- square codes far below what can be counted, checked with a table of fault probabilities that is wrong on purpose (runs/ladder.py, "spoil": the odds of
every edge times F^u, u uniform between -1 and 1).  Does one more qubit still do what the error rate with this table says?  Written, with the guesses WT1 to WT5 of the log, before the runs
were sent.  For every point:
  P             error of the reference with the wrong table, and the factor against the right one (ladder_read.json, the same code and noise)
  curve         what one more qubit with the error rate p is worth, over the half circle and over Eq. (probit) for this P (half_circle_ladder.py)
  x = 4 and 9   sqrt(WB)/P and y / sqrt(x) at the margins where the odds at the edge, counted in a window of one half on both sides, are 4 and 9
  a             twice the tilt at which the law of D has mean zero
Standard errors: leaving out one group of ladders at a time.

    python -X utf8 -B ladder_spoiled.py OUT.json FILE_ladder.json ...
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "runs"))
import half_circle_ladder as HL                                               # noqa: E402
import half_circle_read as HC                                                 # noqa: E402
import ladder as LA                                                           # noqa: E402
import ladder_read as LR                                                      # noqa: E402

PS, X, GRID = HC.PS, (4.0, 9.0), np.arange(0.5, 9.01, 0.25)


def at_odds(x, f):
    """sqrt(WB)/P and y / sqrt(x) at the margins with the odds X at the edge; half of the doubts equal to a margin count on either side"""
    tie = np.abs(x) < 1e-9
    P = f[x < -1e-9].sum() + .5 * f[tie].sum()
    part = lambda sel, eq: f[sel].sum() + .5 * f[eq].sum()                                                                       # noqa: E731
    W = np.array([part(x < g - 1e-9, np.abs(x - g) < 1e-9) for g in GRID]) / P
    B = np.array([part(x < -g - 1e-9, np.abs(x + g) < 1e-9) for g in GRID]) / P
    up = np.array([f[(x > g - .5 - 1e-9) & (x < g + .5 + 1e-9)].sum() for g in GRID])
    dn = np.array([f[(x < -g + .5 + 1e-9) & (x > -g - .5 - 1e-9)].sum() for g in GRID])
    with np.errstate(divide="ignore", invalid="ignore"):
        o, y = np.log(up / dn), np.log((W - 1) / (1 - B))
    m, out = .5 * np.log(W * B), []
    for t in X:
        k = [i for i in range(len(GRID) - 1) if o[i] <= math.log(t) < o[i + 1]]
        if not k:
            out += [math.nan, math.nan, math.nan]
            continue
        i = k[0]
        c = (math.log(t) - o[i]) / (o[i + 1] - o[i])
        g, a, b = (z[i] + c * (z[i + 1] - z[i]) for z in (GRID, m, y))
        out += [g, math.exp(a), math.exp(b) / math.sqrt(t)]
    return np.array(out)


def main(a):
    points, out = {}, []
    for name in a[1:]:
        j = json.load(open(name, encoding="utf-8"))
        for pt in j["points"]:
            if pt["parts"] and pt.get("spoil"):
                points.setdefault(tuple(str(pt.get(b)) for b in ("code", "d", "T", "basis", "p", "spoil", "tilts")), dict(pt, parts=[]))["parts"] += pt["parts"]
    seeds = [q["seed"] for pt in points.values() for q in pt["parts"]]
    assert len(set(seeds)) == len(seeds), "two parts with the same seed"
    right = {(r["code"], r["d"], r["p"]): r["P"] for r in json.load(open(os.path.join(HERE, "ladder_read.json"), encoding="utf-8"))["points"]}
    for pt in points.values():
        H, t, at = LA.together(pt["parts"]), pt["tilts"], LA.means(pt["parts"])

        def one(h):
            x, f = LA.law(h, t, at)
            tilt, var = LR.tilted(x, f)
            return np.concatenate([[LA.numbers(h, t, False, at)[0], 2 * tilt, var], HL.curve(x, f), at_odds(x, f)])
        v, J = one(H.sum(axis=0)), np.array([one(H.sum(axis=0) - h) for h in H])
        se = np.sqrt((len(J) - 1) / len(J) * ((J - J.mean(axis=0)) ** 2).sum(axis=0))
        P, k = math.exp(v[0]), len(PS)
        r = {"code": pt["code"], "d": pt["d"], "T": pt["T"], "p": pt["p"], "spoil": pt["spoil"], "P": P, "P.se": se[0], "worse": P / right.get((pt["code"], pt["d"], pt["p"]), math.nan), "a": v[1], "a.se": se[1],
             "var": v[2], "circle": v[3:3 + k].tolist(), "circle.se": se[3:3 + k].tolist(), "form": HC.form(P).tolist()}
        r["over"] = [x / y for x, y in zip(r["circle"], r["form"])]
        for i, q in enumerate(X):
            z = 3 + k + 3 * i
            r["x=%g" % q] = {"margin": v[z], "mean": v[z + 1], "mean.se": se[z + 1], "root": v[z + 2], "root.se": se[z + 2]}
        r["lnP of the halves"] = [LA.numbers(LA.together(pt["parts"], h).sum(axis=0), t, False, at)[0] if all(np.sum(q["H"][h]) > 0 for q in pt["parts"]) else None for h in (0, 1)]
        out.append(r)
    out.sort(key=lambda r: (r["spoil"], r["p"], r["d"]))
    name = lambda r: "%g/%d d=%d %g" % (r["spoil"][0], r["spoil"][1], r["d"], r["p"])                                             # noqa: E731
    s, by = {}, {(r["spoil"][0], r["spoil"][1], r["p"], r["d"]): r for r in out}

    def score(key, q, good):
        s[key] = [bool(q) and all(good(x) for x in q), [(name(r[0]) if isinstance(r, tuple) else name(r)) for r in q if not good(r)], len(q)]
    score("WT1 the curve over Eq. (probit) at p = 0.3, 0.2, 0.1: within 4 % for d >= 11, within 6 % for d = 9", [r for r in out if r["d"] >= 9],
          lambda r: all(abs(r["over"][i] - 1) <= (.04 if r["d"] >= 11 else .06) for i in (1, 2, 3)))
    score("WT2 sqrt(WB)/P at x = 4 and 9, d >= 13: 0.93 to 1.03", [r for r in out if r["d"] >= 13], lambda r: all(.93 <= r["x=%g" % q]["mean"] <= 1.03 for q in X))
    score("WT3 y / sqrt(x) at x = 4 and 9, d >= 11: within 8 % of one", [r for r in out if r["d"] >= 11], lambda r: all(abs(r["x=%g" % q]["root"] - 1) <= .08 for q in X))
    q = [(by[16, 1, .002, 13], [by[16, 1, .002, d]["worse"] for d in (9, 13, 17)])] if all((16, 1, .002, d) in by for d in (9, 13, 17)) else []
    score("WT4 table wrong by up to 16 times, 0.2 %: at least 8 times as many errors at d = 13, and the factor grows from d = 9 to 13 to 17", q, lambda z: z[1][1] >= 8 and z[1][0] < z[1][1] < z[1][2])
    score("WT5 slope a with the table wrong by up to 16 times, d >= 9: 0.70 to 0.90", [r for r in out if r["d"] >= 9 and r["spoil"][0] == 16], lambda r: .70 <= r["a"] <= .90)
    s["against: a point with d >= 13 off Eq. (probit) by more than 10 % at p = 0.2"] = [[name(r) for r in out if r["d"] >= 13 and abs(r["over"][2] - 1) > .10]]
    json.dump({"p": PS, "points": out, "scores": s}, open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)
    for r in out:
        print("%-22s P %.3g(%.1f %%) = %.2f times the right table; a %.3f(%.3f); over the half circle %s; over Eq. (probit) %s; x = 4, 9: sqrt(WB)/P %.3f(%.3f) %.3f(%.3f), y/sqrt(x) %.3f(%.3f) %.3f(%.3f)" % (
            (name(r), r["P"], 100 * r["P.se"], r["worse"], r["a"], r["a.se"], " ".join("%.3f" % x for x in r["circle"]), " ".join("%.3f(%.3f)" % (x, e / f) for x, e, f in zip(r["over"], r["circle.se"], r["form"])))
            + tuple(r["x=%g" % q][n] for k in ("mean", "root") for q in X for n in (k, k + ".se"))))
    for k, x in s.items():
        print(k, "->", x)


if __name__ == "__main__":
    main(sys.argv[1:])
