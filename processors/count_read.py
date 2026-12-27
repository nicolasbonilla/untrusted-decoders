#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
count_read.py -- a plain count of errors on the test on which the most accurate published decoders are compared.  The decoder of share.py, mode "judge", answers every run and never sees the right answer:
matching where its gap |D| is above "outer", the sign of the joint gap J where |J| is above "inner", and else the sign of the odds L from all explanations (sums by chance, fair_sweep.py).  Its errors are counted,
nothing is weighted.  This does not use the sums as a measure of the limit: a loss of explanations would show as more errors.
The same runs say what two checks do, one inside the other, with the margins G = "outer" and g up to "inner": every run that is open to both is stored with its gaps and its right bit, and the errors outside are counted.
With the odds L as the inner judge where |J| is at most 4, and the sign of J elsewhere, the worst decoder is measured against correlated matching, whose error rate is published: at the margin 1, and at the margin at which it should
break even, 2 ln[(R - exp(-G/2) M) / X] with the errors R of correlated matching, M of matching and X of this judge.

    python count_read.py OUT.json PUBLISHED.json LIMIT.json JUDGED_share.json [JUDGED_share.json ...]          (LIMIT.json: share_si1000.json, for the best possible decoder; "-" if it is not there)
"""
import json
import math
import os
import sys

import numpy as np


def one_round(E, n):
    """errors for one round from the share of wrong answers after n rounds, and its derivative"""
    return 0.5 * (1 - (1 - 2 * E) ** (1 / n)), (1 - 2 * E) ** (1 / n - 1) / n


def quotient(a, b):
    """a and b with their standard errors, independent"""
    x = a[0] / b[0]
    return [x, x * math.hypot(a[1] / a[0], b[1] / b[0])]


def two_checks(T, D, J, bit, G, margins, reps=400):
    """decoders behind two checks over what the law of the two prices says.  T: errors of matching, those with |D| > G, errors of the sign of J with |J| above the stored part and |D| <= G; D, J (for the bit 0) and the right bit of all
    runs with |D| <= G and |J| up to there.  The errors of the sign of J where |D| > G are taken from matching, which decides there; standard errors from repeated draws"""
    R = np.random.default_rng(1)
    s = np.where(bit == 0, 1.0, -1.0) * J                                            # positive: J prefers the right answer
    lost = 1.0 * (s < -1e-9) + 0.5 * (np.abs(s) <= 1e-9)
    W = np.concatenate([np.ones((1, len(s))), R.poisson(1.0, size=(reps, len(s)))]).astype(np.float32)
    t = np.concatenate([[T], np.stack([R.poisson(max(0.0, T[0] - T[1]), reps) + (b := R.poisson(T[1], reps)), b, R.poisson(T[2], reps)], axis=1)]).astype(float)
    sign = t[:, 2] + W @ lost
    out = {"sign of J over matching": sign / t[:, 0], "outer check alone leaves": t[:, 1] / t[:, 0]}
    for g in margins:
        shut = t[:, 1] + t[:, 2] + W @ (lost * (np.abs(s) > g + 1e-9))
        both = {"worst": shut + W @ (1.0 * (np.abs(s) <= g + 1e-9)), "all-knowing": shut}
        for k, sg in (("worst", 1), ("all-knowing", -1)):
            law = math.exp(sg * g / 2) * sign + math.exp(-G / 2) * t[:, 0]
            out["g%g %s over matching" % (g, k)], out["g%g %s over the law" % (g, k)] = both[k] / t[:, 0], both[k] / law
    return {k: [float(x[0]), float(x[1:].std())] for k, x in out.items()}


def with_odds(T, D, J, L, other, bit, G, known, near=4.0, reps=400):
    """the worst decoder behind two checks whose inner judge is the sign of L where |J| <= near and of J elsewhere, over a decoder that errs known[0] times in these runs (relative standard error known[1]).  T as in two_checks"""
    R = np.random.default_rng(2)
    X = np.where(bit == 0, 1.0, -1.0) * np.where(np.abs(J) <= near, L, J)                                  # positive: the judge prefers the right answer
    lost = 1.0 * (X < -1e-9) + 0.5 * (np.abs(X) <= 1e-9)
    w = np.concatenate([np.ones((1, len(X))), R.poisson(1.0, size=(reps, len(X)))])
    t = np.concatenate([[T], np.stack([R.poisson(T[0], reps), R.poisson(T[1], reps), R.poisson(T[2], reps)], axis=1)]).astype(float)
    shut = t[:, 1] + t[:, 2]
    judge = shut + w @ lost
    g0 = 2 * np.log((known[0] - math.exp(-G / 2) * t[:, 0]) / judge)
    out = {"errors of the yardstick, expected": known[0], "judge": float(judge[0]), "margin of break-even": [float(g0[0]), float(g0[1:].std())], "open to both": int((np.abs(X) <= 1.0).sum()), "runs with odds": int((np.abs(J) <= near).sum()),
           "yardstick in these runs": float(T[1] + T[2] + (other != bit).sum())}                        # where |J| or |D| is large it answers as the gap says, up to rare cases
    for name, g in (("g1", np.ones(reps + 1)), ("break-even", g0)):
        worst = shut + np.array([(q * ((X <= m + 1e-9) if m >= 0 else lost)).sum() for q, m in zip(w, g)])
        x = worst / known[0]
        out[name] = {"worst": float(worst[0]), "over the yardstick": [float(x[0]), float(math.hypot(x[1:].std(), x[0] * known[1]))], "over matching": [float(worst[0] / T[0]), float((worst / t[:, 0])[1:].std())]}
    return out


def main(out, published, limit, *files):
    P = json.load(open(published, encoding="utf-8"))["decoders"]
    lim = {} if limit == "-" else {r["d"]: r["limit"] for r in json.load(open(limit, encoding="utf-8"))["rows"] if r["code"] == "si1000" and r["p"] == 0.0015 and "limit" in r}
    S, runs = {}, {}
    for f in files:
        for i, r in enumerate(json.load(open(f, encoding="utf-8"))["points"]):
            if r["from"] == "judge" and "tally" in r and r["code"] == "si1000":
                s = S.setdefault((r["d"], r["T"] - 1), {"files": 0, "runs": 0, "matching wrong": 0.0, "decoder wrong": 0.0, "far": 0.0, "middle": 0.0, "inside": 0.0, "with odds": 0, "with J": 0.0, "prefers": 0, "expected": 0.0, "error2": 0.0, "shifts": []})
                s["files"] += 1
                for a, b in (("runs", r["runs"]), ("matching wrong", r["matching wrong"]), ("decoder wrong", r["decoder wrong"]), ("far", r["tally"][1]), ("middle", r["tally"][2]), ("with J", r["tally"][3]), ("inside", r["inside"]),
                             ("with odds", r["judged"]), ("prefers", r["prefers"]), ("expected", r["expected"]), ("error2", r["error"] ** 2)):
                    s[a] += b
                s["shifts"].append([r["shift"], r["shift.se"]])
                z = np.load(f.replace(".json", "_%d.npz" % i), allow_pickle=False)
                runs.setdefault((r["d"], r["T"] - 1, r["outer"], r["inner"]), []).append((np.array(r["tally"][:3], dtype=float), *(z[k].astype(float) for k in ("D", "J", "bit", "L", "with"))))
    rows = []
    for (d, n), s in sorted(S.items()):
        q = {"d": d, "cycles": n, **{k: v for k, v in s.items() if k not in ("error2", "shifts")}, "expected.se": math.sqrt(s["error2"])}
        w = [1 / e ** 2 for _x, e in s["shifts"]]
        q["shift"] = [sum(a * x for a, (x, _e) in zip(w, s["shifts"])) / sum(w), sum(w) ** -0.5]
        for name in ("decoder", "matching"):
            k = s[name + " wrong"]
            e, slope = one_round(k / s["runs"], n)
            q[name] = [e, slope * math.sqrt(k) / s["runs"]]
        for name, row in P.items():
            if str(d) in row:
                v = row[str(d)]
                p = [v["value"], v["value"] * math.log(v["high"] / v["low"]) / 2 / 1.96]
                q["over " + name] = quotient(q["decoder"], p)
                if name == "PyMatching":
                    q["scale"] = quotient(q["matching"], p)
        if d in lim:
            q["over the best"] = quotient(q["decoder"], lim[d])
        q["two checks"] = {}
        for (d1, n1, G, top), Z in runs.items():
            if (d1, n1) == (d, n):
                q["two checks"]["G%g" % G] = two_checks(sum(z[0] for z in Z), *(np.concatenate([z[k] for z in Z]) for k in (1, 2, 3)), G, [g for g in (1.0, 2.0, 3.0) if g <= top])
                v = P["PyMatching with correlations"].get(str(d))
                if v:
                    known = 0.5 * (1 - (1 - 2 * v["value"]) ** n) * s["runs"], math.log(v["high"] / v["low"]) / 2 / 1.96
                    D, J, bit, L, other = (np.concatenate([z[k] for z in Z]) for k in (1, 2, 3, 4, 5))
                    q.setdefault("two checks with the odds", {})["G%g" % G] = with_odds(sum(z[0] for z in Z), D, J, L, other, bit, G, known)
        rows.append(q)
        print("d = %d, %d rounds, %d files: %d runs, matching wrong in %g, our decoder in %g (gap of matching clear %g, joint gap clear %g, odds %g of %d runs)" % (d, n, s["files"], s["runs"], s["matching wrong"], s["decoder wrong"], s["far"], s["middle"], s["inside"], s["with odds"]))
        print("   for one round %.4g(%.2g); " % tuple(q["decoder"]) + "; ".join("%s %.3f(%.3f)" % (k, *v) for k, v in q.items() if k.startswith("over ") or k == "scale"))
        for G, two in q["two checks"].items():
            print("   two checks, %s: " % G + "; ".join("%s %.3f(%.3f)" % (k, *x) for k, x in two.items()))
        for G, x in q.get("two checks with the odds", {}).items():
            print("   the odds as the inner judge, %s, against correlated matching: %s" % (G, x))
        print("   the odds prefer the right answer in %d runs, expected %.1f(%.1f); shift of L toward matching %.3f(%.3f)" % (s["prefers"], s["expected"], q["expected.se"], *q["shift"]))
    json.dump({"what": "a decoder that uses the odds from all explanations, counted on the test of the published decoders (count_read.py)", "rows": rows}, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
