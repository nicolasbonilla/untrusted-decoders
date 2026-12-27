#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
device_odds_read.py -- reads what runs/device_odds.py wrote: the exact odds L of the two answers for the public runs of a processor.

    python device_odds_read.py OUT.json FOLDER_OR_FILE.npz ...

For every group of files (distance, cycles, prior, both bases and all places together, and every file alone):
  errors   of the decoder "sign of L where |J| <= inner, sign of J beyond", of matching, of the sign of J and of the deposited decoders on the same runs; pairs: runs in which only one of two is wrong
  beyond   the runs with |J| > inner that got L as well: how often its sign is not that of J
  odds     logit of the share of right answers in bins of |L|, over the mean of L there (slope 1: the odds are what they say)
  law      with D replaced by L: P, W/P, B/P, sqrt(WB)/P and y/sqrt(x) at margins 1, 2, 3 for whole runs (runs beyond `inner` are closed for these margins)
  limit from failures   for every decoder the sum of min(1, e^-L) over the runs that it gets wrong, L with the sign of the truth: with the right noise model this is the same number for all of them, the errors of the best possible
           decoder, and so is "expected", the sum of 1 / (1 + e^|L|) over all runs.  Where they differ from each other and from the count, the noise model is not that of the machine.  (Added after law-dev-5, -7x, -7z were read.)
  worst    errors of the worst decoder behind the check with L at margin 1 over those of the correlated matching that was deposited
Guesses DV1 to DV6 of the log (entry 342) are scored at the end.  Written before any result of the jobs law-dev-* was opened.  Standard errors: blocks of runs (20), or the binomial law of the pairs.

An infinite L means that one answer had no explanation left within the width of the sweep; the other answer is given.  A run whose L is missing (nan: no time, no room) keeps the sign of J.  "odds" is the count for the
decoder that does this, and nothing in it is estimated.  "odds, whole" is an estimate of what would be counted if every chosen run had its L: the runs with L stand for those without it in layers of |J|, apart for runs in which J
is right and in which it is wrong.  In law-dev-5, -7x, -7z no chosen run is without L, and the two numbers are the same.  (Until December 26 runs with an infinite L were taken for missing ones, 2750 of 100 000 in law-dev-7x and
-7z, and the change from J to L was scaled as if the others were a fair sample of them: 1606(10) was given, 1623 are counted.)  "odds, J where one answer is left": the count if the sign of J is given in the runs with an infinite L.
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

NEAR = 4.5


def load(path):
    z = np.load(path)
    m = json.loads(str(z["meta"])) if "meta" in z.files else {}
    s = 1 - 2 * z["truth"].astype(int)                                                 # +1: the bit is 0
    q = re.match(r"(.+?)_dev_d(\d+)_(q\d+_\d+)_([XZ])_r(\d+)", os.path.basename(path))
    r = {"file": os.path.basename(path), "tag": q.group(1), "d": int(q.group(2)), "place": q.group(3), "basis": q.group(4), "cycles": int(q.group(5)), "meta": m, "run": z["run"], "s": s,
         "D": z["D"].astype(float) * s, "J": z["J"].astype(float) * s, "L": z["L"].astype(float) * s, "chosen": z["chosen"].astype(bool), "err": np.abs(z["err"].astype(float)),
         "width": z["width"].astype(float), "said": {k[5:]: (z[k] == z["truth"]) for k in z.files if k.startswith("pred_")}}
    return r


def join(R):
    out = {k: np.concatenate([r[k] for r in R]) for k in ("D", "J", "L", "chosen", "err", "width")}
    names = set.intersection(*[set(r["said"]) for r in R])
    out["said"] = {k: np.concatenate([r["said"][k] for r in R]) for k in sorted(names)}
    return out


def wrong(x):
    return np.where(x == 0, 0.5, (x < 0).astype(float))


def pair(a, b):
    """runs in which only a is wrong, only b"""
    return int((a & ~b).sum()), int((~a & b).sum())


def look(G, inner):
    n = len(G["D"])
    has = ~np.isnan(G["L"])
    own = np.where(has, G["L"], G["J"])
    bad = own < 0
    out = {"runs": n, "chosen": int(G["chosen"].sum()), "with L": int(has.sum()), "one answer left": int(np.isinf(G["L"]).sum()), "matching": float(wrong(G["D"]).sum()), "joint": float(wrong(G["J"]).sum()), "odds": float(wrong(own).sum()),
           "odds, J where one answer is left": float(wrong(np.where(np.isfinite(G["L"]), G["L"], G["J"])).sum()),
           "deposited": {k: int((~v).sum()) for k, v in G["said"].items()}}
    # the whole, if some runs did not get L: by layers of |J|, runs in which J is right and in which it is wrong apart
    est, var, rest, e = 0.0, 0.0, np.ones(n, bool), wrong(own)
    for a, b in ((-1.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, NEAR), (NEAR, inner)):
        for side in (G["J"] >= 0, G["J"] < 0):
            lay = (np.abs(G["J"]) > a) & (np.abs(G["J"]) <= b) & side
            k = lay & has
            if k.sum():
                est += e[k].mean() * lay.sum()
                var += lay.sum() ** 2 * e[k].var() / k.sum() * (1 - k.sum() / lay.sum())
                rest &= ~lay
    est += e[rest].sum()
    out["odds, whole"] = [est, math.sqrt(var)]
    size = np.abs(G["J"])
    out["chosen and with L, by |J|"] = [[a, b, int((G["chosen"] & (size > a) & (size <= b)).sum()), int((has & (size > a) & (size <= b)).sum())] for a, b in ((-1, 4), (4, 6), (6, 999))]
    out["pairs (only this wrong, only the other)"] = {k: pair(bad, ~v) for k, v in G["said"].items()}
    out["pairs (only this wrong, only the other)"]["joint"] = pair(bad, G["J"] < 0)
    left = np.minimum(1.0, np.exp(-own))
    out["expected"] = float((1 / (1 + np.exp(np.abs(own)))).sum())
    out["limit from failures"] = {k: [float(left[w].sum()), float(np.sqrt((left[w] ** 2).sum()))] for k, w in {"matching": G["D"] < 0, "joint": G["J"] < 0, **{k: ~v for k, v in G["said"].items()}}.items()}
    far = has & (np.abs(G["J"]) > inner)
    out["beyond"] = {"runs": int(far.sum()), "other sign": int(((G["L"] < 0) != (G["J"] < 0))[far].sum()), "share of all beyond": float(far.sum() / max(1, (np.abs(G["J"]) > inner).sum()))}
    out["last difference: median, 90 %, 99 %"] = [float(np.quantile(G["err"][has & np.isfinite(G["err"])], q)) if (has & np.isfinite(G["err"])).any() else None for q in (.5, .9, .99)]
    x, L = np.abs(G["L"]), G["L"]
    out["odds of the odds"] = []
    for a, b in ((0, .5), (.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 5), (5, 7)):
        k = has & (x > a) & (x <= b) & (np.abs(G["J"]) <= inner)
        if k.sum() < 50:
            continue
        right, m = float((L[k] > 0).mean()), int(k.sum())
        say = float((1 / (1 + np.exp(-x[k]))).mean())
        if 0 < right < 1:
            out["odds of the odds"].append({"bin": [a, b], "runs": m, "right": right, "said": say, "logit": math.log(right / (1 - right)), "logit said": math.log(say / (1 - say)),
                                            "se": 1 / math.sqrt(m * right * (1 - right))})
    if out["odds of the odds"]:
        q = [(r["logit said"], r["logit"], r["se"]) for r in out["odds of the odds"] if r["bin"][0] >= 1 and r["bin"][1] <= 4]
        if q:
            X, Y, E = np.array(q).T
            out["slope 1-4"] = [float((X * Y / E ** 2).sum() / (X ** 2 / E ** 2).sum()), float((X ** 2 / E ** 2).sum() ** -.5)]
    # the law with the odds
    P = wrong(own)
    out["law"] = {}
    for g in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        op = np.abs(own) <= g
        W, B = np.where(op, 1.0, P), np.where(op, 0.0, P)
        lo, hi = max(g - .5, 0), g + .5
        e = (np.abs(own) > lo) & (np.abs(own) <= hi)
        blocks = np.arange(n) % 20
        def f(k):
            p, w, b = P[k].sum(), W[k].sum(), B[k].sum()
            y, xx = (w - p) / max(p - b, .5), ((~bad) & e & k).sum() / max((bad & e & k).sum(), .5)
            return np.array([w / p, b / p, math.sqrt(w * b) / p, y / math.sqrt(xx), xx])
        full = f(np.ones(n, bool))
        jack = np.array([f(blocks != j) for j in range(20)])
        se = np.sqrt(19 / 20 * ((jack - jack.mean(0)) ** 2).sum(0))
        out["law"]["%g" % g] = {k: [float(a), float(b)] for k, a, b in zip(("W/P", "B/P", "root", "y/sqrt x", "x"), full, se)}
        out["law"]["%g" % g]["worst"] = float(W.sum())
    return out


def show(name, r):
    dep = ", ".join("%s %d" % kv for kv in sorted(r["deposited"].items(), key=lambda q: q[1]))
    print("%s: %d runs, L for %d of %d; errors: matching %.0f, sign of J %.0f, sign of L %.0f (whole %.0f +- %.0f); %s" % (
        name, r["runs"], r["with L"], r["chosen"], r["matching"], r["joint"], r["odds"], *r["odds, whole"], dep))
    print("   only ours wrong : only theirs: %s" % ", ".join("%s %d:%d" % (k, *v) for k, v in r["pairs (only this wrong, only the other)"].items()))
    print("   the odds expect %.0f; the limit from the failures of %s" % (r["expected"], ", ".join("%s %.0f(%.0f)" % (k, *v) for k, v in sorted(r["limit from failures"].items(), key=lambda q: q[1]))))
    print("   beyond: %s; last difference %s; slope %s" % (r["beyond"], ["%.2f" % x if x is not None else "-" for x in r["last difference: median, 90 %, 99 %"]], ["%.3f" % x for x in r.get("slope 1-4", [])]))
    print("   %s" % "; ".join("g=%s W/P %.3f(%.3f) B/P %.3f(%.3f) root %.3f(%.3f) y/sqrt x %.3f(%.3f) worst %d" % (
        g, *v["W/P"], *v["B/P"], *v["root"], *v["y/sqrt x"], v["worst"]) for g, v in r["law"].items() if g in ("1", "2", "3")), flush=True)


def main():
    out, files = sys.argv[1], []
    for a in sys.argv[2:]:
        files += sorted(glob.glob(os.path.join(a, "*_dev_*.npz"))) if os.path.isdir(a) else [a]
    R = [load(f) for f in files]
    inner = 7.0
    groups = {}
    for r in R:
        prior = "si" if "si" in r["tag"] else "rl"
        half = "even" if "ev" in r["tag"] else "odd" if r["d"] == 5 else "all"
        groups.setdefault(("d=%d" % r["d"], "%d cycles" % r["cycles"], prior, half), []).append(r)
    res = {}
    for k in sorted(groups, key=str):
        res[" ".join(k)] = look(join(groups[k]), inner)
        res[" ".join(k)]["files"] = [r["file"] for r in groups[k]]
        show(" ".join(k), res[" ".join(k)])
        for b in "XZ":
            q = [r for r in groups[k] if r["basis"] == b]
            if q and len(q) < len(groups[k]):
                res[" ".join(k) + " " + b] = look(join(q), inner)
    # d = 5, both halves
    q = [r for k, v in groups.items() if k[0] == "d=5" and k[2] == "rl" for r in v]
    if len({r["tag"] for r in q}) > 1:
        res["d=5 rl all"] = look(join(q), inner)
        show("d=5 rl all", res["d=5 rl all"])
    say = {}
    a = res.get("d=5 10 cycles rl odd")
    b = res.get("d=5 10 cycles si odd")
    c = res.get("d=7 13 cycles rl all")
    if a:
        say["DV1"] = {"rl": a["odds, whole"], "want": "5797 +- 15", "holds": abs(a["odds, whole"][0] - 5797) <= 15 + 2 * a["odds, whole"][1]}
    if b:
        say["DV1 si"] = {"si": b["odds, whole"], "want": "6129 +- 25", "holds": abs(b["odds, whole"][0] - 6129) <= 25 + 2 * b["odds, whole"][1]}
    if c:
        say["DV2"] = {"d=7, 13 cycles, X and Z": c["odds, whole"], "want": "1650-1820", "holds": 1650 <= c["odds, whole"][0] <= 1820}
    for k in ("d=5 10 cycles rl odd", "d=7 13 cycles rl all", "d=7 30 cycles rl all", "d=7 10 cycles rl all"):
        if k in res:
            say["DV4 " + k] = {"slope": res[k].get("slope 1-4"), "want": "0.75-0.97"}
            say["DV5 " + k] = {g: res[k]["law"][g]["y/sqrt x"] for g in ("1", "2", "3")}
            dep = [v for q, v in res[k]["deposited"].items() if q.startswith("corr")]
            say["DV6 " + k] = {"worst behind L at 1": res[k]["law"]["1"]["worst"], "correlated": dep}
    for k, v in say.items():
        print(k, v)
    json.dump({"groups": res, "guesses": say}, open(out, "w", encoding="utf-8"), indent=1, default=lambda v: v.item())


if __name__ == "__main__":
    main()
