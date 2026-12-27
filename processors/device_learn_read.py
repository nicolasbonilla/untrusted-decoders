#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
device_learn_read.py -- reads what runs/device_learn.py wrote: the exact odds of the public runs of a processor with a noise model learned from the events of the other half of the runs.

    python device_learn_read.py OUT.json RESULT_FOLDER_OR_FILE ... [--old RESULT_FOLDER ...] [--percycle deposited_d7.json]

For every experiment, both bases together and every length: errors, pairs with the deposited decoders, odds against the truth, limits told by the failures of the other decoders, as device_odds_read.py does (same functions); in
addition
  joint, learned    errors of the sign of the joint gap with the learned noise
  old               the same runs with the exact odds of the DEPOSITED noise model (--old): errors, pairs, and the mean of the two odds
  ratio             errors over those of the deposited ensemble (Libra where it was deposited, "harmony" otherwise) on the same runs, with the error from the pairs
  per cycle         ln(1 - 2P) over the cycles through the lengths that are there, for this decoder and for the deposited ones on the same lengths; errors from 400 bootstrap samples of the runs
An infinite L means that one answer had no explanation left within the width of the sweep; the other answer is given.  A run whose L is missing (nan: no time, no room) keeps the sign of the joint gap with the learned noise.
"Whole": the runs that got L stand for those of the same layer of |J| that did not, apart for runs in which the sign of J is right and for runs in which it is wrong (the answers are known by now).
Written before any of the jobs law-own-* was read.  Guesses LO1 to LO6: log, entry 357.
"""
import glob
import json
import math
import os
import sys

import numpy as np

import device_odds_read as R0

INNER = 5.0


def files_of(args):
    out = []
    for a in args:
        out += sorted(f for f in glob.glob(os.path.join(a, "*_dev_*.npz"))) if os.path.isdir(a) else [a]
    return [f for f in out if not f.endswith("_noise.npz")]


def load(f):
    r = R0.load(f)
    z = np.load(f)
    r["J_old"] = r["J"]
    if "J_learned" in z.files:
        r["J"] = z["J_learned"].astype(float) * r["s"]
    return r


def answers(r):
    """for every run of the experiment: is this decoder wrong; the weight that undoes a missing part (runs with L stand for those of their layer that did not get it)"""
    has, J = ~np.isnan(r["L"]), np.abs(r["J"])
    own = np.where(has, r["L"], r["J"])
    w = np.ones(len(J))
    for a, b in ((-1.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, R0.NEAR), (R0.NEAR, INNER)):
        for side in (r["J"] >= 0, r["J"] < 0):
            lay = (J > a) & (J <= b) & side
            if (lay & has).sum():
                w[lay & has] = lay.sum() / (lay & has).sum()
                w[lay & ~has] = 0.0
    return own < 0, w


def cycles_fit(P, se=None):
    """error for a cycle from {cycles: error of a run}: ln(1 - 2P) = a + n ln(1 - 2e), straight line with the binomial weights"""
    n = np.array(sorted(P), dtype=float)
    p = np.array([P[int(k)] for k in n])
    y, w = np.log(1 - 2 * p), (1 - 2 * p) ** 2 / (4 * p * (1 - p))
    if len(n) < 2:
        return float("nan")
    m = (w * n).sum() / w.sum()
    b = (w * (n - m) * y).sum() / (w * (n - m) ** 2).sum()
    return (1 - math.exp(b)) / 2


def main():
    a = sys.argv[1:]
    out, a = a[0], a[1:]
    old, per = [], None
    if "--percycle" in a:
        i = a.index("--percycle"); per = a[i + 1]; a = a[:i] + a[i + 2:]
    if "--old" in a:
        i = a.index("--old"); old, a = a[i + 1:], a[:i]
    R = [load(f) for f in files_of(a)]
    O = {}
    for f in files_of(old):
        r = R0.load(f)
        if "si" not in r["tag"]:
            O.setdefault((r["d"], r["place"], r["basis"], r["cycles"]), []).append(r)
    res, runs = {}, {}
    groups = {}
    for r in R:
        groups.setdefault((r["d"], r["cycles"]), []).append(r)
        groups.setdefault((r["d"], r["cycles"], r["basis"]), []).append(r)
        runs.setdefault((r["d"], r["basis"], r["cycles"]), []).append(r)
    for k in sorted(groups, key=lambda q: (q[0], q[1], len(q), str(q))):
        G = groups[k]
        name = "d=%d %d cycles%s" % (k[0], k[1], " " + k[2] if len(k) > 2 else "")
        J = R0.join(G)
        v = R0.look(J, INNER)
        v["joint, deposited noise"] = float(sum(R0.wrong(r["J_old"]).sum() for r in G))
        bad, w = map(np.concatenate, zip(*[answers(r) for r in G]))
        v["errors, whole"] = [float((bad * w).sum()), float(np.sqrt((bad * w ** 2 * (1 - 1 / np.maximum(w, 1))).sum()))]
        ref = next((q for q in ("libra", "harmony_rl", "harmony") if q in J["said"]), sorted(J["said"], key=lambda q: (~J["said"][q]).sum())[0])
        theirs = ~J["said"][ref]
        A, B = max(float((bad * w).sum()), .5), max(float((theirs * w).sum()), .5)
        se = math.sqrt((w ** 2 * (bad.astype(float) - A / B * theirs) ** 2).sum()) / B
        v["ratio"] = {"to": ref, "ratio": A / B, "se": se, "errors of it": int(theirs.sum())}
        both, X, Y = [], [], []
        for r in G:
            for o in O.get((r["d"], r["place"], r["basis"], r["cycles"]), []):
                _c, i, j = np.intersect1d(r["run"], o["run"], return_indices=True)
                assert (r["s"][i] == o["s"][j]).all()
                n = np.where(~np.isnan(r["L"][i]), r["L"][i], r["J"][i])
                m = np.where(~np.isnan(o["L"][j]), o["L"][j], o["J"][j])
                n, m = np.clip(n, -30, 30), np.clip(m, -30, 30)                        # for the mean of the odds
                full = ~np.isnan(r["L"][i]) | (np.abs(r["J"][i]) > INNER)
                both.append(full); X.append(n); Y.append(m)
        if both:
            f, x, y = np.concatenate(both), np.concatenate(X), np.concatenate(Y)
            x, y = x[f], y[f]
            v["old"] = {"runs": int(len(x)), "learned": int((x < 0).sum()), "deposited noise": int((y < 0).sum()), "only learned wrong": int(((x < 0) & (y >= 0)).sum()), "only the old wrong": int(((x >= 0) & (y < 0)).sum()),
                        "mean of the odds": {"%g" % q: int(((q * y + (1 - q) * x) < 0).sum()) for q in (0.1, 0.2, 0.3, 0.4, 0.5)}}
        v["files"] = [r["file"] for r in G]
        res[name] = v
        if len(k) == 2:
            R0.show(name, v)
            print("   whole %.0f(%.0f); sign of the joint gap: learned noise %.0f, deposited %.0f; over %s %.3f(%.3f)%s" % (
                *v["errors, whole"], v["joint"], v["joint, deposited noise"], ref, A / B, se, "; exact odds with the deposited noise, same runs: %s" % v["old"] if both else ""), flush=True)
    # the error for a cycle, distance 7
    rng, cyc = np.random.default_rng(1), {}
    for d in sorted({k[0] for k in runs}):
        tab = {}
        for (dd, b, n), G in runs.items():
            if dd != d:
                continue
            bad, w = map(np.concatenate, zip(*[answers(r) for r in G]))
            J = R0.join(G)
            tab[b, n] = dict({"ours": (bad, w)}, **{q: (~v, np.ones(len(v))) for q, v in J["said"].items()})
        lengths = sorted({n for _b, n in tab})
        if len(lengths) < 2:
            continue
        names = sorted(set.intersection(*[set(t) for t in tab.values()]))
        rows = {}
        for q in names:
            get = {}
            for b in "XZ":
                L = {n: tab[b, n][q] for n in lengths if (b, n) in tab}
                if len(L) < 2:
                    continue
                get[b] = [cycles_fit({n: (x * w).sum() / w.sum() for n, (x, w) in L.items()})]
                for _ in range(400):
                    P = {}
                    for n, (x, w) in L.items():
                        i = rng.integers(0, len(x), len(x))
                        P[n] = (x[i] * w[i]).sum() / w[i].sum()
                    get[b].append(cycles_fit(P))
            if get:
                M = np.mean([get[b] for b in get], axis=0)
                rows[q] = {"mean": [100 * M[0], 100 * float(M[1:].std())], **{b: [100 * get[b][0], 100 * float(np.std(get[b][1:]))] for b in get}}
        cyc["d=%d" % d] = {"cycles": lengths, "per cent for a cycle": rows}
        print("d = %d, %s cycles, error for a cycle in per cent: %s" % (d, lengths, "; ".join("%s %.4f(%.4f)" % (q, *r["mean"]) for q, r in sorted(rows.items(), key=lambda t: t[1]["mean"][0]))))
    say = {}
    a = res.get("d=7 13 cycles")
    if a:
        say["LO1"] = {"errors": a["errors, whole"], "want": "1420-1530", "holds": 1420 <= a["errors, whole"][0] <= 1530}
        if "slope 1-4" in a:
            say["LO5"] = {"slope": a["slope 1-4"], "want": "0.90-1.02", "holds": .90 <= a["slope 1-4"][0] <= 1.02}
        x = [v[0] for v in a["limit from failures"].values()]
        say["LO6"] = {"spread": (max(x) - min(x)) / float(np.mean(x)), "want": "<= 0.08", "holds": (max(x) - min(x)) / float(np.mean(x)) <= .08}
    a = res.get("d=5 10 cycles")
    if a:
        say["LO2"] = {"errors": a["errors, whole"], "want": "5330-5530", "holds": 5330 <= a["errors, whole"][0] <= 5530}
    a = res.get("d=7 30 cycles")
    if a:
        say["LO3"] = {"ratio": a["ratio"], "want": "0.78-0.85", "holds": .78 <= a["ratio"]["ratio"] <= .85}
    if "d=7" in cyc and "ours" in cyc["d=7"]["per cent for a cycle"]:
        q = cyc["d=7"]["per cent for a cycle"]["ours"]["mean"]
        say["LO4"] = {"per cent for a cycle": q, "want": "< 0.143", "holds": q[0] < .143}
    for k, v in say.items():
        print(k, v)
    json.dump({"groups": res, "per cycle": cyc, "guesses": say}, open(out, "w", encoding="utf-8"), indent=1, default=lambda v: v.item())


if __name__ == "__main__":
    main()
