#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fourth_processor.py -- the square-root law on a processor whose data had not been opened: 72 qubits, 2024, 35 samples in time, freshly calibrated and not
(public record 10.5281/zenodo.13273331, google_72Q_surface_code_d3_d5_set2; runs law-g72-0 to -3, weights of the shot, conditional.py).
Written before the runs were sent; plan and guesses Q1 to Q7: log, 2026-12-24.

  D        difference of the two weights, positive if the lighter explanation has the right answer
  K, S     Pr(|D| > g), E[sign D ; |D| > g];   M = -ln S(0) / 2,   H = -ln(K S / S(0)) / 2,   G = -ln(K S(0) / S) / 2   (sums over places)
  Q1  y / sqrt(x) at g = 1, 2, 3, 4: y = H / G, x = dH / dG at the edge (half width 0.5); d = 5, one group per sample and length, pooled
  Q2  slope a = 2 ln y / g at g = 3 against the length, and the slope of one exponential for whole runs
  Q3  worst decoder behind the check with margin 3, per place: 1 + H / M
  Q4  lines through 10, 20, 30 cycles predict 50: worst and best decoder, sample by sample
  Q5  the nine deposited decoders behind the check with margin 3
  Q6  error per cycle (M / cycles, (M + H) / cycles) from d = 3 (five patches) to d = 5: reference and worst decoder
  Q7  (exploratory) slope a against the error per cycle, over the samples

usage: python -X utf8 -B fourth_processor.py OUT.json FOLDER [FOLDER ...]        python ... --trial OUT.json   (known data of the processor of 2024)
"""
import collections
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edge_average as EA                                                     # noqa: E402
import price_long as L                                                        # noqa: E402
import signed_tail as ST                                                      # noqa: E402

GS, SHORT, LONG = (1.0, 2.0, 3.0, 4.0, 5.0), (10, 20, 30), 50


def read(f):
    z = np.load(f, allow_pickle=False)
    a0, gap, ob = z["a0_conditional"].astype(np.int8), z["gap_conditional"].astype(np.float64), z["obs"].astype(np.int8)
    return {"D": np.where(a0 == ob, gap, -gap), "a0": a0, "gap": gap, "ob": ob, "pub": {k[4:]: z[k].astype(np.int8) for k in z.files if k.startswith("pub_")}}


def costs(D, g):
    """(H, G, M) of the head of this file"""
    n, P = len(D), float((D < 0).mean() + .5 * (D == 0).mean())
    M, (u, b) = -.5 * math.log(1 - 2 * P), EA.ub(D, g, n)
    return u + b - M, M - b, M


def edge(D, g, rng):
    q = EA.point(D, g)
    if q is None:
        return None
    f = lambda z: np.array([math.log(z[1]) - .5 * math.log(z[0]), 2 * math.log(z[1]) / g])
    jk = [EA.point(np.delete(D, b), g) for b in np.array_split(rng.permutation(len(D)), 10)]
    jk = np.array([f(x) for x in jk if x is not None])
    if len(jk) < 10:
        return None
    e = np.sqrt(.9 * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
    return f(q), e, q[0]


def pool(v, e):
    w = 1 / np.asarray(e) ** 2
    m = float((w * np.asarray(v)).sum() / w.sum())
    return m, float(w.sum() ** -.5), float((w * (np.asarray(v) - m) ** 2).sum()), len(w) - 1


def per_cycle(P, T):
    return .5 * (1 - (1 - 2 * P) ** (1 / T)) if P < .5 else .5


def score(files, out, trial=False):
    """files: {(sample, d, T): [paths]}"""
    rng, res = np.random.default_rng(5), {}
    five = sorted({k for k in files if k[1] == 5}, key=lambda k: (k[2], k[0]))
    Ts = sorted({k[2] for k in five})
    short, long_ = (SHORT, LONG) if not trial else (tuple(t for t in Ts if t <= 30), 50)
    X, dec, D5 = {}, collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0]), {}
    for k in five:
        r = [read(f) for f in files[k]]
        D = D5[k] = np.concatenate([q["D"] for q in r])
        X[k] = {"shots": len(D), "errors": float((D < 0).sum() + .5 * (D == 0).sum()), "edge": {g: edge(D, g, rng) for g in GS}, "costs": {g: costs(D, g) for g in GS}}
        x, y = np.abs(D), (D < 0) + .5 * (D == 0)
        X[k]["whole"] = L.fit(x, y, 0.0, long=False)[:2]
        for q in r:
            closed = q["gap"] > 3.0
            for n, v in q["pub"].items():
                z = np.where(closed, q["a0"], v)
                e0, e1 = v != q["ob"], z != q["ob"]
                for i, c in enumerate((len(v), (q["a0"] != q["ob"]).sum(), e0.sum(), e1.sum(), (e0 & ~e1).sum(), (~e0 & e1).sum())):
                    dec[n][i] += int(c)
    res["groups"] = {"%s d%d c%d" % k: {"shots": v["shots"], "errors": v["errors"], "whole": v["whole"], "costs": v["costs"],
                                       "edge": {g: None if q is None else [q[0].tolist(), q[1].tolist(), q[2]] for g, q in v["edge"].items()}} for k, v in X.items()}
    S = {}
    # Q1
    q1 = {}
    for g in GS:
        p = [X[k]["edge"][g] for k in five if X[k]["edge"][g] is not None]
        m, e, chi, dof = pool([q[0][0] for q in p], [q[1][0] for q in p])
        q1["%g" % g] = {"y/sqrt(x)": math.exp(m), "error": math.exp(m) * e, "chi2": chi, "dof": dof, "x median": float(np.median([q[2] for q in p]))}
    box = {"1": (.95, 1.04), "2": (.95, 1.04), "3": (.92, 1.01), "4": (.88, .99)}
    S["Q1"] = [all(a <= q1[g]["y/sqrt(x)"] <= b for g, (a, b) in box.items()), {g: [round(q["y/sqrt(x)"], 4), round(q["error"], 4), round(q["x median"], 1)] for g, q in q1.items()}]
    S["AGAINST the law"] = [any(abs(q1[g]["y/sqrt(x)"] - 1) > .15 for g in ("1", "2", "3")), None]
    # Q2
    a3, whole = {}, {}
    for T in Ts:
        p = [X[k]["edge"][3.0] for k in five if k[2] == T and X[k]["edge"][3.0] is not None]
        a3[T] = pool([q[0][1] for q in p], [q[1][1] for q in p])[:2]
        w = [X[k]["whole"] for k in five if k[2] == T]
        whole[T] = pool([q[0] for q in w], [q[1] for q in w])[:2]
    r = max(v[0] for v in a3.values()) / min(v[0] for v in a3.values())
    S["Q2"] = [r <= 1.10 and whole[Ts[0]][0] / whole[Ts[-1]][0] >= 1.15, {"slope from open runs": {T: [round(x, 4) for x in v] for T, v in a3.items()}, "whole runs": {T: [round(x, 4) for x in v] for T, v in whole.items()}}]
    S["Q2b"] = [all(.64 <= v[0] <= .82 for v in a3.values()), "every length between 0.64 and 0.82"]
    S["AGAINST one number for any length"] = [r > 1.20, round(r, 3)]
    # Q3
    q3 = {T: 1 + sum(X[k]["costs"][3.0][0] for k in five if k[2] == T) / sum(X[k]["costs"][3.0][2] for k in five if k[2] == T) for T in Ts}
    S["Q3"] = [all(2.6 <= v <= 3.6 for v in q3.values()), {T: round(v, 3) for T, v in q3.items()}]
    # Q4
    rows = []
    for s in sorted({k[0] for k in five}):
        have = {k[2]: D5[k] for k in five if k[0] == s}
        if long_ not in have or any(t not in have for t in short):
            continue
        z = {}
        for g in (0.0, 3.0):
            t = {T: ST.tails(D, g) for T, D in have.items()}
            for i, n in ((0, "K"), (1, "S")):
                if g == 0 and n == "K":
                    continue
                y, e = [-math.log(t[T][i][0]) for T in short], [t[T][i][1] / t[T][i][0] for T in short]
                z[n, g] = math.exp(-ST.line(np.array(short, float), np.array(y), np.array(e), float(long_))[0]), t[long_][i][0]
        P = [(1 - z["S", 0.0][j]) / 2 for j in (0, 1)]
        W, B = [1 - (z["K", 3.0][j] + z["S", 3.0][j]) / 2 for j in (0, 1)], [(z["K", 3.0][j] - z["S", 3.0][j]) / 2 for j in (0, 1)]
        rows.append([s, P, W, B])
    tot = {n: sum(r[i][0] for r in rows) / sum(r[i][1] for r in rows) for i, n in ((1, "reference"), (2, "worst"), (3, "best"))}
    off = int(sum(abs(r[2][0] / r[2][1] - 1) > .10 for r in rows))
    S["Q4"] = [.95 <= tot["worst"] <= 1.05 and .88 <= tot["best"] <= 1.12, {"predicted / measured, all samples": {k: round(v, 4) for k, v in tot.items()}, "samples whose worst decoder is off by more than 10 %": [off, len(rows)]}]
    res["long"] = rows
    # Q5
    q5 = {n: {"reference": v[1], "alone": v[2], "behind": v[3], "ratio": v[3] / v[2], "half width": 1.96 * math.sqrt(v[4] + v[5]) / v[2], "kept": (v[1] - v[3]) / (v[1] - v[2]) if v[1] - v[2] > .01 * v[1] else None} for n, v in sorted(dec.items())}
    S["Q5"] = [all(v["ratio"] <= 1.01 for v in q5.values()), {n: [round(v["ratio"], 4), round(v["alone"] / v["reference"], 4), None if v["kept"] is None else round(v["kept"], 3)] for n, v in q5.items()}]
    res["decoders"] = q5
    # Q6
    three = sorted({k for k in files if k[1] == 3})
    if three:
        q6 = {}
        for T in sorted({k[2] for k in three}):
            rec = {}
            for s in sorted({k[0] for k in three if k[2] == T}):
                if (s, 5, T) not in D5:
                    continue
                e3 = []
                for f in files[s, 3, T]:
                    e3.append((os.path.basename(f), read(f)["D"]))
                patch = collections.defaultdict(list)
                for n, D in e3:
                    patch[re.search(r"d3_at_q\d+_\d+", n).group(0)].append(D)
                two = lambda D: (costs(D, 3.0)[2] / T, sum(costs(D, 3.0)[::2]) / T)             # sums over places: the errors of the worst decoder do not cancel
                a = np.mean([two(np.concatenate(v)) for v in patch.values()], axis=0)
                b = two(D5[s, 5, T])
                rec[s] = [float(x) for x in (a[0] / b[0], a[1] / b[1], a[0], a[1], b[0], b[1])]
            q6[T] = {"factor of the reference": math.exp(np.mean([math.log(v[0]) for v in rec.values()])), "factor of the worst": math.exp(np.mean([math.log(v[1]) for v in rec.values()])),
                     "samples where the worst decoder's error falls": [int(sum(v[1] > 1 for v in rec.values())), len(rec)], "samples": {s: [float(x) for x in v] for s, v in rec.items()}}
        S["Q6"] = [bool(q6) and all(v["factor of the worst"] > 1.2 and v["samples where the worst decoder's error falls"][0] >= .85 * v["samples where the worst decoder's error falls"][1] for v in q6.values()),
                   {T: [round(v["factor of the reference"], 3), round(v["factor of the worst"], 3), v["samples where the worst decoder's error falls"]] for T, v in q6.items()}]
        res["distance"] = q6
    # Q7
    from scipy.stats import spearmanr
    xs, ys = [], []
    for s in sorted({k[0] for k in five}):
        p = [X[k]["edge"][3.0] for k in five if k[0] == s and X[k]["edge"][3.0] is not None]
        xs.append(np.mean([per_cycle(X[k]["errors"] / X[k]["shots"], k[2]) for k in five if k[0] == s]))
        ys.append(pool([q[0][1] for q in p], [q[1][1] for q in p])[0])
    S["Q7 (exploratory)"] = [None, {"rank correlation of a with the error per cycle": round(float(spearmanr(xs, ys)[0]), 3) if len(xs) > 4 else None, "slopes": [round(min(ys), 3), round(max(ys), 3)], "errors per cycle": [round(min(xs), 5), round(max(xs), 5)]}]
    res["samples"], res["scores"] = {"error per cycle": xs, "slope": ys}, S
    print("%d groups at d = 5, %d shots, %.0f errors of the reference" % (len(five), sum(v["shots"] for v in X.values()), sum(v["errors"] for v in X.values())))
    for k, (ok, v) in S.items():
        print("  %-34s %-6s %s" % (k, {True: "YES", False: "NO", None: ""}[ok], json.dumps(v)))
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)


def main(a):
    files = collections.defaultdict(list)
    if a[0] == "--trial":
        R = os.path.join(HERE, "..", "runs", "output")
        for f in sorted(glob.glob(R + "/law-device-w/devw_d[35]*_13.npz") + glob.glob(R + "/law-margin-dev/mdev[35]_d*.npz")):
            m = re.search(r"_d(\d)_at_(q\d+_\d+)_[XZ]_(\d+)\.npz", f)
            files["all" if len(a) > 2 else "q6_7" if m.group(1) == "3" else m.group(2), int(m.group(1)), int(m.group(3))].append(f)      # a third word: all patches as one sample
        return score(files, a[1], trial=True)
    for d in a[1:]:
        for f in sorted(glob.glob(os.path.join(d, "g72*_g72_*.npz"))):
            m = re.search(r"_g72_(\d\d)_d(\d)_at_q\d+_\d+_[XZ]_(\d+)\.npz", f)
            files[m.group(1), int(m.group(2)), int(m.group(3))].append(f)
    score(files, a[0])


if __name__ == "__main__":
    main(sys.argv[1:])
