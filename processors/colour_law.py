#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
colour_law.py -- the square-root law and the check with the margin alone in a code WITHOUT a decoding graph: the colour code on the processor of 2024
(public record 10.5281/zenodo.14238944; job law-colour, runs/colour_run.py: exact lightest explanations with both answers).
WRITTEN BEFORE ANY RESULT OF THE JOB WAS OPENED (only the controls were); guesses CL1 to CL7: log, 2026-12-24.

  D, K, S, H, G, M as in fourth_processor.py.  Groups: d = 5, one for each basis and number of cycles (four data sets of 50,000 shots together).
  CL1  y / sqrt(x) at g = 1, 2, 3, 4 (half width 0.5), pooled over the 30 groups at d = 5
  CL2  slope a = 2 ln y / g at g = 3 against the length (5 to 29 cycles), and the slope of one exponential for whole runs
  CL3  worst decoder, margin 3, per place: 1 + H / M at every length
  CL4  lines through 5, 7, 9, 11, 13 cycles predict 29 cycles
  CL5  the published decoders behind the check with margin 3 (the network is called "network")
  CL6  error per cycle (M / cycles, (M + H) / cycles) from d = 3 to d = 5: lightest explanation and worst decoder
  CL7  (exploratory) the same with the error model that knows nothing of the device ("si")

usage: python -X utf8 -B colour_law.py OUT.json FOLDER        python ... --trial FOLDER_FOR_FILES   (normal law, right answers known)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import colour_read as CR                                                      # noqa: E402
import fourth_processor as FP                                                 # noqa: E402
import price_long as L                                                        # noqa: E402
import signed_tail as ST                                                      # noqa: E402

GS, SHORT, LONG, FROM = (1.0, 2.0, 3.0, 4.0, 5.0), (5, 7, 9, 11, 13), 29, 5


def collect(folder):
    """{model: {(patch class, basis, cycles): [rows]}}"""
    ex, T = CR.load([folder]), {}
    for (ds, patch, basis, cyc), e in sorted(ex.items()):
        for model in ("cal", "si"):
            if model + "_gap" in e:
                assert np.isfinite(e[model + "_gap"]).all()
                T.setdefault(model, {}).setdefault((patch, basis, cyc), []).append(CR.rows(e, model))
    return T


def signed(rows):
    return np.concatenate([np.where(r["a0"] == r["obs"], 1.0, -1.0) * r["gap"].astype(np.float64) for r in rows])


def score(T):
    rng, S, R = np.random.default_rng(5), {}, {}
    # added after the first start stopped with an error: groups in which the lightest explanation errs in more than 45 per cent of the runs are left out (rule of edge_average.py);
    # in the colour record these are the four experiments X, 3 cycles, d = 5, where every published decoder with a noise model errs in 56 to 67 per cent of the runs
    wrong = {k: float((signed(v) < 0).mean()) for k, v in T.items()}
    R["left out"] = {"%s %s c%d" % k: round(p, 4) for k, p in wrong.items() if p > .45}
    T = {k: v for k, v in T.items() if wrong[k] <= .45}
    five = sorted((k for k in T if k[0] == "d5"), key=lambda k: (k[2], k[1]))
    D5 = {k: signed(T[k]) for k in five}
    X = {k: {"shots": len(D), "errors": float((D < 0).sum() + .5 * (D == 0).sum()), "edge": {g: FP.edge(D, g, rng) for g in GS}, "costs": {g: FP.costs(D, g) for g in GS},
             "whole": L.fit(np.abs(D), (D < 0) + .5 * (D == 0), 0.0, long=False)[:2]} for k, D in D5.items()}
    R["groups"] = {"%s %s c%d" % k: {"shots": v["shots"], "errors": v["errors"], "whole": v["whole"], "costs": v["costs"],
                                     "edge": {g: None if q is None else [q[0].tolist(), q[1].tolist(), q[2]] for g, q in v["edge"].items()}} for k, v in X.items()}
    q1 = {}
    for g in GS:
        p = [X[k]["edge"][g] for k in five if X[k]["edge"][g] is not None]
        m, e, chi, dof = FP.pool([q[0][0] for q in p], [q[1][0] for q in p])
        q1["%g" % g] = {"y/sqrt(x)": math.exp(m), "error": math.exp(m) * e, "chi2": chi, "dof": dof, "x median": float(np.median([q[2] for q in p]))}
    box = {"1": (.95, 1.05), "2": (.94, 1.05), "3": (.90, 1.03), "4": (.84, 1.01)}
    R["law"] = q1
    S["CL1"] = [all(a <= q1[g]["y/sqrt(x)"] <= b for g, (a, b) in box.items()), {g: [round(q["y/sqrt(x)"], 4), round(q["error"], 4), round(q["x median"], 1), round(q["chi2"], 1), q["dof"]] for g, q in q1.items()}]
    S["CL1 AGAINST the law"] = [any(abs(q1[g]["y/sqrt(x)"] - 1) > b for g, b in (("1", .15), ("2", .15), ("3", .20))), None]
    Ts = sorted({k[2] for k in five if ("d5", "X", k[2]) in X and ("d5", "Z", k[2]) in X})
    a3, whole, q3 = {}, {}, {}
    for t in Ts:
        p = [X[k]["edge"][3.0] for k in five if k[2] == t and X[k]["edge"][3.0] is not None]
        if p:
            a3[t] = FP.pool([q[0][1] for q in p], [q[1][1] for q in p])[:2]
        w = [X[k]["whole"] for k in five if k[2] == t]
        whole[t] = FP.pool([q[0] for q in w], [q[1] for q in w])[:2]
        q3[t] = 1 + sum(X[k]["costs"][3.0][0] for k in five if k[2] == t) / sum(X[k]["costs"][3.0][2] for k in five if k[2] == t)
    long_ = [t for t in Ts if t >= FROM]
    v = [a3[t][0] for t in long_ if t in a3]
    r = max(v) / min(v)
    S["CL2"] = [r <= 1.15 and whole[long_[0]][0] / whole[long_[-1]][0] >= 1.3, {"largest / smallest": round(r, 3), "slope from open runs": {t: [round(x, 4) for x in q] for t, q in a3.items()}, "whole runs": {t: [round(x, 4) for x in q] for t, q in whole.items()}}]
    S["CL2b"] = [all(.60 <= x <= .90 for x in v), "slope between 0.60 and 0.90 at every length"]
    S["CL2 AGAINST one number for any length"] = [r > 1.30, round(r, 3)]
    z = [q3[t] for t in long_]
    S["CL3"] = [all(2.3 <= x <= 3.7 for x in z) and max(z) / min(z) <= 1.15, {t: round(x, 3) for t, x in q3.items()}]
    P = {}
    for basis in ("X", "Z"):
        tails = {g: {t: ST.tails(D5["d5", basis, t], g) for t in SHORT + (LONG,)} for g in (0.0, 3.0)}
        y = {}
        for g in (0.0, 3.0):
            for i, n in ((0, "K"), (1, "S")):
                if g == 0 and n == "K":
                    continue
                a = [-math.log(tails[g][t][i][0]) for t in SHORT]
                e = [tails[g][t][i][1] / tails[g][t][i][0] for t in SHORT]
                y[n, g] = math.exp(-ST.line(np.array(SHORT, float), np.array(a), np.array(e), float(LONG))[0]), tails[g][LONG][i][0]
        P[basis] = [[(1 - y["S", 0.0][j]) / 2, 1 - (y["K", 3.0][j] + y["S", 3.0][j]) / 2, (y["K", 3.0][j] - y["S", 3.0][j]) / 2] for j in (0, 1)]
    q = {n: sum(P[b][0][i] for b in P) / sum(P[b][1][i] for b in P) for i, n in ((0, "reference"), (1, "worst"), (2, "best"))}
    S["CL4"] = [abs(q["worst"] - 1) <= .05 and abs(q["best"] - 1) <= .15, {"predicted / measured": {k: round(x, 4) for k, x in q.items()}, "shares (predicted, measured) of reference, worst, best": P}]
    # the published decoders behind the check with the margin alone
    dec = {}
    for d in ("d5", "d3"):
        C = {}
        for k, rows in T.items():
            if k[0][:2] != d:
                continue
            for r_ in rows:
                open_ = r_["gap"] <= 3.0
                w0 = r_["a0"] != r_["obs"]
                for n, v_ in r_["ans"].items():
                    b = np.where(open_, v_, r_["a0"]) != r_["obs"]
                    e = v_ != r_["obs"]
                    c = C.setdefault(n, [0] * 6)
                    for i, x in enumerate((len(w0), w0.sum(), e.sum(), b.sum(), (e & ~b).sum(), (~e & b).sum())):
                        c[i] += int(x)
                c = C.setdefault("worst", [0] * 6)
                for i, x in enumerate((len(w0), w0.sum(), (w0 | open_).sum(), (w0 | open_).sum(), 0, 0)):
                    c[i] += int(x)
                c = C.setdefault("best", [0] * 6)
                for i, x in enumerate((len(w0), w0.sum(), (w0 & ~open_).sum(), (w0 & ~open_).sum(), 0, 0)):
                    c[i] += int(x)
        dec[d] = {n: {"shots": c[0], "reference": c[1], "alone": c[2], "behind": c[3], "ratio": c[3] / c[2], "half width": 1.96 * math.sqrt(c[4] + c[5]) / c[2],
                      "kept": (c[1] - c[3]) / (c[1] - c[2]) if c[1] - c[2] > .01 * c[1] else None} for n, c in C.items()}
    R["decoders"] = dec
    pub = {n: v for n, v in dec["d5"].items() if n in CR.NAMES}
    S["CL5"] = [all(v["ratio"] <= 1.01 for v in pub.values()) and .80 <= (pub["network"]["kept"] or 0) <= 1.05,
                {n: [round(v["ratio"], 4), "+-%.4f" % v["half width"], "alone / reference %.4f" % (v["alone"] / v["reference"]), "kept %s" % (None if v["kept"] is None else round(v["kept"], 3))] for n, v in dec["d5"].items()}]
    # from d = 3 to d = 5
    q6 = {}
    for t in Ts:
        for basis in ("X", "Z"):
            three = [k for k in T if k[0].startswith("d3") and k[1] == basis and k[2] == t]
            if three and ("d5", basis, t) in X:
                a = np.mean([[FP.costs(signed(T[k]), 3.0)[2], sum(FP.costs(signed(T[k]), 3.0)[::2])] for k in three], axis=0)
                b = X["d5", basis, t]["costs"][3.0]
                q6[basis, t] = float(a[0] / b[2]), float(a[1] / (b[2] + b[0]))
    if q6:
        m = np.exp(np.mean([[math.log(x) for x in v] for (b, t), v in q6.items() if t >= FROM], axis=0))
        R["distance"] = {"%s c%d" % k: v for k, v in q6.items()}
        S["CL6"] = [bool(abs(m[1] / m[0] - 1) <= .10 and m[1] > 1.1), {"factor of the lightest explanation, of the worst decoder, mean over 5 to 29 cycles": [round(float(x), 3) for x in m], "groups where the worst decoder's error falls": [int(sum(v[1] > 1 for v in q6.values())), len(q6)]}]
    R["scores"] = S
    return R


def trial(folder):
    """files with the same names and arrays from a normal law with a known tilt: every guess that rests on the law must come out as computed"""
    rng, a = np.random.default_rng(3), 0.75
    os.makedirs(folder, exist_ok=True)
    for ds in (0, 1):
        for patch, eps in (("d3_east", .025), ("d5", .012)):
            z = {}
            for cyc in (3, 5, 7, 9, 11, 13, 29):
                for basis in "XZ":
                    n, places = 50000, max(1, cyc // 3)                         # a place is three cycles long
                    from scipy.stats import norm
                    s = -2 * norm.ppf(.5 * (1 - (1 - 2 * eps) ** (cyc / places)))
                    D = rng.normal(s * s / 2, s, (n, places)) / a
                    d = np.abs(D).min(axis=1) * np.prod(np.sign(D), axis=1)
                    obs = rng.integers(0, 2, n).astype(np.uint8)
                    a0 = np.where(d > 0, obs, 1 - obs).astype(np.uint8)
                    t = "%s_r%02d_" % (basis, cyc)
                    z.update({t + "obs": np.packbits(obs), t + "ans_network": np.packbits(np.where(np.abs(d) < .4, obs, a0)), t + "cal_a0": np.packbits(a0), t + "cal_gap": np.abs(d).astype(np.float32),
                              t + "cal_idx": np.arange(10, dtype=np.int32), t + "cal_both": np.zeros(2, np.uint8)})
            np.savez_compressed(os.path.join(folder, "trial_%d_%s.npz" % (ds, patch)), **z)


def main(a):
    if a[0] == "--trial":
        trial(a[1])
        a = [os.path.join(a[1], "trial.json"), a[1]]
    T, res = collect(a[1]), {}
    for model in T:
        if len({k[2] for k in T[model] if k[0] == "d5"}) < 7:                 # the uncalibrated model was run at 9 cycles only
            continue
        res[model] = score(T[model])
        g = res[model]["groups"]
        print("left out:", res[model]["left out"])
        print("weights %s: %d groups at d = 5, %d shots, %.0f errors of the lightest explanation" % (model, len(g), sum(v["shots"] for v in g.values()), sum(v["errors"] for v in g.values())))
        for k, (ok, v) in res[model]["scores"].items():
            print("  %-40s %-4s %s" % (k, {True: "YES", False: "NO", None: ""}[None if ok is None else bool(ok)], json.dumps(v)))
    # added after the reading: the groups that were left out, data set by data set (errors in shares of the runs)
    res["defect"] = {}
    for k, v in T["cal"].items():
        if float((signed(v) < 0).mean()) > .45:
            res["defect"]["%s %s c%d" % k] = [dict([("reference", float((r["a0"] != r["obs"]).mean()))] + [(n, float((x != r["obs"]).mean())) for n, x in r["ans"].items()]
                                                   + [(n + " behind", float((np.where(r["gap"] <= 3.0, x, r["a0"]) != r["obs"]).mean())) for n, x in r["ans"].items()]) for r in v]
    res["shots of the record"] = int(sum(len(r["obs"]) for v in T["cal"].values() for r in v))
    json.dump(res, open(a[0], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
