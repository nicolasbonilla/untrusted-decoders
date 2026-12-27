#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
loss_law.py -- how the loss of a decoder, its errors over those of the best possible one, grows with the distance: from the table of limit_worth.py.

For every circuit and noise rate, odd distances from 5 on:
  a straight line  ln(P / P_best) = kappa (d - d0)  for matching, for the sign of the joint gap J and for correlated matching, weighted with the errors; chi^2;
  the part of the way from matching to the best possible decoder, in ln P, that the sign of J covers: weighted mean over the distances and chi^2 against one number;
  the loss of correlated matching over that of J, the same.
Points in LATER came after the lines had been written down: they are left out of the fits and compared with what the lines say.

The sign of J over matching at larger distances, from the difference of two lines, for two_read.py (runs without exact odds).
SI1000 (share_read.py, 120 rounds): the line through d = 5, 7 and 9 and what it says for d = 11 and 15; the line through all counted distances from 5 on; the same lines for the published decoders.

    python loss_law.py OUT.json limit_worth.json [share_si1000.json]
"""
import json
import math
import os
import sys

import numpy as np

LATER = {("ours", 0.001, 15), ("stim", 0.002, 15), ("stim", 0.0005, 5), ("stim", 0.0005, 7), ("stim", 0.0005, 9), ("stim", 0.0005, 11), ("stim", 0.0005, 13), ("stim", 0.0005, 15)}
FROM = {0.002: 5, 0.001: 7, 0.0005: 11}                       # the distance from which on the share of J is one number (seen in the data)


def line(d, y, e):
    A, w = np.vstack([d, np.ones_like(d)]).T, 1 / e ** 2
    C = np.linalg.inv((A * w[:, None]).T @ A)
    b = C @ (A.T @ (w * y))
    zero = -b[1] / b[0]
    g = np.array([b[1] / b[0] ** 2, -1 / b[0]])
    return {"kappa": float(b[0]), "kappa.se": float(C[0, 0] ** .5), "d0": float(zero), "d0.se": float((g @ C @ g) ** .5), "chi2": float((w * (y - A @ b) ** 2).sum()), "free": len(d) - 2, "b": b.tolist(), "C": C.tolist()}


def says(f, d):
    a = np.array([d, 1.0])
    return float(a @ f["b"]), float((a @ np.array(f["C"]) @ a) ** .5)


def one_number(v, e):
    v, e = np.array(v), np.array(e)
    m = (v / e ** 2).sum() / (1 / e ** 2).sum()
    return {"mean": float(m), "se": float((1 / e ** 2).sum() ** -.5), "chi2": float((((v - m) / e) ** 2).sum()), "free": len(v) - 1, "min": float(v.min()), "max": float(v.max())}


def test(R, path):
    """the experiment on which the published decoders are compared: errors of matching over those of the best possible decoder, for one round"""
    X = {r["d"]: r for r in json.load(open(path, encoding="utf-8"))["rows"] if r["code"] == "si1000" and r["p"] == 0.0015 and "best over matching" in r}
    counted = [d for d in sorted(X) if d >= 5 and any(q["way"] == "count" and q["cycles"] == 120 for q in X[d]["points"])]
    y, e = {d: -math.log(X[d]["best over matching"][0]) for d in X}, {d: X[d]["best over matching"][1] / X[d]["best over matching"][0] for d in X}
    out = {"d": sorted(X), "loss": {d: [math.exp(y[d]), math.exp(y[d]) * e[d]] for d in sorted(X)}}
    first = [d for d in counted if d <= 9]
    if len(first) == 3:
        f = line(np.array(first, float), np.array([y[d] for d in first]), np.array([e[d] for d in first]))
        out["first three"] = f
        out["said"] = {}
        for d in sorted(X):
            if d > 9:
                a, b = says(f, d)
                out["said"][d] = {"line": [math.exp(a), math.exp(a) * b], "found": out["loss"][d], "sigma": (y[d] - a) / math.hypot(b, e[d])}
    first = [d for d in counted if d <= 11]
    if len(first) == 4:                                                              # log 375, SF8: the line through four points against larger codes
        f = line(np.array(first, float), np.array([y[d] for d in first]), np.array([e[d] for d in first]))
        out["first four"], out["said by four"] = f, {}
        for d in sorted(X):
            if d > 11:
                a, b = says(f, d)
                out["said by four"][d] = {"line": [math.exp(a), math.exp(a) * b], "found": out["loss"][d], "sigma": (y[d] - a) / math.hypot(b, e[d])}
    if len(counted) > 3:
        out["all counted"] = line(np.array(counted, float), np.array([y[d] for d in counted]), np.array([e[d] for d in counted]))
        for k in ("PyMatching with correlations", "Libra", "AlphaQubit 2"):
            D = [d for d in counted if k + " over the best" in X[d]]
            v = [X[d][k + " over the best"] for d in D]
            if len(D) > 2:
                out[k] = line(np.array(D, float), np.log([x[0] for x in v]), np.array([x[1] / x[0] for x in v]))
    R["si1000"] = out


def by_counts(R, path):
    """the same line through the law of the counts (trace_sites.py, nothing fitted at these noise rates) at the same distances, and through the law of the trace for any share phi"""
    E = {(r["code"], r["p"], r["d"]): r["sites"] for r in json.load(open(path, encoding="utf-8"))["expected"]}
    for row in R["rows"]:
        d = np.array(row["d"], float)
        f = line(d, np.log([E[row["code"], row["p"], x] for x in row["d"]]), np.full(len(d), 0.01))
        row["counts"] = {"kappa": f["kappa"], "d0": f["d0"], "rms": 0.01 * math.sqrt(f["chi2"] / len(d))}
    R["counts"] = {k: [min(r["counts"][k] for r in R["rows"]), max(r["counts"][k] for r in R["rows"])] for k in ("kappa", "d0", "rms")}
    d, got = np.arange(5, 14, 2.0), []
    for phi in np.linspace(0.35, 0.55, 21):
        t = (d + 1) / 2
        got.append(line(d, -np.log(phi ** t + t * (1 - phi) * phi ** (t - 1)), np.full(len(d), 0.01))["d0"])
    R["trace"] = {"phi": [0.35, 0.55], "d0": [min(got), max(got)]}


def main(out, table, path=None):
    X = [r for r in json.load(open(table, encoding="utf-8")) if r["d"] % 2 and r["d"] >= 5 and r["p"] >= 0.0005 and r["T"] - (r["code"] != "ours") == r["d"]]
    old = [r for r in X if (r["code"], r["p"], r["d"]) not in LATER]
    rows, R = {}, {"rows": [], "later": []}
    for r in old:
        rows.setdefault((r["code"], r["p"]), []).append(r)
    for (code, p), q in sorted(rows.items()):
        q.sort(key=lambda r: r["d"])
        d = np.array([r["d"] for r in q], float)
        row = {"code": code, "p": p, "d": d.astype(int).tolist()}
        for n in ("matching", "joint", "correlated"):
            row[n] = line(d, np.log([r[n] for r in q]), np.array([r[n + ".se"] / r[n] for r in q]))
        row["share of J"] = one_number([r["share.joint"] for r in q if r["d"] >= FROM[p]], [r["share.joint.se"] for r in q if r["d"] >= FROM[p]])
        row["correlated over J"] = one_number([r["correlated"] / r["joint"] for r in q], [r["correlated"] / r["joint"] * math.hypot(r["correlated.se"] / r["correlated"], r["joint.se"] / r["joint"]) for r in q])
        R["rows"].append(row)
    for n in ("matching", "joint", "correlated"):
        R["all " + n] = {"chi2": sum(r[n]["chi2"] for r in R["rows"]), "free": sum(r[n]["free"] for r in R["rows"]), "kappa": [min(r[n]["kappa"] for r in R["rows"]), max(r[n]["kappa"] for r in R["rows"])], "d0": [min(r[n]["d0"] for r in R["rows"]), max(r[n]["d0"] for r in R["rows"])]}
    for p in sorted(FROM):
        q = [r for r in old if r["p"] == p and r["d"] >= FROM[p]]
        R["share of J at %g" % p] = one_number([r["share.joint"] for r in q], [r["share.joint.se"] for r in q])
    new = {(r["code"], r["p"], r["d"]): r for r in X if (r["code"], r["p"], r["d"]) in LATER}
    for row in R["rows"]:                                                             # what the lines say for d = 15, and what came
        if row["d"][-1] < 15:
            t = {"code": row["code"], "p": row["p"], "d": 15}
            for n in ("matching", "joint", "correlated"):
                y, e = says(row[n], 15)
                t[n + " predicted"] = [math.exp(y), math.exp(y) * e]
                r = new.get((row["code"], row["p"], 15))
                if r:
                    t[n + " found"] = [r[n], r[n + ".se"]]
            R["later"].append(t)
    q = sorted((r for k, r in new.items() if k[0] == "stim" and k[1] == 0.0005), key=lambda r: r["d"])
    if len(q) > 3:                                                                    # the new row: is it a line, and does it begin where the others do?
        d, row = np.array([r["d"] for r in q], float), {"code": "stim", "p": 0.0005, "d": [r["d"] for r in q], "later": True}
        for n in ("matching", "joint", "correlated"):
            row[n] = line(d, np.log([r[n] for r in q]), np.array([r[n + ".se"] / r[n] for r in q]))
        row["share of J"] = one_number([r["share.joint"] for r in q if r["d"] >= 11], [r["share.joint.se"] for r in q if r["d"] >= 11])
        row["correlated over J"] = one_number([r["correlated"] / r["joint"] for r in q], [r["correlated"] / r["joint"] * math.hypot(r["correlated.se"] / r["correlated"], r["joint.se"] / r["joint"]) for r in q])
        R["new row"] = row
    R["J over matching"] = []
    for row in R["rows"]:
        for d in (15, 17, 19, 21, 25):
            (a, x), (b, z) = says(row["joint"], d), says(row["matching"], d)
            R["J over matching"].append({"code": row["code"], "p": row["p"], "d": d, "said": math.exp(a - b), "se of ln": math.hypot(x, z)})
    k_, a, b = 39, 39.0, 3.4                                                          # arXiv:2612.06400, Table VIII, circuit B, 0.2 %, d = 15: errors of its near-exact decoder; matching and correlated matching over it
    R["published, d = 15"] = {"code": "stim", "p": 0.002, "matching": [a, a * math.sqrt(1 / k_ + 1 / (k_ * a))], "correlated": [b, b * math.sqrt(1 / k_ + 1 / (k_ * b))]}
    even = os.path.join(os.path.dirname(os.path.abspath(table)), "limit_even.json")
    if os.path.exists(even):
        f = [r for r in R["rows"] if r["code"] == "stim" and r["p"] == 0.002][0]["matching"]
        R["even"] = [{"d": r["d"], "line": math.exp(says(f, r["d"])[0]), "found": [r["value"]["P"], r["se"]["P"]]} for r in json.load(open(even, encoding="utf-8")) if r["code"] == "stim" and r["p"] == 0.002]
    R["share from"], R["came later"] = sorted(FROM.items()), sorted(LATER)
    counts = os.path.join(os.path.dirname(os.path.abspath(table)), "trace_sites.json")
    if os.path.exists(counts):
        by_counts(R, counts)
        print("the law of the counts at the same distances:", R["counts"], "law of the trace:", R["trace"])
    near = [os.path.join(os.path.dirname(os.path.abspath(table)), n) for n in ("limit_zero.json", "limit_zero_far.json")]
    if all(os.path.exists(n) for n in near):                                          # almost no noise, p = 1e-6: not used in the fits above
        Q = {(r["code"], r["d"]): r for n in near for r in json.load(open(n, encoding="utf-8")) if r["d"] % 2 and r["d"] >= 5 and (r["code"], r["basis"]) in (("ours", "X"), ("stim", "Z"))}
        R["almost no noise"] = {}
        for c in ("ours", "stim"):
            D = sorted(d for a, d in Q if a == c)
            for k, name in (("P", "matching"), ("J", "joint"), ("correlated", "correlated")):
                v, e = (np.array([Q[c, d][a][k] for d in D]) for a in ("value", "se"))
                R["almost no noise"].setdefault(c, {})[name] = dict(line(np.array(D, float), np.log(v), e / v), d=D)
                print("p = 1e-6", c, name, {a: round(R["almost no noise"][c][name][a], 4) for a in ("kappa", "kappa.se", "d0", "d0.se", "chi2", "free")})
    if path:
        test(R, path)
    json.dump(R, open(out, "w", encoding="utf-8"), indent=1)
    for r in R["rows"] + ([R["new row"]] if "new row" in R else []):
        print(r["code"], r["p"], r["d"], "; ".join("%s kappa %.4f(%.4f) d0 %.2f(%.2f) chi2 %.1f/%d" % (n, r[n]["kappa"], r[n]["kappa.se"], r[n]["d0"], r[n]["d0.se"], r[n]["chi2"], r[n]["free"]) for n in ("matching", "joint", "correlated")),
              "share of J %.4f(%.4f) %.1f/%d" % tuple(r["share of J"][k] for k in ("mean", "se", "chi2", "free")), "corr/J %.3f(%.3f) %.1f/%d" % tuple(r["correlated over J"][k] for k in ("mean", "se", "chi2", "free")))
    for k, v in R.items():
        if k.startswith(("all", "share")):
            print(k, v)
    for t in R["later"]:
        print({k: ([round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in t.items()})
    print("sign of J over matching:", ["%s %g d=%d %.4f(%.1f %%)" % (r["code"], r["p"], r["d"], r["said"], 100 * r["se of ln"]) for r in R["J over matching"]])
    if "si1000" in R:
        for k, v in R["si1000"].items():
            print("SI1000", k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a not in ("b", "C")} if isinstance(v, dict) else v)


if __name__ == "__main__":
    main(*sys.argv[1:])
