#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
colour_read.py -- reads the run on the colour code (kind "colour", colour_run.py), WRITTEN BEFORE ITS DATA WERE OPENED.
Plan, tests and guesses H1 to H7: log, 2026-12-24.

Rules, all fixed before on other data: guard = the decoder's answer is given if it is the one of the lightest explanation, or if the lightest
explanation with it has a proof AND weighs at most 3 more; second opinion = the same with 1 in place of 3.

usage: python -I -X utf8 -B colour_read.py OUT.json FOLDER [FOLDER ...]
"""
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.stats import binomtest

G, G2 = 3.0, 1.0
NAMES = ["network", "network_012", "integer_cal", "integer_si", "chromobius_rl", "chromobius_si"]


def ci(b, c, n1):
    """ratio (n1 - b + c) / n1 with a 95 per cent interval from the shots on which the two differ"""
    r, s = (n1 - b + c) / n1, 1.96 * np.sqrt(b + c) / n1
    return [round(float(x), 4) for x in (r, r - s, r + s)]


def rate(cycles, wrong, shots):
    """error per cycle from the decay of 1 - 2 P over the cycles, weighted least squares"""
    c, P = np.array(cycles, float), np.array(wrong, float) / np.array(shots, float)
    y, v = np.log(1 - 2 * P), 4 * P * (1 - P) / np.array(shots, float) / (1 - 2 * P) ** 2
    W, S0 = 1 / v, (1 / v).sum()
    b = (S0 * (W * c * y).sum() - (W * c).sum() * (W * y).sum()) / (S0 * (W * c * c).sum() - (W * c).sum() ** 2)
    return float((1 - np.exp(b)) / 2)


def load(folders):
    ex = {}
    for f in folders:
        for p in sorted(glob.glob(os.path.join(f, "**", "*.npz"), recursive=True)):
            m = re.match(r".*_(\d)_(d5|d3_[a-z]+)\.npz$", os.path.basename(p))
            z = np.load(p)
            for k in z.files:
                a = re.match(r"([XZ])_r(\d\d)_(.+)$", k)
                ex.setdefault((int(m.group(1)), m.group(2), a.group(1), int(a.group(2))), {})[a.group(3)] = z[k]
    return ex


def rows(e, model):
    """the arrays of one experiment for one error model"""
    n = len(e[model + "_gap"])
    un = lambda x, k=n: np.unpackbits(x)[:k].astype(np.uint8)
    both = np.zeros(n, bool)
    i = e[model + "_idx"]
    both[i] = un(e[model + "_both"], len(i)) == 1
    return {"n": n, "obs": un(e["obs"]), "a0": un(e[model + "_a0"]), "gap": e[model + "_gap"], "both": both, "known": i,
            "ans": {k: un(e["ans_" + k]) for k in NAMES if "ans_" + k in e}}


def add(t, k, v):
    t[k] = t.get(k, 0) + int(v)


def main():
    out, ex = sys.argv[1], load(sys.argv[2:])
    models, T = sorted({k[:-4] for e in ex.values() for k in e if k.endswith("_gap")}), {}
    for (ds, patch, basis, cyc), e in sorted(ex.items()):
        for model in models:
            if model + "_gap" not in e:
                continue
            r = rows(e, model)
            w0, open3, open1 = r["a0"] != r["obs"], r["both"] & (r["gap"] <= G), r["both"] & (r["gap"] <= G2)
            first = r["known"][r["known"] < 1000]
            for key in ("%s|%s|r%02d" % (model, patch[:2], cyc), "%s|%s|all" % (model, patch[:2]), "%s|%s|3-9" % (model, patch[:2]) if cyc <= 9 else None,
                        "%s|%s|set%d" % (model, patch[:2], ds), "%s|%s|%s" % (model, patch[:2], basis)):
                if key is None:
                    continue
                t = T.setdefault(key, {})
                add(t, "shots", r["n"]), add(t, "lightest", w0.sum()), add(t, "worst", (w0 | open3).sum()), add(t, "best", (w0 & ~open3).sum())
                add(t, "gap<=3", (r["gap"] <= G).sum()), add(t, "gap<=3 without proof", ((r["gap"] <= G) & ~r["both"]).sum())
                add(t, "first shots", len(first)), add(t, "first shots both proven", r["both"][first].sum())
                for k, v in r["ans"].items():
                    w = v != r["obs"]
                    g3 = np.where((v == r["a0"]) | open3, v, r["a0"])
                    g1 = np.where((v == r["a0"]) | open1, v, r["a0"])
                    u = t.setdefault(k, {})
                    add(u, "shots", r["n"]), add(u, "lightest", w0.sum()), add(u, "alone", w.sum()), add(u, "kept", (g3 == v).sum())
                    add(u, "guarded", (g3 != r["obs"]).sum()), add(u, "guard repairs", (w & (g3 == r["obs"])).sum()), add(u, "guard spoils", (~w & (g3 != r["obs"])).sum())
                    add(u, "opinion", (g1 != r["obs"]).sum()), add(u, "opinion repairs", (w0 & (g1 == r["obs"])).sum()), add(u, "opinion spoils", (~w0 & (g1 != r["obs"])).sum())
                    add(u, "only lightest wrong", (w0 & ~w).sum()), add(u, "only decoder wrong", (w & ~w0).sum())
                    if "network" in r["ans"] and k != "network":
                        add(u, "network on these shots", (r["ans"]["network"] != r["obs"]).sum())
    for t in T.values():
        t["worst/lightest"] = round(t["worst"] / max(t["lightest"], 1), 4)
        t["both proven"] = round(t["first shots both proven"] / max(t["first shots"], 1), 4)
        for k in NAMES:
            if k in t:
                u = t[k]
                u["alone/lightest"] = ci(u["only lightest wrong"], u["only decoder wrong"], max(u["lightest"], 1))
                u["guarded/alone"] = ci(u["guard repairs"], u["guard spoils"], max(u["alone"], 1))
                u["opinion/lightest"] = ci(u["opinion repairs"], u["opinion spoils"], max(u["lightest"], 1))
                b, c = u["opinion repairs"], u["opinion spoils"]
                u["opinion p"] = float(binomtest(b, b + c).pvalue) if b + c else 1.0
    # error per cycle
    R = {}
    for model in models:
        for d in ("d3", "d5"):
            cy = [c for c in range(3, 30) if "%s|%s|r%02d" % (model, d, c) in T]
            if len(cy) < 4:
                continue
            q = [T["%s|%s|r%02d" % (model, d, c)] for c in cy]
            z = R.setdefault(model, {}).setdefault(d, {"cycles": cy, "lightest": rate(cy, [x["lightest"] for x in q], [x["shots"] for x in q])})
            for k in NAMES:
                if all(k in x and x[k]["shots"] == x["shots"] for x in q):
                    for what in ("alone", "guarded", "opinion"):
                        z["%s %s" % (k, what)] = rate(cy, [x[k][what] for x in q], [x["shots"] for x in q])
        if "d3" in R.get(model, {}) and "d5" in R[model]:
            R[model]["d3/d5"] = {k: round(R[model]["d3"][k] / R[model]["d5"][k], 4) for k in R[model]["d5"] if k != "cycles"}
    # the guesses, with the calibrated model
    s, five, three = {}, T.get("cal|d5|all"), T.get("cal|d3|all")
    if five and three and "network" in five:
        few5, few3 = T["cal|d5|3-9"], T["cal|d3|3-9"]
        per = [T[k] for k in T if re.match(r"cal\|d5\|r\d\d$", k)]
        sig = sum(1 for t in per if t["network"]["opinion/lightest"][0] < 1 and t["network"]["opinion p"] < 0.01)
        s = {"H1 guarded/alone of the network, d=5 (0.99-1.03), d=3 (0.99-1.04)": [five["network"]["guarded/alone"], three["network"]["guarded/alone"]],
             "H1 AGAINST: above 1.05 at d=5": five["network"]["guarded/alone"][0] > 1.05,
             "H2 worst/lightest, 3 to 9 cycles, d=5 (2.0-3.5), d=3 (1.8-3.0)": [few5["worst/lightest"], few3["worst/lightest"]],
             "H2 AGAINST: above 5 at d=5": few5["worst/lightest"] > 5,
             "H3 opinion of the network/lightest, d=5 (0.88-0.96)": [five["network"]["opinion/lightest"], five["network"]["opinion p"]],
             "H3 numbers of cycles with p<0.01 in the good direction (at least 13 of 15)": [sig, len(per)],
             "H3 network alone/lightest, d=5 (0.80-0.95)": five["network"]["alone/lightest"],
             "H4 lightest/integer_cal (0.97-1.06), /chromobius_rl (0.80-0.97), /network (1.05-1.25), d=5": [round(five["lightest"] / five[k]["alone"], 4) for k in ("integer_cal", "chromobius_rl", "network")],
             "H5 opinion without a network, d=5: chromobius_rl (0.99-1.03), integer_cal (0.97-1.01)": [five["chromobius_rl"]["opinion/lightest"], five["integer_cal"]["opinion/lightest"]],
             "H6 both proven, d=5: r=3 (0.15-0.30), r=9 (0.45-0.60), r=29 (above 0.90)": [T.get("cal|d5|r%02d" % c, {}).get("both proven") for c in (3, 9, 29)],
             "H6 both proven, d=3, r=9 (0.30-0.45)": T.get("cal|d3|r09", {}).get("both proven")}
    json.dump({"tables": T, "per_cycle": R, "guesses": s, "experiments": len(ex)}, open(out, "w", encoding="utf-8"), indent=1)
    for k in ("cal|d5|all", "cal|d5|3-9", "cal|d3|all", "cal|d3|3-9", "si|d5|r09", "si|d3|r09"):
        if k in T:
            t = T[k]
            print("%s: %d shots; lightest wrong %d; worst decoder %d (%.2f times); both proven %.3f" % (k, t["shots"], t["lightest"], t["worst"], t["worst/lightest"], t["both proven"]))
            for n in NAMES:
                if n in t:
                    u = t[n]
                    print("    %-14s alone %d (lightest %d on these %d shots; %s)  guarded %d %s  second opinion %d %s p %.2g" % (n, u["alone"], u["lightest"], u["shots"], u["alone/lightest"], u["guarded"], u["guarded/alone"], u["opinion"], u["opinion/lightest"], u["opinion p"]))
    print(json.dumps(R.get("cal", {}).get("d3/d5"), indent=0))
    for k, v in s.items():
        print(k, ":", v)


if __name__ == "__main__":
    main()
