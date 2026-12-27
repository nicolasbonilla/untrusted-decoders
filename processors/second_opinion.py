#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
second_opinion.py -- a released network as a second opinion of matching with the weights of the shot (plan, five tests, levels and guesses:
log, 2026-12-24, entry 235; written before the runs concerned were opened).

The decoder: the answer of matching with the weights of the shot; where the network answers differently, both answers have a proof and the
two lightest explanations differ in weight by at most g = 1, the answer of the network.  Compared with that matching ALONE on the same shots.
Exact two-sided sign test on the shots where exactly one of the two is wrong, level 0.01 in each of the five sets.

usage: python -I -X utf8 -B second_opinion.py OUT.json [--known]        (--known: only the 13-cycle shots on which the margin was picked)
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "runs", "output")
MARGINS = (0.5, 1.0, 1.5, 2.0, 3.0)
WANTED = {9: 100000, 13: 60000, 17: 60000, 21: 20000}
GUESS = {"C1": (.93, .985), "C2": (.94, .99), "C3": (.86, .97), "C4": (.86, .96), "C5": (.92, .98)}
TITLE = {"C1": "Willow, d = 7, 10 + 30 + 50 cycles, Fast", "C2": "Sycamore 2022, d = 5, Fast", "C3": "uniform noise 0.6 %, basis X, d = 9 to 21, Fast",
         "C4": "Willow, d = 7, 13 cycles, Accurate", "C5": "Willow, d = 5, 13 cycles, Accurate"}


def sign_test(b, c):
    """exact two-sided p-value for b against c out of b + c at one half"""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    s = 0.0
    for i in range(k + 1):
        s += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2))
    return min(1.0, 2 * s)


def load(f):
    z = np.load(f, allow_pickle=False)
    return {k: z[k] for k in z.files}


def weights(folder, name, tags):
    """the arrays with the weights of the shot for the experiment NAME"""
    f = [x for t in tags for x in glob.glob(os.path.join(RES, folder, "%s_%s.npz" % (t, name)))]
    return load(f[0]) if len(f) == 1 else None


def pair(net, w, name, bad):
    """the common shots of the two files, with the control that they are the same shots"""
    n = min(len(net["obs"]), len(w["obs"]))
    if (net["obs"][:n] != w["obs"][:n]).any():
        bad.append(name + ": other shots")
        return None
    return net["obs"][:n], net["ans_released"][:n], w["a0_conditional"][:n], w["both_conditional"][:n], w["gap_conditional"][:n]


def sets(known, bad):
    """yields (set, group, name, arrays)"""
    if known:
        for f in sorted(glob.glob(os.path.join(RES, "law-device-[ab]", "dev[ab]*_d*_13.npz"))):
            name = os.path.basename(f).split("_", 1)[1][:-4]
            if "model_rl" in f or "uniform" in f:
                continue
            w = weights("law-device-w", name, ["devw"])
            x = pair(load(f), w, name, bad) if w else bad.append(name + ": no weights")
            if x:
                yield "known", "d = %s" % name[1], name, x
        return
    for f in sorted(glob.glob(os.path.join(RES, "law-device-c", "devc*_d7_*.npz"))):
        name = os.path.basename(f).split("_", 1)[1][:-4]
        w = weights("law-margin-dev", name, ["mdev7"])
        x = pair(load(f), w, name, bad) if w else bad.append(name + ": no weights")
        if x:
            yield "C1", "%s cycles" % name.split("_")[-1], name, x
    for f in sorted(x for k in ("", "2", "3") for x in glob.glob(os.path.join(RES, "law-syc-fast" + k, "syc[35]*_syc_*.npz"))):
        name = os.path.basename(f)[:-4].split("_syc_", 1)[1]
        w = weights("law-margin-rec", "syc_" + name, ["msyc"])
        x = pair(load(f), w, name, bad) if w else bad.append(name + ": no weights")
        if x:
            yield ("C2" if name.startswith("d5") else "extra: Sycamore 2022, d = 3, Fast"), "%s rounds" % name.split("_")[4], name, x
    for d in (9, 13, 17, 21):
        dev = glob.glob(os.path.join(RES, "law-dist-[ab]", "dist%d_uniform_%d_X_%d_0006.npz" % (d, d, d)))
        if len(dev) != 1:
            continue
        z = load(dev[0])
        n = len(z["obs"])
        for q in sorted(glob.glob(os.path.join(RES, "law-dist-[ab]", "distw%d_uniform_%d_X_%d_0006_slice*of*.npz" % (d, d, d)))):
            i, k = (int(t) for t in re.search(r"slice(\d+)of(\d+)", q).groups())
            c = load(q)
            a = WANTED[d] * i // k                                          # slice i starts there; it may be cut by the clock
            idx = np.arange(a, a + len(c["obs"]))
            keep = idx < n
            idx = idx[keep]
            if (c["obs"][keep] != z["obs"][idx]).any():
                bad.append("dist d = %d slice %d: other shots" % (d, i))
                continue
            yield "C3", "d = %d" % d, "slice %d" % i, (z["obs"][idx], z["ans_released"][idx], c["a0_conditional"][keep], c["both_conditional"][keep], c["gap_conditional"][keep])
    for f in sorted(glob.glob(os.path.join(RES, "law-device-acc", "devacc[357]_d*_13.npz"))):
        name = os.path.basename(f).split("_", 1)[1][:-4]
        w = weights("law-device-w", name, ["devw"])
        x = pair(load(f), w, name, bad) if w else bad.append(name + ": no weights")
        if x:
            yield {"7": "C4", "5": "C5"}.get(name[1], "extra: Willow, d = 3, 13 cycles, Accurate"), "13 cycles", name, x


def main(argv):
    out, known, bad, T = argv[0], "--known" in argv, [], {}
    for s, g, name, (ob, net, a0, both, gap) in sets(known, bad):
        for key in ((s, "all"), (s, g)):
            R = T.setdefault(key, {"shots": 0, "matching": 0, "network": 0, "by_margin": {m: [0, 0] for m in MARGINS}})
            R["shots"] += len(ob)
            e0 = a0 != ob
            R["matching"] += int(e0.sum())
            R["network"] += int((net != ob).sum())
            for m in MARGINS:
                ch = (net != a0) & both & (gap <= m)                        # here the network decides
                R["by_margin"][m][0] += int((ch & e0).sum())                # repaired: matching wrong, network right
                R["by_margin"][m][1] += int((ch & ~e0).sum())               # spoiled
    print("CONTROLS: %s" % ("same shots in every pair of files" if not bad else "LOOK: %d, first %r" % (len(bad), bad[:5])))
    rec = {"controls": bad, "margin": 1.0, "level": 0.01, "sets": {}, "scores": {}}
    for (s, g), R in sorted(T.items(), key=lambda x: (x[0][0], x[0][1] != "all", x[0][1])):
        q = {"shots": R["shots"], "matching": R["matching"], "network": R["network"], "margins": {}}
        for m, (b, c) in R["by_margin"].items():
            e = R["matching"]
            h = 1.96 * math.sqrt(b + c) / max(e, 1)
            q["margins"]["%g" % m] = {"errors": e - b + c, "repaired": b, "spoiled": c, "ratio": (e - b + c) / max(e, 1), "lo": (e - b + c) / max(e, 1) - h, "hi": (e - b + c) / max(e, 1) + h, "p": sign_test(b, c)}
        rec["sets"].setdefault(s, {})[g] = q
        x = q["margins"]["1"]
        print("%-44s %-10s %8d shots | matching %6d, network %6d, second opinion %6d = %.4f [%.4f, %.4f], %d repaired, %d spoiled, p = %.2g" % (
            TITLE.get(s, s), g, q["shots"], q["matching"], q["network"], x["errors"], x["ratio"], x["lo"], x["hi"], x["repaired"], x["spoiled"], x["p"]))
        if g == "all":
            print("      errors at margins " + ", ".join("%g: %d" % (m, q["margins"]["%g" % m]["errors"]) for m in MARGINS))
    good = bad_dir = 0
    for s in ("C1", "C2", "C3", "C4", "C5"):
        if s in rec["sets"]:
            x = rec["sets"][s]["all"]["margins"]["1"]
            sig = x["p"] < .01
            good += sig and x["ratio"] < 1
            bad_dir += sig and x["ratio"] > 1
            ok = GUESS[s][0] <= x["ratio"] <= GUESS[s][1]
            rec["scores"][s] = {"guess": GUESS[s], "ratio": x["ratio"], "holds": bool(ok), "p": x["p"], "significant": bool(sig)}
            print("%s guess %.3f to %.3f: %s (%.4f); %s" % (s, GUESS[s][0], GUESS[s][1], "HOLDS" if ok else "FAILS", x["ratio"], "significant at 0.01" if sig else "not significant"))
    if not known:
        done = len(rec["scores"]) == 5
        print("AGAINST (fewer than three significant in the good direction, or any in the bad one): %s" % ("not all five sets are in" if not done else "MET" if good < 3 or bad_dir else "not met"))
        rec["scores"]["against"] = None if not done else bool(good < 3 or bad_dir)
    json.dump(rec, open(out, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
