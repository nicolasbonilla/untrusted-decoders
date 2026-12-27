#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_to_run.py -- are all runs of a machine alike?  The weight c of the lightest explanation counts the faults of a run.  If the faults of distant cycles are independent, the variance and
the mean of c both grow in proportion to the number of cycles, and their quotient stays the same at every length.  If the noise of a run is stronger or weaker as a whole, by a random factor
with relative scatter s, then variance / mean = v0 + s^2 mean: it grows with the length.  Read from the stored runs, weights of the shot.

    python -X utf8 -B run_to_run.py OUT.json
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
RES = os.path.join(HERE, "..", "runs", "output")
SETS = (("Google 2024", "law-margin-dev/mdev*_d%d_*.npz", r"mdev\d_(.*)_(\d+)\.npz"),
        ("test", "law-g72-*/g72*_d%d_*.npz", r"_(g72_.*)_(\d+)\.npz"),
        ("walking", "law-margin-rec/mdyn_dyn_walking_d%d*.npz", r"mdyn_(.*)_(\d+)\.npz"),
        ("hexagonal", "law-margin-rec/mdyn_dyn_hexagonal_d%d*.npz", r"mdyn_(.*)_(\d+)\.npz"),
        ("iswap", "law-margin-rec/mdyn_dyn_iswap_d%d*.npz", r"mdyn_(.*)_(\d+)\.npz"),
        ("Google 2022", "law-margin-rec/msyc_syc_d%d*.npz", r"msyc_(.*)_(\d+)_(?:even|odd)\.npz"),
        ("other maker", "law-margin-rec/mibm_ibm_memory_d%d*.npz", r"mibm_(.*)_(\d+)\.npz"),
        ("simulation", "law-gen-*/gen*_gen_%d_*_part*.npz", r"_gen_(\d+)_(\d+)_\d+_part"))


def main(a):
    out = {}
    for name, pattern, rule in SETS:
        for d in (3, 5, 7, 9):
            place = collections.defaultdict(lambda: collections.defaultdict(list))
            for f in sorted(glob.glob(os.path.join(RES, pattern % d))):
                m = re.search(rule, os.path.basename(f))
                if not m:
                    continue
                z = np.load(f, allow_pickle=False)
                if "cost_lightest_conditional" not in z.files:
                    continue
                key = m.group(1) if name != "simulation" else re.search(r"_gen_\d+_\d+_(\d+)_part", f).group(1)
                place[key][int(m.group(2))].append(z["cost_lightest_conditional"].astype(np.float64))
            if not place:
                continue
            rows = []                                                         # (cycles, mean, variance / mean) for each patch and basis
            for key, v in place.items():
                for T, c in sorted(v.items()):
                    c = np.concatenate(c)
                    rows.append([key, T, float(c.mean()), float(c.var() / c.mean()), len(c)])
            T = sorted({r[1] for r in rows})
            mean = {t: [float(np.mean([r[i] for r in rows if r[1] == t])) for i in (2, 3)] for t in T}
            r = {"cycles": T, "mean": [mean[t][0] for t in T], "quotient": [mean[t][1] for t in T], "runs": int(sum(q[4] for q in rows))}
            fit = []                                                          # one line for each patch and basis with three lengths or more
            for key, v in place.items():
                q = [x for x in rows if x[0] == key]
                if len(q) >= 3:
                    k, c0 = np.polyfit([x[2] for x in q], [x[3] for x in q], 1)
                    fit.append((float(k), float(c0)))
            if fit:
                k = [x[0] for x in fit]
                r["scatter"], r["v0"], r["lines"] = math.copysign(math.sqrt(abs(float(np.mean(k)))), float(np.mean(k))), float(np.mean([x[1] for x in fit])), len(fit)
                r["error of the slope"] = float(np.std(k, ddof=1) / math.sqrt(len(k))) if len(k) > 1 else None
                r["slope"] = float(np.mean(k))
            out["%s d=%d" % (name, d)] = r
            print("%-18s %s  %s" % ("%s d=%d" % (name, d), " ".join("%d:%.2f" % (t, x) for t, x in zip(T, r["quotient"])), "" if not fit else "  scatter %.3f  v0 %.2f  lines %d" % (r["scatter"], r["v0"], len(fit))))
    json.dump(out, open(a[0], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
