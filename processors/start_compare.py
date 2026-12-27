#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
start_compare.py -- does the noise model that is learned from the events of recorded runs (device_learn.py) depend on the rates with which the fit begins?

    python start_compare.py OUT.json FOLDER_OR_FILE_noise.npz ...        files st_rl_<experiment>_noise.npz and st_si_<experiment>_noise.npz (run law-own-st)

"rl": the fit begins at the rates that the owners of the data had optimized; "si": at the deposited standard model, whose rates nobody fitted to an answer.  For every experiment and half, for the faults in the
middle of a run and for those of the first and last layers: number of faults, sums of the probabilities, correlation, and |ln(p_rl / p_si)| for faults with a probability above 2e-4 (median, 90 %).
"""
import glob
import json
import os
import re
import sys

import numpy as np


def rates(z, h):
    c = [json.dumps(x) for x in json.loads(bytes(z["classes_h%d" % h]).decode("utf-8"))]
    return dict(zip(c, np.asarray(z["ends_h%d" % h if "ends_h%d" % h in z.files else "theta_h%d" % h], dtype=float) / 2))


def main(out, args):
    files = {}
    for a in args:
        for f in sorted(glob.glob(os.path.join(a, "*_noise.npz"))) if os.path.isdir(a) else [a]:
            q = re.match(r".*_(rl|si)_(dev_.+)_noise\.npz", os.path.basename(f))
            if q:
                files.setdefault(q.group(2), {})[q.group(1)] = f
    R = {}
    for e, F in sorted(files.items()):
        if len(F) < 2:
            continue
        a, b = np.load(F["rl"], allow_pickle=False), np.load(F["si"], allow_pickle=False)
        for h in (0, 1):
            if "classes_h%d" % h not in a.files or "classes_h%d" % h not in b.files:
                continue
            A, B = rates(a, h), rates(b, h)
            both = [k for k in A if k in B]
            for name, some in (("middle", [k for k in both if '["middle"]' in k]), ("ends", [k for k in both if '["middle"]' not in k])):
                x, y = np.array([A[k] for k in some]), np.array([B[k] for k in some])
                big = np.maximum(x, y) > 2e-4
                r = np.abs(np.log(np.maximum(x[big], 1e-7) / np.maximum(y[big], 1e-7)))
                R["%s half %d %s" % (e, h, name)] = {"faults": len(some), "only one has": len(A) + len(B) - 2 * len(both), "sum": [float(x.sum()), float(y.sum())], "correlation": float(np.corrcoef(x, y)[0, 1]),
                                                     "above 2e-4": int(big.sum()), "median": float(np.median(r)), "90 %": float(np.quantile(r, .9))}
    for k, v in R.items():
        print(k, {a: (round(x, 5) if isinstance(x, float) else x) for a, x in v.items()})
    json.dump(R, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
