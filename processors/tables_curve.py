#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tables_curve.py -- one and the same run checked with seven tables of fault probabilities (law-beliefs): what one more qubit is worth for places of d cycles, defined as in place_curve.py,
against Eq. (probit) with the error rate that the reference has with the same table.  (half_circle_read.py --tables read the same histograms with sums of H, G and M over the places and judged
the announced statements HC1 to HC4 with them; this file only brings the measured curve and the formula into the same form.)

    python -X utf8 -B tables_curve.py OUT.json FOLDER
"""
import collections
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import beliefs_read as R                                                      # noqa: E402
import place_curve as C                                                       # noqa: E402

PS = C.PS
P_ = np.array(PS)[:, None]


def one(h, zero, n):
    """error rate of a place, and the least error of a place with one more qubit"""
    K, S = R.tails(h, zero)
    N = h.sum() + zero
    ok = (K - S) * N / 2 >= 5
    ok[0] = True
    k = int(np.argmin(ok)) if not ok.all() else len(ok)
    a, b = K[:k] ** (1 / n), S[:k] ** (1 / n)
    P = .5 * (1 - S[0] ** (1 / n))
    return P, np.minimum(((1 - P_) * .5 * (a - b) + P_ * (1 - .5 * (a + b))).min(axis=1), PS)


def total(sets, drop=None):
    a = f = 0
    c = 0.0
    for h, z, n in sets:
        x, y = h.sum(axis=0) - (0 if drop is None else h[drop]), z.sum() - (0 if drop is None else z[drop])
        P, q = one(x, y, n)
        m = n * (x.sum() + y)
        a, f, c = a + m * q, f + m * np.array(C.closed(P)), c + m * P
    o = np.array(C.CIRCLE)
    return np.concatenate([a / c / o, f / c / o, a / f])


def main(dst, folder):
    data = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(folder, "*_d[57]_at_*.npz"))):
        m = re.search(r"_(?:g72_(\d\d)_)?(d\d)_at_q\d+_\d+_([XZ])_(\d+)\.npz", f)
        z = np.load(f, allow_pickle=False)
        key = ("smaller" if m.group(1) else "larger", m.group(2), m.group(1) or "", int(m.group(4)))
        for k in z.files:
            if k.startswith("H_"):
                q = data[key].setdefault(k[2:], [0, 0])
                q[0], q[1] = q[0] + z[k].astype(np.int64), q[1] + z["zero_" + k[2:]].astype(np.int64)
    out = {"p": PS, "sets": {}}
    for name in sorted({k[:2] for k in data}):
        keys = [k for k in sorted(data) if k[:2] == name]
        S = out["sets"]["%s %s" % name] = {}
        for t in ("rl", "day", "pij", "un", "si", "x4", "x16"):
            if not all(t in data[k] for k in keys):
                continue
            sets = [(data[k][t][0], data[k][t][1], k[3] / int(k[1][1])) for k in keys]
            q, J = total(sets), np.array([total(sets, b) for b in range(10)])
            e, n = np.sqrt(.9 * ((J - J.mean(axis=0)) ** 2).sum(axis=0)), len(PS)
            S[t] = {"ratio": q[:n].tolist(), "se": e[:n].tolist(), "form": q[n:2 * n].tolist(), "over": q[2 * n:].tolist(), "over.se": e[2 * n:].tolist()}
            print("%-11s %-4s over the half circle %s | Eq. (probit) %s | quotient %s" % ("%s %s" % name, t, " ".join("%.3f" % a for a in q[:n]), " ".join("%.3f" % a for a in q[n:2 * n]),
                  " ".join("%.3f(%s)" % (a, ("%.3f" % b)[-3:]) for a, b in zip(q[2 * n:], e[2 * n:]))), flush=True)
    json.dump(out, open(dst, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
