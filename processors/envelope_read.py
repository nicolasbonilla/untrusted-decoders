#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
envelope_read.py -- what a guard allows, without naming a decoder.

Rule with margin g: an answer that is not the lightest one's is kept only if it has a proof and the difference of the two weights is at most g.
On given shots every answerer, whatever it is, then makes between B(g) and W(g) errors:
  B(g)  the lightest answer is wrong and the other one is not allowed          (an answerer that is always right)
  W(g)  the lightest answer is wrong, or the other one is allowed              (one that knows the truth and answers wrongly whenever it may)
Second table: where a published decoder differs from the lightest answer, how often it is right, by the difference of the weights.

It also computes the numbers of the table REPRODUCED again.
Data only: arrays of the runs of kind 'conditional', and the packed device files for the published answers.

usage: python -I -X utf8 -B envelope_read.py ARRAYS_FOLDER PACKED_DEVICE_FOLDER OUT.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

GRID = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, math.log(1000.0), 8.0, 10.0, 12.0, 15.0, float("inf")]
BINS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 1e9]


def name_of(g):
    return "inf" if g == float("inf") else "%.3f" % g


def group(f):
    """(group, packed file name or None)"""
    x = os.path.basename(f)[:-4].split("_", 1)[1]
    if x.startswith("uniform"):
        _u, d, _b, T, p = x.split("_")
        return "uniform p=0.%s d=%s" % (p[1:], d), None
    if x.startswith("model_rl"):
        _m, _r, d, _at, _q0, _q1, _b, cyc = x.split("_")
        return "model %s %s cycles" % (d, cyc), None
    d, _at, q0, q1, b, cyc = x.split("_")
    return "willow %s %s cycles" % (d, cyc), "dev_%s_%s_%s_%s_r%03d.npz" % (d, q0, q1, b, int(cyc))


def main(argv):
    folder, packed, js = argv
    tot = {}
    for f in sorted(glob.glob(os.path.join(folder, "devw*.npz"))):
        z = np.load(f, allow_pickle=False)
        g, pk = group(f)
        T = tot.setdefault(g, {})
        ob = z["obs"]
        for rule in ("conditional", "plain"):
            a0, both, gap = z["a0_" + rule], z["both_" + rule], z["gap_" + rule]
            w0 = a0 != ob
            R = T.setdefault(rule, {"shots": 0, "matching_errors": 0, "both": 0, "ends": {name_of(x): [0, 0] for x in GRID}, "by_gap": {}})
            R["shots"] += len(ob)
            R["matching_errors"] += int(w0.sum())
            R["both"] += int(both.sum())
            for x in GRID:
                free = both & (gap <= x)
                R["ends"][name_of(x)][0] += int((w0 & ~free).sum())
                R["ends"][name_of(x)][1] += int((w0 | free).sum())
            if pk:
                p = np.load(os.path.join(packed, pk), allow_pickle=False)
                if ((p["obs_flips_actual"][:len(ob)] & 1) != ob).any():
                    raise SystemExit("other shots in " + pk)
                for k in p.files:
                    if k.startswith("pred_"):
                        v = p[k][:len(ob)] & 1
                        dif = (v != a0) & both
                        i = np.digitize(gap, BINS) - 1
                        t = R["by_gap"].setdefault(k[5:], [[0, 0] for _ in BINS[1:]])
                        for j in range(len(BINS) - 1):
                            q = dif & (i == j)
                            t[j][0] += int(q.sum())
                            t[j][1] += int((q & (v == ob)).sum())
    for g in sorted(tot):
        R = tot[g]["conditional"]
        n, m = R["shots"], R["matching_errors"]
        print("\n%s: %d shots; matching with the weights of the shot %d errors (%.3f %%); both answers proven %.2f %%" % (g, n, m, 100.0 * m / n, 100.0 * R["both"] / n))
        print("   g        " + " ".join("%8s" % name_of(x) for x in GRID))
        print("   B, %     " + " ".join("%8.3f" % (100.0 * R["ends"][name_of(x)][0] / n) for x in GRID))
        print("   W, %     " + " ".join("%8.3f" % (100.0 * R["ends"][name_of(x)][1] / n) for x in GRID))
        if m:
            print("   W / matching" + " ".join("%7.2f " % (R["ends"][name_of(x)][1] / m) for x in GRID))
        for k, t in R["by_gap"].items():
            print("   %-10s right where it differs, by difference of weights: " % k + "; ".join("%g-%s %.3f (%d)" % (BINS[j], "%g" % BINS[j + 1] if BINS[j + 1] < 1e9 else "inf", t[j][1] / t[j][0], t[j][0]) for j in range(len(BINS) - 1) if t[j][0]))
    # the numbers of the log
    def pc(g, x, i):
        R = tot[g]["conditional"]
        return 100.0 * R["ends"][x][i] / R["shots"]

    def wm(g):
        R = tot[g]["conditional"]
        return R["ends"]["3.000"][1] / R["matching_errors"]
    want = [("d7 matching alone %", 2.24, 100.0 * tot["willow d7 13 cycles"]["conditional"]["matching_errors"] / tot["willow d7 13 cycles"]["conditional"]["shots"], .005),
            ("d7 B(3)", .53, pc("willow d7 13 cycles", "3.000", 0), .005), ("d7 W(3)", 6.88, pc("willow d7 13 cycles", "3.000", 1), .005),
            ("d7 B(6.9)", .10, pc("willow d7 13 cycles", "6.908", 0), .005), ("d7 W(6.9)", 20.4, pc("willow d7 13 cycles", "6.908", 1), .05),
            ("d7 B(inf)", .05, pc("willow d7 13 cycles", "inf", 0), .005), ("d7 W(inf)", 51.8, pc("willow d7 13 cycles", "inf", 1), .05),
            ("d3 W(3)/matching", 2.5, wm("willow d3 13 cycles"), .05), ("d5 W(3)/matching", 3.0, wm("willow d5 13 cycles"), .05), ("d7 W(3)/matching", 3.1, wm("willow d7 13 cycles"), .05),
            ("d7 30 cycles W(3)/matching", 3.0, wm("willow d7 30 cycles"), .05),
            ("uniform 0.3 % d7 W(3)", 1.09, pc("uniform p=0.003 d=7", "3.000", 1), .005), ("uniform 0.3 % d9 W(3)", .145, pc("uniform p=0.003 d=9", "3.000", 1), .0006),
            ("uniform 0.3 % d11 W(3)", .015, pc("uniform p=0.003 d=11", "3.000", 1), .0006), ("uniform 0.3 % d7 W(inf)", 22.0, pc("uniform p=0.003 d=7", "inf", 1), .5),
            ("uniform 0.3 % d9 W(inf)", 11.9, pc("uniform p=0.003 d=9", "inf", 1), .05), ("uniform 0.3 % d11 W(inf)", 14.7, pc("uniform p=0.003 d=11", "inf", 1), .05)]
    print("\nREPRODUCED (log of 2026-12-23 23:39 UTC)")
    bad = 0
    for a, b, c, tol in want:
        ok = abs(b - c) <= tol + 1e-9
        bad += not ok
        print("  %-32s log %8.3f   now %9.4f   %s" % (a, b, c, "same" if ok else "OTHER"))
    json.dump({"groups": tot, "reproduced": bad == 0}, open(js, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
