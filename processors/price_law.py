#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
price_law.py -- what does it cost not to trust the decoder?  The worst decoder behind the check with margin g is wrong wherever the lightest
explanation with the wrong answer weighs at most g more than the one with the right answer (D <= g; D < 0: matching itself is wrong).  The PRICE is
the ratio of the two error rates, P(D <= g) / P(D < 0).

Symmetry: if the difference x of the two weights means what it says up to one factor a, that is, the odds in favour of the lighter answer are
exp(a |x|), the density f of D obeys f(-x) = exp(-a x) f(x).  So f(x) = exp(a x / 2) h(x) with an even function h.  Where h is flat on the scale
of g the price is exp(a g / 2), whatever the code, its distance, the noise and the number of rounds.  The factor a is read from the shots without
regard to the price: it is the slope of the logarithm of the odds that matching is right, as a function of |x| (one number, no constant).

Every group of shots is split: the slope comes from the shots with an even number, the price from the others.

    python price_law.py OUT      (from runs/output)
"""
import collections
import glob
import json
import math
import os
import re
import sys

import numpy as np

G = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]


def slope(x, y):
    a = 0.8
    for _ in range(100):
        q = 1 / (1 + np.exp(np.clip(a * x, -50, 50)))
        H = float(np.sum(x * x * q * (1 - q)))
        step = float(np.sum(x * (q - y))) / max(H, 1e-12)
        a += max(-0.3, min(0.3, step))
        if abs(step) < 1e-8:
            break
    return a, 1 / math.sqrt(max(H, 1e-12))


def analyse(D):
    even, odd = D[::2], D[1::2]
    a, sa = slope(np.abs(even), (even < 0) + 0.5 * (even == 0))
    wrong = float((odd < 0).sum() + 0.5 * (odd == 0).sum())
    r = {"shots": int(len(D)), "wrong": float((D < 0).sum() + 0.5 * (D == 0).sum()), "slope": a, "slope_error": sa, "price": {}, "law": {}, "error": {}}
    for g in G:
        n = float((odd <= g).sum())
        r["price"][str(g)] = n / wrong if wrong else None
        r["error"][str(g)] = (n / wrong) * math.sqrt(max(1 / wrong - 1 / max(n, 1), 0)) if wrong else None   # wrong shots are among the n
        r["law"][str(g)] = math.exp(a * g / 2)
    return r


def groups():
    out = collections.OrderedDict()

    def add(name, f, key):
        z = np.load(f, allow_pickle=False)
        if "a0_" + key not in z.files:                                                 # (files of the networks on the same shots)
            return
        a0, gap, obs = z["a0_" + key].astype(int), z["gap_" + key].astype(float), z["obs"].astype(int)
        out.setdefault((name, key), []).append(np.where(a0 == obs, gap, -gap))
    for key in ("plain", "conditional"):
        for f in sorted(glob.glob("law-device-w/devw_*.npz")):
            add("processor A, d=%s, 13 cycles" % re.search(r"_d(\d)_", f).group(1), f, key)
        for f in sorted(glob.glob("law-margin-dev/mdev*.npz")):
            add("processor A, d=%s, %s cycles" % (re.search(r"_d(\d)_", f).group(1), re.search(r"_(\d+)\.npz", f).group(1)), f, key)
        for f in sorted(glob.glob("law-margin-rec/mdyn_*.npz")):
            m = re.search(r"dyn_([a-z]+)_d(\d)", f)
            add("processor A, %s circuit, d=%s" % (m.group(1), m.group(2)), f, key)
        for f in sorted(glob.glob("law-margin-rec/mibm_ibm_memory*.npz")):
            add("processor B, d=%s" % re.search(r"_d(\d)_", f).group(1), f, key)
        for f in sorted(glob.glob("law-margin-rec/msyc_*.npz")):
            add("processor of 2022, d=3", f, key)
        for f in sorted(glob.glob("law-dist-*/distw*.npz")):
            add("simulated, 0.6 %%, d=%s" % re.search(r"distw(\d+)_", f).group(1), f, key)
        for f in sorted(glob.glob("law-gen-*/gen*_gen_*_part*.npz")):
            m = re.search(r"_gen_(\d+)_(\d+)_(\d+)_part", f)
            add("simulated, 0.%s %%, d=%s, %s cycles" % (m.group(3).lstrip("0"), m.group(1), m.group(2)), f, key)
    return out


def main(a):
    res = []
    print("%-44s %-11s %8s %7s  slope   " % ("", "weights", "shots", "wrong"), " ".join("%9s" % ("g=%g" % g) for g in (0.5, 1, 2, 3, 4, 6)))
    for (name, key), D in groups().items():
        D = np.concatenate(D)
        r = analyse(D)
        r.update(name=name, weights=key)
        res.append(r)
        print("%-44s %-11s %8d %7.0f  %.3f " % (name, key, r["shots"], r["wrong"], r["slope"]), " ".join("%4.2f/%4.2f" % (r["price"][str(float(g))], r["law"][str(float(g))]) for g in (0.5, 1, 2, 3, 4, 6)))
    json.dump({"margins": G, "groups": res}, open(a[1], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
