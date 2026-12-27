#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
one_sample.py -- the 35 samples in time of the smaller processor of 2024, one by one: how uneven are the runs of a sample, and does its curve return to Eq. (probit) when runs that are alike
are compared?  (Guess CE3, CE4, written before.)  For each sample: error rate of a place, scatter of the noise between runs (run_to_run.py), quotient measured / Eq. (probit) at p = 0.4,
0.3, 0.2, 0.1 with all runs of an experiment together and with eight groups (one_curve.py).

    python -X utf8 -B one_sample.py OUT.json
"""
import collections
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import like_runs as LR                                                        # noqa: E402
import one_curve as OC                                                        # noqa: E402


def scatter(data):
    """square root of the slope of variance / mean of the weights against their mean, mean over the bases and patches with three lengths or more; the sign of the slope is kept"""
    v = collections.defaultdict(list)
    for (key, T), (_e, _g, c) in data.items():
        v[key].append((c.mean(), c.var() / c.mean()))
    k = [np.polyfit(*zip(*q), 1)[0] for q in v.values() if len(q) >= 3]
    k = float(np.mean(k))
    return math.copysign(math.sqrt(abs(k)), k)


def main(dst):
    sample = collections.defaultdict(dict)
    for k, v in LR.read("test", 5).items():
        sample[int(re.match(r"g72_(\d\d)_", k[0]).group(1))][k] = v
    out = {"p": OC.PS, "samples": []}
    for s, data in sorted(sample.items()):
        r = {"sample": s, "experiments": len(data), "scatter": scatter(data)}
        for n in (1, OC.N):
            v, lost = OC.points(data, 5, n)
            w = sum(x[1] for x in v)
            q = OC.total(v)[len(OC.PS):]
            jk = np.array([OC.total(OC.points(data, 5, n, b)[0])[len(OC.PS):] for b in range(10)])
            r["n%d" % n] = {"P": sum(x[0] * x[1] for x in v) / w, "left out": lost, "over": q.tolist(), "se": np.sqrt(.9 * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0)).tolist()}
        out["samples"].append(r)
        print("%2d  P %.4f  scatter %.3f   one group %s   eight %s (%.3f)" % (s, r["n1"]["P"], r["scatter"], " ".join("%.3f" % x for x in r["n1"]["over"]), " ".join("%.3f" % x for x in r["n8"]["over"]), r["n8"]["se"][-1]))
    a, b, c = [np.array([f(r) for r in out["samples"]]) for f in (lambda r: r["scatter"], lambda r: r["n1"]["over"][-1], lambda r: r["n8"]["over"][-1])]
    out["correlation of the scatter with the quotient at p = 0.1"] = float(np.corrcoef(a, b)[0, 1])
    print("correlation of the scatter with the quotient at p = 0.1: %.2f; eight groups: %.3f to %.3f" % (out["correlation of the scatter with the quotient at p = 0.1"], c.min(), c.max()))
    json.dump(out, open(dst, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
