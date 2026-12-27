#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
uneven_runs.py -- what does the half circle look like if the runs of a machine are not alike?  Surface code of distance 5 with circuit noise whose strength is drawn anew for every run
(log-normal, mean 1, relative scatter s), the check has the weights of the mean strength.  Read like the processors: groups of 5, 10, 20 and 30 rounds, place by place (d rounds).

    python -X utf8 -B uneven_runs.py OUT.json RUNS P SCATTER [SCATTER ...]        P: noise in percent
"""
import json
import math
import os
import sys
from statistics import NormalDist

import numpy as np
import stim

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import half_circle_read as HC                                                 # noqa: E402
from untrusted import Check                                                   # noqa: E402

D_, LENGTHS, STRATA = 5, (5, 10, 20, 30), 40


def circuit(p, rounds):
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=D_, rounds=rounds, after_clifford_depolarization=p, before_measure_flip_probability=p,
                                  after_reset_flip_probability=p, before_round_data_depolarization=p)


def main(a):
    runs, p, out = int(a[1]), float(a[2]) / 100, {}
    rng = np.random.default_rng(1)
    for s in map(float, a[3:]):
        v = math.sqrt(math.log(1 + s * s))
        f = [math.exp(v * NormalDist().inv_cdf((i + .5) / STRATA) - v * v / 2) for i in range(STRATA)] if s else [1.0]
        m = sum(f) / len(f)
        groups, r = [], {"cycles": [], "P": [], "quotient": [], "mean": []}
        for T in LENGTHS:
            check = Check(circuit(p, T).detector_error_model(decompose_errors=True))
            D, c = [], []
            for i, x in enumerate(f):
                shots, truth = circuit(p * x / m, T).compile_detector_sampler(seed=1000 * T + i).sample(runs // len(f), separate_observables=True)
                e = check.explanations(shots)
                D.append(check.doubt(e, truth[:, 0]))
                c.append(e.min(axis=1))
            D, c = np.concatenate(D), np.concatenate(c)
            r["cycles"].append(T), r["P"].append(float((D < 0).mean() + .5 * (D == 0).mean())), r["quotient"].append(float(c.var() / c.mean())), r["mean"].append(float(c.mean()))
            groups.append(HC.blocks(D, rng) + (T / D_,))
        q, e, pts, _M, form = HC.measure(groups)
        k = np.polyfit(r["mean"], r["quotient"], 1)
        r.update({"ratio": q.tolist(), "error": e.tolist(), "form": form.tolist(), "points": pts, "scatter read": math.copysign(math.sqrt(abs(k[0])), k[0]), "v0": float(k[1])})
        out["%g" % s] = r
        print("scatter %.2f  read %.2f  P %s  var/mean %s\n      half circle %s   form over it %s" % (s, r["scatter read"], " ".join("%.3f" % x for x in r["P"]), " ".join("%.1f" % x for x in r["quotient"]),
              "  ".join("%.3f(%s)" % (x, ("%.3f" % y)[-3:]) for x, y in zip(q, e)), " ".join("%.3f" % x for x in form)), flush=True)
    json.dump({"d": D_, "noise": p, "runs": runs, "strata": STRATA, "p": HC.PS, "scatter": out}, open(a[0], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
