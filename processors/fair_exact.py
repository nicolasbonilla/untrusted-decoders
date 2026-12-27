#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fair_exact.py -- the whole way from the failures of matching to the best possible decoder, with sums by chance (fair_sweep.py), against the law of ALL records: noise SI1000, distance 3, two rounds, 16 detectors, 65,536 records.

The law of all records gives  P(best) / P(matching)  without any sum by chance.  Then failures of matching are drawn from this law, every one gets six sweeps for either answer, and share_read.py makes the value, the estimate from below and
the one from above out of them, as for the large codes.  Once with the settings of the cloud runs, whose sums hardly scatter at this size, and once with a line that is far too narrow and without guides, so that single sums are wrong by large factors.

    python fair_exact.py OUT.json RUNS [NOISE]
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "runs"))
sys.path.insert(0, HERE)
import fair_sweep as FS                                                              # noqa: E402
import full_odds as FO                                                               # noqa: E402
import share as SH                                                                   # noqa: E402
import share_read as SR                                                              # noqa: E402
SETTINGS = {"cloud": {"width": 4.0, "tube": 4.0, "slope": 1.0, "reach": 8, "goal": 1200, "skip": 6.0, "times": 6, "pilots": 3},
            "narrow": {"width": 0.0, "tube": 0.0, "slope": 0.0, "reach": 0, "goal": 100000, "skip": 12.0, "times": 6, "pilots": 0}}


def main(out, runs, p=0.0015):
    n, p = int(runs), float(p)
    A = SH.Tools({"code": "si1000", "d": 3, "T": 3, "basis": "Z", "p": p, "from": "count"})
    law = FO.law_of_all(A.odds)
    records = np.arange(law.shape[1])
    events = ((records[:, None] >> np.arange(A.odds.nd)) & 1).astype(np.uint8)
    a = np.asarray(A.both.plain.decode_batch(events), dtype=np.int64)[:, 0]          # the answers of matching
    lost = law[1 - a, records]                                                       # the probability that the record comes and matching is wrong
    exact = float(np.minimum(law[0], law[1]).sum() / lost.sum())
    k = np.random.default_rng(17).choice(len(records), size=n, p=np.maximum(lost, 0) / np.maximum(lost, 0).sum())
    s = np.where(a[k] == 0, 1.0, -1.0)
    L = s * np.log(law[0, k] / law[1, k])                                            # the odds for the answer of matching
    true = np.minimum(1, np.exp(L))
    done = {"noise": p, "records": int(law.shape[1]), "total": float(law.sum()), "matching": float(lost.sum()), "best over matching": exact, "runs": n, "distinct": int(len(np.unique(k))),
            "drawn": [float(true.mean()), float(true.std(ddof=1) / math.sqrt(n))], "ways": {}}
    for name, q in SETTINGS.items():
        z, top = FS.fair(A.odds, np.ascontiguousarray(events[k]), seed=23, steps=2000, **q)
        Z = {"J": np.zeros(n), "weight": np.ones(n), "weight2": np.zeros(n), "first": np.full(n, np.nan), "sweeps": z}
        f = lambda x, i: np.minimum(1, np.exp(np.minimum(0, s[i] * x)))               # noqa: E731
        b = lambda zero, x, i: np.where(zero == (s[i] > 0), 1.0, np.exp(np.minimum(60, s[i] * x)))                   # noqa: E731
        value, low, high, _c, _m = SR.two_ways(Z, f, b, lambda i: SR.below(Z, i, s[i]))
        d = SR.halves(Z)[:, 0] * s - L
        one = z - np.log(np.stack([law[0, k], law[1, k]], axis=1))[:, None, :] + np.log1p(-A.odds.p).sum()           # single sweeps: ln(sum / exact); the sweeps leave out the probability that nothing happens
        mean = np.exp(np.where(np.isfinite(one), one, -np.inf))
        done["ways"][name] = {"largest number of states": int(top), "nothing left": float(np.isinf(z).mean()), "single sweep, rms of its factor": float(mean.std()), "single sweep, mean of its factor": [float(mean.mean()), float(mean.mean(axis=(1, 2)).std(ddof=1) / math.sqrt(n))],
                              "rms of L": float(np.sqrt((d[np.isfinite(d)] ** 2).mean())), "infinite": int((~np.isfinite(d)).sum()),
                              **{x: [float(y[:, 0].mean()), float((y[:, 0] - true).mean()), float((y[:, 0] - true).std(ddof=1) / math.sqrt(n))] for x, y in (("low", low), ("value", value), ("high", high))}, "settings": q}
        print(name, {x: (np.round(y, 4).tolist() if isinstance(y, list) else y) for x, y in done["ways"][name].items() if x != "settings"}, flush=True)
    json.dump(done, open(out, "w", encoding="utf-8"), indent=0)
    print({x: y for x, y in done.items() if x != "ways"})


if __name__ == "__main__":
    main(*sys.argv[1:])
