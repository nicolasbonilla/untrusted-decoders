#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fair_test.py -- the sums by chance (fair_sweep.py) against sums with wide cuts, where these settle: failures of matching in the noise SI1000 of 0.15 %, 30 rounds, distances 5 and 7.

For every failure the odds L for the answer of matching come from the sweeps of full_odds.py with widths 9, 11, ... 17 until two agree within 0.05, and from six sweeps by chance with the settings of the cloud runs, with their own error from
the scatter of the six.  Output: per distance the number of runs in which the wide sums settled, mean and root mean square of the differences, the same over the errors, and the runs in which width 7 alone keeps nothing for one of the answers.

    python fair_test.py OUT.json D SECONDS [SEED]
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "runs"))
import fair_sweep as FS                                                              # noqa: E402
import share as SH                                                                   # noqa: E402
SET = {"width": 4.0, "tube": 4.0, "slope": 1.0, "reach": 8, "goal": 1200, "skip": 6.0, "times": 6, "pilots": 3}


def main(out, d, seconds, seed=11):
    d, end = int(d), time.time() + float(seconds)
    A = SH.Tools({"code": "si1000", "d": d, "T": 31, "basis": "Z", "p": 0.0015, "from": "count"})
    bits, obs = A.M.circuit.compile_detector_sampler(seed=int(seed)).sample(60000, separate_observables=True)
    a = np.asarray(A.both.plain.decode_batch(bits), dtype=np.uint8)[:, 0]
    k = np.flatnonzero(a != obs[:, 0])
    dets, s, rows = np.ascontiguousarray(bits[k].astype(np.uint8)), np.where(a[k] == 0, 1.0, -1.0), []
    for i in range(len(k)):
        if time.time() > end:
            break
        one = dets[i:i + 1]
        L, err, last = A.odds.limit(one, near=(2.1, 2.1), more=10.0, most=1 << 17)
        first = A.odds.limit(one, near=(2.1, 2.1), more=10.0, widths=(7.0,), most=1 << 17)[0]
        z = FS.fair(A.odds, one, seed=1000 + i, near=(2.1, 2.1), more=10.0, **SET)[0][0]
        x = np.exp(z - z.max(axis=0))
        e = math.hypot(*(x.std(axis=0, ddof=1) / x.mean(axis=0) / math.sqrt(len(z))))
        m = FS.ln_mean(z[None], axis=1)[0]
        rows.append([float(s[i] * L[0]), float(err[0]), float(last[0]), float(s[i] * first[0]), float(s[i] * (m[0] - m[1])), float(e)])
    R = np.array(rows)
    done = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else {}
    ok = np.isfinite(R[:, 0]) & (np.abs(R[:, 1]) <= 0.05)
    dL = R[ok, 4] - R[ok, 0]
    done[str(d)] = {"rounds": 30, "failures": len(R), "settled": int(ok.sum()), "lost at width 7": int(np.isinf(R[:, 3]).sum()), "mean": float(dL.mean()), "mean.se": float(dL.std(ddof=1) / math.sqrt(len(dL))),
                    "rms": float(np.sqrt((dL ** 2).mean())), "largest": float(np.abs(dL).max()), "rms over error": float(np.sqrt(((dL / R[ok, 5]) ** 2).mean())), "error": float(np.median(R[ok, 5])),
                    "share": [float(np.minimum(1, np.exp(R[ok, c])).mean()) for c in (0, 4)], "rows": np.round(R, 4).tolist(), "settings": SET}
    json.dump(done, open(out, "w", encoding="utf-8"), indent=0)
    print(d, {k: v for k, v in done[str(d)].items() if k not in ("rows", "settings")})


if __name__ == "__main__":
    main(*sys.argv[1:])
