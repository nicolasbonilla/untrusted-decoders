#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
failures_check.py -- several decoders, one limit: the error rate of the best possible decoder, read off the failures of each of them (mean of min(1, e^-L) over the failures, L the odds for the right answer).

Runs of the standard memory experiment (circuit B) from the sampler of the circuit.  Decoders: matching, matching with correlations, matching that never sees the last layer of events, matching that takes every weight for the
same, and a decoder that always says 0.  For the last two kinds, which fail often, only the first `most` failures get their odds.

    python failures_check.py OUT.json [d p runs [most]]
"""
import json
import math
import os
import sys
import time

import numpy as np
import pymatching
import stim

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("UNTRUSTED_RUNS", os.path.join(os.path.dirname(HERE), "runs"))
from untrusted.limit import BestPossible                                             # noqa: E402


def main():
    out = sys.argv[1]
    d, p, n = (int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (5, 0.003, 1000000)
    most = int(sys.argv[5]) if len(sys.argv) > 5 else 3000
    c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d, after_clifford_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p, before_round_data_depolarization=p)
    x, y = c.compile_detector_sampler(seed=11).sample(n, separate_observables=True)
    y = y[:, 0].astype(np.uint8)
    model = c.detector_error_model(decompose_errors=True)
    plain = pymatching.Matching.from_detector_error_model(model)
    corr = pymatching.Matching.from_detector_error_model(model, enable_correlations=True)
    last = np.array([t[-1] for _i, t in sorted(c.get_detector_coordinates().items())])
    cut = x.copy()
    cut[:, last == last.max()] = 0
    same = stim.DetectorErrorModel("\n".join("error(%g) %s" % (p, str(z).split(") ", 1)[1]) if z.type == "error" else str(z) for z in model.flattened()))
    said = {"matching": plain.decode_batch(x)[:, 0], "matching with correlations": corr.decode_batch(x, enable_correlations=True)[:, 0], "matching, last layer not seen": plain.decode_batch(cut)[:, 0],
            "matching, all weights the same": pymatching.Matching.from_detector_error_model(same).decode_batch(x)[:, 0], "always 0": np.zeros(n, dtype=np.uint8)}
    best = BestPossible(c)
    rows, t = [], time.time()
    for name, a in said.items():
        k = np.flatnonzero(a != y)
        use = k[:most]
        q, dq = best.left(x[use], y[use])
        P = len(k) / n
        rows.append({"decoder": name, "failures": int(len(k)), "with odds": int(len(use)), "error rate": P, "left": q, "left.se": dq, "limit": P * q, "limit.se": P * q * math.hypot(dq / q, 1 / math.sqrt(len(k)))})
        print("%-32s %7d failures, limit %.4g (%.2g)   %.0f s" % (name, len(k), P * q, rows[-1]["limit.se"], time.time() - t), flush=True)
    counted = int((best(x) != y).sum())                                               # the decoder at the limit itself, on all runs
    print("counted: %d errors, %.4g   %.0f s" % (counted, counted / n, time.time() - t), flush=True)
    w = np.array([1 / r["limit.se"] ** 2 for r in rows])
    m = float((w * [r["limit"] for r in rows]).sum() / w.sum())
    chi2 = float((w * (np.array([r["limit"] for r in rows]) - m) ** 2).sum())
    json.dump({"d": d, "rounds": d, "p": p, "runs": n, "rows": rows, "counted": counted, "mean": m, "chi2": chi2}, open(out, "w", encoding="utf-8"), indent=1)
    print("mean %.4g, chi^2 %.1f for %d decoders" % (m, chi2, len(rows)))


if __name__ == "__main__":
    main()
