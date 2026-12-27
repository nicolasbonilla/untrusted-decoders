#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sample_margin.py -- the worst decoder behind the check with margin g, SAMPLED on the same circuit, with the same weights of the check as in
dangerous_paths.py (whole multiples of UNIT nats): the shots in which the lightest explanation with the wrong answer weighs at most g more than
the lightest one with the right answer.  A decoder that knows the faults and always tries the wrong answer is wrong on exactly these shots;
no decoder behind the check is wrong on more.  Shots come from the circuit itself (stim), so the errors of a gate exclude each other as in the
second form of the theorem.

    python sample_margin.py D T BASIS P UNIT SHOTS SEED OUT
"""
import json
import os
import sys
import time

import numpy as np
import pymatching
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import explicit_bound as EB  # noqa: E402
from dangerous_paths import MARGINS  # noqa: E402


def matcher(g, W):
    """detectors 0..n-1, the side S1 as an ordinary node n, the side S0 as the boundary: the parity at S1 is the answer"""
    M = pymatching.Matching()
    for e, (x, y) in enumerate(zip(g.a.tolist(), g.b.tolist())):
        if x >= g.n:
            x, y = y, x
        if y == g.S0:
            M.add_boundary_edge(x, weight=float(W[e]), merge_strategy="disallow")
        else:
            M.add_edge(x, g.n if y == g.S1 else y, weight=float(W[e]), merge_strategy="disallow")
    return M


def main(a):
    d, T, basis, p, unit, shots, seed = int(a[1]), int(a[2]), a[3], float(a[4]), float(a[5]), int(float(a[6])), int(a[7])
    t = time.time()
    g = EB.circuit_graph(d, T, basis, p)
    import common as K
    circuit = K.World(d, basis, p, T, with_matcher=False).circuit
    W = np.maximum(np.rint(np.log((1 - g.p) / g.p) / unit).astype(np.int64), 1)
    M = matcher(g, W)
    sampler = circuit.compile_detector_sampler(seed=seed)
    k = np.array([int(np.floor(x / unit + 1e-9)) for x in MARGINS])
    worst, wrong, ties, n, quiet = np.zeros(len(k), dtype=np.int64), 0, 0, 0, 0
    while n < shots:
        m = min(200000, shots - n)
        det, obs = sampler.sample(m, separate_observables=True)
        n += m
        det, truth = det[:, g.dets], obs[:, 0].astype(np.int64)
        some = det.any(axis=1) | (truth == 1)
        quiet += int((~some).sum())                                                    # no event, answer 0: the other answer costs a whole path
        det, truth = det[some], truth[some]
        x = np.zeros((len(det), g.n + 1), dtype=np.uint8)
        x[:, :g.n] = det
        w = []
        for side in (0, 1):
            x[:, g.n] = side
            w.append(np.rint(M.decode_batch(x, return_weights=True)[1]).astype(np.int64))
        w = np.stack(w, axis=1)
        r = np.arange(len(truth))
        more = w[r, 1 - truth] - w[r, truth]
        worst += (more[:, None] <= k[None, :]).sum(axis=0)
        wrong += int((more < 0).sum())
        ties += int((more == 0).sum())
    x = np.zeros((1, g.n + 1), dtype=np.uint8)
    x[0, g.n] = 1
    alone = float(M.decode_batch(x, return_weights=True)[1][0]) * unit
    rec = {"d": d, "T": T, "basis": basis, "p": p, "unit": unit, "shots": n, "seed": seed, "wrong": wrong, "ties": ties, "lightest_path": alone,
           "worst": {str(m): int(c) for m, c in zip(MARGINS, worst)}, "seconds": time.time() - t}
    if alone <= max(MARGINS):
        raise SystemExit("a path without any event is within the margin: the quiet shots must be counted")
    with open(a[8], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print("d=%d T=%d %s p=%g: %d shots, matching wrong %d (ties %d), worst decoder g=0 %d, g=1 %d, g=3 %d, g=6 %d; %.0f s" % (
        d, T, basis, p, n, wrong, ties, rec["worst"]["0.0"], rec["worst"]["1.0"], rec["worst"]["3.0"], rec["worst"]["6.0"], rec["seconds"]))


if __name__ == "__main__":
    main(sys.argv)
