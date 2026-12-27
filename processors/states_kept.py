#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
states_kept.py -- how many sets of open detectors the exact sums keep at once.

    python states_kept.py OUT.json RUNS FILE_open_k.npz ...        (files of the jobs law-lim-*; the code in runs is used)

For RUNS of the drawn runs with |J| <= 4 in every file the sums are taken again with the widths 7, 9, 11, 13, as in the jobs: one after the other, until two of them agree within 0.3.  Written down are the largest number of sets that
was kept at any detector of the sweep, for the first width and for the last one, and the time.  Needs numba.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs"))
import exact_draw as ED                                                                # noqa: E402
import full_odds as FO                                                                 # noqa: E402

WIDTHS, MOST = (7.0, 9.0, 11.0, 13.0), 1 << 18


def one(path, n, rng):
    z = np.load(path, allow_pickle=False)
    pt = json.loads(str(z["point"]))
    F = FO.Full(ED.Exact(pt), pt)
    F.programme = True
    k = np.flatnonzero(np.abs(z["J"]) <= 4)
    q = rng.choice(k, min(n, len(k)), replace=False)
    dets = np.unpackbits(z["dets"][q], axis=1)[:, :int(z["detectors"])]
    A, B, O, _flip = F.start(dets)
    near = (2.1, 2.1) if F.N > 8000 else None
    first, last, used, t0 = [], [], [], time.time()
    for i in range(len(q)):
        both, x0 = F.ready(dets[i], A[i], B[i], O[i], near, 16.0), None
        for j, w in enumerate(WIDTHS):
            x, top = F.swept(both, w, MOST)
            if not j:
                first.append(int(top))
            if x0 is not None and abs(x - x0) <= .3:
                break
            x0 = x
        last.append(int(top)); used.append(j + 1)
    q = lambda a, b: float(np.quantile(a, b))
    r = {"code": pt["code"], "d": pt["d"], "p": pt["p"], "faults": int(F.N), "runs": len(last), "most allowed": MOST, "first": [q(first, .5), q(first, .9), max(first)], "last": [q(last, .5), q(last, .9), max(last)],
         "widths used": np.bincount(used, minlength=5)[1:].tolist(), "seconds": (time.time() - t0) / len(last)}
    print(r, flush=True)
    return r


if __name__ == "__main__":
    rng = np.random.default_rng(20261226)
    out = [one(p, int(sys.argv[2]), rng) for p in sys.argv[3:]]
    json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
