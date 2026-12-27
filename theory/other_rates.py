#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
other_rates.py -- the bound of same_check.py when the machine is noisier than the check believes.  The weights of the check are those of the certificate for the circuit noise p; the faults have the probabilities of the noise f p.
Theorem 4 allows any weights, so the sum stays a bound: with T layers of detectors every decoder behind the check errs with probability at most T times the number, for every T.

    python other_rates.py OUT.jsonl BASIS P F D [D ...]                     (circuit "ours"; F = 1.1: all rates 10 % higher)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dangerous_ways as DW  # noqa: E402
import same_check as SC  # noqa: E402

SHOWN = (3.0, 9.0, 10.0)


def bound(d, basis, p, f, unit=0.5, K=3, steps=600):
    table = os.path.join(HERE, "certificate", "half", "table_ours_%s_%.4f.json" % (basis, p))
    h, E, q = DW.strip_edges(d, basis, p, anywhere=True)
    h1, E1, q1 = DW.strip_edges(d, basis, f * p, anywhere=True)
    if h != h1 or not np.array_equal(E, E1):
        raise SystemExit("the two graphs differ: stop")
    S = DW.Ways(h, E, q1, unit)                                                       # faults: rates of f p
    S.W = SC.class_weights(table, d, basis, E, h, unit)[0]                            # check: weights of the certificate for p
    S.key = S.W * DW.ONE + S.b
    S.cost = np.stack([S.W[S.edge], -S.W[S.edge]], axis=1)
    S.keys = np.stack([S.key[S.edge], -S.key[S.edge]], axis=1)
    inner = ~S.first & ~S.last
    S.ev = S.key[S.edge][inner][np.argsort(S.tail[inner], kind="stable")]
    S.tables = {}
    w = 12 + 1.6 * float(np.max(S.W)) * unit * math.sqrt(d)
    return S.count(K, w, w, steps, margins=(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 10.0, 12.0), small=os.environ.get("SMALL") == "1")


def main(a):
    out, basis, p, f = a[1], a[2], float(a[3]), float(a[4])
    for d in (int(x) for x in a[5:]):
        t = time.time()
        r = bound(d, basis, p, f)
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"d": d, "basis": basis, "p": p, "f": f, "correlated": r, "seconds": time.time() - t}) + "\n")
        print("%s d=%d p=%g rates %g times: " % (basis, d, p, f) + ("no convergence" if r is None else ", ".join("g=%g %.3g" % (g, DW.value(r, "%s" % g)) for g in SHOWN)
              + " (rest %.1g, %d steps, %.0f s)" % (r["3.0"]["rest"], r["steps"], time.time() - t)), flush=True)


if __name__ == "__main__":
    main(sys.argv)
