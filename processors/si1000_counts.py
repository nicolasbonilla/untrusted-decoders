#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
si1000_counts.py -- the law of the counts (trace_sites.py) for the experiment on which the most accurate published decoders are compared: SI1000 at 0.15 %, XZZX code, d rounds.
phi from the shortest paths (trace_circuit.py) less 0.25 / d, the shift of trace_sites.py, S and A from the neighbours of their faults (trace_touch.py); nothing is decoded and nothing is fitted.
Without the noise of the first reset and of the last measurement of the data qubits: in a run of 120 rounds the middle counts, and in a short one the ends, where such faults are frequent and leave no
trace, would hide it.

    python -X utf8 -B si1000_counts.py OUT.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trace_circuit as TC                                                             # noqa: E402
import trace_law as TL                                                                 # noqa: E402
import trace_sites as TS                                                               # noqa: E402
import trace_touch as TT                                                               # noqa: E402

NOISE, SIZES, Model = 0.0015, (3, 5, 7, 9, 11, 13, 15), TC.LA.Model
TC.LA.Model = lambda pt: Model(dict(pt, ends=False))

if __name__ == "__main__":
    out = {"p": NOISE, "rows": []}
    for d in SIZES:
        none, one, both, _plain = TC.count("si1000", "Z", d)
        phi, r = TL.solve(d, (none + one) / both), TT.rates("si1000", "Z", d)
        S, A = r["touch"], r["accidental"]
        out["rows"].append({"d": d, "phi": phi, "S": S, "A": A, "loss": float(1 / TS.left(d, phi - .25 / d, S, A, NOISE)), "loss at no noise": float(both / (none + one))})
        print({k: round(v, 3) for k, v in out["rows"][-1].items()}, flush=True)
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
