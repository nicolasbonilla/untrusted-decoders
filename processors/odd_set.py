#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
odd_set.py -- one set of counted runs of the test of the published decoders at d = 15 holds 1.5 times as many errors of matching as the published rate allows (count_control.py).  Is it the computer, another kind of errors, or
does the rate go on in new runs?

    python odd_set.py count OUT.json FIRST LAST                        new runs of the same test: errors of matching in the pieces FIRST ... LAST - 1 of 15,000 runs each (about 25 s a piece)
    python odd_set.py read OUT.json PUBLISHED.json SET.npz AGAIN.npz OTHER.npz ... -- NEW.json ...

SET holds the errors of the odd set, AGAIN those of a second calculation with the same random numbers on another computer, OTHER those of other sets at d = 15, NEW the files of "count".  The simulator gives other runs for the
same seed when the processor works with registers of another width, so that the files of "count" depend on the computer.  The result says how many of the errors are there again (same events), whether the gaps and the numbers of
events of the errors are distributed as in the other sets (Kolmogorov and Smirnov), and what the new runs give.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK, SEED = 15000, 1750000000


def count(out, first, last):
    for f in (os.path.join(HERE, "..", "runs"), os.path.join(HERE, "..", "runs")):
        if os.path.isdir(f):
            sys.path.insert(0, f)
    import pymatching
    import si1000_circuit
    c = si1000_circuit.circuit(15, 120, 0.0015, True)
    m, wrong, t = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True)), [], time.time()
    for k in range(int(first), int(last)):
        bits, obs = c.compile_detector_sampler(seed=SEED + k).sample(BLOCK, separate_observables=True, bit_packed=True)
        a = np.asarray(m.decode_batch(bits, bit_packed_shots=True), dtype=np.uint8)[:, 0]
        wrong.append(int((a != (np.asarray(obs, dtype=np.uint8)[:, 0] & 1)).sum()))
        json.dump({"what": "errors of matching in pieces of %d runs, d = 15, 120 rounds (odd_set.py count)" % BLOCK, "first": int(first), "block": BLOCK, "wrong": wrong}, open(out, "w", encoding="utf-8"))
        print(k, wrong[-1], "sum %d in %d runs, %.0f s" % (sum(wrong), len(wrong) * BLOCK, time.time() - t), flush=True)


def errors(f):
    """the errors of a file of share.py: both gaps for the right answer, the number of events, and the events themselves"""
    z = np.load(f, allow_pickle=False)
    s, e = np.where(z["bit"] == 0, 1.0, -1.0), z["events"]
    return {"D": z["D"] * s, "J": z["J"] * s, "events": e.sum(1).astype(float), "runs": {x.tobytes() for x in np.packbits(e, axis=1)}}


def read(out, published, *files):
    from scipy import stats
    k = files.index("--")
    p = json.load(open(published, encoding="utf-8"))["decoders"]["PyMatching"]["15"]["value"]
    odd, again, others = errors(files[0]), errors(files[1]), [errors(f) for f in files[2:k]]
    new = [json.load(open(f, encoding="utf-8")) for f in files[k + 1:]]
    runs, wrong = sum(len(n["wrong"]) * n["block"] for n in new), sum(sum(n["wrong"]) for n in new)
    r = {"what": "the set of runs at d = 15 with too many errors of matching (odd_set.py)", "errors": len(odd["runs"]), "again": len(odd["runs"] & again["runs"]), "again all": len(again["runs"]),
         "in the other sets": len(odd["runs"] & set().union(*(o["runs"] for o in others))), "others": sum(len(o["D"]) for o in others),
         "same kind": {n: float(stats.ks_2samp(again[n], np.concatenate([o[n] for o in others])).pvalue) for n in ("D", "J", "events")},
         "new runs": runs, "new wrong": wrong, "new published": 0.5 * (1 - (1 - 2 * p) ** 120) * runs}
    json.dump(r, open(out, "w", encoding="utf-8"), indent=1)
    print(r)


if __name__ == "__main__":
    {"count": count, "read": read}[sys.argv[1]](*sys.argv[2:])
