#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
known_failures.py -- the public test cases for the two released networks (repository of "Certified test cases for AI decoders in quantum error correction",
doi 10.5281/zenodo.25459425): sets of fewer than d/2 faults after which a released network with matching behind it gives the wrong logical answer, while matching alone
gives the right one.  Here every one of them meets the check, with the WRONG answer as the answer of the untrusted decoder, which is what the network said.

Two checks:  "equal": weight 1 for every edge and a margin below 1; for sets of fewer than d/2 faults the theorem leaves no room (a lie is one more fault);
             "noise": the weights of the noise model at several strengths and the margin 3 of the paper; no theorem about numbers of faults, so this is counted.

usage: python -B known_failures.py FOLDER_OF_THAT_REPOSITORY OUT.json          (the folder holds src/circuit.py and data/certified_*.json; both are only read)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..")]
from untrusted import Check                                                    # noqa: E402

NOISE = (0.001, 0.002, 0.003, 0.006)
MARGIN, SMALL = 3.0, 0.5


def mechanisms(dem):
    """detectors and the logical bit of every fault, in the order of the model"""
    out = []
    for line in dem:
        if line.type == "error":
            out.append(([t.val for t in line.targets_copy() if t.is_relative_detector_id()], sum(t.is_logical_observable_id() for t in line.targets_copy()) % 2))
    return out


def main(a):
    folder, dst = a
    sys.path.insert(0, os.path.join(folder, "src"))
    import circuit as C
    sets = {}
    for f in sorted(glob.glob(os.path.join(folder, "data", "certified_*.json"))):
        x = json.load(open(f, encoding="utf-8"))
        for s in x["sets"]:
            k = (x["model"], x["distance"], x["rounds"], s["basis"], tuple(sorted(s["members"])))
            sets.setdefault(k, (s["n_faults"], os.path.basename(f)))
    rows = []
    for model, d, T, basis in sorted({k[:4] for k in sets}):
        members = [k[4] for k in sorted(sets) if k[:4] == (model, d, T, basis)]
        M = mechanisms(C.dem_plain(C.build_circuit(d, T, basis, p=0.006)))
        n = C.build_circuit(d, T, basis, p=0.006).num_detectors
        shots, truth = np.zeros((len(members), n), dtype=np.uint8), np.zeros(len(members), dtype=np.uint8)
        for i, m in enumerate(members):
            for e in m:
                for q in M[e][0]:
                    shots[i, q] ^= 1
                truth[i] ^= M[e][1]
        size = np.array([len(m) for m in members])
        assert (size < d / 2).all()
        row = {"network": model, "d": d, "T": T, "basis": basis, "sets": len(members), "faults": [int(size.min()), int(size.max())]}
        models = {p: C.dem_for_matching(C.build_circuit(d, T, basis, p=p)) for p in NOISE}
        for name, dem, margin, w in [("equal", models[0.006], SMALL, "equal")] + [("noise %g" % p, models[p], MARGIN, "noise") for p in NOISE]:
            c = Check(dem, margin, w)
            X = c.explanations(shots)
            D = c.doubt(X, truth)
            out = c(shots, 1 - truth)
            assert (out == c.decide(X, 1 - truth)).all()
            row[name] = {"corrected": int((out == truth).sum()), "matching alone right": int((D > 0).sum()), "smallest D": float(D.min())}
        rows.append(row)
        print("%-8s d=%2d %s: %4d sets of %d to %d faults; " % (model, d, basis, row["sets"], *row["faults"]) + "; ".join("%s %d (alone %d, D >= %.2f)" % (
            k, v["corrected"], v["matching alone right"], v["smallest D"]) for k, v in row.items() if isinstance(v, dict)), flush=True)
    total = {"sets": sum(r["sets"] for r in rows)}
    for k in ["equal"] + ["noise %g" % p for p in NOISE]:
        total[k] = sum(r[k]["corrected"] for r in rows)
        total[k + ", matching alone"] = sum(r[k]["matching alone right"] for r in rows)
    print(total)
    json.dump({"margin": MARGIN, "margin with equal weights": SMALL, "rows": rows, "total": total}, open(dst, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
