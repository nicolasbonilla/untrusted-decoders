#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
share_shift.py -- what the test with outcomes allows for the limit.  In runs that were chosen by their record alone, the shift of L toward the answer of matching that fits the outcomes best is known with its error
(judged in share.py).  Here the same shift is given to the odds of the failures of matching, and the mean of min(1, e^-L) is taken again: by what factor would the error rate of the best possible decoder change?
Once with the shift that fits best and once with the largest one that the outcomes allow (one-sided, 95 %).

    python share_shift.py OUT.json JUDGED_share.json [JUDGED_share.json ...] -- COUNTED_share.json [COUNTED_share.json ...]          (the .npz files lie next to the .json files)
Several tests at one distance count together, each with the inverse square of its error.  A file with runs that were chosen by their record alone may stand after "--" as well (the plain count): then its failures of matching are
taken, as in share_read.py, and those beyond the two gaps keep what the counted decoder did there.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs"))
import share as SH                                                                   # noqa: E402


def points(path):
    for i, r in enumerate(json.load(open(path, encoding="utf-8"))["points"]):
        yield r, np.load(path.replace("_share.json", "_share_%d.npz" % i))


def moved(z, shift):
    """the counted failures with L moved toward the answer of matching"""
    s = np.where(np.asarray(z["matching"]) == 0, 1.0, -1.0)
    q = {k: np.asarray(z[k], dtype=float) for k in ("J", "first", "L", "weight", "weight2")}
    q["L"] = q["L"] + shift * s
    if not (q["weight2"] > 0).any():                                                 # at distances 5 to 9 a cut sweep comes first and the new sums correct it for a part of the runs: there only the last step is moved
        q["first"] = q["first"] + shift * s
    q["matching"] = z["matching"]
    return SH.of_errors(q)


def failures(r, z):
    """the failures of matching in a file of the plain count, in the form of the counted ones: those with odds, and the others with an answer that no shift can move"""
    m, truth, L = np.asarray(z["matching"]).astype(int), np.where(np.asarray(z["bit"]) == 0, 1.0, -1.0), np.asarray(z["L"], dtype=float)
    k = np.flatnonzero((m != 2) & (np.where(m == 0, 1.0, -1.0) * truth < 0) & ~np.isnan(L))
    far = int(r["tally"][1] + r["tally"][2])
    rest = int(round(r["tally"][0])) - len(k) - far
    join = lambda a, b: np.concatenate([np.asarray(a, dtype=float), np.asarray(b, dtype=float)])                      # noqa: E731
    n = far + rest
    out = {"J": join(z["J"][k], np.r_[np.full(far, 60.0), np.full(rest, -60.0)]), "first": join(L[k], np.zeros(n)), "L": join(L[k], np.zeros(n)), "weight": join(np.ones(len(k)), np.zeros(n)), "weight2": np.zeros(len(k) + n)}
    return dict(out, matching=join(m[k], np.zeros(n)).astype(int))


def together(tests):
    w = [t["shift.se"] ** -2 for t in tests]
    return {"shift": sum(a * t["shift"] for a, t in zip(w, tests)) / sum(w), "shift.se": sum(w) ** -0.5, "judged": sum(t["judged"] for t in tests), "runs": sum(t["runs"] for t in tests), "tests": len(tests)}


def main(out, *files):
    k = files.index("--")
    judged, counted, test, sets, R = files[:k], files[k + 1:], {}, {}, {}
    for path in judged:
        for r, _z in points(path):
            if r["from"] == "judge":
                test.setdefault(r["d"], []).append(r)
    test = {d: together(x) for d, x in test.items()}
    for path in counted:
        for r, z in points(path):
            if r["from"] == "count" and r["d"] in test:
                sets.setdefault(r["d"], []).append({k: z[k] for k in z.files})
            if r["from"] == "judge" and "tally" in r and r["d"] in test:
                sets.setdefault(r["d"], []).append(failures(r, {k: z[k] for k in ("matching", "bit", "J", "L")}))
    for d, Z in sorted(sets.items()):
        t = test[d]
        f = lambda x: float(np.concatenate([moved(z, x) for z in Z]).mean())          # noqa: E731
        most = t["shift"] + 1.645 * t["shift.se"]
        one = [moved(z, 0.0) for z in Z]                                             # each file alone
        R[str(d)] = {**t, "most": most, "share": f(0.0), "best fit": f(t["shift"]) / f(0.0), "largest": f(most) / f(0.0), "files": [[float(x.mean()), float(x.std() / (len(x) - 1) ** 0.5)] for x in one]}
        print(d, {k: round(v, 4) if isinstance(v, float) else v for k, v in R[str(d)].items()})
    json.dump(R, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
