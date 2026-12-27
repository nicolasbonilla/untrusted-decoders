#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
half_circle_plain.py -- the same as half_circle_read.py for the two sets of weights that were stored for every run: those of the noise model alone ("plain") and those that depend on the
run ("conditional").  Does the curve change, apart from its height P?

    python -X utf8 -B half_circle_plain.py OUT.json
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import half_circle_read as HC                                                 # noqa: E402
import price_final as F                                                       # noqa: E402


def main(a):
    o = os.path.abspath(a[0])
    os.chdir(os.path.join(HERE, "..", "runs", "output"))
    rng, fam = np.random.default_rng(3), collections.defaultdict(dict)
    for key in ("plain", "conditional"):
        for (dev, circuit, d, T), v in F.files(key).items():
            D = [x for x in (load(f) for f, load in v) if x is not None]
            if not D or dev.startswith("simulation"):
                continue
            D = np.concatenate(D).astype(np.float64)
            P = float((D < 0).mean() + .5 * (D == 0).mean())
            if P * len(D) >= 200 and P <= .45:
                fam[dev, "d=3" if d == 3 else "d=%d" % d].setdefault((circuit, T), {})[key] = HC.blocks(D, rng) + (T / d, P, len(D))
    out = {"p": HC.PS, "families": {}}
    for k, S in sorted(fam.items()):
        both = [s for s in S if len(S[s]) == 2]
        if not both:
            continue
        r = {}
        for key in ("plain", "conditional"):
            q, e, pts, M, f = HC.measure([S[s][key][:3] for s in both])
            r[key] = {"ratio": q.tolist(), "error": e.tolist(), "form": f.tolist(), "points": pts, "M": M, "errors": sum(S[s][key][3] * S[s][key][4] for s in both)}
        r["sets"] = len(both)
        out["families"]["%s, %s" % k] = r
        print("%-26s %2d sets  errors plain/conditional %.3f" % ("%s, %s" % k, len(both), r["plain"]["errors"] / r["conditional"]["errors"]))
        for key in ("plain", "conditional"):
            q = r[key]
            print("      %-12s half circle %s   closed form %s" % (key, "  ".join("%.3f(%s)" % (x, ("%.3f" % y)[-3:]) for x, y in zip(q["ratio"], q["error"])), " ".join("%.3f" % (x / y) for x, y in zip(q["ratio"], q["form"]))))
    json.dump(out, open(o, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
