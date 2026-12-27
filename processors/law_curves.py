#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
law_curves.py -- the whole law of the signed gap D of the experiments law-ladder-*: ln Pr(D <= t), half of the runs with D = t, from the far tail to the typical values (for Fig. 1).

    python -X utf8 -B law_curves.py OUT.json FILE_ladder.json ...
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runs"))
import ladder as LA                                                           # noqa: E402

points = {}
for name in sys.argv[2:]:
    x = json.load(open(name, encoding="utf-8"))
    for pt in x["points"]:
        if pt["parts"]:
            k = tuple(str(pt.get(a)) for a in ("code", "d", "m", "T", "basis", "p", "unit", "tilts"))
            points.setdefault(k, dict(pt, parts=[]))["parts"] += pt["parts"]
out = []
for pt in points.values():
    H = LA.together(pt["parts"])
    x, f = LA.law(H.sum(axis=0), pt["tilts"], LA.means(pt["parts"]))
    f = f / f.sum()
    c = np.concatenate([[0.0], np.cumsum(f)])
    t = np.arange(-12, 60.01, 0.5)
    F = (c[np.searchsorted(x, t - 1e-9, "right")] + c[np.searchsorted(x, t + 1e-9, "right")]) / 2
    n = H.sum(axis=(0,)).sum() if H.ndim > 1 else 0
    q = {a: pt.get(a) for a in ("code", "d", "T", "basis", "p")}
    q.update(t=t.tolist(), lnF=[float(np.log(v)) if v > 0 else None for v in F], top=float(x[f > 0].max()), low=float(x[f > 0].min()))
    out.append(q)
    print("%s d=%d p=%g: ln F at -6, 0, 6, 12, 24: %s; D from %.1f to %.1f" % (q["code"], q["d"], q["p"], np.round(np.log(np.maximum(F[np.searchsorted(t, [-6, 0, 6, 12, 24])], 1e-300)), 2).tolist(), q["low"], q["top"]))
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"))
