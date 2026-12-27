#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
price_global.py -- for the groups of price_final.py: the slope of the calibration as it is usually fitted, ln odds = a x for the whole experiment
(it falls with the number of cycles), beside the local slope of Theorem S6; and the measured calibration curves
P(wrong | |D| = x) of a few lengths against the prediction with one number for all of them.

    python price_global.py KEY OUT      (from runs/output)
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_final as F                                                                                 # noqa: E402
import price_long as L                                                                                  # noqa: E402


def main(a):
    key, res = a[1], []
    for (dev, circuit, d, T), v in F.files(key).items():
        D = [x for x in (load(f) for f, load in v) if x is not None]
        if not D:
            continue
        D = np.concatenate(D)
        P = float((D < 0).sum() + 0.5 * (D == 0).sum()) / len(D)
        if P >= 0.47 or P * len(D) < 100:
            continue
        x, y = np.abs(D), (D < 0) + 0.5 * (D == 0)
        M = -0.5 * math.log(1 - 2 * P)
        loc, e1, _ = L.fit(x, y, M)
        glo, e2, _ = L.fit(x, y, 0.0, long=False)
        r = {"device": dev, "circuit": circuit, "d": d, "T": T, "shots": len(D), "P": P, "M": M, "local": loc, "local_error": e1, "global": glo, "global_error": e2}
        if dev == "Google 2024" and circuit == "standard" or dev == "Google 2022" and d == 5:
            edges = np.array([0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10])
            k = np.digitize(x, edges) - 1
            r["curve"] = [[float(x[k == i].mean()), int((k == i).sum()), float(y[k == i].mean())] for i in range(len(edges) - 1) if (k == i).sum() >= 200]
        res.append(r)
    json.dump({"weights": key, "groups": res}, open(a[2], "w", encoding="utf-8"), indent=1)
    for r in res:
        if r["circuit"] == "standard" and r["device"].startswith("Google"):
            print("%-12s d=%d T=%2d P %.3f local %.3f global %.3f" % (r["device"], r["d"], r["T"], r["P"], r["local"], r["global"]))


if __name__ == "__main__":
    main(sys.argv)
