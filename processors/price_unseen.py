#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
price_unseen.py -- the law of price_long.py on data it has not seen: the processor of 2022 at distance 5 (cost_0, cost_1: weights of the lightest
explanations of the two answers), one group for every number of cycles.  The program of the law is used unchanged.

    python price_unseen.py OUT      (from runs/output)
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_long as L                                                                                  # noqa: E402


def main(a):
    groups = {}
    for f in sorted(glob.glob("law-syc-fast/syc5_*.npz") + glob.glob("law-syc-fast2/syc5_*.npz") + glob.glob("law-syc-fast3/syc3_*.npz")):
        m = re.search(r"syc_d(\d)_\d_\d_[XZ]_(\d+)_", f)
        z = np.load(f, allow_pickle=False)
        obs, c0, c1 = z["obs"].astype(int), z["cost_0"].astype(float), z["cost_1"].astype(float)
        groups.setdefault((int(m.group(1)), int(m.group(2))), []).append(np.where(obs == 0, c1 - c0, c0 - c1))
    res = []
    for (d, T), D in sorted(groups.items()):
        r = L.analyse(np.concatenate(D))
        r.update(d=d, cycles=T)
        res.append(r)
        print("2022, d=%d, %2d cycles  %8d shots  P %.4f  local slope %5.3f(%2.0f)  global %5.3f " % (d, T, r["shots"], r["P"], r["slope"], 1000 * r["slope_error"], r["global_slope"]), " ".join("%5.2f/%5.2f" % (r["price"][str(g)], r["law"][str(g)]) for g in (0.5, 1.0, 2.0, 3.0, 4.0)))
    json.dump({"margins": L.G, "groups": res}, open(a[1], "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv)
