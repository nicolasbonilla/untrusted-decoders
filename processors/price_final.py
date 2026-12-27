#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
price_final.py -- the square-root law on every recorded or simulated set of shots, one group for each device, circuit, distance and NUMBER OF CYCLES
(Supplemental Material, Secs. S1 and S4).  Quantities and formulas as in price_places.py: price and lost per place, slope a from the other half of
the shots.  For every device one more number: the slope fitted to all its lengths at once.

    python price_final.py KEY OUT      (from runs/output; KEY plain | conditional: weights of the noise, weights of the shot)
"""
import collections
import glob
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import price_long as L                                                                                  # noqa: E402
import price_places as PP                                                                               # noqa: E402

G = PP.G


def files(key):
    out = collections.OrderedDict()

    def put(dev, circuit, d, T, f, loader):
        out.setdefault((dev, circuit, d, T), []).append((f, loader))

    def two(f):
        z = np.load(f, allow_pickle=False)
        if "a0_" + key not in z.files:
            return None
        a0, gap, obs = z["a0_" + key].astype(int), z["gap_" + key].astype(float), z["obs"].astype(int)
        return np.where(a0 == obs, gap, -gap)

    for f in sorted(glob.glob("law-device-w/devw_*.npz")):
        put("Google 2024", "standard", int(re.search(r"_d(\d)_", f).group(1)), 13, f, two)
    for f in sorted(glob.glob("law-margin-dev/mdev*.npz")):
        put("Google 2024", "standard", int(re.search(r"_d(\d)_", f).group(1)), int(re.search(r"_(\d+)\.npz", f).group(1)), f, two)
    for f in sorted(glob.glob("law-margin-rec/mdyn_*.npz")):
        m = re.search(r"dyn_([a-z]+)_d(\d)\S*_(\d+)\.npz", f)
        put("Google 2024", m.group(1), int(m.group(2)), int(m.group(3)), f, two)
    for f in sorted(glob.glob("law-margin-rec/mibm_ibm_memory*.npz")):
        m = re.search(r"memory_d(\d)_q\d+_(\d+)\.npz", f)
        put("IBM", "heavy-hexagonal", int(m.group(1)), int(m.group(2)), f, two)
    for f in sorted(glob.glob("law-margin-rec/msyc_*.npz")):                    # until 2026-12-24 21:30 UTC "conditional" took the stored weights of law-syc-fast here, which are plain
        m = re.search(r"syc_d(\d)_\d_\d_[XZ]_(\d+)", f)
        put("Google 2022", "standard", int(m.group(1)), int(m.group(2)), f, two)
    for f in sorted(glob.glob("law-dist-*/distw*.npz")):
        d = int(re.search(r"distw(\d+)_", f).group(1))
        put("simulation 0.6 %", "standard", d, d, f, two)
    for f in sorted(glob.glob("law-gen-*/gen*_gen_*_part*.npz")):
        m = re.search(r"_gen_(\d+)_(\d+)_(\d+)_part", f)
        put("simulation 0.%s %%" % m.group(3).lstrip("0"), "standard", int(m.group(1)), int(m.group(2)), f, two)
    return out


def main(a):
    key, res = a[1], []
    pool = collections.OrderedDict()
    for (dev, circuit, d, T), v in files(key).items():
        D = [x for x in (load(f) for f, load in v) if x is not None]
        if not D:
            continue
        D = np.concatenate(D)
        even, odd = D[::2], D[1::2]
        Pe = PP.places(even, [1.0])[0]
        if Pe >= 0.47 or Pe * len(D) < 100:
            res.append({"device": dev, "circuit": circuit, "d": d, "T": T, "shots": len(D), "P": Pe, "skipped": True})
            continue
        slope, se, chi = L.fit(np.abs(even), (even < 0) + 0.5 * (even == 0), -0.5 * math.log(1 - 2 * Pe))
        P, M, price, lost, err = PP.places(odd)
        res.append({"device": dev, "circuit": circuit, "d": d, "T": T, "shots": len(D), "P": P, "M": M, "slope": slope, "slope_error": se, "misfit": chi, "price": price, "lost": lost, "price_error": err})
        pool.setdefault((dev, circuit, d), []).append(res[-1])
    json.dump({"weights": key, "margins": G, "groups": res}, open(a[2], "w", encoding="utf-8"), indent=1)
    print("weights:", key, " groups", len(res), " skipped", sum("skipped" in r for r in res))
    for k, v in pool.items():
        w = np.array([1 / r["slope_error"] ** 2 for r in v])
        s = np.array([r["slope"] for r in v])
        print("%-17s %-15s d=%2d  cycles %-28s P %.3f-%.3f  slope %.3f to %.3f  mean %.3f |" % (*k, ",".join(str(r["T"]) for r in v)[:28], min(r["P"] for r in v), max(r["P"] for r in v), s.min(), s.max(), (w * s).sum() / w.sum()),
              " ".join("g=%g %.2f-%.2f law %.2f" % (g, min(r["price"][G.index(g)] for r in v), max(r["price"][G.index(g)] for r in v), math.exp((w * s).sum() / w.sum() * g / 2)) for g in (1.0, 2.0, 3.0)))


if __name__ == "__main__":
    main(sys.argv)
