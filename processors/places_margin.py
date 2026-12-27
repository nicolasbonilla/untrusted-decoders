#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
places_margin.py -- the check of the short paper applied place by place: the correction of the decoder is taken at every place where it costs at most g more than the
lightest explanation (weights of the shot); no other condition.  Next to it the same check applied to the one bit of the whole run (open if the two lightest explanations
of the run differ by at most g) and the worst decoder behind it.  Reads the pieces that places.py stored (runs/output/law-places-5, -7); nothing is sampled here.
Writes places_margin.json.

    python -B places_margin.py
"""
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "runs", "output")
MARGINS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
WHO = ("released", "late", "other")
TOL = 1e-4                                                                                     # the gaps are stored in single precision


def rule(a0, shot, take):
    return a0 ^ (np.bincount(shot[take], minlength=len(a0)) & 1).astype(np.uint8)


def main():
    cells, pair = {}, {}
    for f in sorted(glob.glob(os.path.join(RES, "law-places-[57]", "pl[57]_d*_at_*.npz"))):
        z = np.load(f, allow_pickle=False)
        name = os.path.basename(f)[:-4]
        d, T = int(name.split("_")[1][1:]), int(name.split("_")[-1])
        k = "d%d_c%d" % (d, T)
        c = cells.setdefault(k, {"d": d, "cycles": T, "shots": 0, "reference": 0})

        def put(key, v):
            c[key] = c.get(key, 0) + int(v)
        ob, a0, gap = z["obs"], z["matching"], z["gap"]
        assert set(np.unique(ob)) <= {0, 1} and len(ob) == len(a0) == len(gap) and gap.min() >= 0
        put("shots", len(ob))
        put("reference", (a0 != ob).sum())
        for g in MARGINS:
            put("worst|%g" % g, ((gap <= g + TOL) | (a0 != ob)).sum())
            put("best|%g" % g, ((gap > g + TOL) & (a0 != ob)).sum())
        for w in WHO:
            v, s, y = z["ans_" + w], z["pc_%s_shot" % w], z["pc_%s_gap" % w]
            assert (rule(a0, s, y < np.inf) == v).all(), "the pieces do not add up to the answer of the decoder: stop"
            least = np.full(len(ob), np.inf)
            np.minimum.at(least, s, y)
            assert (least >= gap - 2e-3 * (1 + gap)).all(), "a place that costs less than the second explanation of the run: stop"
            put(w, (v != ob).sum())
            put(w + "|places", len(s))
            for g in MARGINS:
                one, place = np.where(gap <= g + TOL, v, a0), rule(a0, s, y <= g + TOL)
                put("%s|one bit|%g" % (w, g), (one != ob).sum())
                put("%s|place|%g" % (w, g), (place != ob).sum())
                put("%s|only place wrong|%g" % (w, g), ((place != ob) & (a0 == ob)).sum())
                put("%s|only reference wrong|%g" % (w, g), ((place == ob) & (a0 != ob)).sum())
    out = {"margins": MARGINS, "cells": cells, "pooled": {}}
    print("errors over those of the reference, margin 3: one bit / place by place / the older rule is in places_read.json")
    for k in sorted(cells, key=lambda k: (cells[k]["d"], cells[k]["cycles"])):
        c = cells[k]
        r = c["reference"]
        print("%-8s %7d shots, reference %6d, worst %.3f | " % (k, c["shots"], r, c["worst|3"] / r) + " | ".join(
            "%s alone %.2f: %.3f / %.3f" % (w, c[w] / r, c[w + "|one bit|3"] / r, c[w + "|place|3"] / r) for w in WHO))
    for d in (5, 7):
        for w in WHO:
            C = [c for c in cells.values() if c["d"] == d]
            for g in MARGINS:
                r = sum(c["reference"] for c in C)
                a, b = sum(c["%s|only place wrong|%g" % (w, g)] for c in C), sum(c["%s|only reference wrong|%g" % (w, g)] for c in C)
                x = {"reference": r, "place": sum(c["%s|place|%g" % (w, g)] for c in C), "one bit": sum(c["%s|one bit|%g" % (w, g)] for c in C), "alone": sum(c[w] for c in C),
                     "shots": sum(c["shots"] for c in C)}
                x["ratio"], x["half"] = x["place"] / r, 1.96 * math.sqrt(a + b) / r
                out["pooled"]["d%d|%s|%g" % (d, w, g)] = x
                if g in (1.0, 3.0, 6.0):
                    print("d = %d, %-8s margin %g: place by place %.4f +- %.4f of the reference, one bit %.3f, alone %.2f" % (d, w, g, x["ratio"], x["half"], x["one bit"] / r, x["alone"] / r))
    json.dump(out, open(os.path.join(HERE, "places_margin.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
