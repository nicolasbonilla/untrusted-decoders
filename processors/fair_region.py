#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fair_region.py -- which part of the circuit has to take part in the sums over explanations (noise SI1000 at 0.15 %).  The sums of share.py take the faults near any line across the code that costs at most `more` = 6
units more than the lightest one.  Here the same failures of matching get L from the same cut sweep with this part and with a larger one: the whole circuit at distances 5 and 7, `more` = 16 at distance 9.

    python fair_region.py OUT.json D ROUNDS WIDTH SECONDS [MORE]          (OUT.json keeps the other distances)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "runs"))
import share as SH                                                                   # noqa: E402


def main(out, d, rounds, width, seconds, large=None):
    d, n, end = int(d), int(rounds), time.time() + float(seconds)
    A = SH.Tools({"code": "si1000", "d": d, "T": n + 1, "basis": "Z", "p": 0.0015, "from": "count"})
    bits, obs = A.M.circuit.compile_detector_sampler(seed=17).sample(200000, separate_observables=True)
    a = np.asarray(A.both.plain.decode_batch(bits), dtype=np.uint8)[:, 0]
    k, R, part = np.flatnonzero(a != obs[:, 0]), [], []
    sets = [dict(near=(2.1, 2.1), more=6.0), dict(near=(2.1, 2.1), more=float(large)) if large else dict(near=None, more=10.0)]
    for i in k:
        if time.time() > end:
            break
        one, r, m = np.ascontiguousarray(bits[i:i + 1].astype(np.uint8)), [], []
        for s in sets:
            r.append(float(A.odds.limit(one, widths=(float(width),), most=1 << 17, **s)[0][0]) * (1 if a[i] == 0 else -1))
            m.append(len(A.odds.may_))
        R.append(r); part.append(m)
    R = np.array(R)
    ok = np.isfinite(R).all(axis=1)
    x, f = R[ok, 0] - R[ok, 1], np.minimum(1, np.exp(np.minimum(0, R[ok])))
    y = f[:, 0] - f[:, 1]
    done = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else {}
    done[str(d)] = {"rounds": n, "width": float(width), "large": float(large) if large else "whole circuit", "runs": len(R), "both sums": int(ok.sum()), "faults": np.mean(part, axis=0).round(1).tolist(), "of": int(A.odds.N),
                    "share": f.mean(axis=0).tolist(), "change": [float(y.mean()), float(y.std(ddof=1) / math.sqrt(len(y)))], "L": [float(x.mean()), float(np.sqrt((x ** 2).mean())), float(np.abs(x).max())], "rows": np.round(R, 4).tolist()}
    json.dump(done, open(out, "w", encoding="utf-8"), indent=0)
    print(d, {q: v for q, v in done[str(d)].items() if q != "rows"})


if __name__ == "__main__":
    main(*sys.argv[1:])
