#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
count_control.py -- a control of plain counts on the test of the published decoders: how often matching errs in every file of share.py (counted or judged runs), against its published error rate, and whether the errors of the pieces
of a file scatter as independent runs do.  A file whose matching is off by more than 3 standard errors is not used before the reason is known.

    python count_control.py OUT.json PUBLISHED.json SHARE.json [SHARE.json ...]
"""
import json
import math
import os
import sys

import numpy as np


def many(E, n):
    """share of wrong answers after n rounds from the errors for one round"""
    return 0.5 * (1 - (1 - 2 * E) ** n)


def main(out, published, *files):
    P = json.load(open(published, encoding="utf-8"))["decoders"]["PyMatching"]
    rows = []
    for f in files:
        for i, p in enumerate(json.load(open(f, encoding="utf-8"))["points"]):
            if p["code"] != "si1000" or p["from"] not in ("count", "judge") or "runs" not in p or str(p["d"]) not in P:
                continue
            wrong = p["wrong"] if p["from"] == "count" else p.get("matching wrong")
            if wrong is None:
                continue
            q, n = P[str(p["d"])], p["T"] - 1
            E, dE = many(q["value"], n), (many(q["high"], n) - many(q["low"], n)) / 2 / 1.96
            want = E * p["runs"]
            r = {"file": os.path.basename(os.path.dirname(os.path.abspath(f))), "d": p["d"], "from": p["from"], "runs": p["runs"], "wrong": wrong, "published": want, "over": wrong / want,
                 "sigma": (wrong - want) / math.sqrt(want + (dE * p["runs"]) ** 2)}
            if p["from"] == "count":                                                 # every piece has its own seed
                m = p["runs"] // p["block"]
                c = np.bincount(np.load(f.replace(".json", "_%d.npz" % i), allow_pickle=False)["unit"] // 1000, minlength=m)
                r["pieces"], r["scatter"], r["scatter.se"] = m, float(c.var(ddof=1) / c.mean()), math.sqrt(2 / (m - 1))
            rows.append(r)
            print("%-10s d=%d %-5s %9d runs, matching wrong %6g, published %.1f: %.3f, %+.1f standard errors%s" % (r["file"], r["d"], r["from"], r["runs"], wrong, want, r["over"], r["sigma"],
                  "; scatter of %d pieces over that of chance %.2f(%.2f)" % (r["pieces"], r["scatter"], r["scatter.se"]) if "pieces" in r else ""))
    json.dump({"what": "errors of matching in every file of counted runs against the published error rate (count_control.py)", "rows": rows}, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
