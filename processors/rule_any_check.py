"""A second program for the drawn part of rule_any.json: plain loops, only the answer that was true in each drawn run, and no odds as weights.

    python rule_any_check.py OUT.json rule_any.json FILE.npz ...        (the files of limit_read.py; about four minutes)
"""
import json
import math
import sys

import numpy as np

G, TINY = 9.0, 1e-6


def err(x):
    return 1.0 if x < 0 else 0.5 if x == 0 else 0.0


def main(out, other, *paths):
    known = {(r["code"], r["p"], r["d"]): r for r in json.load(open(other, encoding="utf-8")) if r["from"] == "drawn"}
    points, rows = {}, []
    for f in paths:
        z = np.load(f, allow_pickle=False)
        if "L" in z.files:
            pt = json.loads(str(z["point"]))
            points.setdefault((pt["code"], pt["p"], pt["d"]), []).append((pt["G"], z))
    for key in sorted(k for k in points if k in known):
        files, runs = points[key], []
        often = [(g, float(z["pairs"]) / float(z["scale"])) for g, z in files]                 # how often a run with this gap is drawn, on average
        for _g, z in files:
            k = [i for i, n in enumerate(z["names"]) if str(n).startswith("corr")][0]
            D, J, L, V = (z[a].astype(float) for a in ("D", "J", "L", "V"))
            wrong = (z["code"].astype(int) >> k) & 1
            for i in range(len(V)):
                if V[i] > 0:
                    runs.append((D[i], L[i] if math.isfinite(L[i]) else J[i], V[i] / sum(q for g, q in often if D[i] <= g + TINY), wrong[i]))
        P = sum(w * err(D) for D, X, w, c in runs)
        PX = sum(w * (err(X) if abs(D) <= G + TINY else err(D)) for D, X, w, c in runs)
        PR = sum(w * c for D, X, w, c in runs)
        own, his = 2 * math.log((PR - math.exp(-G / 2) * P) / PX), known[key]["margin"]
        W = [sum(w for D, X, w, c in runs if D < -G - TINY or (abs(D) <= G + TINY and X <= m + TINY)) / PR for m in (own, his)]
        rows.append({"code": key[0], "p": key[1], "d": key[2], "margin": own, "worst over correlated": W[0], "at the margin of rule_any.json": W[1], "over rule_any.json": W[1] / known[key]["worst over correlated"][0]})
        print("%-7s %.4f d %2d: margin %.3f (%.3f), worst over correlated %.3f, at the other margin %.3f (%.3f)" % (*key, own, his, *W, known[key]["worst over correlated"][0]), flush=True)
    json.dump(rows, open(out, "w", encoding="utf-8", newline="\n"), indent=1)
    x = [r["over rule_any.json"] for r in rows]
    print("%d points, one program over the other at the same margin: %.4f on average, %.4f to %.4f" % (len(x), sum(x) / len(x), min(x), max(x)))


if __name__ == "__main__":
    main(*sys.argv[1:])
