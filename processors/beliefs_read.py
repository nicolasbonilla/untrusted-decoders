#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
beliefs_read.py -- the same runs checked with different tables of fault probabilities (runs law-beliefs, program beliefs.py).  Written before the runs were sent;
guesses BL1 to BL6: log, 2026-12-24.

Per group (sample, cycles; both bases together) from the histogram of D = signed difference of the two weights:  K = Pr(|D| > g), S = E[sign D; |D| > g],
M = -ln S(0) / 2, H = -ln(K S / S(0)) / 2, G = -ln(K S(0) / S) / 2;  sums over the groups;  W/P = 1 + H/M, B/P = 1 - G/M;
odds at the edge x = dH / dG (half width 0.5), odds of all open runs y = H / G.  Tables are compared at equal x.  Doubts equal to the margin count half.
Errors: ten blocks of runs, one left out at a time.

usage: python -X utf8 -B beliefs_read.py OUT.json FOLDER [FOLDER ...]
"""
import collections
import glob
import json
import math
import os
import re
import sys

import numpy as np

PER, CLIP, X0 = 64, 16, (2.0, 4.0, 9.0, 16.0)
GRID = np.arange(1, 13 * PER) / PER                                           # margins up to 13 for which nothing is clipped


def tails(H, zero):
    """(K, S) at 0 and at every margin of GRID; H: bins of 1/64 from -16 to 16, first and last bin hold all beyond; D = 0 apart"""
    n, mid = H.sum() + zero, CLIP * PER
    neg, pos = np.cumsum(H[:mid]), np.cumsum(H[::-1][:mid])                   # shares below -g (whole bins) and at or above g
    k = np.arange(1, 13 * PER)
    lo, hi = neg[mid - k - 1], pos[mid - k - 1]
    K, S = (lo + hi) / n, (hi - lo) / n
    return np.concatenate([[1.0], K]), np.concatenate([[(H[mid:].sum() - H[:mid].sum()) / n], S])


def costs(H, zero):
    """(H, G) at margins 0 and GRID, and M"""
    K, S = tails(H, zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -.5 * np.log(K * S / S[0]), -.5 * np.log(K * S[0] / S), -.5 * math.log(S[0])


def whole_costs(W):
    """the same at margins 0, 1, 2, ... for whole numbers -16..16; half of the runs at the margin counts on either side"""
    n, c = W.sum(), CLIP
    out = []
    for g in range(0, 9):
        hi = W[c + g + 1:].sum() + (.5 * W[c + g] if g else 0)
        lo = W[:c - g].sum() + (.5 * W[c - g] if g else 0)
        K, S = (hi + lo) / n if g else 1.0, (hi - lo) / n
        out.append((K, S))
    S0 = out[0][1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.array([-.5 * np.log(k * s / S0) for k, s in out]), np.array([-.5 * np.log(k * S0 / s) for k, s in out]), -.5 * math.log(S0)


def curves(groups, table):
    """sums over groups of (H, G, M); groups: list of (hist, zero, whole)"""
    f = whole_costs if table == "one" else None
    q = [f(w) if f else costs(h, z) for h, z, w in groups]
    return sum(x[0] for x in q), sum(x[1] for x in q), sum(x[2] for x in q)


def at_x(H, G, M):
    """margin, W/P, B/P, y/sqrt(x) where the odds at the edge are x0"""
    g, w = np.concatenate([[0.0], GRID]), PER // 2
    x = (H[2 * w:] - H[:-2 * w]) / (G[2 * w:] - G[:-2 * w])                   # at the margins g[w:-w]
    gm, ok = g[w:-w], np.isfinite(x) & (x > 0)
    out = []
    for x0 in X0:
        k = np.flatnonzero(ok[:-1] & ok[1:] & (x[:-1] <= x0) & (x[1:] > x0))
        if not len(k):
            out.append([np.nan] * 4)
            continue
        lx = np.log(x)
        c = np.polyfit(gm[max(0, k[0] - 24):k[0] + 25], lx[max(0, k[0] - 24):k[0] + 25], 1)     # smooth over the noise of single bins
        g0 = float((math.log(x0) - c[1]) / c[0])
        W, B = 1 + np.interp(g0, g, H) / M, 1 - np.interp(g0, g, G) / M
        out.append([g0, W, B, np.interp(g0, g, H) / np.interp(g0, g, G) / math.sqrt(x0)])
    return np.array(out)


def summary(H, G, M, table):
    if table != "one":
        return at_x(H, G, M).ravel()
    r = []
    for g in (1, 2, 3):                                                       # odds of the runs exactly at the whole margin: differences of the half-counted curves
        W, B = 1 + H[g] / M, 1 - G[g] / M
        x = (H[g + 1] - H[g - 1]) / (G[g + 1] - G[g - 1])
        r += [x, W, B, H[g] / G[g] / math.sqrt(x)]
    return np.array(r)


def main(a):
    data = collections.defaultdict(dict)
    notes = []
    for d in a[1:]:
        for f in sorted(glob.glob(os.path.join(d, "*_beliefs.json"))):
            x = json.load(open(f, encoding="utf-8"))
            notes.append([os.path.basename(f), len(x["experiments"]), x["not_done"], x["stopped"], [[e["source"], k, v["not usable"]] for e in x["experiments"] for k, v in e["models"].items() if "not usable" in v]])
        for f in sorted(glob.glob(os.path.join(d, "*_d[57]_at_*.npz"))):
            m = re.search(r"_(?:g72_(\d\d)_)?(d\d)_at_q\d+_\d+_([XZ])_(\d+)\.npz", f)
            z = np.load(f, allow_pickle=False)
            key = ("smaller" if m.group(1) else "larger", m.group(2), m.group(1) or "", int(m.group(4)))
            for k in z.files:
                if k.startswith("H_"):
                    t = k[2:]
                    q = data[key].setdefault(t, [0, 0, 0])
                    for i, y in enumerate((z[k], z["zero_" + t], z["whole_" + t])):
                        q[i] = q[i] + y.astype(np.int64)
    out = {"notes": notes, "sets": {}}
    for name in sorted({k[:2] for k in data}):
        keys = [k for k in sorted(data) if k[:2] == name]
        tables = [t for t in ("rl", "pij", "un", "si", "day", "x4", "x16", "one") if all(t in data[k] for k in keys)]
        some = [t for t in ("pij", "un", "si", "day") if any(t in data[k] for k in keys) and t not in tables]
        S = out["sets"]["%s %s" % name] = {"groups": len(keys), "tables": {}, "tables that are not usable everywhere": some}
        for t in tables:
            full = [tuple(q.sum(axis=0) for q in data[k][t]) for k in keys]
            H, G, M = curves(full, t)
            v = summary(H, G, M, t)
            J = np.array([summary(*curves([tuple(q.sum(axis=0) - q[b] for q in data[k][t]) for k in keys], t), t) for b in range(10)])
            se = np.sqrt(.9 * ((J - J.mean(axis=0)) ** 2).sum(axis=0))
            n = sum(int(h.sum() + z) for h, z, _w in full)
            wrong = sum(float(h[:CLIP * PER].sum() + .5 * z) for h, z, _w in full)
            rec = {"runs": n, "errors": wrong, "M": M}
            if t == "one":
                for i, g in enumerate((1, 2, 3)):
                    x, W, B, r = v[4 * i:4 * i + 4]
                    rec["g=%d" % g] = {"x": x, "W/P": W, "B/P": B, "sqrt(WB)/P": math.sqrt(W * B), "y/sqrt(x)": r, "se y/sqrt(x)": se[4 * i + 3]}
            else:
                for i, x0 in enumerate(X0):
                    g0, W, B, r = v[4 * i:4 * i + 4]
                    sq = np.sqrt(J[:, 4 * i + 1] * J[:, 4 * i + 2])
                    rec["x=%g" % x0] = {"g": g0, "W/P": W, "B/P": B, "sqrt(WB)/P": math.sqrt(W * B), "se": float(np.sqrt(.9 * ((sq - sq.mean()) ** 2).sum())), "y/sqrt(x)": r, "se y/sqrt(x)": se[4 * i + 3]}
            S["tables"][t] = rec
        r0 = S["tables"]["rl"]
        for t, rec in S["tables"].items():
            rec["errors over rl"] = rec["errors"] / r0["errors"]
            if t != "one":
                for x0 in ("x=4", "x=9"):
                    rec[x0]["over rl"] = [rec[x0][q] / r0[x0][q] for q in ("sqrt(WB)/P", "W/P", "B/P")]
    # scores
    A, B7 = out["sets"].get("smaller d5"), out["sets"].get("larger d7")
    sc = out["scores"] = {}
    for tag, S, lim in (("BL1", A, .05), ("BL6a", B7, .07)):
        if S:
            y = {t: [r[x]["over rl"][0] for x in ("x=4", "x=9")] for t, r in S["tables"].items() if t not in ("rl", "one")}
            sc[tag] = [all(abs(q - 1) <= lim for v in y.values() for q in v), y, "AGAINST" if any(abs(q - 1) > .12 for v in y.values() for q in v) else ""]
            z = {t: [r[x]["over rl"][i] for x in ("x=4", "x=9") for i in (1, 2)] for t, r in S["tables"].items() if t not in ("rl", "one")}
            sc["BL4" if tag == "BL1" else "BL6b"] = [all(abs(q - 1) <= (.12 if tag == "BL1" else .15) for v in z.values() for q in v), z]
    if A:
        e = {t: r["errors over rl"] for t, r in A["tables"].items()}
        box = {"day": (1.02, 1.25), "pij": (1.05, 1.35), "un": (1.05, 1.40), "x4": (1.08, 1.45), "x16": (1.5, 3.0), "one": (1.15, 1.9)}
        sc["BL2"] = [all(lo <= e[t] <= hi for t, (lo, hi) in box.items() if t in e), e]
        y = {t: [r[x]["y/sqrt(x)"] for x in ("x=4", "x=9")] for t, r in A["tables"].items() if t != "one"}
        sc["BL3"] = [all(.90 <= q <= 1.05 for v in y.values() for q in v), y]
        y = [A["tables"]["one"]["g=%d" % g]["sqrt(WB)/P"] for g in (1, 2)]
        sc["BL5"] = [all(.85 <= q <= 1.03 for q in y), y]
    if A and B7:
        t = [k for k in ("rl", "x4", "x16") if k in A["tables"] and k in B7["tables"]]
        y = [float(np.mean([S["tables"][k]["x=9"]["sqrt(WB)/P"] for k in t])) for S in (A, B7)]
        sc["BL6c"] = [y[1] > y[0], y]
    json.dump(out, open(a[0], "w", encoding="utf-8"), indent=1)
    for n in notes:
        print(n)
    for k, S in out["sets"].items():
        print(k, S["groups"], "groups; not usable everywhere:", S["tables that are not usable everywhere"])
        for t, r in S["tables"].items():
            print("  %-4s errors %d of %d (%.3f of rl); " % (t, r["errors"], r["runs"], r["errors over rl"]) + "; ".join(
                "%s: %s" % (x, " ".join("%s %.4g" % (a_, b_) for a_, b_ in q.items() if not isinstance(b_, list))) for x, q in r.items() if isinstance(q, dict)))
    for k, q in sc.items():
        print(k, "YES" if q[0] else "NO", json.dumps(q[1:]))


if __name__ == "__main__":
    main(sys.argv[1:])
