#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rule_margin.py -- how far may a decoder be heard behind two checks?  If the two prices add up, W2 = e^(g/2) P_J + e^(-G/2) P, the worst decoder behind the margins G and g errs no more often than matching up to the inner margin

      g0 = 2 ln r ,   r = (1 - e^(-G/2)) P / P_J ,

that is, up to odds of r^2, the square of the lead of the inner judge (the sign of the joint gap J) over matching.  P and P_J can be counted without a decoder.  Here the errors of the worst decoder at the odds r, r^2 and r^3 are
compared with those of matching; the law says r^(-1/2), 1 and r^(1/2), plus e^(-G/2).
  drawn     critical runs, the files of two_read.py, G = 6, 9 and 12;
  recorded  runs of a processor (files of device_odds.py);
  counted   ordinary simulated runs at the noise of present machines (files of now_count.py).

    python rule_margin.py OUT.json [drawn FILE.npz ...] [recorded FOLDER_OR_FILE.npz ...] [counted FILE.npz ...]
"""
import glob
import json
import math
import os
import sys

import numpy as np

PARTS, POWERS = 40, (1, 2, 3)


def wrong(x):
    """x: a gap for the right answer; a tie counts half"""
    return 1.0 * (x < -1e-6) + 0.5 * (np.abs(x) <= 1e-6)


def lead(G, share):
    """share: errors of the sign of J over those of matching"""
    return (1 - math.exp(-G / 2)) / share


def pieces(D, J, f, part, P, PJ, G, said, far):
    """sums over the parts for one outer margin; far: errors of matching beyond the margins that are not among the runs handed over"""
    add = lambda x: np.bincount(part, weights=f * x, minlength=PARTS)                    # noqa: E731
    shut, on = add(1.0 * (D < -G - 1e-6)) + far, np.abs(D) <= G + 1e-6
    o = np.argsort(J[on], kind="stable")
    Js, Fs, Ps = J[on][o], f[on][o], part[on][o]

    def at(keep):
        p, q = P[keep].sum(), PJ[keep].sum()
        r = lead(G, q / p)
        w = []
        for s in POWERS:
            n = np.searchsorted(Js, s * math.log(r) + 1e-6, side="right")
            w.append((shut[keep].sum() + np.bincount(Ps[:n], weights=Fs[:n], minlength=PARTS)[keep].sum()) / p)
        return [r] + w

    a = at(np.arange(PARTS))
    jack = np.array([at(np.delete(np.arange(PARTS), i)) for i in range(PARTS)])
    se = np.sqrt((PARTS - 1) / PARTS * ((jack - np.array(a)) ** 2).sum(axis=0))
    g0 = 2 * math.log(a[0])
    out = {"G": G, "lead": a[0], "lead se": float(se[0]), "g0": g0, "worst": {str(s): a[1 + i] for i, s in enumerate(POWERS)}, "worst se": {str(s): float(se[1 + i]) for i, s in enumerate(POWERS)}, "decoders": {}}
    low, near, p = on & (J < -g0 - 1e-6), on & (np.abs(J) <= g0 + 1e-6), P.sum()
    base = shut.sum() + float((f * low).sum())
    out["all-knowing"], out["open"] = base / p, float((f * near).sum()) / p
    for k, x in said.items():
        out["decoders"][k] = (base + float((f * near * x).sum())) / p
    return out


def drawn(paths):
    pts, out = {}, []
    for path in paths:
        pt = json.loads(str(np.load(path, allow_pickle=False)["point"]))
        pts.setdefault((pt["code"], pt["basis"], pt["p"], pt["d"]), []).append((pt["G"], path))
    for (code, basis, p, d), files in sorted(pts.items()):
        files = [(G, np.load(path, allow_pickle=False)) for G, path in files]
        D, J = (np.concatenate([z[k] for _g, z in files]).astype(np.float64) for k in ("D", "J"))
        E = np.zeros(len(D))
        for G, z in files:
            E += np.where(D <= G + 1e-6, float(z["pairs"]) / float(z["scale"]), 0.0)
        f, top, part = 1 / E, max(G for G, _z in files), np.random.default_rng(7).integers(PARTS, size=len(D))
        P, PJ = (np.bincount(part, weights=f * wrong(x), minlength=PARTS) for x in (D, J))
        lists = [[str(x) for x in z["names"]] for _G, z in files]
        both = [a for a in lists[0] if all(a in q for q in lists)]
        said = {a: np.concatenate([(z["code"].astype(int) >> q.index(a)) & 1 for (_g, z), q in zip(files, lists)]).astype(float) for a in both}
        for G in (6.0, 9.0, 12.0):
            if G <= top + 1e-6:
                out.append({"from": "drawn", "code": code, "p": p, "d": d, "runs": len(D), **pieces(D, J, f, part, P, PJ, G, said, 0.0)})
    return out


def counted_runs(D, J, said, G, far=0.0, P=None):
    """runs as they occur; D, J: gaps for the right answer of all runs, or of those with |D| <= G (then far: errors of matching beyond, P: all of them)"""
    n, part = len(D), np.arange(len(D)) % PARTS
    hD, inside = wrong(D), np.abs(D) <= G + 1e-6
    p = np.bincount(part, weights=hD, minlength=PARTS) + (0.0 if P is None else far / PARTS)
    # the inner judge has the word only where the outer check leaves it: elsewhere its errors are those of matching
    q = np.bincount(part, weights=np.where(inside, wrong(J), hD), minlength=PARTS) + (0.0 if P is None else far / PARTS)
    return pieces(D, J, np.ones(n), part, p, q, G, said, np.full(PARTS, far / PARTS))


def halves(D, J, G):
    """the margin from one half of the runs, the count in the other half, and the other way round: errors of the worst decoder over those of matching, at odds of r^2"""
    k, w, P = np.arange(len(D)) % 2 == 0, 0.0, 0.0
    for a, b in ((k, ~k), (~k, k)):
        g0, q = counted_runs(D[a], J[a], {}, G)["g0"], np.abs(D[b]) <= G + 1e-6
        w += float((wrong(D[b]) * ~q).sum()) + float(((J[b] <= g0 + 1e-6) & q).sum())
        P += float(wrong(D[b]).sum())
    return w / P


def main(a):
    files, kind = {"drawn": [], "recorded": [], "counted": []}, None
    for x in a[1:]:
        if x in files:
            kind = x
        else:
            files[kind] += sorted(glob.glob(x)) if "*" in x else sorted(glob.glob(os.path.join(x, "*_dev_*.npz"))) if os.path.isdir(x) else [x]
    out = drawn(files["drawn"])
    if files["recorded"]:
        import device_odds_read as DO
        groups = {}
        for f in files["recorded"]:
            r = DO.load(f)
            groups.setdefault((r["d"], r["cycles"], r["tag"]), []).append(r)
        for (d, c, tag), R in sorted(groups.items()):
            x = DO.join(R)
            for G in (6.0, 9.0):
                said = {k: 1.0 - v.astype(float) for k, v in x["said"].items()}
                q, P = counted_runs(x["D"], x["J"], said, G), float(wrong(x["D"]).sum())
                out.append({"from": "recorded", "d": d, "cycles": c, "tag": tag, "runs": len(x["D"]), "matching": P, "joint": float(wrong(x["J"]).sum()), **q,
                            "worst, margin from the other half": halves(x["D"], x["J"], G), "alone": {k: float(v.sum()) / P for k, v in said.items()}})
    for f in files["counted"]:
        z = np.load(f)
        pt, t, s = json.loads(str(z["point"])), z["table"].sum(axis=0).astype(float), np.where(z["bit"] == 0, 1.0, -1.0)
        out.append({"from": "counted", "code": pt["code"], "p": pt["p"], "d": pt["d"], "runs": t[0], "matching": t[1], **counted_runs(s * z["D"].astype(float), s * z["J"].astype(float), {}, 9.0, far=t[2], P=t[1])})
    for r in out:
        print("%-9s %s G %g: lead %.2f(%.0f), g0 %.2f; worst over matching at odds r, r^2, r^3: %s" % (
            r["from"], ("%s %.2f %% d %2d" % (r["code"], 100 * r["p"], r["d"])) if "code" in r else "d %d, %d cycles %s" % (r["d"], r["cycles"], r["tag"]), r["G"], r["lead"], 100 * r["lead se"], r["g0"],
            ", ".join("%.3f(%.0f)" % (r["worst"][str(s)], 1000 * r["worst se"][str(s)]) for s in POWERS)))
    for k in files:
        for G in (6.0, 9.0, 12.0):
            q = [r["worst"]["2"] for r in out if r["from"] == k and r["G"] == G]
            if q:
                print("%s, G %g: %d points, %.3f to %.3f" % (k, G, len(q), min(q), max(q)))
    json.dump(out, open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
