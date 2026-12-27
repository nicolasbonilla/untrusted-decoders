#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rule_any.py -- how far a decoder may be heard, measured against correlated matching, if the inner judge knows the odds from all explanations.

Behind an outer check with the margin G = 9 and an inner judge X with the margin g the worst decoder errs W2 = e^(g/2) P_X + e^(-G/2) P times (the sum of the two prices; P: matching, P_X: the judge itself).  So it breaks even
with any decoder whose error rate P_R has been counted at g_R = 2 ln[(P_R - e^(-G/2) P) / P_X].  Here P_R is correlated matching, and X is the logarithm L of the odds from all explanations (where it was not computed: the joint gap J).
  recorded  runs of a processor (files of device_odds.py);
  drawn     critical runs with their odds (files of limit_read.py);
  counted   ordinary runs at the noise of present machines, X = J (files of now_count.py).
"open" is the share of all experiments that the outer check leaves to the judge.  Points at which the judge has no lead over the yardstick are left out.

    python rule_any.py OUT.json [recorded FOLDER_OR_FILE.npz ...] [drawn FILE.npz ...] [counted FILE.npz ...]
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import limit_read as LR                                                              # noqa: E402

PARTS, G = 40, 9.0
NEAR = 4.0


def half(x):
    return 1.0 * (x < -1e-6) + 0.5 * (np.abs(x) <= 1e-6)


def solve(weigh, D, X, corr, said=None):
    """weigh(s -> event) gives the sums of the parts; corr: those of correlated matching; said: other decoders, 1 where they are wrong"""
    P, J = weigh(lambda s: half(s * D)), weigh(lambda s: np.where(np.abs(D) <= G + 1e-6, half(s * X), half(s * D)))
    keep = [np.delete(np.arange(PARTS), i) for i in range(PARTS)]
    gap = lambda k: 2 * math.log((corr[k].sum() - math.exp(-G / 2) * P[k].sum()) / J[k].sum())                                                                      # noqa: E731
    all_ = np.arange(PARTS)
    g = gap(all_)
    grid = sorted({round(g, 6)} | {round(gap(k), 6) for k in keep})
    W = {x: weigh(lambda s, x=x: 1.0 * ((s * D < -G - 1e-6) | ((np.abs(D) <= G + 1e-6) & (s * X <= x + 1e-6)))) for x in grid}
    B = weigh(lambda s: 1.0 * ((s * D < -G - 1e-6) | ((np.abs(D) <= G + 1e-6) & (s * X < -g - 1e-6))))
    at = lambda k: W[round(gap(k), 6)][k].sum() / corr[k].sum()                                                                                                    # noqa: E731
    v = np.array([at(k) for k in keep])
    b = np.array([B[k].sum() / J[k].sum() for k in keep])
    se = lambda y: float(math.sqrt((PARTS - 1) / PARTS * ((y - y.mean()) ** 2).sum()))                                                                              # noqa: E731
    near = (np.abs(D) <= G + 1e-6) & (np.abs(X) <= g + 1e-6)
    known = {n: [float(x.sum() / corr.sum()), float((B.sum() + (x * near).sum()) / corr.sum())] for n, x in (said or {}).items()}                                  # alone and behind the check, over correlated matching
    return {"decoders": known, "margin": g, "odds": math.exp(g), "matching": float(P.sum()), "judge": float(J.sum()), "correlated": float(corr.sum()), "lead": float(corr.sum() / J.sum()),
            "worst over correlated": [float(at(all_)), se(v)], "worst over matching": float(W[round(g, 6)].sum() / P.sum()), "all-knowing over judge": [float(B.sum() / J.sum()), se(b)]}


def quick(weigh, D, X, J, corr, open_):
    """the same with a judge that is asked for the odds only where |J| is at most 4, as in the decoder with three steps (reach_read.py); elsewhere the sign of J stands"""
    x = solve(weigh, D, np.where(np.abs(J) <= NEAR, X, J), corr)
    return {"sums needed": open_((np.abs(D) <= G + 1e-6) & (np.abs(J) <= NEAR)), **{k: x[k] for k in ("odds", "lead", "worst over correlated", "worst over matching", "all-knowing over judge")}}


def halves(D, X, corr):
    """recorded runs: the margin from one half of them, the count in the other half, and the other way round"""
    k, w, c = np.arange(len(D)) % 2 == 0, 0.0, 0.0
    for a, b in ((k, ~k), (~k, k)):
        on = np.abs(D[a]) <= G + 1e-6
        g = 2 * math.log((corr[a].sum() - math.exp(-G / 2) * half(D[a]).sum()) / np.where(on, half(X[a]), half(D[a])).sum())
        on = np.abs(D[b]) <= G + 1e-6
        w, c = w + float(((D[b] < -G - 1e-6) | (on & (X[b] <= g + 1e-6))).sum()), c + float(corr[b].sum())
    return w / c


def recorded(paths):
    import device_odds_read as DO
    groups, out = {}, []
    for f in paths:
        r = DO.load(f)
        groups.setdefault((r["d"], r["cycles"], r["tag"]), []).append(r)
    for (d, c, tag), R in sorted(groups.items()):
        x = DO.join(R)
        X, part = np.where(np.isnan(x["L"]), x["J"], x["L"]), np.arange(len(x["D"])) % PARTS
        name = next((k for k in ("corr_rl", "corr") if k in x["said"]), None)
        if name is None:
            continue
        weigh = lambda e: np.bincount(part, weights=1.0 * e(1), minlength=PARTS)                                                                                    # noqa: E731
        out.append({"from": "recorded", "d": d, "cycles": c, "tag": tag, "runs": len(X), "with": name, "open": float((np.abs(x["D"]) <= G + 1e-6).mean()), "margin from the other half": halves(x["D"], X, 1.0 * ~x["said"][name]), "quick": quick(weigh, x["D"], X, x["J"], np.bincount(part, weights=1.0 * ~x["said"][name], minlength=PARTS), lambda k: float(k.mean())), **solve(weigh, x["D"], X, np.bincount(part, weights=1.0 * ~x["said"][name], minlength=PARTS), {k: 1.0 * ~v for k, v in x["said"].items()})})
    return out


def drawn(paths):
    pts, out = {}, []
    for path in paths:
        z = np.load(path, allow_pickle=False)
        if "L" in z.files:
            pt = json.loads(str(z["point"]))
            pts.setdefault((pt["code"], pt["basis"], pt["p"], pt["d"], pt["T"]), []).append((pt["G"], z))
    for (code, basis, p, d, _T), files in sorted(pts.items()):
        names = [str(x) for x in files[0][1]["names"]]
        a = {k: np.concatenate([z[k] for _g, z in files]).astype(np.float64) for k in ("D", "J", "L", "V")}
        u = np.concatenate([z["code"] for _g, z in files]).astype(int)
        E = np.zeros(len(u))
        for g, z in files:
            E += np.where(a["D"] <= g + 1e-6, float(z["pairs"]) / float(z["scale"]), 0.0)
        q, top = a["V"] > 0, max(g for g, _z in files)
        if top < G - 1e-6 or "corr" not in " ".join(names):
            continue
        k = next(i for i, n in enumerate(names) if n.startswith("corr"))
        D, J, L, V, f, w = a["D"][q], a["J"][q], a["L"][q], a["V"][q], 1 / E[q], ((u[q] >> k) & 1).astype(float)
        known = np.isfinite(L)
        e, X, out_ = np.exp(-np.clip(np.where(known, L, 0), -60, 60)), np.where(known, L, J), D < -top - 1e-6
        c = np.where(out_, 1.0, 1 / (1 + e)) * f * V
        one, two = np.where(known, c, f * V), np.where(known & ~(out_ & (L < -LR.REACH)), c * e, 0.0)                                   # as in limit_read.py: both answers as the truth, each with its odds
        part = np.random.default_rng(7).integers(PARTS, size=int(q.sum()))
        weigh = lambda ev: np.bincount(part, weights=one * ev(1) + two * ev(-1), minlength=PARTS)                                                                    # noqa: E731
        out.append({"from": "drawn", "code": code, "p": p, "d": d, "runs": int(q.sum()), "with": names[k], "open": float((f * V)[np.abs(D) <= G + 1e-6].sum()), "quick": quick(weigh, D, X, J, np.bincount(part, weights=one * w + two * (1 - w), minlength=PARTS), lambda k: float((f * V)[k].sum())), **solve(weigh, D, X, np.bincount(part, weights=one * w + two * (1 - w), minlength=PARTS))})
    return out


def counted(paths):
    out = []
    for f in paths:
        z = np.load(f)
        pt, (_runs, P, far, corr, corr_far) = json.loads(str(z["point"])), z["table"].sum(axis=0)
        s = np.where(z["bit"] == 0, 1.0, -1.0)
        D, J, part, w = s * z["D"], s * z["J"], np.arange(len(z["D"])) % PARTS, 1.0 * (z["with"] != z["bit"])
        # errors of matching beyond the margin: the same for every event, spread over the parts
        weigh = lambda ev: np.bincount(part, weights=1.0 * ev(1), minlength=PARTS) + far / PARTS                                                                     # noqa: E731
        if corr > half(J).sum() + far:
            out.append({"from": "counted", "code": pt["code"], "p": pt["p"], "d": pt["d"], "runs": int(_runs), **solve(weigh, D, J, np.bincount(part, weights=w, minlength=PARTS) + corr_far / PARTS)})
    return out


def main(a):
    files, kind = {"drawn": [], "recorded": [], "counted": []}, None
    for x in a[1:]:
        if x in files:
            kind = x
        else:
            files[kind] += sorted(glob.glob(os.path.join(x, "*_dev_*.npz"))) if os.path.isdir(x) else [x]
    out = recorded(files["recorded"]) + drawn(files["drawn"]) + counted(files["counted"])
    json.dump(out, open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)
    for r in out:
        print("%-8s %-6s p %-6s d %2d %-5s: matching %9.4g judge %9.4g correlated %9.4g; g_R %.2f odds %.2f; worst over correlated %.3f(%.3f), over matching %.3f; all-knowing over judge %.2f(%.2f)" % (
            r["from"], r.get("code", ""), r.get("p", ""), r["d"], r.get("tag", ""), r["matching"], r["judge"], r["correlated"], r["margin"], r["odds"], *r["worst over correlated"], r["worst over matching"], *r["all-knowing over judge"]))


if __name__ == "__main__":
    main(sys.argv[1:])
