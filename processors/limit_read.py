#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
limit_read.py -- how far decoders are from the best possible one, on runs drawn from the list of the proof (drawn_decoders.py with "inner" and "odds", files <tag>_two_<k>.npz).

L is the logarithm of the exact odds of the two answers given all events (full_odds.py), with the sign of the truth.  No decoder has fewer errors than the sign of L.  A run whose events have the odds L
is the truth with probability 1/(1 + exp(-L)); so a run tells not only what happened but also what would have been counted had the other answer been the truth.  Let x be 1 if a decoder is wrong in the
run; with the other answer as the truth it is wrong if x = 0.  Then

    error of the decoder  =  sum over runs  f V c (x + exp(-L) (1 - x)),      c = 1/(1 + exp(-L)) ,

f: the probability that a drawn run stands for (several margins put together), V: 1/(share of the runs that got their odds).  For D < -(largest margin) the other truth is never drawn, and c = 1.  The
same for the checks, where a run counts if its (signed) doubt is small enough.  Runs beyond the last |J| have no odds and are counted as they are.  Standard errors: jackknife over 40 random parts.
With the other truth, a run with D < -(largest margin) stands for one beyond the largest margin.  Its weight exp(-L) is kept only for L >= -REACH (all that the checks up to REACH and the best decoder need);
so errors of a decoder in runs that are both beyond the largest margin and clearer than REACH are not in the sums.  "beyond D q" gives the share of the errors at D > q: how fast they die out.

    python limit_read.py OUT.json FILE_two_0.npz ...
"""
import json
import math
import sys

import numpy as np

GATES, PARTS, REACH = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0), 40, 4.0


def half(x):
    return (x < -1e-6) + .5 * (np.abs(x) <= 1e-6)


def sums(a, top, part):
    """every sum that the numbers are made of, separately for the PARTS parts of the runs"""
    D, J, T, L, f, V, w = a["D"], a["J"], a["T"], a["L"], a["f"], a["V"], a["w"]
    known = np.isfinite(L)
    e = np.exp(-np.clip(np.where(known, L, 0), -60, 60))
    out_ = D < -top - 1e-6
    c = np.where(out_, 1.0, 1 / (1 + e)) * f * V
    one, two = np.where(known, c, f * V), np.where(known & ~(out_ & (L < -REACH)), c * e, 0.0)                 # weight of what was counted, and of what would have been counted with the other answer as the truth

    def rate(x, y):
        """x: counted in the run; y: counted if the other answer is the truth"""
        return np.bincount(part, weights=one * x + two * y, minlength=PARTS)
    pair = lambda fun: rate(fun(1), fun(-1))
    X = np.where(known, L, J)                                                         # beyond the last |J| its sign is taken for that of L
    out = {"best": pair(lambda s: half(s * X)), "counted": np.bincount(part, weights=f * V * half(X), minlength=PARTS), "best inside": pair(lambda s: half(s * X) * (s * D <= top + 1e-6)), "P": pair(lambda s: half(s * D)), "J": pair(lambda s: half(s * J)), "T": pair(lambda s: half(s * T))}
    for k, x in w.items():
        out[k] = rate(x, 1 - x)
    for q in (2.0, 4.0, 6.0, 7.0, 8.0):                                                    # where the errors of the best decoder are
        out["best beyond J %g" % q] = pair(lambda s: half(s * X) * (np.abs(J) > q))
        out["J beyond J %g" % q] = pair(lambda s: half(s * J) * (np.abs(J) > q))              # minus the line above: what is lost if the sign of J is taken there
        if q < top:
            out["best beyond D %g" % q] = pair(lambda s: half(s * X) * (s * D > q))
            out["J beyond D %g" % q] = pair(lambda s: half(s * J) * (s * D > q))
            for k, x in w.items():
                out["%s beyond D %g" % (k, q)] = rate(x * (D > q), (1 - x) * (-D > q))
    for name, y in (("L", X), ("J", J), ("D", D)):
        out["%s own" % name] = pair(lambda s: half(s * y))
        for g in GATES:
            out["%s worst %g" % (name, g)], out["%s least %g" % (name, g)] = pair(lambda s: 1.0 * (s * y <= g + 1e-6)), pair(lambda s: 1.0 * (s * y < -g - 1e-6))
            on = np.abs(y) <= g + 1e-6
            shut = lambda s: 1.0 * (s * y < -g - 1e-6)
            for k, x in w.items():
                out["%s %s %g" % (name, k, g)] = rate(shut(1) + on * x, shut(-1) + on * (1 - x))
            out["%s sign of L %g" % (name, g)] = pair(lambda s: shut(s) + on * half(s * X))                                # the best decoder behind this check
    # two checks, one inside the other: |D| <= G and |J| <= g are open.  "two sign of L": the best possible decoder behind both; "two least": one that always knows the truth
    for G in (6.0, 9.0):
        if G > top + 1e-6:
            continue
        for g in (2.0, 3.0, 4.0):
            on, near = np.abs(D) <= G + 1e-6, np.abs(J) <= g + 1e-6
            shut = lambda s: 1.0 * (s * D < -G - 1e-6) + on * (s * J < -g - 1e-6)
            k = "two G%g g%g " % (G, g)
            out[k + "least"], out[k + "sign of L"] = pair(shut), pair(lambda s: shut(s) + on * near * half(s * X))
            out[k + "sign of J"], out[k + "worst"] = pair(lambda s: shut(s) + on * near * half(s * J)), pair(lambda s: 1.0 * (s * D < -G - 1e-6) + on * (s * J <= g + 1e-6))
            for n, x in w.items():
                out[k + n] = rate(shut(1) + on * near * x, shut(-1) + on * near * (1 - x))
    # L against J: the mean of |L| where |J| is given
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6)):
        q = known & (np.abs(J) > lo) & (np.abs(J) <= hi)
        z, s = np.where(q, one + two, 0.0), np.where(q, np.sign(J) * np.where(known, L, 0.0), 0.0)
        for name, x in (("n", 1.0), ("m", s), ("v", s ** 2), ("o", 1.0 * (s < 0))):
            out["%s at J %g-%g" % (name, lo, hi)] = np.bincount(part, weights=z * x, minlength=PARTS)
    return out


def numbers(z):
    """the numbers from the sums"""
    best, out = z["best"], {"best": z["best"]}
    for k, x in z.items():
        if k == "best" or k.endswith(" own") or k[1:].startswith(" at J"):
            continue
        out[k] = x / best
    for name in "LJD":
        own = z[name + " own"]
        for g in GATES:
            W, B = z["%s worst %g" % (name, g)], z["%s least %g" % (name, g)]
            out["%s W %g" % (name, g)], out["%s B %g" % (name, g)], out["%s root %g" % (name, g)] = W / own, B / own, math.sqrt(max(0.0, W * B)) / own
    out["counted over inside"] = z["counted"] / z["best inside"]                      # errors of the best decoder: as they happened, over what the odds say (runs with D up to the largest margin)
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6)):
        k = "%g-%g" % (lo, hi)
        n = z["n at J " + k]
        if n > 0:
            m = z["m at J " + k] / n
            out["L at J " + k], out["spread at J " + k], out["other sign at J " + k] = m, math.sqrt(max(0.0, z["v at J " + k] / n - m * m)), z["o at J " + k] / n
    return out


def read(paths):
    pts = {}
    for path in paths:
        z = np.load(path, allow_pickle=False)
        if "L" not in z.files:
            continue
        pt = json.loads(str(z["point"]))
        pts.setdefault((pt["code"], pt["basis"], pt["p"], pt["d"], pt["T"]), []).append((pt["G"], z))
    res = []
    for (code, basis, p, d, T), files in sorted(pts.items()):
        names = [str(x) for x in files[0][1]["names"]]
        a = {k: np.concatenate([z[k] for _g, z in files]).astype(np.float64) for k in ("D", "J", "T", "L", "E", "V")}
        u = np.concatenate([z["code"] for _g, z in files]).astype(int)
        E = np.zeros(len(u))
        for G, z in files:
            E += np.where(a["D"] <= G + 1e-6, float(z["pairs"]) / float(z["scale"]), 0.0)
        a["f"], top = 1 / E, max(G for G, _z in files)
        full = {"P": (a["f"] * half(a["D"])).sum()}                                   # all runs, without the odds
        for k, n in enumerate(names):
            full[n + "/P"] = (a["f"] * ((u >> k) & 1)).sum() / full["P"]
        full["J/P"] = (a["f"] * half(a["J"])).sum() / full["P"]
        n = len(u)
        a["w"] = {x: ((u >> k) & 1).astype(float) for k, x in enumerate(names)}
        pick = lambda q: {k: ({x: y[q] for x, y in v.items()} if k == "w" else v[q]) for k, v in a.items()}
        a = pick(a["V"] > 0)
        m = len(a["D"])
        z = sums(a, top, np.random.default_rng(7).integers(PARTS, size=m))
        all_ = numbers({k: v.sum() for k, v in z.items()})
        jack = [numbers({k: v.sum() - v[b] for k, v in z.items()}) for b in range(PARTS)]
        se = {k: math.sqrt((PARTS - 1) / PARTS * sum((v.get(k, all_[k]) * (PARTS / (PARTS - 1) if k == "best" else 1) - all_[k]) ** 2 for v in jack)) for k in all_}
        # is the law of the truth the one that L says?  (only where both truths are drawn)
        q = np.isfinite(a["L"]) & (np.abs(a["D"]) <= min(G for G, _z in files) + 1e-6)
        x = np.abs(a["L"][q])
        wrong, right = a["L"][q] < 0, 1 / (1 + np.exp(np.minimum(x, 60)))
        law = [[lo, hi, int(s.sum()), int(wrong[s].sum()), float(right[s].sum()), float(math.sqrt((right[s] * (1 - right[s])).sum()))] for lo, hi in ((0, .5), (.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4), (4, 6), (6, 9))
               for s in [(x >= lo) & (x < hi)] if s.any()]
        err = np.abs(a["E"][np.isfinite(a["L"])])
        res.append({"code": code, "basis": basis, "p": p, "d": d, "T": T, "margins": sorted(G for G, _z in files), "runs": n, "with the odds": int(np.isfinite(a["L"]).sum()), "plain": full, "value": all_, "se": se,
                    "law of the truth": law, "last difference": {"median": float(np.nanmedian(err)), "99 %": float(np.nanquantile(err, .99)), "above 0.05": float(np.nanmean(err > .05)), "none": int(np.isnan(err).sum())}})
    return res


def main():
    res = read(sys.argv[2:])
    json.dump(res, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
    for r in res:
        v, s = r["value"], r["se"]
        t = lambda k, n=3: "%.*f(%.0f)" % (n, v[k], s[k] * 10 ** n)
        names = [k[:-2] for k in r["plain"] if k.endswith("/P") and k != "J/P"]
        print("%s %s d=%d T=%d p=%g: %d runs (%d with L, margins %s); best possible %.4g(%.1f%%); times this: matching %s, sign of J %s, %s; counted over expected %s, beyond the margins %.1f%%" % (
            r["code"], r["basis"], r["d"], r["T"], r["p"], r["runs"], r["with the odds"], r["margins"], v["best"], 100 * s["best"] / v["best"], t("P", 2), t("J"), ", ".join("%s %s" % (k, t(k)) for k in names), t("counted over inside"), 100 * (1 - v["best inside"])))
        print("    check with L: " + "; ".join("g=%g W/P %s B/P %s root %s" % (g, t("L W %g" % g), t("L B %g" % g), t("L root %g" % g)) for g in (1, 2, 3, 4)))
        print("    worst decoder behind the check with L, over the best possible: " + ", ".join("%g: %s" % (g, t("L worst %g" % g, 2)) for g in GATES) + "; with J: " + ", ".join("%g: %s" % (g, t("J worst %g" % g, 2)) for g in GATES))
        print("    best errors beyond |J| = " + ", ".join("%g: %s" % (q, t("best beyond J %g" % q)) for q in (2, 4, 6, 8)) + "; |L| at |J| in " + ", ".join("%s: %s, other sign %s" % (k, t("L at J " + k, 2), t("other sign at J " + k)) for k in (
            "0-1", "1-2", "2-3", "3-4", "4-6") if "L at J " + k in v))
        print("    truth: " + "; ".join("%g-%g %d of %d, expected %.1f (%.1f)" % (a, b, w, n, e, (w - e) / max(x, 1e-9)) for a, b, n, w, e, x in r["law of the truth"]))


if __name__ == "__main__":
    main()
