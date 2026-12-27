#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
two_read.py -- two checks, one inside the other, on runs drawn from the list of the proof (drawn_decoders.py with "inner": true, files <tag>_two_<k>.npz).

Outer check: the difference D of the weights on the graph of the bit, margin G (wide).  Inner check, only for runs that the outer one leaves open: the difference J of the weights of both kinds of
events together, margin g.  A decoder is believed only where |D| <= G and |J| <= g.

    the worst decoder behind both    Pr(D < -G) + Pr(|D| <= G, J <= g)
    the best possible one            Pr(D < -G) + Pr(|D| <= G, J < -g)
    the sign of J                    Pr(D < -G) + Pr(|D| <= G, J < 0) + half of the ties

Draws with several margins M are put together: a run with doubt D counts 1 / sum over M >= D of pairs_M / scale_M.  Standard errors: jackknife over 40 random parts.

    python two_read.py OUT.json FILE_two_0.npz ...
"""
import json
import math
import sys

import numpy as np

INNER, OUTER, PARTS = (1.0, 2.0, 3.0, 4.0), (6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 99.0), 40


def half(x):
    return (x < -1e-6) + .5 * (np.abs(x) <= 1e-6)


def sums(D, J, T, w, f, top, part):
    """every sum that the numbers are made of, separately for the PARTS random parts of the runs; w: {decoder: wrong}; f: the probability that every run stands for; top: the largest margin drawn"""
    add = lambda x: np.bincount(part, weights=f * x, minlength=PARTS)                    # noqa: E731
    hJ, out = half(J), {"D": add(half(D)), "J": add(half(J)), "T": add(half(T))}
    w = {a: x.astype(np.float64) for a, x in w.items()}
    for a, x in w.items():
        out["is " + a] = add(x)
    for q in (0.0, 3.0, 6.0, 9.0, 12.0, 15.0):                                         # where the errors of the free decoders are
        if q < top:
            far = D > q
            out["J > %g" % q] = add(hJ * far)
            for a, x in w.items():
                out["%s > %g" % (a, q)] = add(x * far)
    for g in INNER:
        low, shut, near = J <= g + 1e-6, J < -g - 1e-6, np.abs(J) <= g + 1e-6
        out["W %g" % g], out["B %g" % g] = add(low), add(shut)
        out["a %g" % g], out["b %g" % g] = add((J > g - .5) & (J <= g + .5)), add((J >= -g - .5) & (J < -g + .5))
        for q in (3.0, 6.0, 9.0, 12.0, 15.0):
            if q < top:
                out["W %g > %g" % (g, q)] = add(low & (D > q))
        for G in OUTER:
            if G > top and G < 99:
                continue
            G = min(G, top)
            on, k = np.abs(D) <= G + 1e-6, "G%g g%g " % (G, g)
            if k + "low" in out:
                continue
            out["G%g shut" % G], out["G%g J" % G] = add(D < -G - 1e-6), add(hJ * on)
            out[k + "low"], out[k + "less"] = add(on & low), add(on & shut)
            for a, x in w.items():
                out[k + "is " + a] = add(x * (on & near))
        # one check with the graph of the bit alone, for comparison
        inside = np.abs(D) <= g + 1e-6
        out["one %g low" % g], out["one %g less" % g], out["one %g J" % g] = add(D <= g + 1e-6), add(D < -g - 1e-6), add(hJ * inside)
        for a, x in w.items():
            out["one %g is %s" % (g, a)] = add(x * inside)
    return out


def numbers(z, names, top):
    """the numbers from the sums"""
    P, Q = z["D"], z["J"]
    out = {"P": P, "J/P": Q / P, "T/P": z["T"] / P}
    for a in names:
        out[a + "/P"] = z["is " + a] / P
    for q in (0.0, 3.0, 6.0, 9.0, 12.0, 15.0):
        if q < top:
            out["J beyond %g" % q] = z["J > %g" % q] / Q
            for a in names:
                out["%s beyond %g" % (a, q)] = z["%s > %g" % (a, q)] / z["is " + a]
    for g in INNER:
        W, B, a, b = (z["%s %g" % (k, g)] for k in "WBab")
        out["W/J %g" % g], out["B/J %g" % g], out["root %g" % g] = W / Q, B / Q, math.sqrt(max(0.0, W * B)) / Q
        out["odds %g" % g] = math.log(a / b) / g if b > 0 and a > 0 else float("nan")
        for q in (3.0, 6.0, 9.0, 12.0, 15.0):
            if q < top:
                out["open %g beyond %g" % (g, q)] = z["W %g > %g" % (g, q)] / W
        for G in OUTER:
            if G > top and G < 99:
                continue
            G = min(G, top)
            k, shut = "G%g g%g " % (G, g), z["G%g shut" % G]
            out[k + "worst"], out[k + "best"], out[k + "sign"] = (shut + z[k + "low"]) / P, (shut + z[k + "less"]) / P, (shut + z["G%g J" % G]) / P
            for a in names:
                out[k + a] = (shut + z[k + "less"] + z[k + "is " + a]) / P
        less = z["one %g less" % g]
        out["one g%g worst" % g], out["one g%g best" % g], out["one g%g J" % g] = z["one %g low" % g] / P, less / P, (less + z["one %g J" % g]) / P
        for a in names:
            out["one g%g %s" % (g, a)] = (less + z["one %g is %s" % (g, a)]) / P
    return out


def point(files, names):
    """the numbers of one point from all runs of the files, for the decoders `names`, which every file must hold (the order in the files may differ)"""
    D, J, T = (np.concatenate([z[k] for _g, z in files]).astype(np.float64) for k in ("D", "J", "T"))
    E = np.zeros(len(D))
    for G, z in files:
        E += np.where(D <= G + 1e-6, float(z["pairs"]) / float(z["scale"]), 0.0)
    f, top = 1 / E, max(G for G, _z in files)
    w = {a: np.concatenate([(z["code"].astype(int) >> [str(x) for x in z["names"]].index(a)) & 1 for _g, z in files]) for a in names}
    z = sums(D, J, T, w, f, top, np.random.default_rng(7).integers(PARTS, size=len(D)))
    all_ = numbers({k: v.sum() for k, v in z.items()}, names, top)
    jack = [numbers({k: v.sum() - v[b] for k, v in z.items()}, names, top) for b in range(PARTS)]
    se = {k: math.sqrt((PARTS - 1) / PARTS * sum((v[k] * (PARTS / (PARTS - 1) if k == "P" else 1) - all_[k]) ** 2 for v in jack)) for k in all_}
    return {"margins": sorted(G for G, _z in files), "runs": len(D), "runs with J <= 3": int((J <= 3).sum()), "value": all_, "se": se}


def read(paths):
    pts = {}
    for path in paths:
        z = np.load(path, allow_pickle=False)
        pt = json.loads(str(z["point"]))
        pts.setdefault((pt["code"], pt["basis"], pt["p"], pt["d"]), []).append((pt["G"], z))
    res = []
    for (code, basis, p, d), files in sorted(pts.items()):
        lists = [[str(x) for x in z["names"]] for _G, z in files]
        both = [a for a in lists[0] if all(a in q for q in lists)]
        r = point(files, both)
        for a in sorted({a for q in lists for a in q} - set(both)):                   # a decoder that saw only some of the files: its numbers from these alone
            own = point([f for f, q in zip(files, lists) if a in q], [a])
            r.setdefault("runs of", {})[a] = own["runs"]
            r.setdefault("own", {})[a] = {k: [own["value"][k], own["se"][k]] for k in ("G9 g3 sign", "G9 g3 worst", "G9 g3 best") if k in own["value"]}
            for k in own["value"]:
                if k not in r["value"]:
                    r["value"][k], r["se"][k] = own["value"][k], own["se"][k]
        res.append({"code": code, "basis": basis, "p": p, "d": d, **r})
    return res


def main():
    res = read(sys.argv[2:])
    json.dump(res, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
    for r in res:
        v, s, top = r["value"], r["se"], max(r["margins"])
        t = lambda k, n=3: "%.*f(%.0f)" % (n, v[k], s[k] * 10 ** n)
        k = "G%g g3 " % min(top, 99.0)
        print("%s %s d=%d p=%g: %d runs (%d with J <= 3), P %.4g(%.1f%%); over P: correlated %s, sign of J %s, T %s" % (
            r["code"], r["basis"], r["d"], r["p"], r["runs"], r["runs with J <= 3"], v["P"], 100 * s["P"] / v["P"], t("correlated/P"), t("J/P"), t("T/P")))
        print("    behind both checks (margins %g and 3): worst %s, correlated %s, best %s;  behind one (3): worst %s, correlated %s, J %s, best %s" % (
            top, t(k + "worst"), t(k + "correlated"), t(k + "best"), t("one g3 worst"), t("one g3 correlated"), t("one g3 J"), t("one g3 best")))
        print("    W/P_J, B/P_J, root, odds per unit:  " + ";  ".join("g=%g %s %s %s %s" % (g, t("W/J %g" % g, 2), t("B/J %g" % g), t("root %g" % g), t("odds %g" % g, 2)) for g in INNER))
        print("    share of the runs with J <= 3 that have D beyond " + ", ".join("%g: %s" % (q, t("open 3 beyond %g" % q)) for q in (3, 6, 9, 12, 15) if "open 3 beyond %g" % q in v))


if __name__ == "__main__":
    main()
