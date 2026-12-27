#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ladder_window.py -- the two conditions of Theorem S1(iv), looked at in a window that grows with the code.

If ln F, F(t) = Pr(D <= t), is within eps_d of a concave function for |t| <= x0 d with eps_d -> 0, and F(xd) = exp(-d I(x) + o(d)) with an I that has a derivative at zero, then
W/P -> Gamma^s, B/P -> Gamma^-s.  The runs law-ladder-* give the law of D of whole square codes under circuit noise from its typical values down to ties and beyond, so both conditions can be
looked at for |t| <= x0 d, d = 5 to 21.  Written, with the guesses CW1 to CW4 of the log, before anything was looked at beyond |t| = 12.  (Changed after the first look: the stored histograms
have bins of 1/32 for |D| < 8 and of 1/4 beyond; F is now taken only where a bin ends.  The first version took it inside the wide bins and saw jumps there that the data do not have.)

  eps     half of the largest distance of ln F from its upper concave hull.  Circuit B (weights are real numbers): at every end of a bin, so that every jump of F within |t| < 8 counts.  Circuit A (the
          weights are halves): in the middle between two values.  "half": the mean over halves of the independent groups; if eps were noise of the sampling, it would be larger by sqrt(2).
          "se": standard error of the distance at the place where it is largest, the three places held fixed.
  slope   s(x) = ln[F(xd + h) / F(xd - h)] / 2h, h = 1.5 (the nearest ends of bins), at x = t/d = -1 ... 1
  odds    ln[f(t) / f(-t)] / t, f counted between t - 1 and t + 1, at t = xd
  kink    s(x) = c0 + c1 x + c2 x^2 + (delta/2) sign(x), fitted to |x| <= 1 without the points that reach over the tie
Standard errors: leaving out one group of ladders at a time.

    python -X utf8 -B ladder_window.py OUT.json FILE_ladder.json ...
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runs"))
import ladder as LA                                                           # noqa: E402

XS = [round(-1 + .125 * i, 3) for i in range(17)]
WINDOWS, H0 = (0.5, 1.0), 1.5


def ends(top, step):
    """the places between two bins of the stored histograms, from -top to top: 1/32 apart up to |t| = 8 and 1/4 beyond (the bins there hold the values that round to a multiple of 1/4, halves to the
    even one); for weights that are multiples of 1/2 the middle between two values"""
    if step >= .5:
        n = int(math.floor(top / step + 1e-9))
        return step * (np.arange(-n, n) + .5)
    fine = (np.arange(-256, 256) + .5) / 32
    k = np.arange(32, int(4 * top) + 2)
    wide = (k + .5) / 4 + np.where(k % 2 == 0, 1, -1) / 64
    T = np.concatenate([-wide[::-1], fine, wide])
    return T[np.abs(T) <= top]


def cumulative(x, f, T):
    c = np.concatenate([[0.0], np.cumsum(f)])
    return c[np.searchsorted(x, T, "right")]


def eps(T, y):
    """half of the largest distance between the points and their upper concave hull"""
    hull = []
    for q in zip(T, y):
        while len(hull) > 1 and (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0]) <= (q[1] - hull[-2][1]) * (hull[-1][0] - hull[-2][0]):
            hull.pop()
        hull.append(q)
    hx, hy = zip(*hull)
    return float((np.interp(T, hx, hy) - y).max() / 2)


def eps_error(H, t, at, T):
    """standard error of eps: the place of the largest distance and the two corners of the hull around it are held fixed"""
    def y(h):
        x, f = LA.law(h, t, at)
        return np.log(np.maximum(cumulative(x, f / f.sum(), T), 1e-300))
    Y, hull = y(H.sum(axis=0)), []
    for q in enumerate(Y):
        while len(hull) > 1 and (hull[-1][1] - hull[-2][1]) * (T[q[0]] - T[hull[-2][0]]) <= (q[1] - hull[-2][1]) * (T[hull[-1][0]] - T[hull[-2][0]]):
            hull.pop()
        hull.append(q)
    I = np.array([i for i, _ in hull])
    m = int(np.argmax(np.interp(T, T[I], Y[I]) - Y))
    lo, hi = I[I <= m].max(), I[I >= m].min()
    c = (T[m] - T[lo]) / (T[hi] - T[lo]) if hi > lo else 0.0
    J = np.array([(1 - c) * v[lo] + c * v[hi] - v[m] for v in (y(H.sum(axis=0) - h) for h in H)])
    return float(math.sqrt((len(J) - 1) / len(J) * ((J - J.mean()) ** 2).sum()) / 2), float(T[m])


def one(H, t, at, d, step):
    """all numbers of one law: eps in the windows, slopes, odds, kink"""
    x, f = LA.law(H, t, at)
    f = f / f.sum()
    out = []
    for x0 in WINDOWS:
        T = ends(x0 * d, step)
        F = cumulative(x, f, T)
        ok = F > 0
        out.append(eps(T[ok], np.log(F[ok])))
    c, E = np.array(XS) * d, ends(d + 2 * H0, step)
    near = lambda q: E[np.argmin(np.abs(E[None, :] - q[:, None]), axis=1)]                                                                                         # noqa: E731
    ta, tb = near(c - H0), near(c + H0)
    a, b = cumulative(x, f, ta), cumulative(x, f, tb)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.log(b / a) / (tb - ta)
    out += s.tolist()
    keep = np.abs(c) > H0 + .5
    z = np.array(XS)
    M = np.stack([np.ones(len(z)), z, z * z, np.sign(z) / 2], axis=1)[keep]
    good = np.isfinite(s[keep])
    fit = np.linalg.lstsq(M[good], s[keep][good], rcond=None)[0]
    out += fit.tolist()
    for u in [max(1.5, q * d) for q in (.25, .5, 1.0)] + list(range(1, d + 1)):                                        # the last d of them for the figure
        lo, hi = near(np.array([u - 1, u + 1]))
        up, dn = np.diff(cumulative(x, f, np.array([lo, hi])))[0], np.diff(cumulative(x, f, np.array([-hi, -lo])))[0]
        out.append(math.log(up / dn) / ((lo + hi) / 2) if up > 0 and dn > 0 else math.nan)
    return np.array(out)


def main(a):
    points, out = {}, []
    for name in a[1:]:
        j = json.load(open(name, encoding="utf-8"))
        for pt in j["points"]:
            if pt["parts"] and not pt.get("spoil"):
                points.setdefault(tuple(str(pt.get(b)) for b in ("code", "d", "m", "T", "basis", "p", "unit", "tilts")), dict(pt, parts=[]))["parts"] += pt["parts"]
    for pt in points.values():
        H, t, at, d = LA.together(pt["parts"]), pt["tilts"], LA.means(pt["parts"]), pt["d"]
        step = .5 if pt["code"] == "ours" else 1 / 32
        v = one(H.sum(axis=0), t, at, d, step)
        J = np.array([one(H.sum(axis=0) - h, t, at, d, step) for h in H])
        se = np.sqrt((len(J) - 1) / len(J) * ((J - J.mean(axis=0)) ** 2).sum(axis=0))
        rng, n = np.random.default_rng(5), len(H)
        half = np.mean([one(H[rng.permutation(n)[:n // 2]].sum(axis=0), t, at, d, step)[:2] for _ in range(12)], axis=0)
        k = len(WINDOWS)
        err = [eps_error(H, t, at, ends(x0 * d, step)) for x0 in WINDOWS]
        out.append({"code": pt["code"], "d": d, "p": pt["p"], "groups": n, "eps": v[:k].tolist(), "eps.half": half.tolist(), "eps.se": [e for e, _ in err], "eps.at": [a for _, a in err], "slope": v[k:k + len(XS)].tolist(), "slope.se": se[k:k + len(XS)].tolist(),
                    "fit": v[k + len(XS):k + len(XS) + 4].tolist(), "fit.se": se[k + len(XS):k + len(XS) + 4].tolist(), "odds": v[k + len(XS) + 4:k + len(XS) + 7].tolist(),
                    "odds.se": se[k + len(XS) + 4:k + len(XS) + 7].tolist(), "line": [[i + 1, a, b] for i, (a, b) in enumerate(zip(v[k + len(XS) + 7:].tolist(), se[k + len(XS) + 7:].tolist()))]})
    out.sort(key=lambda r: (r["code"], r["p"], r["d"]))
    s, by = {}, {(r["code"], r["p"], r["d"]): r for r in out}
    keys = sorted({(c, p) for c, p, _ in by})
    line = lambda c, p: [by[c, p, d] for d in (5, 7, 9, 11, 13, 17, 21) if (c, p, d) in by]                                                                              # noqa: E731
    q = {"%s %g" % k: [round(r["eps"][1], 4) for r in line(*k)] for k in keys}
    s["CW1 circuit B, window |t| <= d: eps falls with every step from d = 5 to 13, and is at most 0.03 at d = 17 from 0.1 % on"] = [
        all(all(x["eps"][1] > y["eps"][1] for x, y in zip(line("stim", p), line("stim", p)[1:]) if y["d"] <= 13) for c, p in keys if c == "stim")
        and all(by["stim", p, 17]["eps"][1] <= .03 for p in (.001, .002, .003)), q]
    z = {}
    for c, p in keys:
        R = [r for r in line(c, p) if r["d"] >= 11]
        if len(R) > 1:
            A = np.array([r["slope"] for r in R])
            z["%s %g" % (c, p)] = round(float((A.max(axis=0) / A.min(axis=0) - 1).max()), 4)
    s["CW2 the slopes at t = xd, |x| <= 1, are the same function of x for all d >= 11, within 4 %"] = [all(x <= .04 for x in z.values()), z]
    z = {"%s %g d%d" % (r["code"], r["p"], r["d"]): [round(r["fit"][3], 4), round(r["fit.se"][3], 4)] for r in out if r["d"] >= 13}
    s["CW3 no kink at the tie: |delta| <= 0.02 or within two standard errors of zero, d >= 13"] = [all(abs(x) <= max(.02, 2 * e) for x, e in z.values()), z]
    z = {"%s %g d%d" % (r["code"], r["p"], r["d"]): round(r["odds"][2] / r["odds"][0] - 1, 4) for r in out if r["d"] >= 9}
    s["CW4 the logarithm of the odds is a straight line: at t = d its slope is that at t = d/4 within 5 %, d >= 9"] = [all(abs(x) <= .05 for x in z.values()), z]
    json.dump({"x": XS, "windows": WINDOWS, "points": out, "scores": s}, open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)
    for r in out:
        print("%s %.2f%% d=%-2d eps %.4f %.4f (halves %.4f %.4f)  slope at -1 -.5 0 .5 1: %s  delta %.4f(%.4f)  odds/t at d/4 d/2 d: %s" % (r["code"], 100 * r["p"], r["d"], *r["eps"], *r["eps.half"], " ".join("%.4f(%.0f)" % (
            r["slope"][i], 1e4 * r["slope.se"][i]) for i in (0, 4, 8, 12, 16)), r["fit"][3], r["fit.se"][3], " ".join("%.4f(%.0f)" % (x, 1e4 * e) for x, e in zip(r["odds"], r["odds.se"]))))
    for k, x in s.items():
        print(k, "->", x[0], json.dumps(x[1])[:900])


if __name__ == "__main__":
    main(sys.argv[1:])
