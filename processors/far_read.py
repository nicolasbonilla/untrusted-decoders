#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
far_read.py -- the law of D of a whole square code from -d to d, put together from independent draws (exact_draw.py) at margins three apart, and the two conditions of Theorem S1(iv) read off it.
Written, with the guesses FW1 to FW6 of the log (entry 333), before any of the jobs law-far-* was sent.

A sample drawn with the margin G holds independent runs with D <= G; n_G(t) of them have the doubt t, and one pair drawn stands for the probability scale / pairs.  The counts of all samples are
independent Poisson numbers with means f(t) pairs_G / scale_G, so that the best estimate of the law is

     f(t) = sum over the samples with G >= t of n_G(t)  /  sum over the same samples of pairs_G / scale_G .

Circuit B: D is a real number and the histogram has bins of 1/32; the bin that holds G itself is left out.  Circuit A: D is a multiple of 1/2, nothing is rounded.

  eps      half of the largest distance of ln F from its upper concave hull for |t| <= d/2 and |t| <= d; circuit B at every end of a bin, circuit A in the middle between two values
  noise    the same for data drawn from a concave curve without steps (ln F a polynomial of degree 3 in t fitted to the data, or 2 if that is not concave) with the same numbers of pairs: mean,
           99 % point, and the share of these draws whose eps is at least as large as the one seen
  slope    s(x) = ln[F(xd + h) / F(xd - h)] / 2h, h = 1.5, x = t/d
  kink     s(x) = c0 + c1 x + c2 x^2 + (delta/2) sign x, |x| <= 1, without the points that reach over the tie
  odds     ln[f(t) / f(-t)] / t, f between t - 1 and t + 1, at t = d/4, d/2, d
  law      P, W/P, B/P (half of the runs on a margin), sqrt(WB)/P and the closed form that takes B from P and W alone
Standard errors: 300 draws of all counts (Poisson).

    python -X utf8 -B far_read.py OUT.json FILE_exact.json ...
"""
import json
import math
import os
import sys

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
XS = [round(-1 + .125 * i, 3) for i in range(17)]
H0, GS = 1.5, (1.0, 2.0, 3.0, 4.0)


def hull_gap(T, y):
    """half of the largest distance between the points and their upper concave hull, and where"""
    h = []
    for q in zip(T.tolist(), y.tolist()):
        while len(h) > 1 and (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0]) <= (q[1] - h[-2][1]) * (h[-1][0] - h[-2][0]):
            h.pop()
        h.append(q)
    a, b = zip(*h)
    z = np.interp(T, a, b) - y
    return float(z.max() / 2), float(T[int(np.argmax(z))])


class Law(object):
    def __init__(self, pt, samples):
        self.pt, self.lattice = pt, pt["code"] == "ours"
        self.G = np.array(sorted(samples))
        S = [samples[g] for g in self.G]
        self.weight = np.array([q["pairs"] / q["scale"] for q in S])
        x = np.array(sorted({b for q in S for b in q["n"]}), dtype=np.int64)
        if not self.lattice:                                                           # every bin, also the empty ones
            x = np.arange(x.min(), x.max() + 1)
        self.n = np.zeros((len(S), len(x)))
        for k, q in enumerate(S):
            i = np.searchsorted(x, np.array(list(q["n"])))
            self.n[k, i] = list(q["n"].values())
        self.x = x / 32.0
        top = self.G[:, None] + (1e-9 if self.lattice else -1 / 32 + 1e-9)
        self.ok = self.x[None, :] <= top
        assert self.lattice or (np.abs(self.G * 32 - np.round(self.G * 32)) < 1e-9).all()
        self.n = self.n * self.ok
        self.E = (self.ok * self.weight[:, None]).sum(axis=0)
        keep = self.E > 0
        self.x, self.n, self.ok, self.E = self.x[keep], self.n[:, keep], self.ok[:, keep], self.E[keep]
        self.kept = [int(q["kept"]) for q in S]

    def f(self, n=None):
        return (self.n if n is None else n).sum(axis=0) / self.E

    def ends(self, top):
        top = min(top, self.x[-1])
        if self.lattice:
            T = np.arange(-int(2 * top) - 1, int(2 * top) + 1) / 2 + .25
        else:
            T = (np.arange(-int(32 * top) - 1, int(32 * top) + 1) + .5) / 32
        return T[np.abs(T) <= top]

    def F(self, f, T):
        c = np.concatenate([[0.0], np.cumsum(f)])
        return c[np.searchsorted(self.x, T, "right")]

    def numbers(self, f, windows=(.5, 1.0)):
        d = self.pt["d"]
        out = []
        for x0 in windows:
            T = self.ends(x0 * d)
            Y = self.F(f, T)
            q = Y > 0
            out.append(hull_gap(T[q], np.log(Y[q]))[0])
        E = self.ends(d + 2 * H0)
        near = lambda q: E[np.argmin(np.abs(E[None, :] - np.atleast_1d(q)[:, None]), axis=1)]                                  # noqa: E731
        c = np.array(XS) * d
        ta, tb = near(c - H0), near(c + H0)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.log(self.F(f, tb) / self.F(f, ta)) / (tb - ta)
        out += s.tolist()
        z, keep = np.array(XS), np.abs(c) > H0 + .5
        M = np.stack([np.ones(len(z)), z, z * z, np.sign(z) / 2], axis=1)
        good = keep & np.isfinite(s)
        out += np.linalg.lstsq(M[good], s[good], rcond=None)[0].tolist()
        for u in [max(1.5, q * d) for q in (.25, .5, 1.0)] + list(range(1, d + 1)):
            lo, hi = near(u - 1)[0], near(u + 1)[0]
            up, dn = np.diff(self.F(f, np.array([lo, hi])))[0], np.diff(self.F(f, np.array([-hi, -lo])))[0]
            out.append(math.log(up / dn) / ((lo + hi) / 2) if up > 0 and dn > 0 else math.nan)
        half = lambda g: float(f[self.x < g - 1e-9].sum() + .5 * f[np.abs(self.x - g) < 1e-9].sum())                            # noqa: E731
        P = half(0.0)
        out.append(math.log(P))
        for g in GS:
            W, B = half(g), half(-g)
            zP = -norm.ppf(P)
            t = zP + norm.ppf(W)
            out += [W / P, B / P, math.sqrt(W * B) / P, math.sqrt(W * norm.sf(zP + t)) / P]
        return np.array(out)

    def smooth(self):
        """ln F(t) without steps: a concave polynomial fitted at the ends of the bins; returns the law on the same bins"""
        f, d = self.f(), self.pt["d"]
        T = np.append(self.x[:-1] + np.diff(self.x) / 2, self.x[-1] + (self.x[-1] - self.x[-2]) / 2)
        Y = np.cumsum(f)
        q = (Y > 0) & (np.abs(T) <= d + 1.5)
        u = T / d
        n = np.array([(self.n * (self.x[None, :] <= t)).sum() for t in T[q]])
        for degree in (3, 2, 1):
            c = np.polyfit(u[q], np.log(Y[q]), degree, w=np.sqrt(np.maximum(n, 1)))
            if (np.polyval(np.polyder(c, 2), u[q]) <= 0).all():
                break
        # beyond the window the tangent at its ends
        v = np.clip(u, u[q][0], u[q][-1])
        Z = np.exp(np.polyval(c, v) + np.polyval(np.polyder(c), v) * (u - v))
        return np.maximum(np.diff(np.concatenate([[0.0], Z])), 0.0)


def together(files):
    out, seeds = {}, []
    for name in files:
        for pt in json.load(open(name, encoding="utf-8"))["points"]:
            if not pt["parts"] or pt.get("spoil"):
                continue
            key = (pt["code"], pt["p"], pt["d"], pt["T"], pt["basis"])
            S = out.setdefault(key, {})
            for q in pt["parts"]:
                seeds.append(q["seed"])
                k = S.setdefault(pt["G"], {"pairs": 0.0, "scale": q["scale"], "n": {}, "kept": 0})
                a = q["scale"] / k["scale"]                                             # other tilts, other scale: pairs in units of the first
                k["pairs"] += q["pairs"] / a
                k["kept"] += q["kept"]
                for b, n in zip(q["bins"], q["n"]):
                    k["n"][b] = k["n"].get(b, 0) + n
    if len(set(seeds)) != len(seeds):
        raise SystemExit("two parts with the same seed: stop")
    return out


def main(a):
    rng, out = np.random.default_rng(6), []
    waves = {}
    p = os.path.join(HERE, "list_read.json")
    if os.path.isfile(p):
        for r in json.load(open(p, encoding="utf-8"))["points"]:
            waves[r["code"], r["p"], r["d"]] = r
    for (code, p, d, T, basis), S in sorted(together(a[1:]).items()):
        if max(S) < d + 1:
            continue
        L = Law({"code": code, "p": p, "d": d}, S)
        v = L.numbers(L.f())
        R = np.array([L.numbers(L.f(rng.poisson(L.n))) for _ in range(300)])
        se = np.nanstd(R, axis=0)
        g = L.smooth()
        N = np.array([[hull_gap(t[y > 0], np.log(y[y > 0]))[0] for t in (L.ends(.5 * d), L.ends(1.0 * d)) for y in [L.F(h, t)]] for h in (L.f(rng.poisson(g[None, :] * L.ok * L.weight[:, None])) for _ in range(300))])
        k, m = 2, len(XS)
        r = {"code": code, "p": p, "d": d, "T": T, "basis": basis, "margins": L.G.tolist(), "kept": L.kept, "eps": v[:2].tolist(), "eps.noise": N.mean(axis=0).tolist(), "eps.noise99": np.quantile(N, .99, axis=0).tolist(),
             "eps.share": [float((N[:, i] >= v[i] - 1e-12).mean()) for i in (0, 1)], "slope": v[k:k + m].tolist(), "slope.se": se[k:k + m].tolist(), "fit": v[k + m:k + m + 4].tolist(), "fit.se": se[k + m:k + m + 4].tolist(),
             "odds": v[k + m + 4:k + m + 7].tolist(), "odds.se": se[k + m + 4:k + m + 7].tolist(), "line": [[i + 1, x, e] for i, (x, e) in enumerate(zip(v[k + m + 7:k + m + 7 + d].tolist(), se[k + m + 7:k + m + 7 + d].tolist()))]}
        q = k + m + 7 + d
        r.update({"lnP": v[q], "se.lnP": se[q], "law": {str(g): {n: [v[q + 1 + 4 * i + j], se[q + 1 + 4 * i + j]] for j, n in enumerate(("W/P", "B/P", "root(WB)/P", "closed form"))} for i, g in enumerate(GS)}})
        w = waves.get((code, p, d))
        if w:
            r["eps.list"], r["waves"] = w["eps"], sum(q[3] for q in w["waves"])
        out.append(r)
    s, by = {}, {(r["code"], r["p"], r["d"]): r for r in out}
    name = lambda k: "%s %g d%d" % k                                                                                               # noqa: E731
    gone = {("ours", .0010): 11, ("ours", .0020): 9, ("stim", .0010): 15, ("stim", .0020): 13}                                      # FW1
    z = {name(k): [round(r["eps"][1], 5), round(r["eps.noise99"][1], 5), round(r["eps.share"][1], 3)] for k, r in by.items() if k[:2] in gone and k[2] >= gone[k[:2]]}
    s["FW1 the steps are gone: eps (|t| <= d) no larger than a curve without steps gives with the same counts (99 %), from d = 11 (A) or 15 (B) at 0.1 % and 9 (A) or 13 (B) at 0.2 %"] = [bool(z) and all(v[0] <= v[1] for v in z.values()), z]
    z = {name(k): [round(r["eps"][1], 5), round(r["eps.list"], 5), round(r["eps"][1] / r["eps.list"], 2)] for k, r in by.items() if "eps.list" in r and r["eps"][1] > .01 and r["eps"][1] > r["eps.noise99"][1]}
    s["FW2 where eps is larger than 0.01 and than noise, it is 1.2 to 5 times that of the sum of the proof"] = [bool(z) and all(1.2 <= v[2] <= 5 for v in z.values()), z]
    z = {name(k): [round(r["eps"][1], 5), round(r["waves"], 5), round(r["eps"][1] / r["waves"], 2)] for k, r in by.items() if "waves" in r and r["eps"][1] > .01 and r["eps"][1] > r["eps.noise99"][1]}
    s["FW7 there it is 0.5 to 1.7 times the sum of the heights of the four largest waves of the sum of the proof"] = [bool(z) and all(.5 <= v[2] <= 1.7 for v in z.values()), z]
    z = {name(k): [round(r["fit"][3], 5), round(r["fit.se"][3], 5)] for k, r in by.items() if k[2] >= 13 and k[1] >= .001}
    s["FW3 no kink at the tie: |delta| <= 0.003 or within three standard errors, d >= 13, 0.1 and 0.2 %"] = [bool(z) and all(abs(x) <= max(.003, 3 * e) for x, e in z.values()), z]
    z = {name(k): round(r["odds"][2] / r["odds"][0] - 1, 4) for k, r in by.items() if k[2] >= 13 and k[1] >= .001}
    s["FW4 the logarithm of the odds is a straight line: at t = d its slope is that at t = d/4 within 1 %, d >= 13, 0.1 and 0.2 %"] = [bool(z) and all(abs(x) <= .01 for x in z.values()), z]
    z = {name(k): {g: round(q["root(WB)/P"][0] / q["closed form"][0] - 1, 4) for g, q in r["law"].items()} for k, r in by.items() if k[2] >= 13 and k[1] >= .001}
    s["FW5 sqrt(WB)/P is that of the closed form within 1 % for g = 1 to 4, d >= 13, 0.1 and 0.2 %"] = [bool(z) and all(abs(x) <= .01 for v in z.values() for x in v.values()), z]
    line = [by["ours", .0005, d]["eps"][1] for d in (5, 7, 9, 11, 13, 15, 17) if ("ours", .0005, d) in by]
    s["FW6 circuit A, 0.05 %: eps falls with every step from d = 5 to 17 and is at most 0.02 at d = 17"] = [len(line) == 7 and all(x > y for x, y in zip(line, line[1:])) and line[-1] <= .02, [round(x, 5) for x in line]]
    json.dump({"x": XS, "points": out, "scores": s}, open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)
    for r in out:
        print("%s %.2f%% d=%-2d %d margins, %d runs | eps %.5f %.5f (noise 99 %%: %.5f %.5f; share %.3f)%s | slope at -1 -.5 0 .5 1: %s | delta %.4f(%.4f) | odds/t: %s | P %.4g(%.2f%%) root(WB)/P %s form %s" % (
            r["code"], 100 * r["p"], r["d"], len(r["margins"]), sum(r["kept"]), *r["eps"], *r["eps.noise99"], r["eps.share"][1], " list %.5f, waves %.5f" % (r["eps.list"], r["waves"]) if "eps.list" in r else "",
            " ".join("%.4f" % r["slope"][i] for i in (0, 4, 8, 12, 16)), r["fit"][3], r["fit.se"][3], " ".join("%.4f(%.0f)" % (x, 1e4 * e) for x, e in zip(r["odds"], r["odds.se"])), math.exp(r["lnP"]), 100 * r["se.lnP"],
            " ".join("%.4f" % r["law"][str(g)]["root(WB)/P"][0] for g in GS), " ".join("%.4f" % r["law"][str(g)]["closed form"][0] for g in GS)))
    for k, x in s.items():
        print(k, "->", x[0], json.dumps(x[1])[:900])


if __name__ == "__main__":
    main(sys.argv[1:])
