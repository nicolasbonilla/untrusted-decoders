#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
half_circle.py -- the untrusted decoder as one more qubit.

Add to a code one bit that shows the right answer and is flipped with probability p, independently of everything else.  The best decoder of the larger code is the check with the margin
Gamma = (1 - p) / p, with the new bit in the place of the untrusted decoder.  So its error rate is P+(p) = (1 - p) B + p W: a concave curve whose tangent at p meets the borders p = 0 and
p = 1 at the heights B and W.  In large codes it is a half circle, P+ = 2 sqrt(p (1 - p)) P, and W B = P^2 is the theorem of Apollonius on tangents (Conics III, 42).

Checked here:
  1  with exact fractions, for random repetition codes: P+(p) is the error rate of the code with one bit more, computed directly as the smallest error over all decoders;
  2  the identity P+(p) = 2 sqrt(p (1 - p)) P H(g) / H(0) with H(g) = sum over x of exp(-|x - g| / 2) h(x), and W, B = exp(+-g / 2) (H / 2 -+ H');
  3  committees: n decoders with margins g_i, some right all the time, some wrong all the time: the error is F(sum over the wrong - sum over the right);
  4  repetition codes with unequal rates as they grow: P+ lies inside the half circle and above the closed form that knows P alone; the bell h is wider than that of a normal law with the
     same Z, because ln cosh(w / 2) <= w^2 / 8.

    python -X utf8 theory/half_circle.py          writes theory/bound/half_circle.json
"""
import json
import math
import os
import random
from fractions import Fraction as Q
from itertools import product

import numpy as np


def closed(P, ps):
    """closed form (normal law of D) over the half circle, from the error rate alone"""
    phi = lambda t: .5 * math.erfc(-t / math.sqrt(2))                            # noqa: E731
    lo, hi = 0.0, 40.0
    for _ in range(100):
        z = (lo + hi) / 2
        lo, hi = (z, hi) if phi(-z) > P else (lo, z)
    u = [math.log((1 - p) / p) for p in ps]
    return [((1 - p) * phi(-z - a / (2 * z)) + p * phi(-z + a / (2 * z))) / P / (2 * math.sqrt(p * (1 - p))) for p, a in zip(ps, u)]


def odds_law(p):
    """law of the exact odds: list of (odds of the right answer against the wrong one, probability); the right answer is 0, the syndrome are the differences of the bits"""
    out = {}
    for e in product((0, 1), repeat=len(p) - 1):                                  # errors of all bits but the first, up to the common flip
        a = b = Q(1)
        for x, q in zip((0,) + e, p):
            a, b = a * (q if x else 1 - q), b * (1 - q if x else q)
        for u, v in ((a, b), (b, a)):                                            # the two mirror images: right answer with probability u, and v is that of the other one
            out[u / v] = out.get(u / v, Q(0)) + u
    return out


def errors(law, G):
    """P, W, B of the check with the margin G (runs with odds up to G are open)"""
    P = sum((q for r, q in law.items() if r < 1), Q(0)) + sum((q for r, q in law.items() if r == 1), Q(0)) / 2
    return P, sum((q for r, q in law.items() if r <= G), Q(0)), sum((q for r, q in law.items() if r * G < 1), Q(0))


def best(p):
    """error rate of the best decoder of the repetition code with the error rates p: for every syndrome the smaller of the two probabilities"""
    s = Q(0)
    for e in product((0, 1), repeat=len(p) - 1):
        a = b = Q(1)
        for x, q in zip((0,) + e, p):
            a, b = a * (q if x else 1 - q), b * (1 - q if x else q)
        s += min(a, b)
    return s


def main():
    rng, out = random.Random(11), {}
    n = bad = 0
    for _ in range(400):
        d = rng.randint(1, 7)
        code, new = [Q(rng.randint(1, 499), 1000) for _ in range(d)], Q(rng.randint(1, 499), 1000)
        P, W, B = errors(odds_law(code), (1 - new) / new)
        n, bad = n + 1, bad + ((1 - new) * B + new * W != best(code + [new])) + (P != best(code))
    print("1  one more bit: %d random repetition codes of 1 to 7 bits, exact fractions, %d differences" % (n, bad))
    out["one more bit"] = {"codes": n, "differences": bad}

    worst = 0.0
    for _ in range(300):
        d = rng.randint(1, 8)
        law = {math.log(float(r)): float(q) for r, q in odds_law([Q(rng.randint(5, 495), 1000) for _ in range(d)]).items()}
        h = {x: q * math.exp(-x / 2) for x, q in law.items()}
        H = lambda g: sum(q * math.exp(-abs(x - g) / 2) for x, q in h.items())
        dH = lambda g: sum(.5 * q * math.exp(-abs(x - g) / 2) * (1 if x > g else -1) for x, q in h.items())
        P = sum(q for x, q in law.items() if x < -1e-12) + .5 * sum(q for x, q in law.items() if abs(x) <= 1e-12)
        g = rng.uniform(.05, 6)
        W, B, p = sum(q for x, q in law.items() if x <= g), sum(q for x, q in law.items() if x < -g), 1 / (1 + math.exp(g))
        for a, b in (((1 - p) * B + p * W, 2 * math.sqrt(p * (1 - p)) * P * H(g) / H(0)), (W, math.exp(g / 2) * (H(g) / 2 - dH(g))), (B, math.exp(-g / 2) * (H(g) / 2 + dH(g)))):
            worst = max(worst, abs(a - b))
    print("2  identity with H: largest difference %.1e" % worst)
    out["identity"] = worst

    n = bad = 0
    for _ in range(300):
        d, k = rng.randint(1, 6), rng.randint(1, 4)
        law, gam, wrong = odds_law([Q(rng.randint(1, 499), 1000) for _ in range(d)]), [Q(rng.randint(11, 200), 10) for _ in range(k)], [rng.random() < .5 for _ in range(k)]
        t = Q(1)
        for x, w in zip(gam, wrong):
            t = t * x if w else t / x
        direct = sum((q for r, q in law.items() if r / t < 1), Q(0)) + sum((q for r, q in law.items() if r == t), Q(0)) / 2      # odds after all votes, the right answer first
        value = sum((q for r, q in law.items() if r < t), Q(0)) + sum((q for r, q in law.items() if r == t), Q(0)) / 2             # F(sum of the logarithms)
        n, bad = n + 1, bad + (direct != value)
    print("3  committees: %d, %d differences" % (n, bad))

    # 4  repetition codes with rates between 5 and 25 %, exactly: the logarithms w of the odds are rounded to a grid of 0.02, which changes the rates a little and nothing else
    out["growth"], out["between"] = {}, {}
    ps, step = (.4, .3, .2, .1, .05), .02
    for d in (3, 7, 15, 31, 63, 127, 255):
        r = []
        for s in range(20):
            rg = random.Random(1000 * d + s)
            k = [round(math.log((1 - q) / q) / step) for q in (rg.uniform(.05, .25) for _ in range(d))]
            h = np.zeros(2 * sum(k) + 1)                                         # law of the walk with even signs = the bell h up to a constant
            h[sum(k)] = 1.0
            for a in k:
                h = .5 * (np.roll(h, a) + np.roll(h, -a))
            x = step * (np.arange(len(h)) - sum(k))
            f = np.exp(x / 2 + sum(math.log(2 * math.sqrt(q * (1 - q))) for q in (1 / (1 + math.exp(a * step)) for a in k))) * h
            lnZ = -sum(math.log(math.cosh(a * step / 2)) for a in k)
            P = float(f[x < -1e-9].sum() + .5 * f[np.abs(x) <= 1e-9].sum())
            c = np.concatenate([[0.0], np.cumsum(f)])
            g = np.arange(1, 400) * step + step / 2
            W, B = c[np.searchsorted(x, g)], c[np.searchsorted(x, -g)]
            v = [min(1.0, float(((1 - p) * B + p * W).min() / P)) / (2 * math.sqrt(p * (1 - p))) for p in ps]
            r.append([v, [a / b for a, b in zip(v, closed(P, ps))], sum((a * step) ** 2 for a in k) / (-8 * lnZ), P])
        mid = lambda q: sorted(q)[len(q) // 2]                                   # noqa: E731
        out["growth"][d] = {"half circle": [mid([x[0][i] for x in r]) for i in range(len(ps))], "closed form": [mid([x[1][i] for x in r]) for i in range(len(ps))],
                            "outside": sum(x[0][i] > 1.0005 for x in r for i in (1, 2, 3, 4)), "below the closed form": sum(x[1][i] < .9995 for x in r for i in (1, 2, 3, 4)), "of": 4 * len(r),
                            "square of the width over 8 ln(1/Z)": [min(x[2] for x in r), max(x[2] for x in r)], "P": [min(x[3] for x in r), max(x[3] for x in r)]}
        q = out["growth"][d]
        print("4  %3d bits, P %.1e to %.1e: over the half circle %s | over the closed form %s | outside %d, below %d of %d | width^2 / 8 ln(1/Z) %.3f to %.3f" % (
            d, q["P"][0], q["P"][1], " ".join("%.3f" % a for a in q["half circle"]), " ".join("%.3f" % a for a in q["closed form"]), q["outside"], q["below the closed form"], q["of"], *q["square of the width over 8 ln(1/Z)"]))
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bound"), exist_ok=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bound", "half_circle.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
