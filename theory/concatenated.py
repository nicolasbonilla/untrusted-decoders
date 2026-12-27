#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
concatenated.py -- the square-root law in concatenated codes, computed without sampling.

Codes that are built by repeating two steps, from independent flips whose rates the decoder knows:

  repetition of n parts     the parts carry the same answer; the logarithms of the odds add up            D = D_1 + ... + D_n
  parity of m parts         the answer is the parity of the parts, nothing else is known                  tanh(D/2) = product of tanh(D_i/2)

Shor's code [[9,1,3]] is n = 3, m = 3: bit flips first repetition, then parity, phase flips the other way round.  Concatenated with itself, the kinds change
places at every level, and neighboring steps of the same sort merge.  K levels, distance 3^K, are for bit flips  R3 P3 | R3 P9 R3 | R3 P9 R9 P3 | R3 P9 R9 P9 R3 | ...
and for phase flips  P3 R3 | P3 R9 P3 | P3 R9 P9 R3 | ...  (R: repetition, P: parity).  With the two kinds exchanged by a Hadamard gate at every level the steps are
R3 P3 R3 P3 ... instead, the steps of the Migdal-Kadanoff picture.  The distance is the product of the numbers behind R.  Checks are perfect here.

The law f of D is symmetric, f(-x) = exp(-x) f(x), at every level.  With h(x) = exp(-x/2) f(x), an even function:
  repetition: h becomes its n-fold convolution, exactly; parity: h is multiplied by m, up to terms in which two parts are in doubt at the same time.
So repetition widens the bell and parity only lifts it (proof: Supplemental Material, theorem on concatenated codes).  The same two steps are the Migdal-Kadanoff
picture of the statistical model of the surface code: couplings side by side add up, couplings in a row multiply their tanh.  This program carries h on a grid; all numbers added are positive, so small probabilities keep their
relative accuracy.  The rates of the flips are drawn from a law with a density: w = ln((1-p)/p) uniform between two values (nodes of the grid; the two end
nodes have half of the weight of the others, the rule of the trapezoid).  Errors of the grid: halving the step changes the ratios by less than 0.002.

    python concatenated.py            prints the tables and writes concatenated.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def spread(x, mass, step, size):
    """mass at the points x, put on the grid 0, step, 2 step, ... so that the mean is kept"""
    k = np.minimum(x / step, size - 1.000001)
    i = k.astype(np.int64)
    a = k - i
    return np.bincount(i, mass * (1 - a), size) + np.bincount(i + 1, mass * a, size + 1)[:size]


def parity(mu, nu, step):
    """law of |D| for the parity of two parts with the laws mu, nu of |D_i|"""
    size = max(len(mu), len(nu))
    x = np.arange(size) * step
    out = np.zeros(size)
    for i in np.nonzero(mu > 0)[0]:
        y = x[:len(nu)]
        lo = np.minimum(x[i], y)
        hi = np.maximum(x[i], y)
        # exact: D = lo + ln[(1 + e^{-(lo+hi)}) / (1 + e^{-(hi-lo)})]
        d = lo + np.log1p(np.exp(-(lo + hi))) - np.log1p(np.exp(-(hi - lo)))
        out += spread(np.maximum(d, 0.0), mu[i] * nu, step, size)
    return out


def to_h(mu, step):
    """h on the grid -N..N from the law of |D|; the point zero is counted once"""
    x = np.arange(len(mu)) * step
    half = mu / (2 * np.cosh(np.minimum(x / 2, 700)))
    return np.concatenate([half[:0:-1], [2 * half[0]], half[1:]])


def to_mu(h, step):
    n = len(h) // 2
    x = np.arange(n + 1) * step
    mu = 2 * np.cosh(np.minimum(x / 2, 700)) * h[n:]
    mu[0] = h[n]
    return mu


def trim(mu, eps=1e-40):
    k = np.nonzero(mu > eps)[0]
    return mu[:k[-1] + 1]


def numbers(mu, step, margins):
    """P, W, B from the law of |D| (cells are cut in the middle at the margin)"""
    x = np.arange(len(mu)) * step
    right = 1 / (1 + np.exp(-x))
    P = float((mu * (1 - right)).sum())
    out = []
    for g in margins:
        k = g / step
        i = int(round(k))
        c = np.zeros(len(mu))
        c[:min(i, len(mu))] = 1
        if i < len(mu):
            c[i] = 0.5
        W = P + float((mu * c * right).sum()) - 0.0
        B = P - float((mu * c * (1 - right)).sum())
        out.append((g, W / P, B / P))
    return P, out


def run(name, w1, w2, blocks, step=0.02, margins=(1, 2, 3, 4, 5, 6)):
    """blocks: list of ("rep", n) and ("par", m)"""
    a, b = int(round(w1 / step)), int(round(w2 / step))
    assert abs(a * step - w1) < 1e-9 and abs(b * step - w2) < 1e-9, "the ends have to be nodes of the grid"
    size = b + 2
    x = np.arange(size) * step
    mu = np.zeros(size)
    mu[a:b + 1] = 1.0
    if b > a:
        mu[a] = mu[b] = 0.5
    mu /= mu.sum()
    rows, d = [], 1
    p = 1 / (1 + np.exp(x))
    print("%s: flips with rates between %.3g and %.3g, mean %.4g" % (name, 1 / (1 + math.exp(w2)), 1 / (1 + math.exp(w1)), float((mu * p).sum())))
    for kind, n in blocks:
        if kind == "rep":
            h = to_h(mu, step)
            H = h
            for _ in range(n - 1):
                H = np.convolve(H, h)
            mu, d = trim(to_mu(H, step)), d * n
        else:
            M = mu
            for _ in range(n - 1):
                M = parity(M, mu, step)
            mu = trim(M)
        P, r = numbers(mu, step, margins)
        h = to_h(mu, step)
        c, one = len(h) // 2, int(round(1 / step))
        flat = [float(h[c + int(round(g / step))] / h[c]) if h[c] > 1e-3 * h.max() and c + int(round(g / step)) < len(h) else float("nan") for g in margins]
        var = float((h * ((np.arange(len(h)) - c) * step) ** 2).sum() / h.sum())
        rows.append({"after": "%s %d" % (kind, n), "d": d, "P": P, "total": float(mu.sum()), "width": math.sqrt(var), "Z": float(h.sum()), "h/h(0)": [None if y != y else y for y in flat],
                     "W/P/sqrt": [a / math.exp(g / 2) for g, a, b in r], "B/P*sqrt": [b * math.exp(g / 2) for g, a, b in r]})
        print("  after %s %d: d = %2d, P = %.3g, width of h %.2f, h(g)/h(0) %s" % (kind, n, d, P, math.sqrt(var), " ".join("%.3f" % y for y in flat)))
        print("      W/(P sqrt G) %s    B sqrt G/P %s" % (" ".join("%.3f" % y for y in rows[-1]["W/P/sqrt"]), " ".join("%.3f" % y for y in rows[-1]["B/P*sqrt"])))
        sys.stdout.flush()
    return {"name": name, "w": [w1, w2], "margins": list(margins), "rows": rows}


def shor(K, kind):
    """steps of Shor's code concatenated K - 1 times with itself, for one kind of flips"""
    steps = []
    for level in range(K):
        first_repetition = (level % 2 == 0) == (kind == "bit")
        for what in (("rep", "par") if first_repetition else ("par", "rep")):
            if steps and steps[-1][0] == what:
                steps[-1] = (what, steps[-1][1] * 3)
            else:
                steps.append((what, 3))
    return steps


if __name__ == "__main__":
    MK = [("rep", 3), ("par", 3)] * 3 + [("rep", 3)]
    out = {"levels": run("repetition and parity of three parts", 2.4, 3.9, MK),
           "shor": [dict(run("Shor's code, %d levels, %s flips" % (K, kind), 2.4, 3.9, shor(K, kind), step=0.02 if K < 5 else 0.05)["rows"][-1], K=K, kind=kind) for K in (1, 2, 3, 4, 5) for kind in ("bit", "phase")],
           "narrow": run("rates near 1 %: ln((1-p)/p) between 4.5 and 4.7", 4.5, 4.7, MK)["rows"][-1],
           "wider": run("rates near 1 %: ln((1-p)/p) between 4.2 and 5.0", 4.2, 5.0, MK)["rows"][-1],
           "equal": run("equal rates of 1 %", 4.6, 4.6, MK)["rows"][-1],
           "outside": run("parity of nine parts at every level, outside the condition of the theorem", 2.4, 3.9, [("rep", 3), ("par", 9)] * 3 + [("rep", 3)])["rows"][-1]}
    json.dump(out, open(os.path.join(HERE, "concatenated.json"), "w", encoding="utf-8"), indent=1, allow_nan=False, default=str)
