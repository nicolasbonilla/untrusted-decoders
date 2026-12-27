#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
price_exact.py -- the price of an untrusted decoder when the check knows the EXACT odds of the two answers, and when it knows only the lightest
explanation of each.  Rotated surface code of distance d, independent bit flips with probability p, perfect parity checks.  The two classes of
errors are summed exactly (a sum over the (d^2 - 1)/2 generators, one spin each, with a transfer matrix) and, on the same shots, minimised exactly.

D = ln(probability of the right class / of the wrong class), or the difference of the two least weights.  With the exact odds the density of D obeys
f(-x) = exp(-x) f(x), so the slope is a = 1 and nothing is fitted.

    python price_exact.py D P SPREAD SHOTS SEED OUT      (SPREAD: the rate of every qubit is P exp(SPREAD x), x normal, the same in all shots)
"""
import json
import math
import sys
import time

import numpy as np

G = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]


def spins(d):
    """qubits (r, c); the generators of one kind sit on the plaquettes (i, j), corners (i-1..i, j-1..j), i + j even, and of the boundary only those
    at the top and at the bottom.  Returns for every qubit the one or two generators it touches, and a representative of the logical operator."""
    index, touch = {}, {(r, c): [] for r in range(d) for c in range(d)}
    for i in range(d + 1):
        for j in range(d + 1):
            corners = [(r, c) for r in (i - 1, i) for c in (j - 1, j) if 0 <= r < d and 0 <= c < d]
            if (i + j) % 2 or len(corners) < 2:
                continue
            if len(corners) == 2 and i not in (0, d):
                continue
            index[(i, j)] = len(index)
            for q in corners:
                touch[q].append((i, j))
    assert len(index) == (d * d - 1) // 2 and all(1 <= len(t) <= 2 for t in touch.values())
    logical = [(r, 0) for r in range(d)]                                              # commutes with the generators of the other kind
    other = [(i, j) for i in range(d + 1) for j in range(d + 1) if (i + j) % 2 == 1]
    for i, j in other:
        corners = [(r, c) for r in (i - 1, i) for c in (j - 1, j) if 0 <= r < d and 0 <= c < d]
        if len(corners) == 4 or (len(corners) == 2 and j in (0, d)):
            assert sum(q in logical for q in corners) % 2 == 0
    return index, touch, logical


def classes(E, d, rate, exact_too=True, least_too=True):
    """E: shots x d x d error bits, rate: d x d probabilities known to the check.  Returns ln Z of the two classes and their least weights"""
    index, touch, logical = spins(d)
    order = sorted(touch)
    last = {}
    for k, q in enumerate(order):
        for v in touch[q]:
            last[v] = k
    n, out = len(E), []
    for cls in (0, 1):
        F = E.astype(np.int64)
        if cls:
            for r, c in logical:
                F[:, r, c] ^= 1
        for exact in (True, False):
            if not (exact_too if exact else least_too):
                out.append(None)
                continue
            act, T, scale = [], (np.ones((n, 1)) if exact else np.zeros((n, 1))), np.zeros(n)
            for k, q in enumerate(order):
                w = math.log((1 - rate[q]) / rate[q])
                for v in touch[q]:
                    if v not in act:                                                  # a new spin is the highest bit
                        act.append(v)
                        T = np.concatenate((T, T), axis=1)
                idx = np.arange(T.shape[1])
                bits = np.zeros(T.shape[1], dtype=np.int64)
                for v in touch[q]:
                    bits ^= (idx >> act.index(v)) & 1
                if exact:
                    T *= np.stack((np.where(bits == 1, math.exp(-w), 1.0), np.where(bits == 0, math.exp(-w), 1.0)))[F[:, q[0], q[1]]]
                else:
                    T += np.stack((np.where(bits == 1, w, 0.0), np.where(bits == 0, w, 0.0)))[F[:, q[0], q[1]]]
                for v in list(touch[q]):
                    if last[v] == k:
                        pos = act.index(v)
                        T = T.reshape(n, -1, 2, 1 << pos)
                        T = (T[:, :, 0] + T[:, :, 1] if exact else np.minimum(T[:, :, 0], T[:, :, 1])).reshape(n, -1)
                        act.pop(pos)
                if exact and (k % d == d - 1):
                    m = T.max(axis=1)
                    T /= m[:, None]
                    scale += np.log(m)
            assert T.shape[1] == 1
            out.append(scale + np.log(T[:, 0]) if exact else T[:, 0])
    return out


def main(a):
    d, p, spread, shots, seed, path = int(a[1]), float(a[2]), float(a[3]), int(a[4]), int(a[5]), a[6]
    rate = np.minimum(p * np.exp(spread * np.random.default_rng([20261224, d]).standard_normal((d, d))), 0.4)
    rng = np.random.default_rng([20261224, d, int(round(p * 1e6)), int(round(spread * 100)), seed])
    t = time.time()
    D, M = [], []
    left = shots
    while left:
        n = min(left, 4000)
        E = (rng.random((n, d, d)) < rate[None]).astype(np.uint8)
        z0, w0, z1, w1 = classes(E, d, rate)
        D.append(z0 - z1)
        M.append(w1 - w0)
        left -= n
    D, M = np.concatenate(D), np.concatenate(M)
    r = {"d": d, "p": p, "spread": spread, "shots": shots, "seconds": round(time.time() - t, 1)}
    post = 1 / (1 + np.exp(np.abs(D)))                                                # exact probability that the likelier class is wrong
    P = post.mean()
    r["exact"] = {"wrong_counted": float((D < 0).mean()), "wrong": float(P), "price": {}, "error": {}, "beyond": {}}
    for g in G:
        open_ = np.abs(D) <= g
        w = np.where(open_, 1.0, post)
        W = w.mean()
        r["exact"]["price"][str(g)] = float(W / P)
        r["exact"]["error"][str(g)] = float(np.std(w - W / P * post) / math.sqrt(shots) / P)
        r["exact"]["beyond"][str(g)] = float((np.where(open_, 0, post)).mean() / P)
    PM = (M < -1e-9).mean() + 0.5 * (np.abs(M) < 1e-9).mean()
    r["lightest"] = {"wrong": float(PM), "price": {str(g): float((M <= g + 1e-9).mean() / PM) for g in G}}
    print(json.dumps(r))
    open(path, "a", encoding="utf-8").write(json.dumps(r) + "\n")
    np.savez_compressed(path.replace(".jsonl", "_%d.npz" % seed), exact=D.astype(np.float32), lightest=M.astype(np.float32))


if __name__ == "__main__":
    main(sys.argv)
