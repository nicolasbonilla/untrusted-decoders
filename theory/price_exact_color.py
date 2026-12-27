#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
price_exact_color.py -- the square-root law in a code without a decoding graph: triangular 6.6.6 color code, independent bit flips, perfect checks,
exact odds of the two answers (sum over all products of the (n - 1)/2 generators, one spin each, eliminated qubit by qubit).  No number is fitted:
with exact odds the slope is one and the price of an untrusted decoder should tend to exp(g / 2).

    python price_exact_color.py D P SPREAD SHOTS SEED OUT      (SPREAD: the rate of every qubit is P exp(SPREAD x), x normal)
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import other_codes as OC  # noqa: E402

G = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]


def order_of(d):
    """qubits row by row, as colour_code numbers them"""
    return None


def log_sums(E, H, L, rate):
    """ln of the probability of the class of E and of the class of E + L (up to a common factor); E shots x n"""
    n_q = H.shape[1]
    touch = [np.flatnonzero(H[:, q]).tolist() for q in range(n_q)]
    last = {}
    for k in range(n_q):
        for v in touch[k]:
            last[v] = k
    n, out, width = len(E), [], 0
    for cls in (0, 1):
        F = E.astype(np.int64) ^ (cls * L.astype(np.int64))[None, :]
        act, T, scale = [], np.ones((n, 1)), np.zeros(n)
        for k in range(n_q):
            w = math.log((1 - rate[k]) / rate[k])
            for v in touch[k]:
                if v not in act:
                    act.append(v)
                    T = np.concatenate((T, T), axis=1)
            width = max(width, len(act))
            idx = np.arange(T.shape[1])
            bits = np.zeros(T.shape[1], dtype=np.int64)
            for v in touch[k]:
                bits ^= (idx >> act.index(v)) & 1
            T *= np.stack((np.where(bits == 1, math.exp(-w), 1.0), np.where(bits == 0, math.exp(-w), 1.0)))[F[:, k]]
            for v in list(touch[k]):
                if last[v] == k:
                    pos = act.index(v)
                    T = T.reshape(n, -1, 2, 1 << pos)
                    T = (T[:, :, 0] + T[:, :, 1]).reshape(n, -1)
                    act.pop(pos)
            if k % 10 == 9:
                m = T.max(axis=1)
                T /= m[:, None]
                scale += np.log(m)
        assert T.shape[1] == 1
        out.append(scale + np.log(T[:, 0]))
    return out[0], out[1], width


def brute(E, H, L, rate):
    """the same by listing all products (small codes)"""
    w = np.log((1 - rate) / rate)
    r = len(H)
    combos = ((np.arange(1 << r)[:, None] >> np.arange(r)) & 1) @ H.astype(np.int64) & 1
    out = []
    for cls in (0, 1):
        F = E.astype(np.int64) ^ (cls * L.astype(np.int64))[None, :]
        out.append(np.log(np.exp(-((F[:, None, :] ^ combos[None]) * w).sum(axis=2)).sum(axis=1)))
    return out


def main(a):
    d, p, spread, shots, seed, path = int(a[1]), float(a[2]), float(a[3]), int(a[4]), int(a[5]), a[6]
    H = OC.colour_code(d)[0]
    n_q = H.shape[1]
    L = np.ones(n_q, dtype=np.uint8)                                                  # all qubits: commutes with every check, n is odd
    assert not ((H.astype(int) @ L.astype(int)) & 1).any() and n_q % 2 == 1
    rate = np.minimum(p * np.exp(spread * np.random.default_rng([20261224, 7, d]).standard_normal(n_q)), 0.4)
    rng = np.random.default_rng([20261224, 7, d, int(round(p * 1e6)), int(round(spread * 100)), seed])
    if d <= 5:
        E = (rng.random((50, n_q)) < 0.3).astype(np.uint8)
        x, y = log_sums(E, H, L, rate)[:2], brute(E, H, L, rate)
        assert np.allclose(x[0] - x[1], y[0] - y[1], atol=1e-9), "the elimination disagrees with the list"
    t, D, left, width = time.time(), [], shots, 0
    while left:
        n = min(left, 4000)
        z0, z1, width = log_sums((rng.random((n, n_q)) < rate[None]).astype(np.uint8), H, L, rate)
        D.append(z0 - z1)
        left -= n
    D = np.concatenate(D)
    np.savez_compressed(path.replace(".jsonl", "_%d.npz" % seed), exact=D.astype(np.float32))
    post = 1 / (1 + np.exp(np.abs(D)))
    P = post.mean()
    r = {"code": "color", "d": d, "n": n_q, "p": p, "spread": spread, "shots": shots, "width": width, "seconds": round(time.time() - t, 1), "wrong": float(P), "wrong_counted": float((D < 0).mean()),
         "price": {str(g): float(np.where(np.abs(D) <= g, 1, post).mean() / P) for g in G}, "lost": {str(g): float(np.where(np.abs(D) <= g, 0, post).mean() / P) for g in G}}
    print(json.dumps(r))
    open(path, "a", encoding="utf-8").write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main(sys.argv)
