#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exact_odds.py -- the price of an untrusted decoder when the check knows the EXACT odds of the two answers: rotated surface codes and triangular 6.6.6 color codes,
independent bit flips with a rate of its own for every qubit, perfect checks.  The probabilities of the two classes of errors are sums over all products of the
generators of one kind (one spin each), carried out with a transfer matrix.  Every run contributes its exact probabilities:  D = ln(class of the error / other class),
q = 1/(1 + exp|D|) is the probability that the likelier class is wrong,

    reference: q        worst decoder behind the margin g: 1 if |D| <= g, else q        best decoder: 0 if |D| <= g, else q.

Sums are stored for blocks of runs, so that errors of all ratios can be found afterwards.  Rates: p exp(SPREAD x), x normal, at most 0.4, a new draw of all
rates for every DRAW; the same x for every p.

Job task, kind "exact": tag, points [[code, d, p, spread, draws, runs of every draw], ...], workers, seed, limit_s, blocks.
    python exact_odds.py test
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

G = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]


def surface(d):
    """generators of one kind (rows) and a logical operator of the other kind of question, qubits row by row"""
    rows = []
    for i in range(d + 1):
        for j in range(d + 1):
            c = [(r, s) for r in (i - 1, i) for s in (j - 1, j) if 0 <= r < d and 0 <= s < d]
            if (i + j) % 2 or len(c) < 2 or (len(c) == 2 and i not in (0, d)):
                continue
            v = np.zeros(d * d, dtype=np.uint8)
            v[[r * d + s for r, s in c]] = 1
            rows.append(v)
    L = np.zeros(d * d, dtype=np.uint8)
    L[::d] = 1                                                                       # one column
    assert len(rows) == (d * d - 1) // 2
    return np.array(rows), L


def color(d):
    """triangular 6.6.6 color code: generators and all qubits as the logical operator"""
    w = d + (d - 1) // 2
    cells = [(x, y) for y in range(w) for x in range(w - y)]
    data = {c: i for i, c in enumerate(c for c in cells if (c[0] + 2 * c[1]) % 3 != 2)}
    rows = []
    for x, y in cells:
        if (x + 2 * y) % 3 == 2:
            v = np.zeros(len(data), dtype=np.uint8)
            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)):
                if (x + a, y + b) in data:
                    v[data[(x + a, y + b)]] = 1
            rows.append(v)
    n = len(data)
    assert n == (3 * d * d + 1) // 4 and len(rows) == (n - 1) // 2
    return np.array(rows), np.ones(n, dtype=np.uint8)


class Code(object):
    def __init__(self, name, d):
        self.S, self.L = (surface if name == "surface" else color)(d)
        self.n = self.S.shape[1]
        touch = [np.flatnonzero(self.S[:, q]).tolist() for q in range(self.n)]
        last = {v: k for k in range(self.n) for v in touch[k]}
        act, self.plan, self.width = [], [], 0
        for k in range(self.n):                                                      # what happens at every qubit: new spins, parity pattern, spins summed
            new = [v for v in touch[k] if v not in act]
            act += new
            self.width = max(self.width, len(act))
            idx = np.arange(1 << len(act))
            bits = np.zeros(len(idx), dtype=np.int64)
            for v in touch[k]:
                bits ^= (idx >> act.index(v)) & 1
            out = []
            for v in touch[k]:
                if last[v] == k:
                    out.append(act.index(v))
                    act.pop(out[-1])
            self.plan.append((len(new), bits == 1, out))

    def doubts(self, E, rate):
        """ln of the probability of the class of E over that of the class of E + L, for every row of E"""
        z = []
        for c in (0, 1):
            F, T, s = E ^ (c * self.L)[None], np.ones((len(E), 1)), np.zeros(len(E))
            for k, (new, odd, out) in enumerate(self.plan):
                for _ in range(new):
                    T = np.concatenate((T, T), axis=1)
                x = rate[k] / (1 - rate[k])
                T *= np.stack((np.where(odd, x, 1.0), np.where(odd, 1.0, x)))[F[:, k]]
                for pos in out:
                    T = T.reshape(len(E), -1, 2, 1 << pos)
                    T = (T[:, :, 0] + T[:, :, 1]).reshape(len(E), -1)
                if k % 10 == 9 or k == self.n - 1:
                    m = T.max(axis=1)
                    T /= m[:, None]
                    s += np.log(m)
            assert T.shape[1] == 1
            z.append(s + np.log(T[:, 0]))
        return z[0] - z[1]


def rates(name, d, p, spread, draw):
    n = d * d if name == "surface" else (3 * d * d + 1) // 4
    x = np.random.default_rng([20261224, 11, 1 if name == "surface" else 2, d, draw]).standard_normal(n)
    return np.minimum(p * np.exp(spread * x), 0.4)


_C = {}


def _work(a):
    i, draw, name, d, p, spread, runs, seed = a
    if (name, d) not in _C:
        _C.clear()
        _C[name, d] = Code(name, d)
    code, r, t = _C[name, d], rates(name, d, p, spread, draw), time.time()
    rng = np.random.default_rng([seed, i, draw])
    part = max(50, min(4000, (1 << 25) >> code.width))
    q, w, b, left, n = 0.0, np.zeros(len(G)), np.zeros(len(G)), runs, 0
    while left > 0:
        k = min(left, part)
        D = np.abs(code.doubts((rng.random((k, code.n)) < r[None]).astype(np.int64), r))
        e = 1 / (1 + np.exp(D))
        q += float(e.sum())
        for j, g in enumerate(G):
            o = D <= g
            w[j] += float(np.where(o, 1.0, e).sum())
            b[j] += float(np.where(o, 0.0, e).sum())
        left -= k
        n += k
    return i, draw, n, q, w.tolist(), b.tolist(), time.time() - t


def run(job, task, out_dir, log=print):
    t0, limit, jobs = time.time(), task.get("limit_s", 36000), []
    for i, (name, d, p, spread, draws, runs) in enumerate(task["points"]):
        blocks = task.get("blocks", 40)
        for k in range(blocks):
            for draw in range(draws):
                jobs.append(((k + 0.5) / blocks, i, draw, name, d, p, spread, int(math.ceil(runs / blocks)), task["seed"] + k))
    jobs.sort()
    res = {"margins": G, "complete": False,
           "points": [{"code": c, "d": d, "p": p, "spread": s, "draws": [{"blocks": []} for _ in range(n)]} for c, d, p, s, n, _r in task["points"]]}
    path, last, done = os.path.join(out_dir, "%s_exact.json" % task["tag"]), time.time(), 0

    def save(end):
        res["complete"], res["seconds"] = end, time.time() - t0
        json.dump(res, open(path, "w", encoding="utf-8"))
    with mp.get_context("spawn").Pool(task.get("workers", 4)) as pool:
        for i, draw, n, q, w, b, sec in pool.imap_unordered(_work, [j[1:] for j in jobs]):
            res["points"][i]["draws"][draw]["blocks"].append([n, q, w, b, round(sec, 2)])
            done += 1
            if time.time() - last > 120:
                save(False); last = time.time()
                log("exact: %d of %d blocks, %.0f s" % (done, len(jobs), time.time() - t0))
            if time.time() - t0 > limit:
                log("exact: time is up after %d of %d blocks" % (done, len(jobs)))
                pool.terminate()
                break
    save(done == len(jobs))
    return path


def test():
    """against a list of all products of the generators"""
    rng = np.random.default_rng(1)
    for name, d in (("surface", 3), ("color", 3), ("color", 5)):
        c, r = Code(name, d), rates(name, d, 0.05, 0.5, 0)
        E = (rng.random((40, c.n)) < 0.3).astype(np.int64)
        all_ = ((np.arange(1 << len(c.S))[:, None] >> np.arange(len(c.S))) & 1) @ c.S.astype(np.int64) & 1
        w = np.log((1 - r) / r)
        z = [np.log(np.exp(-(((E ^ (k * c.L)[None])[:, None, :] ^ all_[None]) * w).sum(axis=2)).sum(axis=1)) for k in (0, 1)]
        assert np.allclose(c.doubts(E, r), z[0] - z[1], atol=1e-9)
        print("%s code, distance %d: equal to the sum over all %d products; width %d" % (name, d, len(all_), c.width))
    for name, d, n in (("surface", 5, 20000), ("surface", 9, 8000), ("surface", 13, 4000), ("surface", 17, 1500), ("color", 5, 20000), ("color", 9, 4000), ("color", 13, 600)):
        _C[name, d] = Code(name, d)
        t = time.time()
        i, draw, n, q, w, b, sec = _work((0, 0, name, d, 0.05, 0.5, n, 5))
        print(name, d, "width %d  P %.4g  W/P at e^3 %.3f  B/P %.3f   %.3f ms for a run" % (_C[name, d].width, q / n, w[4] / q, b[4] / q, 1000 * (time.time() - t) / n))


if __name__ == "__main__":
    test()
