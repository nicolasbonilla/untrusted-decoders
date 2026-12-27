#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
list_law.py -- the sum of the proof as a function of the margin, S(t) = sum of pi_L(A) over all pairs (L, A) with c_A(L) <= t, computed without sampling.

The list of exact_draw.py (walks from side to side with marked faults) has the generating function  Z(z) = sum of pi_L(A) exp(-z c),  which a linear system gives for every complex z.  The margin is
then a Fourier variable,

     S(t) = 1/(2 pi) * integral over theta of  Z(s + i theta) exp((s + i theta) t) K(s + i theta),      K(z) = 1/z, or h / (2 sinh(h z / 2)) if the weights are multiples of h (t in the middle of two values),

and the size of Z(s + i theta) says which waves the law of the costs has, R(theta) = |Z(s + i theta)| / Z(s).  R(theta) falls exponentially with the distance for every theta that is not a common
period of all closed walks: this is how the steps of a law with few different weights disappear.

Job task, kind "waves": tag, points ("code", "d", "T", "basis", "p", "unit", optional "top", "step"), workers.  Output <tag>_list.json: theta, Z (real and imaginary part), and S at the ends of the bins.

    python list_law.py test          distance 3: S against the list written out, and against the drawn pairs
    python list_law.py one '{"code": "ours", ...}' OUT.json
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import exact_draw as ED                                                                # noqa: E402


class Sums(object):
    """Z(s + i theta) for many theta at once"""

    def __init__(self, M, s=0.5, plain=False):
        A = ED.Walks(M, 0.0, (s,))
        self.s, self.real, self.states = s, A.Z, A.states
        cost = np.where(A.bit == 1, -M.w[A.edge], M.w[A.edge]) if plain else A.cost            # plain: the weights of the check, without what breaks ties
        self.share, self.cost = np.where(A.bit == 1, M.p[A.edge], 1 - M.p[A.edge]), cost
        self.first, self.last, self.end = A.first, A.last, A.end.astype(float)
        self.begin = np.flatnonzero(A.x[A.first] == A.S0)
        self.P = sp.csr_matrix((np.ones(len(A.to)), A.to, A.ptr), shape=(A.states, A.states))
        self.rounds = A.rounds
        del A

    def at(self, theta, small=1e-11, most=6000):
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        let = self.share[:, None] * np.exp(-(self.s + 1j * theta[None, :]) * self.cost[:, None])
        L, b = let[self.last], self.begin
        h = let[self.first[b]] * L[b]
        end = np.repeat(self.end[:, None], len(theta), axis=1).astype(complex)
        V, Z, calm = end.copy(), None, 0
        for it in range(most):
            V = end + self.P @ (L * V)
            Y = (h * V[b]).sum(axis=0)
            if Z is not None:
                calm = calm + 1 if np.abs(Y - Z).max() < small * self.real else 0
                if calm > 12 and it > 40:                                                      # walks of one more step add nothing any more
                    return Y
            Z = Y
        raise SystemExit("the sum over all paths does not converge: stop")


def curve(theta, Z, s, t, h=None):
    """S(t) from Z on an even grid of theta >= 0 (the first one is 0)"""
    z = s + 1j * theta
    K = 1 / z if h is None else h / (2 * np.sinh(h * z / 2))
    c = np.full(len(theta), 2.0)
    c[0] = 1.0
    if h is not None and abs(theta[-1] - math.pi / h) < 1e-9:
        c[-1] = 1.0
    step = theta[1] - theta[0]
    q = c * Z * K
    return np.array([float((q * np.exp(z * x)).sum().real) for x in np.atleast_1d(t)]) * step / (2 * math.pi)


def point(pt, log=print, wide=250.0, batch=8):
    t0 = time.time()
    M = ED.Exact(pt)
    h = pt.get("unit")
    A = Sums(M, plain=h is not None)
    if h:
        n = int(math.ceil(math.pi / h * wide / (2 * math.pi)))
        theta = np.arange(n + 1) * (math.pi / h) / n
        t = np.arange(-int(2 * pt["d"] / (2 * h)) - 4, int(2 * pt["d"] / (2 * h)) + 4) * h + h / 2
    else:
        theta = np.arange(int(pt.get("top", 16.0) * wide / (2 * math.pi)) + 1) * 2 * math.pi / wide
        t = (np.arange(-32 * (pt["d"] + 2), 32 * (pt["d"] + 2)) + .5) / 32
    Z = np.concatenate([A.at(theta[i:i + batch]) for i in range(0, len(theta), batch)])
    S = curve(theta, Z, A.s, t, h)
    log("list %s d=%d p=%g: %d states, %d values of theta, S(0) %.5g, %.0f s" % (pt["code"], pt["d"], pt["p"], A.states, len(theta), float(np.interp(0, t, S)), time.time() - t0))
    return dict(pt, s=A.s, states=A.states, theta=theta.tolist(), Z=[Z.real.tolist(), Z.imag.tolist()], t=t.tolist(), S=S.tolist(), seconds=time.time() - t0)


def _work(a):
    i, pt = a
    return i, point(pt, log=lambda *_: None)


def run(job, task, out_dir, log=print):
    t0, path = time.time(), os.path.join(out_dir, "%s_list.json" % task["tag"])
    out = [None] * len(task["points"])
    with mp.get_context("spawn").Pool(task.get("workers", 4), maxtasksperchild=1) as pool:
        for i, r in pool.imap_unordered(_work, list(enumerate(task["points"]))):
            out[i] = r
            json.dump({"points": [q for q in out if q], "complete": all(q is not None for q in out), "seconds": time.time() - t0}, open(path, "w", encoding="utf-8"))
            log("list %s d=%d p=%g: %d states, %.0f s" % (r["code"], r["d"], r["p"], r["states"], r["seconds"]))
    return {"files": [os.path.basename(path)]}


def test():
    """the sum by the Fourier integral against drawn pairs of the same list (the number of pairs with a cost up to t, each with its weight)"""
    ok = True
    for pt in ({"code": "ours", "d": 3, "T": 3, "basis": "X", "p": 0.002, "unit": 0.5}, {"code": "stim", "d": 3, "T": 3, "basis": "Z", "p": 0.002}, {"code": "ours", "d": 5, "T": 5, "basis": "Z", "p": 0.001, "unit": 0.5}, {"code": "stim", "d": 5, "T": 5, "basis": "X", "p": 0.001}):
        r = point(pt)
        M = ED.Exact(pt)
        t, S = np.array(r["t"]), np.array(r["S"])
        G = float(pt["d"])
        A = ED.Walks(M, G, (0.4,))
        rng, pairs, c = np.random.default_rng(3), 4000000, []
        for _ in range(20):
            row, e, b, n = A.draw(pairs // 20, rng)
            c.append(np.bincount(row, weights=np.where(b == 1, -M.w[e], M.w[e]), minlength=n))
        c = np.concatenate(c)
        dev, line = [], []
        for x in (-2.25, .25, 2.25, G - .25) if "unit" in pt else (-2.015625, .015625, 2.015625, G - .234375):
            k = int((c <= x).sum())
            a, b = float(S[np.argmin(np.abs(t - x))]), k * A.scale / pairs
            dev.append((b - a) / (b / math.sqrt(max(k, 1))))
            line.append("S(%.3f) %.5g / %.5g" % (x, a, b))
        good = max(map(abs, dev)) < 4
        ok &= good
        print("   walks that cross themselves are in the first number and not in the second; sum / drawn:", "; ".join(line), "| standard errors", " ".join("%.1f" % z for z in dev))
    print("OK" if ok else "LOOK")


if __name__ == "__main__":
    if sys.argv[1:2] == ["test"]:
        test()
    elif sys.argv[1:2] == ["one"]:
        json.dump(point(json.loads(sys.argv[2])), open(sys.argv[3], "w", encoding="utf-8"))
