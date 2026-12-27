#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bulk_memory.py -- how far does the explicit bound reach?  Growth of the walks of explicit_bound.py in the translation-invariant interior.

plain K     walks that never return to a detector within K steps (every simple path is one).
minimal K   only paths that cannot be shortened are needed.  Give every edge the cost w_e if it is not a fault and -w_e if it is.  If a
            wrong answer passes the check there is a simple path between the sides of cost at most g; take one with the fewest edges.  If
            two of its detectors are joined by an edge h that is not on it, the piece between them costs less than h does, at most w_h:
            otherwise h would shorten the path without raising its cost above g.  So the sum runs over walks together with the
            faults on them, and leaves out every piece of at most K steps that closes a loop or that an edge would shorten.
Weights of a step at tilt s: not a fault (1 - p) exp(-s w/2), a fault p exp(s w/2); the bound is exp(s g/2) times the sum.

    python bulk_memory.py KMAX OUT [P ...]
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import explicit_bound as EB  # noqa: E402


class Bulk(object):
    def __init__(self, steps, ax, K, minimal):
        self.D = np.rint(np.array([s[0] for s in steps]) * 2).astype(np.int64)
        self.p = np.array([s[1] for s in steps])
        self.w = np.log((1 - self.p) / self.p)
        self.n, self.K, self.minimal = len(steps), K, minimal
        self.x = self.D[:, ax] / np.abs(self.D[:, ax]).max()
        self.q = 2 * self.n if minimal else self.n                                   # letters: step, or step and fault
        self.build()

    def split(self, a):
        return (a // 2, a % 2) if self.minimal else (a, np.zeros_like(a))

    def allowed(self, T):
        """T (N, m) letters: may the whole piece of m steps stand on the path?"""
        s, f = self.split(T)
        disp = self.D[s].sum(axis=1)
        ok = (disp != 0).any(axis=1)
        if self.minimal:
            cost = (self.w[s] * (1 - 2 * f)).sum(axis=1)
            for h in range(self.n):
                ok &= ~((disp == self.D[h]).all(axis=1) & (cost >= self.w[h] - 1e-9))
        return ok

    def build(self):
        q = self.q
        V = np.arange(q)[:, None]
        codes = np.arange(q)
        for m in range(2, self.K + 1):
            N = len(V)
            if N * q > 4.0e7:
                raise SystemExit("too many states")
            T = np.concatenate([np.repeat(V, q, axis=0), np.tile(np.arange(q), N)[:, None]], axis=1)
            suf = np.zeros(len(T), dtype=np.int64)
            for j in range(1, m):
                suf = suf * q + T[:, j]
            at = np.minimum(np.searchsorted(codes, suf), len(codes) - 1)
            ok = codes[at] == suf
            idx = np.flatnonzero(ok)
            idx = idx[self.allowed(T[idx])]
            if m == self.K:
                self.src, self.dst, self.last = idx // q, at[idx], T[idx, -1]
                self.states = N
                return
            V = T[idx]
            codes = np.zeros(len(V), dtype=np.int64)
            for j in range(m):
                codes = codes * q + V[:, j]                                          # (sorted, because V was built in order)

    def growth(self, kappa, s=1.0, rounds=400, tol=1e-7):
        st, f = self.split(np.arange(self.q))
        if self.minimal:
            c = np.where(f == 1, self.p[st] * np.exp(s * self.w[st] / 2), (1 - self.p[st]) * np.exp(-s * self.w[st] / 2))
        else:
            c = (1 - self.p) * np.exp(-s * self.w / 2) + self.p * np.exp(s * self.w / 2)
        c = c * np.exp(kappa * self.x[st])
        y, old = np.ones(self.states), 0.0
        k = c[self.last]
        for r in range(rounds):
            z = np.bincount(self.dst, weights=y[self.src] * k, minlength=self.states)
            g = z.sum() / y.sum()
            y = z / z.sum()
            if r > 8 and abs(g - old) < tol * g:
                break
            old = g
        return float(g)

    def best(self, kappa):
        """least growth over the tilt s"""
        if not self.minimal:
            return self.growth(kappa), 1.0
        lo, hi = 0.6, 1.3
        phi = (math.sqrt(5) - 1) / 2
        a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
        fa, fb = self.growth(kappa, a), self.growth(kappa, b)
        for _ in range(9):
            if fa < fb:
                hi, b, fb = b, a, fa
                a = hi - phi * (hi - lo)
                fa = self.growth(kappa, a)
            else:
                lo, a, fa = a, b, fb
                b = lo + phi * (hi - lo)
                fb = self.growth(kappa, b)
        return (fa, a) if fa < fb else (fb, b)

    def decay(self):
        g0, s0 = self.best(0.0)
        if g0 >= 1:
            return g0, s0, None
        lo, hi = 0.0, 4.0
        for _ in range(14):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if self.growth(m, s0) < 1 else (lo, m)
        return g0, s0, math.exp(-lo)


def main(argv):
    kmax, out = int(argv[1]), []
    ps = [float(x) for x in argv[3:]] or [0.001, 0.0015, 0.002, 0.0025]
    for p in ps:
        steps, ax = EB.bulk(p, "X")
        for minimal in (False, True):
            for K in range(2, kmax + 1):
                if minimal and K < 3:
                    continue
                b = Bulk(steps, ax, K, minimal)
                g, s, dec = b.decay()
                row = {"p": p, "kind": "minimal" if minimal else "plain", "K": K, "states": int(b.states), "growth": g, "tilt": s, "decay_per_step": dec}
                out.append(row)
                print("p=%.3f%% %-7s K=%d states %7d growth %.4f tilt %.3f decay per step %s" % (100 * p, row["kind"], K, b.states, g, s, "-" if dec is None else "%.4f" % dec), flush=True)
        with open(argv[2], "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv)
