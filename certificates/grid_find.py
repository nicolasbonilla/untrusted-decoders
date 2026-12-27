#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grid_find.py -- makes the certificates for computations on a grid (verify_grid.py checks them; nothing in here has to be trusted).

    python grid_find.py KINDS_GRID.json CERTIFICATE_FOLDER KIND AXIS P S R|- OUT_FOLDER       KIND 0 or 1, AXIS across or layer; R = -: search the least one and add 0.01
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_grid as VG  # noqa: E402


class Table:
    def __init__(self, kinds, v, gap, axis, p, s, order):
        n = len(v)
        self.v, self.p, self.s, self.axis = v, float(p), float(s), axis
        neg = [v.index(tuple(-a for a in u)) for u in v]
        cls, c = [None] * n, 0
        for j in range(n):
            if cls[j] is None:
                cls[j] = cls[neg[j]] = c
                c += 1
        self.kinds = {}
        for k in kinds:
            self.kinds.setdefault(k[0], []).append(tuple(k[1:]))
        self.kinds = {e: VG.maximal(k) for e, k in self.kinds.items()}
        inside = [k for x in self.kinds.values() for k in x if all(k[:n]) and not k[n]]
        q = [max(k[j] for k in inside) * self.p / 15 for j in range(n)]
        self.W = [int(round(1000 * math.log((1 - q[cls.index(a)]) / q[cls.index(a)]))) for a in range(6)]
        self.side = min(self.W)
        self.A = order
        rule = VG.Rule(v, cls, self.W, order, gap)
        states = rule.words()[VG.K - 1]
        self.order = sorted(states, key=lambda z: (z[0], VG.FAR if z[1] is None else z[1]))
        at = {z: i for i, z in enumerate(self.order)}
        self.back = np.array([neg[z[0][-1] >> 1] for z in self.order])
        self.T = {}
        for e in (None,) + VG.NEAR:
            src, dst, let = [], [], []
            for i, z in enumerate(self.order):
                if z[1] is None:
                    end = VG.FAR if e is None else e
                    if e is not None and VG.crosses(z[0], e, v, gap):
                        continue
                else:
                    if (z[1] if z[1] in VG.NEAR else None) != e:
                        continue
                    end = z[1]
                for a, y in VG.goes_on(rule, z[0], end, states):
                    src.append(i); dst.append(at[y]); let.append(a)
            self.T[e] = tuple(np.array(x) for x in (src, dst, let))
        self.cls = cls

    def letters(self, r):
        w = np.array([self.W[c] for c in self.cls]) / 1000
        a = r ** -np.array([u[self.axis] for u in self.v], dtype=float)
        out = {}
        for e, kk in self.kinds.items():
            out[e] = []
            for k in kk:
                q = np.array(k[:12]) * self.p / 15
                J = np.zeros(24)
                J[0::2] = np.where(q > 0, np.exp(-self.s * w / 2) * a, 0)
                J[1::2] = q * np.exp(self.s * w / 2) * a
                out[e].append((np.array(k[:12]) > 0, J))
        return out

    def step(self, L, V, add=0.0):
        """largest over the kinds of the sum over the next steps"""
        N0 = len(self.order)
        N = np.zeros(N0)
        for e, (src, dst, let) in self.T.items():
            z = V[dst]
            for have, J in L[e]:
                b = np.bincount(src, weights=J[let] * z, minlength=N0)
                np.maximum(N, np.where(have[self.back], b, 0), out=N)
        return N

    def growth(self, r, rounds=400, tol=1e-6):
        L, V, old = self.letters(r), np.ones(len(self.order)), 0
        for _ in range(rounds):
            N = self.step(L, V)
            g = N.max()
            V = np.maximum(N / g, 1e-300)
            if abs(g - old) < tol:
                break
            old = g
        return g

    def fix(self, L, base, both, rounds=4000, tol=1e-9):
        """least solution of X = base + L X (both) or X = max(base, L X)"""
        X = base.copy()
        for _ in range(rounds):
            N = self.step(L, X) * (1 + 5e-6)                                                                   # room for the rounding of the letters
            Y = base + N if both else np.maximum(base, N)
            if np.max(np.abs(Y - X) / Y) < tol:
                return Y * (1 + 1e-8)
            X = Y
            if not np.isfinite(X).all() or X.max() > 1e9:
                return None
        return None


def main(a):
    t = time.time()
    M, cert, kind, across, p, s, r, out = json.load(open(a[1], encoding="utf-8")), a[2], int(a[3]), a[4], a[5], a[6], a[7], a[8]
    name = "stim_" + "ZX"[kind]
    v = [tuple(u) for u in json.load(open(os.path.join(cert, "kinds_%s.json" % name), encoding="utf-8"))["displacements"]]          # (row, column, layer)
    order = json.load(open(os.path.join(cert, "order_%s.json" % name), encoding="utf-8"))["order"]
    gap = 0 if kind == 0 else 1                                                                                # Z detectors: patches above each other; X detectors: side by side
    axis = 2 if across == "layer" else 1 - gap
    kinds = [tuple(k) for k in M["kinds"][str(kind)]]
    X = Table(kinds, v, gap, axis, p, s, order)
    g1 = X.growth(1.0)
    print("kind %d %s p = %s s = %s: %d states, kinds needed %s, weights %s, growth at r = 1: %.5f   %.0f s" % (kind, across, p, s, len(X.order), {e: len(k) for e, k in X.kinds.items()}, X.W, g1, time.time() - t), flush=True)
    if g1 >= 1:
        return
    if r == "-":
        lo, hi = 0.05, 1.0
        while hi - lo > 0.002:
            m = (lo + hi) / 2
            lo, hi = (lo, m) if X.growth(m, tol=1e-5) < 1 else (m, hi)
        r = "%.3f" % (math.ceil((hi + 0.01) * 200) / 200)
        print("    least r about %.3f, taken %s   %.0f s" % (hi, r, time.time() - t), flush=True)
    one, fast = X.letters(1.0), X.letters(float(r))
    T = X.fix(one, np.ones(len(X.order)) * (1 + 1e-6), True)
    V = X.fix(fast, T, False)
    U = X.fix(one, V * (1 + 1e-6), True)
    assert T is not None and V is not None and U is not None, "no table"
    w = lambda x: [max(int(math.ceil(z * VG.V1)) + 2, 1) for z in x]                                           # noqa: E731
    f = os.path.join(out, "grid_%d_%s_%s.json" % (kind, across, p))
    c = {"name": "%s detectors, %s" % ("ZX"[kind], across), "p": p, "s": s, "r": r, "displacements": v, "gap": gap, "axis": axis, "kinds": kinds, "weights": X.W, "side_weight": X.side, "order": X.A, "C": "99999999", "T": w(T), "V": w(V), "U": w(U)}
    json.dump(c, open(f, "w", encoding="utf-8"))
    print("    largest T %.2f V %.2f U %.2f   %.0f s" % (T.max(), V.max(), U.max(), time.time() - t), flush=True)
    _n, C = VG.check(f, quiet=True)
    c["C"] = "%.3f" % (math.ceil(float(sum(C)) * 1000 + 1e-6) / 1000)
    json.dump(c, open(f, "w", encoding="utf-8"))
    print("    C = %s (side %.3f, loops %.3f), %d inequalities   %.0f s" % (c["C"], C[0], C[1], _n, time.time() - t), flush=True)


if __name__ == "__main__":
    main(sys.argv)
