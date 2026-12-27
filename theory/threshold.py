#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
threshold.py -- a noise strength below which the error of EVERY decoder behind the check falls exponentially with the distance, for all distances
and all numbers of rounds at once (Theorem 5).

The check uses everywhere the weights of the interior, w_c = ln((1 - p_c)/p_c) for an edge of displacement c, rounded to 1e-6.  By Theorem
thm:explicit it is enough to bound the sum over walks between the sides, together with the faults on them, that hold no piece of at most K
steps which an edge would shorten.  A CERTIFICATE is a table V > 0 of one number per state (the last K - 1 steps with their fault bits) such
that at every detector, whatever its surroundings,

    sum over the allowed next steps of  letter * exp(kappa * advance) * V(new state)  <=  growth * V(state),      growth < 1.

The surroundings of a detector are the steps that exist there and their probabilities: 12 in the interior, fewer at the edges of the patch and in
the first and last rounds, where some probabilities are larger.  Up to d = 13 all of them are collected from the circuits themselves; from some size
on nothing new appears, because the patch and the circuit repeat.  threshold_check.py shows that a finite patch has no displacement that the
interior does not have, and that no edge is missing between two detectors that the interior would join.

    python threshold.py find  K P [BASIS]            least growth over the tilt s, no decay asked for (kappa = 0)
    python threshold.py prove K P OUT [BASIS]        largest decay with a certificate, constants for all d and T; -> OUT (json line)
    python threshold.py check 3 P D T OUT            the sum itself on one patch against the bound for all distances in OUT
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bulk_memory as BM  # noqa: E402
import threshold_check as TC  # noqa: E402

PATCHES = [(3, 2), (3, 3), (3, 5), (5, 2), (5, 3), (5, 5), (7, 2), (7, 4), (9, 2), (9, 4), (11, 4), (13, 3)]


class Rounded(BM.Bulk):
    """the interior with whole-number weights, so that every comparison is exact"""

    def __init__(self, steps, ax, K):
        self.D = np.rint(np.array([s[0] for s in steps]) * 2).astype(np.int64)
        self.p = np.array([s[1] for s in steps])
        self.W = np.rint(np.log((1 - self.p) / self.p) * 1e6).astype(np.int64)
        self.w = self.W / 1e6
        self.n, self.K, self.minimal = len(steps), K, True
        self.unit = int(np.abs(self.D[:, ax]).max())
        self.x = self.D[:, ax] / self.unit
        self.q = 2 * self.n
        self.build()

    def allowed(self, T):
        s, f = self.split(T)
        disp = self.D[s].sum(axis=1)
        ok = (disp != 0).any(axis=1)
        cost = (self.W[s] * (1 - 2 * f)).sum(axis=1)
        for h in range(self.n):
            ok &= ~((disp == self.D[h]).all(axis=1) & (cost >= self.W[h]))
        return ok

    def build(self):
        super().build()
        if self.K == 2:
            raise SystemExit("K >= 3 here")


def upper(p, kind):
    """probability of an edge as it enters the bound: the sum of the probabilities of the errors that are the edge (see the Supplemental Material)"""
    return -0.5 * np.log1p(-2 * p) if kind == "correlated" else p


def surroundings(B, steps, ax, basis, p, patches=PATCHES):
    """all surroundings of detectors in the patches: for every step of the interior the probability there (0: no such edge), and the
    probabilities of the edges to the two sides; only those that no other one dominates are kept"""
    index = {tuple(D): i for i, D in enumerate(B.D.tolist())}
    seen, first = {}, {}
    side = 0.0
    for d, T in patches:
        g, xyt = TC.placed(d, T, basis, p)
        X = np.rint(2 * xyt).astype(np.int64)
        env = np.zeros((g.n, B.n))
        out = np.zeros((g.n, 2))
        for a, b, q in zip(g.a.tolist(), g.b.tolist(), g.p.tolist()):
            if a >= g.n:
                a, b = b, a
            if b >= g.n:
                out[a, b - g.n] += q
                side = max(side, q)
                continue
            i = index[tuple((X[b] - X[a]).tolist())]
            env[a, i] = q
            env[b, index[tuple((X[a] - X[b]).tolist())]] = q
        for v in range(g.n):
            k = tuple(np.round(env[v], 12)) + tuple(np.round(out[v], 12))
            if k not in seen:
                seen[k] = (env[v].copy(), out[v].copy())
                first.setdefault((d, T), 0)
                first[(d, T)] += 1
    E = [e for e, _o in seen.values()]
    keep = []
    for i, e in enumerate(E):
        # e is dominated by f: same steps or more, no smaller probability.  (The steps by which one arrives are taken from the surroundings too.)
        if not any((j != i) and (f >= e * (1 - 1e-13)).all() and ((f > e * (1 + 1e-13)).any() or j < i) for j, f in enumerate(E)):
            keep.append(e)
    return np.array(keep), len(E), first, side, list(seen.values())


class Certificate(object):
    def __init__(self, p, K, basis="X", kind="correlated"):
        inner, self.ax = TC.interior(p, basis)
        steps = [(tuple(x / 2 for x in D), q) for D, q in sorted(inner.items())]
        self.B = Rounded(steps, self.ax, K)
        self.kind, self.basis, self.p0 = kind, basis, p
        self.E, self.types, self.first, self.side, self.all = surroundings(self.B, steps, self.ax, basis, p)
        B = self.B
        anti = np.array([int(np.flatnonzero((B.D == -D).all(axis=1))[0]) for D in B.D])
        st, self.f = B.split(np.arange(B.q))
        self.st = st
        # last letter of a state: the letter with which it was reached
        self.lastletter = np.zeros(B.states, dtype=np.int64)
        self.lastletter[B.dst] = B.last
        self.back = anti[st[self.lastletter]]                                         # the step that must exist at the detector where the state ends

    def letters(self, s, kappa, env):
        B = self.B
        q = upper(env[self.st], self.kind)
        on = env[self.st] > 0
        one = 1.0 if self.kind == "correlated" else 1 - env[self.st]
        c = np.where(self.f == 1, q * np.exp(s * B.w[self.st] / 2), one * np.exp(-s * B.w[self.st] / 2))
        return np.where(on, c, 0.0) * np.exp(kappa * B.x[self.st])

    def once(self, V, s, kappa):
        """largest, over all surroundings, of the sum over the allowed next steps"""
        B, out = self.B, np.zeros(self.B.states)
        for env in self.E:
            c = self.letters(s, kappa, env)
            z = np.bincount(B.src, weights=V[B.dst] * c[B.last], minlength=B.states)
            np.maximum(out, np.where(env[self.back] > 0, z, 0.0), out=out)
        return out

    def growth(self, s, kappa, V=None, rounds=60, tol=1e-6):
        """bracket for the growth: after every round max(once(V)/V) is an upper bound that comes with its certificate V"""
        V = np.ones(self.B.states) if V is None else V
        best, bestV, old = math.inf, V, math.inf
        for r in range(rounds):
            z = self.once(V, s, kappa)
            pos = V > 0
            g = float((z[pos] / V[pos]).max())
            if g < best:
                best, bestV = g, V
            if r > 5 and abs(old - g) < tol * g:
                break
            old = g
            V = z / z.max() * 0.7 + V * 0.3 + 1e-12
            V /= V.max()
        return best, bestV


def interior_growth(C, s, kappa):
    e = np.array([C.B.p])
    keep, C.E = C.E, e
    g = C.growth(s, kappa)[0]
    C.E = keep
    return g


def prove(p, K, path, basis, s=0.92):
    """the largest decay for which a certificate is found, and the constants of the theorem.

    U(state) = V(state) exp(kappa * (position - position of the last detectors)) * A bounds the sum over all ways to go on from a state to the
    second side: inside by the certificate; at a detector with an edge to the second side because A is chosen large enough there.  The first
    K - 1 steps are bounded one by one with the largest value over all surroundings."""
    t = time.time()
    C = Certificate(p, K, basis)
    B = C.B
    lo, hi, V, g = 0.0, 1.5, None, None
    g0, V0 = C.growth(s, 0.0)
    if g0 >= 1:
        print("p=%g K=%d: growth %.4f, no certificate" % (p, K, g0))
        return 1
    V, g = V0, g0
    for _ in range(9):                                                                # bisection: decay that still leaves room for the ends
        m = (lo + hi) / 2
        gm, Vm = C.growth(s, m, V)
        if gm < 1 - 1e-3:
            lo, V, g = m, Vm, gm
        else:
            hi = m
    kappa = lo
    # final check with a margin far above the rounding errors
    z = C.once(V, s, kappa)
    pos = V > 0
    assert (z[pos] <= V[pos] * (1 - 5e-4)).all()
    V = V / V[pos].min()
    # the edges to a side: largest probability anywhere, weight of the check from the smallest one of them, so that the letter is an upper bound
    sides = [q for _e, o in C.all for q in o.tolist() if q > 0]
    qmax = max(sides)
    wside = math.log((1 - qmax) / qmax)
    cside = math.exp(-s * wside / 2) + float(upper(np.array([qmax]), C.kind)[0]) * math.exp(s * wside / 2)
    # last step: at a detector with an edge to the second side, V keeps (1 - growth there) of its value free
    slack = math.inf
    n_end = 0
    for e, o in C.all:
        if o[1] > 0:
            n_end += 1
            c = C.letters(s, kappa, e)
            zz = np.bincount(B.src, weights=V[B.dst] * c[B.last], minlength=B.states)
            ok = (V > 0) & (e[C.back] > 0)
            if ok.any():
                slack = min(slack, float((V[ok] - zz[ok]).min()))
    A = cside / slack
    # first steps: from the first side over one edge, then K - 1 steps up to a state, each bounded by its largest sum
    big = max(float(C.letters(s, kappa, e).sum()) for e, _o in C.all)
    rec = {"p": p, "K": K, "basis": basis, "kind": C.kind, "tilt": s, "kappa": kappa, "decay_per_step": math.exp(-kappa), "growth": g,
           "kinds": C.types, "not_dominated": len(C.E), "states": int(B.states), "V_max": float(V.max()), "c_side": cside, "q_side": qmax, "slack": slack, "A": A,
           "first_steps": big ** (K - 1), "constant": cside * big ** (K - 1) * float(V.max()) * A, "seconds": time.time() - t}
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print("p=%.3f%% K=%d %s: decay per unit of distance %.4f with a certificate of growth %.4f; constant %.3g per edge of the first side; %.0f s" % (
        100 * p, K, basis, rec["decay_per_step"], g, rec["constant"], rec["seconds"]), flush=True)
    return 0


def check(p, d, T, path, basis="X"):
    """the sum itself (pieces of at most three steps) on one patch, with the weights of the certificate, against the bound for all distances"""
    import minimal_paths as MP
    rec = [r for r in map(json.loads, open(path, encoding="utf-8")) if r["p"] == p and r["K"] == 3 and r["basis"] == basis][-1]
    inner, ax = TC.interior(p, basis)
    g, xyt = TC.placed(d, T, basis, p)
    X = np.rint(2 * xyt).astype(np.int64)
    W = {D: int(round(math.log((1 - q) / q) * 1e6)) for D, q in inner.items()}
    wside = int(round(math.log((1 - rec["q_side"]) / rec["q_side"]) * 1e6))
    ww, near = [], []
    for a, b in zip(g.a.tolist(), g.b.tolist()):
        if a >= g.n or b >= g.n:
            ww.append(wside)
            near.append((min(a, b), max(a, b) - g.n))
        else:
            ww.append(W[tuple((X[b] - X[a]).tolist())])
    lo, hi = X[:, ax].min(), X[:, ax].max()
    unit = max(abs(D[ax]) for D in inner)
    ends = {0: {int(X[v][ax]) for v, k in near if k == 0}, 1: {int(X[v][ax]) for v, k in near if k == 1}}
    if ends not in ({0: {lo}, 1: {hi}}, {0: {hi}, 1: {lo}}):
        raise SystemExit("an edge to a side from the middle: %r" % ends)
    ww = np.array(ww, dtype=np.int64)

    class Fixed(MP.Minimal):
        def __init__(self, n, a, b, p):
            super().__init__(n, a, b, np.exp(-ww / 1e6) / (1 + np.exp(-ww / 1e6)))         # weights of the check ...
            assert (self.W == ww).all()
            self.p = np.asarray(p, dtype=float)                                         # ... and the probabilities of the patch
    M = Fixed(g.n, g.a, g.b, g.p)
    s = rec["tilt"]
    M.letters = lambda s, kind: np.stack([np.exp(-s * M.w[M.edge] / 2), upper(M.p[M.edge], "correlated") * np.exp(s * M.w[M.edge] / 2)], axis=1)
    z = M.memory_three(s, "correlated")[0]
    N = sum(1 for v, k in near if k == 0)
    width = (hi - lo) / unit
    bound = rec["constant"] * N * rec["decay_per_step"] ** width
    print("d=%d T=%d p=%g: the sum itself %.4g, bound for all distances %.4g (%.1f times), %d edges to the first side, width %g %s" % (
        d, T, p, z, bound, bound / z, N, width, "" if z <= bound else "EXCEPTION"))
    return 0 if z <= bound else 1


def main(a):
    K, p, t = int(a[2]), float(a[3]), time.time()
    if os.environ.get("NOISE") == "full_readout":
        TC.EB.NOISE = TC.EB.full_readout_noise
    if a[1] == "find":
        C = Certificate(p, K, a[4] if len(a) > 4 else "X")
        res = []
        for s in (0.86, 0.89, 0.92, 0.95):
            res.append((C.growth(s, 0.0, tol=1e-4)[0], s))
        g, s = min(res)
        print("p=%.3f%% K=%d %s: %d kinds of surroundings (%d not dominated; new ones by patch %r), %d states, growth %.4f at tilt %.2f (interior alone %.4f); %.0f s" % (
            100 * p, K, C.basis, C.types, len(C.E), {"%d,%d" % k: v for k, v in C.first.items()}, C.B.states, g, s, interior_growth(C, s, 0.0), time.time() - t), flush=True)
        return 0
    if a[1] == "check":
        return check(p, int(a[4]), int(a[5]), a[6])
    if a[1] == "prove":
        return prove(p, K, a[4], a[5] if len(a) > 5 else "X")
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
