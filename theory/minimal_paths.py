#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
minimal_paths.py -- the sharper form of the explicit bound (Supplemental Material, Sec. S2) on the decoding graph of a circuit.

Give every edge the cost c(e) = w_e if it is not a fault and -w_e if it is.  If an answer that passes the check with margin g is wrong, there
is a simple path between the sides of cost at most g.  Take one with the fewest edges.  If an edge h that is not on it joins two of its
detectors (or one of them and a side), the piece between them costs less than c(h) <= w_h, because otherwise h would shorten the path
without raising its cost above g.  So it is enough to sum over walks from side to side TOGETHER with the faults on them, leaving out every
piece of at most K = 2 or 3 steps that closes a loop or that an edge would shorten:

    P(wrong) <= exp(s g / 2) * sum over (walk, faults on it) of  prod_{not a fault} u_e exp(-s w_e/2)  *  prod_{fault} p_e exp(s w_e/2),

for every s > 0, with u_e = 1 - p_e for independent faults and u_e = 1 if only P(all of S are faults) <= prod_S p_e is known for every S.
The weights are rounded to 1e-6, so that the comparisons are made with whole numbers; the theorem holds for any weights.  The sum is the
least solution of a linear system with non-negative coefficients; a super-solution is checked.

    python minimal_paths.py check SEED                small graphs against complete lists
    python minimal_paths.py graph D T BASIS P K S OUT one circuit, one tilt s -> OUT (json line)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import explicit_bound as EB  # noqa: E402

UNIT = 1.0e6


class Minimal(EB.Walks):
    def __init__(self, n, a, b, p):
        super().__init__(n, a, b)
        self.p = np.asarray(p, dtype=float)
        self.W = np.rint(np.log((1 - self.p) / self.p) * UNIT).astype(np.int64)
        self.w = self.W / UNIT
        a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
        m, q = len(a), n + 2
        key = np.concatenate([a * q + b, b * q + a])
        self.kord = np.argsort(key, kind="stable")
        self.key, self.q = key[self.kord], q
        self.kedge = np.concatenate([np.arange(m)] * 2)[self.kord]
        order = np.argsort(self.tail, kind="stable")
        start = np.searchsorted(self.tail[order], np.arange(q))
        stop = np.searchsorted(self.tail[order], np.arange(q), side="right")
        cnt = np.where(self.last, 0, (stop - start)[self.head])
        i = np.repeat(np.arange(self.k), cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        j = order[start[self.head[i]] + off]
        ok = self.head[j] != self.tail[i]                                             # no turning back
        self.pi, self.pj = i[ok], j[ok]
        self.np = len(self.pi)
        h = self.chord(self.tail[self.pi], self.head[self.pj])
        self.cost = np.stack([self.W[self.edge], -self.W[self.edge]], axis=1)          # step, fault bit
        A = np.ones((self.np, 2, 2), dtype=bool)
        has = h >= 0
        for x in (0, 1):
            for y in (0, 1):
                c = self.cost[self.pi, x] + self.cost[self.pj, y]
                A[:, x, y] = ~(has & (c >= np.where(has, self.W[np.maximum(h, 0)], 0)))
        self.A = A

    def chord(self, u, v):
        """the edge between u and v, -1 if there is none"""
        want = u * self.q + v
        at = np.minimum(np.searchsorted(self.key, want), len(self.key) - 1)
        return np.where(self.key[at] == want, self.kedge[at], -1)

    def letters(self, s, kind):
        p, w = self.p[self.edge], self.w[self.edge]
        u = 1 - p if kind == "independent" else np.ones(len(p))
        return np.stack([u * np.exp(-s * w / 2), p * np.exp(s * w / 2)], axis=1)

    def memory_two(self, s, kind="independent", tol=1e-11, most=20000):
        c = self.letters(s, kind)
        src = [np.flatnonzero(~self.A[:, x, y]) for x in (0, 1) for y in (0, 1)]
        inner, hasr = ~self.first, self.rev >= 0
        c0 = np.where(self.first[:, None], c, 0.0).ravel()

        def homogeneous(z):
            y = z.reshape(-1, 2)
            t = y.sum(axis=1)
            S = np.bincount(self.head, weights=t, minlength=self.q)
            base = np.where(inner, S[self.tail] - np.where(hasr, t[self.rev], 0.0), 0.0)
            sub = np.zeros((self.k, 2))
            for q, (x, w) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                e = src[q]
                sub[:, w] += np.bincount(self.pj[e], weights=y[self.pi[e], x], minlength=self.k)
            return (c * np.maximum(base[:, None] - sub, 0.0)).ravel()
        last = np.repeat(self.last, 2)
        return self._solve(lambda z: c0 + homogeneous(z), homogeneous, np.zeros(2 * self.k), lambda z: float(z[last].sum()), tol, most)

    def prepare_three(self):
        """for every pair (j, k) the steps i in front of it such that (i, j, k) may not stand on the path"""
        order = np.argsort(self.pj, kind="stable")                                     # pairs (i, j) sorted by j
        pj = self.pj[order]
        start, stop = np.searchsorted(pj, np.arange(self.k)), np.searchsorted(pj, np.arange(self.k), side="right")
        cnt = (stop - start)[self.pi]                                                  # for the pair (j, k): the pairs (i, j)
        src, dst, chunk = [], [], 400000
        for s0 in range(0, self.np, chunk):
            r = np.arange(s0, min(self.np, s0 + chunk))
            n = cnt[r]
            two = np.repeat(r, n)
            off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
            one = order[start[self.pi[two]] + off]
            u, x = self.tail[self.pi[one]], self.head[self.pj[two]]
            loop, h = u == x, self.chord(u, x)
            keep = np.flatnonzero(loop | (h >= 0))
            one, two, loop, h = one[keep], two[keep], loop[keep], h[keep]
            wh = np.where(h >= 0, self.W[np.maximum(h, 0)], 0)
            for fi in (0, 1):
                for fj in (0, 1):
                    for fk in (0, 1):
                        co = self.cost[self.pi[one], fi] + self.cost[self.pj[one], fj] + self.cost[self.pj[two], fk]
                        bad = np.flatnonzero((loop | (co >= wh)) & self.A[one, fi, fj] & self.A[two, fj, fk])
                        src.append((4 * one[bad] + 2 * fi + fj).astype(np.int32))
                        dst.append((4 * two[bad] + 2 * fj + fk).astype(np.int32))
        self.src, self.dst = np.concatenate(src), np.concatenate(dst)

    def memory_three(self, s, kind="independent", tol=1e-9, most=20000):
        if not hasattr(self, "src"):
            self.prepare_three()
        c = self.letters(s, kind)
        A = self.A.astype(float)
        ck = (A * c[self.pj][:, None, :]).ravel()                                      # state (pair, fi, fj), allowed or not
        first = (np.where(self.first[self.pi][:, None], c[self.pi], 0.0)[:, :, None] * np.ones((1, 1, 2))).ravel() * ck

        def homogeneous(z):
            y = z.reshape(-1, 2, 2).sum(axis=1)                                        # sum over the fault bit of the first step
            S = np.stack([np.bincount(self.pj, weights=y[:, f], minlength=self.k) for f in (0, 1)], axis=1)
            inc = (S[self.pi][:, :, None] * np.ones((1, 1, 2))).ravel()
            inc = inc - np.bincount(self.dst, weights=z[self.src], minlength=4 * self.np)
            return ck * np.maximum(inc, 0.0)
        last = np.repeat(self.last[self.pj], 4)
        return self._solve(lambda z: first + homogeneous(z), homogeneous, np.zeros(4 * self.np), lambda z: float(z[last].sum()), tol, most)


def listed(n, a, b, p, s, kind, K):
    """complete list: simple paths with all fault patterns on them that pass the rule for pieces of at most K steps"""
    M = Minimal(n, a, b, p)
    c = np.stack([(1 - M.p if kind == "independent" else np.ones(len(M.p))) * np.exp(-s * M.w / 2), M.p * np.exp(s * M.w / 2)], axis=1)
    ends = {}
    for e, (u, v) in enumerate(zip(a.tolist(), b.tolist())):
        ends[(u, v)] = ends[(v, u)] = e
    tot = 0.0
    for P in EB.simple_paths(n, a, b):
        x, places = n, [n]
        for e in P:
            x = int(b[e]) if int(a[e]) == x else int(a[e])
            places.append(x)
        L = len(P)
        for S in range(1 << L):
            f = [S >> i & 1 for i in range(L)]
            co = [int(M.W[e]) * (1 - 2 * f[i]) for i, e in enumerate(P)]
            good = True
            for m in range(2, min(K, L) + 1):
                for i in range(0, L - m + 1):
                    h = ends.get((places[i], places[i + m]))
                    if h is not None and sum(co[i:i + m]) >= int(M.W[h]):
                        good = False
                        break
                if not good:
                    break
            if good:
                tot += float(np.prod([c[e, f[i]] for i, e in enumerate(P)]))
    return tot


def check(seed):
    rng = np.random.default_rng(seed)
    out = {"graphs": 0, "sums": 0, "two_below_list": 0, "three_below_list": 0, "three_above_two": 0, "worst_cases": 0, "worst_case_above_list": 0}
    ratio = []
    for _ in range(70):
        n = int(rng.integers(3, 7))
        a, b = EB.random_graph(rng, n, int(rng.integers(2, 6)))
        m = len(a)
        p = 10 ** rng.uniform(-3.0, -0.7, m)
        if rng.random() < 0.3:
            p[:] = p[0]                                                                # equal weights: ties
        M = Minimal(n, a, b, p)
        for kind in ("independent", "correlated"):
            for s in (0.85, 1.0, 1.1):
                z2, z3 = M.memory_two(s, kind)[0], M.memory_three(s, kind)[0]
                l2, l3 = listed(n, a, b, p, s, kind, 2), listed(n, a, b, p, s, kind, 3)
                out["sums"] += 1
                out["two_below_list"] += z2 < l2 * (1 - 1e-9)
                out["three_below_list"] += z3 < l3 * (1 - 1e-9)
                out["three_above_two"] += z3 > z2 * (1 + 1e-6)
                if kind == "independent" and m <= 11:
                    full = listed(n, a, b, p, s, kind, 99)                              # every piece: the sum of the theorem itself
                    for g in (0.0, 2.0):
                        bad = EB.worst_case(n, a, b, p, g - 1e-4)                       # (the weights there are not rounded)
                        out["worst_cases"] += 1
                        out["worst_case_above_list"] += bad > math.exp(s * g / 2) * full * (1 + 1e-6)
                        ratio.append(bad / (math.exp(s * g / 2) * full))
        out["graphs"] += 1
    out["largest_worst_case_over_list"] = float(max(ratio))
    return out


def main(argv):
    if argv[1] == "check":
        r = check(int(argv[2]))
        bad = sum(int(r[k]) for k in ("two_below_list", "three_below_list", "three_above_two", "worst_case_above_list"))
        print(json.dumps({k: (float(v) if isinstance(v, float) else int(v)) for k, v in r.items()}), "exceptions:", bad)
        return 1 if bad else 0
    if argv[1] == "graph":
        d, T, basis, p, K, s, t = int(argv[2]), int(argv[3]), argv[4], float(argv[5]), int(argv[6]), float(argv[7]), time.time()
        g = EB.circuit_graph(d, T, basis, p)
        M = Minimal(g.n, g.a, g.b, g.p)
        rec = {"d": d, "T": T, "basis": basis, "p": p, "K": K, "s": s, "detectors": int(g.n), "edges": int(g.m), "D": None}
        for kind in ("independent", "correlated"):
            z, r = (M.memory_two if K == 2 else M.memory_three)(s, kind)
            rec[kind], rec["rounds_" + kind] = z, r
        rec["seconds"] = time.time() - t
        with open(argv[8], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print("d=%d T=%d %s p=%g K=%d s=%g: independent %.3g, correlated %.3g; %.0f s" % (d, T, basis, p, K, s, rec["independent"], rec["correlated"], rec["seconds"]), flush=True)
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
