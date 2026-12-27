#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
low_noise.py -- the law of the doubt at low noise, for whole square surface codes under circuit noise, exactly.

The check counts faults: D = (least number of faults that explain the events with the wrong answer) - (least number with the right one).  d: least number of faults
without events that flip the bit.  Then for every code and every set A of n faults  D(A) >= d - 2n, with equality exactly if A lies on a logical set of d faults.
So for faults with probabilities kappa_e p and p -> 0

    Pr(D <= d - 2n)   =  p^n  M_n  (1 + O(p)),     M_n : sum over the sets of n faults that lie on a lightest logical set, of the product of their kappa_e,
    Pr(D = d + 1 - 2n) =  p^n M'_n (1 + O(p)),     M'_n: the same for the sets of n faults with D = d + 1 - 2n,

and with ties and runs at the margin counted half, for a margin of 2j faults and odd d = 2k - 1:   W : P : B = m_(k-j) p^-j : m_k : m_(k+j) p^j,   m_n = M_n + M'_n / 2;
for even d = 2k:  the same with m_n = M_n / 2.

This program computes M_n and M'_n of the decoding graph with sums over chains of faults (transfer from fault to fault), and tests them against all sets of faults of small
codes, whose D is found with matching.

usage: python low_noise.py --test [OUT.json]           all sets of up to 3 faults, d = 2 to 4 (and pairs for d = 5)
       python low_noise.py OUT.json                    the table
"""
import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, ".."), os.path.join(HERE, "..", "runs"), os.path.join(HERE, "..", "certificates")]
TINY = 1e-7


def graph(circuit, d, T, basis="X"):
    """decoding graph and kappa_e = lim p_e / p"""
    import stim
    from untrusted.graph import Graph
    if circuit == "bit flips":
        c = stim.Circuit.generated("surface_code:rotated_memory_%s" % basis.lower(), distance=d, rounds=1, before_round_data_depolarization=1.5 * TINY)
    elif circuit == "B":
        c = stim.Circuit.generated("surface_code:rotated_memory_%s" % basis.lower(), distance=d, rounds=T - 1, after_clifford_depolarization=TINY, before_round_data_depolarization=TINY,
                                   before_measure_flip_probability=TINY, after_reset_flip_probability=TINY)
    else:
        import circuit as C
        return Graph(C.dem_for_matching(C.build_circuit(d, T, basis, p=TINY)))
    return Graph(c.detector_error_model(decompose_errors=True))


class Chains:
    def __init__(self, g):
        n, self.g = g.n, g
        self.kappa = g.p / TINY
        inner = (g.u < n) & (g.v < n)
        A = csr_matrix((np.ones(2 * inner.sum()), (np.r_[g.u[inner], g.v[inner]], np.r_[g.v[inner], g.u[inner]])), shape=(n, n))
        self.delta = shortest_path(A, unweighted=True)                        # between detectors, not through the sides
        side = [np.where(g.v[(g.u == s) | (g.v == s)] == s, g.u[(g.u == s) | (g.v == s)], g.v[(g.u == s) | (g.v == s)]) for s in (n, n + 1)]
        self.L = np.r_[1 + self.delta[side[0]].min(axis=0), 0, np.inf]        # level: distance from side 0; the last two entries are the sides
        self.R = np.r_[1 + self.delta[side[1]].min(axis=0), np.inf, 0]
        self.d = int((self.L[:n] + self.R[:n]).min())
        self.L[n + 1], self.R[n] = self.d, self.d
        # oriented faults a -> b that go one level up and lie on a lightest crossing
        a, b, k = np.r_[g.u, g.v], np.r_[g.v, g.u], np.r_[self.kappa, self.kappa]
        ok = (a != n + 1) & (b != n) & (self.L[a] + 1 + self.R[b] == self.d) & (self.L[b] == self.L[a] + 1)
        self.a, self.b, self.k = a[ok], b[ok], k[ok]
        up = (a != n + 1) & (b != n) & (self.L[b] == self.L[a] + 1)             # one level up, not necessarily on a lightest crossing
        self.a1, self.b1, self.k1 = a[up], b[up], k[up]
        flat = (g.u < n) & (g.v < n)
        flat[flat] = self.L[g.u[flat]] == self.L[g.v[flat]]
        self.static = [(int(g.u[e]), int(g.v[e]), float(self.kappa[e])) for e in np.flatnonzero(flat)]

    def excess(self, x, y):
        """edges of the shortest way from x to y beyond the difference of the levels; x, y detectors or arrays of them"""
        return self.delta[x, y] - (self.L[y] - self.L[x])

    def lightest(self, top):
        """M_1 .. M_top"""
        n, a, b, k = self.g.n, self.a, self.b, self.k
        T = np.zeros((len(a), len(a)), dtype=np.float32)
        i, j = np.flatnonzero(b < n), np.flatnonzero(a < n)
        T[np.ix_(i, j)] = self.excess(b[i][:, None], a[j][None, :]) == 0
        f, M = k.copy(), []
        for _ in range(top):
            M.append(float(f.sum()))
            f = (f @ T) * k
        return np.array(M)

    def one_more(self, top):
        """M'_1 .. M'_top"""
        n, a, b, k, L, R, d = self.g.n, self.a1, self.b1, self.k1, self.L, self.R, self.d
        i, j = np.flatnonzero(b < n), np.flatnonzero(a < n)
        E = np.full((len(a), len(a)), 9, dtype=np.float32)
        E[np.ix_(i, j)] = self.excess(b[i][:, None], a[j][None, :])
        T0, T1 = (E == 0).astype(np.float32), (E == 1).astype(np.float32)
        del E
        end0, end1 = (L[b] + R[b] == d).astype(float), (L[b] + R[b] == d + 1).astype(float)
        f0, f1, out = [k.copy()], [np.zeros(len(k))], []
        for _ in range(top):
            f1.append((f1[-1] @ T0 + f0[-1] @ T1) * k)
            f0.append((f0[-1] @ T0) * k)
        b0 = [k * end0]                                                       # the same from the other end: chains that begin with a fault and reach side 1 without excess
        for _ in range(top):
            b0.append(k * (T0 @ b0[-1]))
        loose = np.array([float(f0[m] @ end1 + f1[m] @ end0) for m in range(top)])   # the excess lies between faults (or behind the last one)
        fixed = np.zeros(top)                                                 # one of the faults itself is the extra edge
        into = [np.flatnonzero(b == x) for x in range(n)]
        outof = [np.flatnonzero(a == x) for x in range(n)]

        memo = {}

        def left(y, other, m):
            """chains of m faults that reach y, side 0 included, such that no unbroken run that ends in y could be replaced by a shorter one that ends in `other`"""
            if m == 0:
                return 1.0
            if (0, y, other, m) in memo:
                return memo[0, y, other, m]
            s = i[(b[i] != y) & (self.excess(b[i], y) == 0)]
            w = float(f0[m - 1][s].sum())
            for e in into[y]:
                x = a[e]
                if x < n and self.excess(x, other) == 1:
                    w += k[e] * left(x, other, m - 1)
            memo[0, y, other, m] = w
            return w

        def right(y, other, m):
            if m == 0:
                return float(L[y] + R[y] == d)
            if (1, y, other, m) in memo:
                return memo[1, y, other, m]
            s = j[(a[j] != y) & (self.excess(y, a[j]) == 0)]
            w = float(b0[m - 1][s].sum())
            for e in outof[y]:
                x = b[e]
                if x < n and self.excess(other, x) == 1:
                    w += k[e] * right(x, other, m - 1)
            memo[1, y, other, m] = w
            return w
        for u, v, kap in self.static:
            lu, lv = [left(u, v, m) for m in range(top)], [left(v, u, m) for m in range(top)]
            ru, rv = [right(u, v, m) for m in range(top)], [right(v, u, m) for m in range(top)]
            s = i[(b[i] != u) & (b[i] != v) & (self.excess(b[i], u) == 0) & (self.excess(b[i], v) == 0)]
            t = j[(a[j] != u) & (a[j] != v) & (self.excess(u, a[j]) == 0) & (self.excess(v, a[j]) == 0)]
            lb = [1.0] + [float(f0[m][s].sum()) for m in range(top)]
            rb = [float(L[u] + R[u] == d and L[v] + R[v] == d)] + [float(b0[m][t].sum()) for m in range(top)]
            for m in range(top):                                              # m other faults, m1 of them before
                fixed[m] += kap * sum(lu[m1] * rv[m - m1] + lv[m1] * ru[m - m1] - lb[m1] * rb[m - m1] for m1 in range(m + 1))
        return loose + fixed


def every_set(g, sizes):
    """{n: {D: sum of the products}} over all sets of n faults"""
    import pymatching
    H, k, m = g.H.tocsc(), g.p / TINY, g.m
    light = pymatching.Matching.from_check_matrix(g.H, weights=np.ones(m), faults_matrix=np.zeros((1, m), dtype=np.uint8))
    dense, out = np.asarray(H.todense(), dtype=np.uint8).T, {}
    for n in sizes:
        q, it = {}, itertools.combinations(range(m), n)
        while True:
            part = np.array(list(itertools.islice(it, 200000)), dtype=np.int64)
            if not len(part):
                break
            x = np.bitwise_xor.reduce(dense[part], axis=1)
            y = x.copy()
            y[:, -1] ^= 1
            D = np.rint(light.decode_batch(y, return_weights=True)[1] - light.decode_batch(x, return_weights=True)[1]).astype(int)
            w = k[part].prod(axis=1)
            for v in np.unique(D):
                q[int(v)] = q.get(int(v), 0.0) + float(w[D == v].sum())
        out[n] = q
    return out


def test(dst=None):
    worst, codes, cases = 0, 0, 0
    for circuit, d, T, basis, sizes in (("bit flips", 3, 2, "X", (1, 2, 3)), ("bit flips", 5, 2, "X", (1, 2, 3, 4)), ("B", 3, 3, "X", (1, 2, 3)), ("B", 3, 3, "Z", (1, 2, 3)), ("A", 3, 3, "X", (1, 2, 3)),
                                        ("A", 3, 4, "X", (1, 2)), ("B", 4, 4, "X", (1, 2)), ("B", 5, 4, "X", (1, 2)), ("A", 5, 5, "Z", (1, 2))):
        g = graph(circuit, d, T, basis)
        c = Chains(g)
        top = max(sizes)
        M, M1, t0 = c.lightest(top), c.one_more(top), time.time()
        E = every_set(g, sizes)
        codes, cases = codes + 1, cases + len(sizes)
        for n in sizes:
            low = min(E[n])
            a, b = E[n].get(c.d - 2 * n, 0.0), E[n].get(c.d + 1 - 2 * n, 0.0)
            e = max(abs(M[n - 1] - a) / max(a, 1e-9), abs(M1[n - 1] - b) / max(b, 1e-9)) if a or b else max(M[n - 1], M1[n - 1])
            worst = max(worst, e)
            print("%-9s d=%d T=%d %s, %d edges, %d faults: least D %d (d - 2n = %d); M %.6g sets %.6g; M' %.6g sets %.6g%s" % (circuit, c.d, T, basis, g.m, n, low, c.d - 2 * n, M[n - 1], a, M1[n - 1], b, "" if e < 1e-3 else "   <-- DIFFERENT"), flush=True)
            assert low >= c.d - 2 * n
    print("largest relative difference %.2g" % worst, "PASS" if worst < 1e-3 else "FAIL")
    borders = {circuit + " " + basis: box(circuit, basis) for circuit in "AB" for basis in "XZ"}
    if dst:
        json.dump({"codes": codes, "cases": cases, "largest relative difference": worst, "borders": borders}, open(dst, "w", encoding="utf-8", newline="\n"), indent=1)


def bulk(d, n):
    """ways to put n faults on lightest crossings of distance d in an infinitely wide code with bit flips, for one place of the first of them: ((l + 1) places within l free steps)"""
    from math import comb
    return comb(d + n - 1, 2 * n - 1)


def saddle(Q, dQ):
    """z with z Q'(z) / Q(z) = 1: as many free steps as faults"""
    a, b = 0.0, 1.0 - 1e-12
    for _ in range(200):
        z = (a + b) / 2
        a, b = (z, b) if z * dQ(z) / Q(z) < 1 else (a, z)
    return a


def limits():
    """1 / (Q z) and the variance of a gap for bit flips, Q = 1 / (1 - z)^2, and for circuit noise, Q = (1 + z) / (1 - z)^3"""
    out = {}
    for name, Q, dQ in (("bit flips", lambda z: (1 - z) ** -2, lambda z: 2 * (1 - z) ** -3), ("circuit noise", lambda z: (1 + z) * (1 - z) ** -3, lambda z: (1 - z) ** -3 + 3 * (1 + z) * (1 - z) ** -4)):
        z, h = saddle(Q, dQ), 1e-5
        f = lambda y: y * dQ(y) / Q(y)                                                                                                       # noqa: E731
        out[name] = {"z": z, "factor": 1 / (Q(z) * z), "variance of a gap": z * (f(z + h) - f(z - h)) / (2 * h)}
    return out


def box(circuit, basis, d=11):
    """What the proof needs near the borders of the box (first and last row, first and last layer): some kappa_e are larger there than inside, but more places are missing.
    For the places of two middle columns: the four edges ahead, their sum less that inside ("gain" if positive, "loss" if negative, all of it outside the box), one step s of the
    four that leads from every place with a gain to a place whose loss, times z, is larger; and directly the sum over the next fault, sum_l z^l sum_x' kappa(x'), x' reached
    within the box in l free steps, against Q(z) kappa.  Also the mean step of a fault: the drift."""
    import find as FI
    which = "stim" if circuit == "B" else "ours"
    g, co = graph(circuit, d, d, basis), FI.places(which, FI.circuit(which, d, d, basis, TINY), d, d, basis)
    X, ch, z = np.array([co[int(q)][:3] for q in g.detectors]), Chains(g), limits()["circuit noise"]["z"]
    lev = ch.L[:g.n].astype(int)
    r = 0 if abs(np.corrcoef(X[:, 0], lev)[0, 1]) < 0.5 else 1
    row, t = (X[:, r] - X[:, r].min()) // 2, X[:, 2].astype(int)                 # rows in steps of a forward edge
    at = {(int(a), int(b), int(c)): i for i, (a, b, c) in enumerate(zip(lev, row, t))}
    assert len(at) == g.n
    out = [{} for _ in range(g.n)]
    for u, v, k in zip(g.u, g.v, ch.kappa):
        if u < g.n and v < g.n and lev[u] != lev[v]:
            u, v = (u, v) if lev[u] < lev[v] else (v, u)
            assert lev[v] == lev[u] + 1
            out[u][(int(row[v] - row[u]), int(t[v] - t[u]))] = float(k) * 15     # in units of p / 15
    mid = d // 2
    inside = out[next(i for i in range(g.n) if lev[i] == mid and 2 < row[i] < row.max() - 2 and t[i] == d // 2)]
    kappa = sum(inside.values())
    assert len(inside) == 4 and {(-a, -b) for a, b in inside} == set(inside)
    ahead = {i: sum(out[i].values()) for i in range(g.n)}
    gain = {i: ahead[i] - kappa for i in range(g.n) if lev[i] in (mid, mid + 1) and ahead[i] > kappa + 1e-3}
    loss = lambda i, s: kappa - ahead.get(at.get((int(lev[i]) + 1, int(row[i]) + s[0], int(t[i]) + s[1]), -1), 0.0)                             # noqa: E731
    one = [(min(loss(i, s) for i in gain) if gain else kappa, s) for s in inside]
    # the sum over the next fault, directly
    worst = 0.0
    for c in (mid - 1, mid):
        for i in (j for j in range(g.n) if lev[j] == c):
            now, total, w = {(int(row[i]), int(t[i]))}, 0.0, 1.0
            for l in range(60):
                cc = mid - 1 + (c - mid + 1 + l) % 2                             # columns repeat with period two
                total += w * sum(ahead[at[(cc, *x)]] for x in now)
                now, w = {(x[0] + s[0], x[1] + s[1]) for x in now for s in out[at[(cc, *x)]]}, w * z
            worst = max(worst, total / (kappa * (1 + z) / (1 - z) ** 3))
    q = {"kappa": kappa, "drift in rows, steps per fault": sum(s[0] * k for s, k in inside.items()) / kappa, "drift in layers per fault": sum(s[1] * k for s, k in inside.items()) / kappa,
         "largest gain": max(gain.values(), default=0.0), "smallest loss one step away": max(one)[0], "step": max(one)[1], "z": z, "largest sum over the next fault / inside": worst,
         "rows": int(row.max()) + 1, "places": g.n}
    print(circuit, basis, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in q.items()}, "PASS" if q["largest gain"] < z * q["smallest loss one step away"] and worst <= 1 else "FAIL")
    return q


def table(dst):
    rows, t0 = [], time.time()
    for circuit, basis, D in (("bit flips", "X", (3, 5, 7, 9, 13, 17, 21, 31, 41)), ("A", "X", (3, 5, 7, 9, 11, 13)), ("B", "X", (3, 5, 7, 9, 11, 13)), ("B", "Z", (5, 9, 13))):
        for d in D:
            g = graph(circuit, d, 2 if circuit == "bit flips" else d, basis)
            c = Chains(g)
            k = (d + 1) // 2
            top = min(d, k + 3)
            M = c.lightest(top)
            M1 = np.zeros(top) if circuit == "bit flips" else c.one_more(top)
            m = M + M1 / 2
            r = {"circuit": circuit, "basis": basis, "d": d, "edges": g.m, "M": M.tolist(), "M'": M1.tolist(), "kappa": float(c.k.sum() / d / max(1, len(set(c.b.tolist())) / d))}
            r["WB/P^2"] = [float(m[k - 1 - j] * m[k - 1 + j] / m[k - 1] ** 2) for j in (1, 2, 3) if 0 <= k - 1 - j and k - 1 + j < top]
            r["the same, lightest sets only"] = [float(M[k - 1 - j] * M[k - 1 + j] / M[k - 1] ** 2) for j in (1, 2, 3) if 0 <= k - 1 - j and k - 1 + j < top]
            r["m_(k-1) / m_k, m_k / m_(k+1)"] = [float(m[k - 2] / m[k - 1]), float(m[k - 1] / m[k])]
            r["M' / M at k"] = float(M1[k - 1] / M[k - 1])
            rows.append(r)
            print("%-9s %s d=%2d  WB/P^2 at margins of 2, 4, 6 faults: %-24s  (lightest sets only %s)   m_(k-1)/m_k %.4g  m_k/m_(k+1) %.4g   M'/M %.3f   %.0f s" % (
                circuit, basis, d, " ".join("%.4f" % x for x in r["WB/P^2"]), " ".join("%.4f" % x for x in r["the same, lightest sets only"]), *r["m_(k-1) / m_k, m_k / m_(k+1)"], r["M' / M at k"], time.time() - t0), flush=True)
    lim = limits()
    print(lim)
    wide = {d: [bulk(d, (d + 1) // 2 - j) * bulk(d, (d + 1) // 2 + j) / bulk(d, (d + 1) // 2) ** 2 for j in (1, 2, 3) if (d + 1) // 2 > j and (d + 1) // 2 + j <= d] for d in (5, 9, 21, 41, 101, 201, 401)}
    print("bit flips, infinitely wide:", {d: [round(x, 4) for x in v] for d, v in wide.items()})
    borders = {circuit + " " + basis: box(circuit, basis) for circuit in "AB" for basis in "XZ"}
    json.dump({"rows": rows, "limits": lim, "borders": borders, "bit flips, infinitely wide": wide, "seconds": round(time.time() - t0)}, open(dst, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "--test":
        test(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        table(sys.argv[1])
