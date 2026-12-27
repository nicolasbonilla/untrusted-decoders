#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dangerous_ways.py -- the expected number of DANGEROUS paths behind the check with margin g, for a whole experiment (finite) or per round of an experiment
of any length (strip).  It bounds the probability of a wrong answer of EVERY decoder behind the check.

WHAT IS COUNTED.  S: the faults.  R_a: the lightest explanation of the events with the answer a; ties are decided by a fixed order, that is, every edge e has besides
its weight w_e a small whole number b_e, and of two equally light sets the one with the smaller sum of the b_e comes first.  (Which of the lightest explanations is
taken does not matter for the check.  The b_e only serve the proof; here they are random, always the same.)  When a wrong answer a passes, S + R_a holds a path P
between the two sides whose cost

      c_S(P) = weight of the edges of P that are no faults - weight of its faults

is at most g.  THE RULE for the pieces of P: let R be a piece of P (some steps in a row) and H ANY set of edges with the same ends and the same effect on the
answer.  R_a + R + H explains the same events with the same answer, so it does not come before R_a.  Hence

      c_S(R) <= weight of H ,   and if the two are equal, the same holds for the b_e:  b(R without faults) - b(faults of R) <= b(H) .            (*)

So a piece may cost no more than the lightest way between its ends.  (dangerous_paths.py and strip_paths.py used for H one edge only.)  Here H runs over all ways of
up to MOST edges, also those that touch one side twice.  In the strip H may only use rounds that R itself visits: then H is there in an experiment of any
length, also at its first and last round.  A path is counted in the round where it leaves the first side, so the probability of a wrong answer grows by at most the
number per round for every round far from the ends of an experiment ("strip").  Next to the last round the edges in time are a little more probable than in the
middle; "strip-any" gives every edge the largest probability that it has in any round, and then, for ANY number of rounds,

      P(wrong answer accepted)  <=  (number of layers of detectors) x (number per round)

for the check that has the weights of these probabilities in every round.

The noise: of the Pauli errors of one place of the circuit at most one happens; p_e is (at least) the sum of the probabilities of all errors that are the edge e, and
the edges of a set are all faulty with probability at most the product of the p_e.  An edge without a fault has the factor 1.

HOW.  States are the allowed words of K - 1 steps with their fault bits; a step may follow if every piece of up to K steps that it ends obeys (*).  Weights are whole
multiples of UNIT (any weights are allowed).  The distribution of the cost is carried along step by step; what leaves the range of costs or has not arrived after the
last step is bounded with exponential functions of the cost, the best of five for every place, and added.

    python dangerous_ways.py strip|strip-any D BASIS P K UNIT LOW HIGH STEPS OUT        LOW, HIGH: range of costs that is carried along, 0: chosen
    python dangerous_ways.py finite D:T BASIS P K UNIT LOW HIGH STEPS OUT               here (3.2 standard deviations, in the middle, of a closed random walk of d weights)
"""
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import explicit_bound as EB  # noqa: E402

MARGINS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0)
TILTS = (0.32, 0.38, 0.44, 0.5, 0.56)
BIG, ONE = 1 << 61, 1 << 40                                                                 # a key is weight * ONE + b


def finite_edges(d, T, basis, p):
    g = EB.circuit_graph(d, T, basis, p)
    a, b = np.minimum(g.a, g.b), np.maximum(g.a, g.b)                                 # a detector first, a side second
    if (g.S0, g.S1) != (g.n, g.n + 1) or (a >= g.n).any():
        raise SystemExit("unexpected numbering: stop")
    return g.n, np.stack([a, b, np.zeros(len(a), dtype=np.int64)], axis=1), np.asarray(g.p, dtype=float)


def by_round(d, T, basis, p):
    """the edges of an experiment of T cycles: {round of the earlier detector: {(position, position or side, shift in time): probability}}, h positions per round"""
    g = EB.circuit_graph(d, T, basis, p)
    import reopen as RO
    lat = RO.Lattice(d, T, basis)
    node_of = np.full(lat.nd, -1, dtype=np.int64)
    node_of[lat.det[lat.has]] = lat.has
    node = node_of[g.dets]
    if (node // ((T + 1) * lat.h) != lat.own).any():
        raise SystemExit("a detector of the other kind in the graph: stop")
    t, pos, h, R = (node // lat.h) % (T + 1), node % lat.h, lat.h, {}
    for a, b, q in zip(g.a.tolist(), g.b.tolist(), g.p.tolist()):
        if a >= g.n:
            a, b = b, a
        if b >= g.n:
            r, k = int(t[a]), (int(pos[a]), h if b == g.S0 else h + 1, 0)
        else:
            if (t[a], pos[a]) > (t[b], pos[b]):
                a, b = b, a
            r, k = int(t[a]), (int(pos[a]), int(pos[b]), int(t[b] - t[a]))
        if k in R.setdefault(r, {}):
            raise SystemExit("two edges with the same ends: stop")
        R[r][k] = q
    return h, R


def strip_edges(d, basis, p, T=7, anywhere=False):
    """one round of the strip, far from the ends; anywhere: every edge with the largest probability that it has in any round of an experiment"""
    h, R = by_round(d, T, basis, p)
    far = [{k: round(q, 14) for k, q in R[r].items()} for r in range(2, T - 2)]
    if any(x != far[0] for x in far):
        raise SystemExit("the graph does not repeat: stop")
    best = {}
    for r in R:
        for k, q in R[r].items():
            best[k] = max(best.get(k, 0.0), q)
    if set(best) != set(far[0]):
        raise SystemExit("an edge that is only there next to an end: stop")
    E = sorted(best)
    return h, np.array(E, dtype=np.int64), np.array([(best if anywhere else far[0])[k] for k in E])


class Ways(object):
    """h positions, S0 = h and S1 = h + 1 the sides; E: rows (position, position or side, shift in time); p: probability of each edge"""

    def __init__(self, h, E, p, unit, most=3, order=2026):
        self.h, self.S0, self.S1, self.unit, self.most = h, h, h + 1, unit, most
        self.p = -0.5 * np.log1p(-2 * p)                                              # at least the sum of what was combined
        self.W = np.maximum(np.rint(np.log((1 - p) / p) / unit).astype(np.int64), 1)
        self.b = np.random.default_rng(order).integers(0, 1 << 10, size=len(p))
        self.key = self.W * ONE + self.b
        a, b, s = np.asarray(E, dtype=np.int64).T
        e = np.arange(len(a))
        tail, head = np.concatenate([a, b]), np.concatenate([b, a])
        disp, edge = np.concatenate([s, -s]), np.concatenate([e, e])
        ok = (head != self.S0) & (tail != self.S1)
        self.tail, self.head, self.disp, self.edge, self.k = tail[ok], head[ok], disp[ok], edge[ok], int(ok.sum())
        self.first, self.last = self.tail == self.S0, self.head == self.S1
        self.prob = np.stack([np.ones(self.k), self.p[self.edge]], axis=1)
        self.cost = np.stack([self.W[self.edge], -self.W[self.edge]], axis=1)
        self.keys = np.stack([self.key[self.edge], -self.key[self.edge]], axis=1)
        self.off = 8 * max(int(np.abs(s).max()), 1)
        inner = ~self.first & ~self.last
        o = np.argsort(self.tail[inner], kind="stable")
        self.ex, self.ey, self.es, self.ev = (z[inner][o] for z in (self.tail, self.head, self.disp, self.key[self.edge]))
        self.lo, self.hi = np.searchsorted(self.ex, np.arange(h)), np.searchsorted(self.ex, np.arange(h), side="right")
        self.tables = {}

    def code(self, x, y, s):
        return (x * (self.h + 2) + y) * (2 * self.off + 1) + s + self.off

    def table(self, lo, hi):
        """the first ways of at most `most` edges that stay in the rounds lo .. hi (the start is in round 0): the least key"""
        if (lo, hi) in self.tables:
            return self.tables[lo, hi]
        side = [np.full(self.h, BIG), np.full(self.h, BIG)]
        np.minimum.at(side[0], self.head[self.first], self.key[self.edge[self.first]])
        np.minimum.at(side[1], self.tail[self.last], self.key[self.edge[self.last]])
        q = (self.es >= lo) & (self.es <= hi)
        X, Y, S, V = [self.ex[q]], [self.ey[q]], [self.es[q]], [self.ev[q]]
        for _n in range(self.most - 1):
            a, b, c, w = X[-1], Y[-1], S[-1], V[-1]
            cnt = (self.hi - self.lo)[b]
            i = np.repeat(np.arange(len(a)), cnt)
            j = self.lo[b[i]] + np.arange(len(i)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            a, b, c, w = a[i], self.ey[j], c[i] + self.es[j], w[i] + self.ev[j]
            q = (c >= lo) & (c <= hi)
            a, b, c, w = a[q], b[q], c[q], w[q]
            k = self.code(a, b, c)
            o = np.lexsort((w, k))
            keep = o[np.concatenate([[True], k[o][1:] != k[o][:-1]])]
            X.append(a[keep]), Y.append(b[keep]), S.append(c[keep]), V.append(w[keep])
        out = []
        for m in (0, 1):                                                                # from a detector in round 0 to a side, through other detectors
            z = side[m].copy()
            for a, b, w in zip(X[:-1], Y[:-1], V[:-1]):
                np.minimum.at(z, a, np.minimum(w + side[m][b], BIG))
            out.append(z)
        k, v = self.code(np.concatenate(X), np.concatenate(Y), np.concatenate(S)), np.concatenate(V)
        o = np.lexsort((v, k))
        k, v = k[o], v[o]
        first = np.concatenate([[True], k[1:] != k[:-1]])
        self.tables[lo, hi] = (k[first], v[first], out)
        return self.tables[lo, hi]

    def way(self, x, y, s, lo, hi):
        """the least key of an H for pieces from x (round 0) to y (round s) that visit the rounds lo .. hi"""
        out = np.full(len(x), BIG)
        for l, u in sorted(set(zip(lo.tolist(), hi.tolist()))):
            r = (lo == l) & (hi == u)
            a, b = r & (x == self.S0), r & (y == self.S1)
            q = r & ~a & ~b
            keys, vals, side = self.table(l, u)
            c = b & ~a
            out[c] = side[1][x[c]]
            for sh in np.unique(s[r]).tolist():                                         # seen from y the rounds are l - s .. u - s
                other = self.table(l - sh, u - sh)[2]
                c = a & ~b & (s == sh)
                out[c] = other[0][y[c]]
                c = q & (s == sh)
                out[c] = np.minimum(side[0][x[c]] + other[0][y[c]], side[1][x[c]] + other[1][y[c]])
            k = self.code(x[q], y[q], s[q])
            i = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
            out[q] = np.minimum(out[q], np.where(keys[i] == k, vals[i], BIG))
        return out

    def words(self, K):
        """allowed words of 1 .. K steps; for each longer word the numbers of the word without its last and without its first step"""
        n, b = np.repeat(np.arange(self.k), 2), np.tile([0, 1], self.k)
        s = self.disp[n]
        w = {"i": n[:, None], "b": b[:, None], "s": s, "key": self.keys[n, b], "lo": np.minimum(s, 0), "hi": np.maximum(s, 0)}
        ok = w["key"] <= self.way(self.tail[n], self.head[n], s, w["lo"], w["hi"])
        L = [{k: v[ok] for k, v in w.items()}]
        for m in range(2, K + 1):
            A = L[-1]
            if m == 2:
                left, right = self.head[A["i"][:, 0]], self.tail[A["i"][:, 0]]
            else:
                pack = lambda i, z: np.sum((2 * i + z) * (2 * self.k) ** np.arange(m - 2)[None, :], axis=1)      # noqa: E731
                left, right = pack(A["i"][:, 1:], A["b"][:, 1:]), pack(A["i"][:, :-1], A["b"][:, :-1])
            o = np.argsort(right, kind="stable")
            lo, hi = np.searchsorted(right[o], left), np.searchsorted(right[o], left, side="right")
            cnt = np.where(self.last[A["i"][:, -1]], 0, hi - lo)
            p = np.repeat(np.arange(len(left)), cnt)
            q = o[lo[p] + np.arange(len(p)) - np.repeat(np.cumsum(cnt) - cnt, cnt)]
            i, z = np.concatenate([A["i"][p], A["i"][q][:, -1:]], axis=1), np.concatenate([A["b"][p], A["b"][q][:, -1:]], axis=1)
            s, c = A["s"][p] + self.disp[i[:, -1]], A["key"][p] + self.keys[i[:, -1], z[:, -1]]
            l, u = np.minimum(A["lo"][p], s), np.maximum(A["hi"][p], s)
            x, y = self.tail[i[:, 0]], self.head[i[:, -1]]
            ok = (c <= self.way(x, y, s, l, u)) & ~((x == y) & (s == 0))
            L.append({"i": i[ok], "b": z[ok], "s": s[ok], "key": c[ok], "lo": l[ok], "hi": u[ok], "from": p[ok], "to": q[ok]})
        for w in L:
            w["c"] = self.cost[w["i"], w["b"]].sum(axis=1)
        return L

    def ahead(self, Mt, prob, cost, last, s):
        """an upper bound on the sum, over all ways to go on from a state to the other side, of (factors) x exp(-s x cost); None if the sum does not converge"""
        letter, end = prob * np.exp(-s * self.unit * cost), last.astype(float)
        step = lambda z: Mt @ (letter * z)                                             # noqa: E731
        V, one, done = end.copy(), np.ones(len(end)), False
        for _it in range(1000):                                                        # from below
            N, nu = end + step(V), 1.0 + step(one)
            done = max(np.max(np.abs(N - V)), np.max(np.abs(nu - one) / nu)) < 1e-10
            V, one = N, nu
            if done or nu.max() > 1e12:
                break
        if not done or not np.all(1.0 + step(1.001 * one) <= 1.001 * one):
            return None
        V = V + 1e-9 * 1.001 * one                                                     # a super-solution ...
        assert np.all(end + step(V) <= V)
        for _it in range(400):                                                         # ... stays one when the map is applied, and comes down
            N = end + step(V)
            done = np.max(1 - N / np.maximum(V, 1e-300)) < 1e-6
            V = N
            if done:
                break
        return V * (1 + 1e-9)

    def count(self, K, low, high, steps, tilts=TILTS, margins=MARGINS, small=False):
        L = self.words(K)
        A, B, u = L[K - 2], L[K - 1], self.unit
        n, i, b = len(A["c"]), A["i"], A["b"]
        M = sp.csr_matrix((np.ones(len(B["c"]), dtype=np.float32 if small else float), (B["to"], B["from"])), shape=(n, n))
        prob, cost = self.prob[i[:, -1], b[:, -1]], self.cost[i[:, -1], b[:, -1]]
        start, last, c0 = np.where(self.first[i[:, 0]], np.prod(self.prob[i, b], axis=1), 0.0), self.last[i[:, -1]], A["c"]
        short = []                                                                     # paths of fewer than K - 1 steps
        for m in range(1, K - 1):
            w = L[m - 1]
            q = self.first[w["i"][:, 0]] & self.last[w["i"][:, -1]]
            short.append((w["c"][q], np.prod(self.prob[w["i"], w["b"]], axis=1)[q]))
        del L, B
        Mt = M.T.tocsr().astype(float)
        V = {s: self.ahead(Mt, prob, cost, last, s) for s in tilts}
        V = {s: v for s, v in V.items() if v is not None}
        if not V:
            return None
        one = {s: float((start * np.exp(-s * u * c0)) @ v) for s, v in V.items()}
        s0 = min(one, key=one.get)
        lo, hi = -int(low / u), int(high / u)
        nb, far = hi - lo + 1, int(np.max(np.abs(cost)))
        fact = np.exp(-s0 * u * (np.arange(nb) + lo))
        groups = [(v, np.flatnonzero(cost == v)) for v in np.unique(cost)]
        T = np.zeros((n, nb), dtype=np.float32 if small else float)
        at = np.flatnonzero(start > 0)
        T[at, c0[at] - lo] = start[at]
        out, above, below, alive = np.zeros(nb), np.zeros((n, far)), np.zeros((n, far)), None
        for c, q in short:
            np.add.at(out, c - lo, q)
        for r in range(1, steps + 1):
            out += T[last].sum(axis=0, dtype=float)
            T[last] = 0.0
            alive = T @ fact.astype(T.dtype)
            if r == steps or float(V[s0] @ alive) < 1e-7 * max(out[:1 - lo].sum(), 1e-300):
                break
            R = M @ T
            T[:] = 0.0
            for v, rows in groups:
                X = R[rows] * prob[rows, None].astype(T.dtype)
                if v > 0:
                    T[rows, v:] = X[:, :nb - v]
                    above[rows, :v] += X[:, nb - v:]                                   # costs hi + 1 ... hi + v
                else:
                    T[rows, :nb + v] = X[:, -v:]
                    below[rows, :-v] += X[:, :-v][:, ::-1]                             # costs lo - 1 ... lo + v
            del R
        up = 1 + (1e-4 if small else 1e-9)
        cum, rec = np.cumsum(out) * up, {}
        flushed = 2.4e-38 * r if small else 0.0                                        # single precision: what may have been lost below its smallest number, per place
        for g in margins:                                                              # every lost part is bounded with the tilt that is best for its place
            rest = float(V[s0] @ alive) * math.exp(s0 * g)
            for sign, Z, edge in ((1, above, hi), (-1, below, lo)):
                best = np.full(n * far, np.inf).reshape(n, far)
                for s, v in V.items():
                    np.minimum(best, v[:, None] * np.exp(s * (g - u * (edge + sign * np.arange(1, far + 1))))[None, :], out=best)
                rest += float((Z * best).sum())
            if small:
                rest += flushed * float(V[s0].sum() * fact.sum()) * math.exp(s0 * g)
            rec[str(g)] = {"paths": float(cum[int(math.floor(g / u + 1e-9)) - lo]), "rest": rest * up}
        rec["one_exponential"], rec["tilt"], rec["steps"], rec["states"] = one[s0], s0, r, n
        return rec


def value(r, g):
    return r[g]["paths"] + r[g]["rest"]


def main(a):
    kind, basis, p, K, unit, low, high, steps, t = a[1], a[3], float(a[4]), int(a[5]), float(a[6]), float(a[7]), float(a[8]), int(a[9]), time.time()
    if kind != "finite":
        d = int(a[2])
        h, E, q = strip_edges(d, basis, p, anywhere=kind == "strip-any")
        rec = {"d": d, "basis": basis, "p": p, "K": K, "unit": unit, "edges_per_round": len(E), "ends": kind == "strip-any"}
    else:
        d, T = (int(x) for x in a[2].split(":"))
        h, E, q = finite_edges(d, T, basis, p)
        rec = {"d": d, "T": T, "basis": basis, "p": p, "K": K, "unit": unit, "edges": len(E)}
    S = Ways(h, E, q, unit)
    if low == 0 or high == 0:
        w = float(np.max(S.W)) * unit
        low, high = low or 12 + 1.6 * w * math.sqrt(d), high or 12 + 1.6 * w * math.sqrt(d)
    rec["range"] = [round(low, 1), round(high, 1)]
    r = rec["correlated"] = S.count(K, low, high, steps, small=os.environ.get("SMALL") == "1")
    rec["weights"], rec["seconds"] = sorted(set(S.W.tolist())), time.time() - t
    with open(a[10], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print("%s %s %s p=%g K=%d: " % (kind, a[2], basis, p, K)
          + ("no convergence" if r is None else ", ".join("g=%s %.3g" % (g, value(r, g)) for g in ("0.0", "3.0", "6.0")) + " (rest %.0g, one exponential %.3g at tilt %g, %d states, %d steps)" % (r["3.0"]["rest"], r["one_exponential"], r["tilt"], r["states"], r["steps"])) + "; %.0f s" % rec["seconds"], flush=True)


if __name__ == "__main__":
    main(sys.argv)
