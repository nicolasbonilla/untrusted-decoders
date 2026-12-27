#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quick_gap.py -- the doubt D of a run for little more than the price of matching it once.

D is the weight of the lightest explanation with the other answer minus that of the lightest one.  The usual way asks matching a second time with the other answer forced, which makes one region grow
through half of the code.  Here the second question is not asked.  The difference between the two explanations is one path from side to side on which the pairs of the first matching alternate with new
connections: side 1 - a new connection to an event, its old pair given up, a new connection from the partner, ... - side 0.  New connections cost the distance of the two events (a table), old ones are
paid back.  The cheapest such path is searched among the pairs of the run.  It may go through a pair in both directions, which no true difference does; so the result is never above D (up to the rounding
of the weights inside the matching program), and nearly always equal to it.  As a check with the margin G this is all that is needed: where the result is above G, D is above G; where it is not, the usual
way is asked.

    python quick_gap.py check '{"code": "ours", "d": 9, "T": 9, "basis": "X", "p": 0.001, "unit": 0.5}' 20000      against matching with the answer forced, and the time of both
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numba as nb                                                                   # noqa: E402


MARKS = 4                                                                            # places whose distances to all events are known: |distance(m, a) - distance(m, b)| <= distance(a, b)


@nb.njit(cache=True)
def _far(P, i, j):
    """a lower bound of the distance of two events that needs no look at the large table"""
    z = np.float32(0)
    for k in range(1, MARKS):
        z = max(z, abs(P[i, k] - P[j, k]))
    return z


@nb.njit(cache=True)
def _gap(pairs, m, dist, one, two, marks, across, top):
    """pairs: an event and its partner, -1 for a side.  Returns the smaller of `top` and the cost of the cheapest path from side to side, and the number of events matched to side 1.

    Potentials y with y(a) + y(b) = distance for every pair: the pairs given up cost nothing, a new connection costs what is left, distance - y(a) - y(b), and this is hardly ever negative, so that only
    events near side 1 are looked at.  Where it is negative the search goes on beyond `top` by as much as all negative costs together could give back.  The events are sorted by the distance to the first
    mark, so that only neighbours in this order are compared"""
    e0, m0, y0, side1, n = np.empty(2 * m, dtype=np.int64), np.empty(2 * m, dtype=np.int64), np.empty(2 * m, dtype=np.float32), 0, 0
    for i in range(m):
        a, b = pairs[i, 0], pairs[i, 1]
        if b < 0:
            e0[n] = a
            if one[a] < two[a]:
                m0[n], side1, y0[n] = -1, side1 + 1, one[a]
            else:
                m0[n], y0[n] = -2, two[a]
            n += 1
        else:
            e0[n], e0[n + 1], m0[n], m0[n + 1] = a, b, n + 1, n
            y0[n] = y0[n + 1] = dist[a, b] / 2
            n += 2
    key = np.empty(n, dtype=np.float32)
    for i in range(n):
        key[i] = marks[e0[i], 0]
    order = np.argsort(key)
    back = np.empty(n, dtype=np.int64)
    for i in range(n):
        back[order[i]] = i
    ev, mate, y, P = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64), np.empty(n, dtype=np.float32), np.empty((n, MARKS), dtype=np.float32)     # mate: place of the partner, -1 side 1, -2 side 0
    high = np.float32(0)
    for i in range(n):
        q = order[i]
        ev[i], y[i], mate[i] = e0[q], y0[q], back[m0[q]] if m0[q] >= 0 else m0[q]
        high = max(high, y[i])
        for k in range(MARKS):
            P[i, k] = marks[ev[i], k]
    lack = np.float32(0)                                                              # all that negative costs can give back (every connection both ways)
    for turn in range(4):                                                             # move the potential inside a pair away from events that are too near
        moved, lack = False, np.float32(0)
        for i in range(n):
            x, near = ev[i], min(one[ev[i]], two[ev[i]])
            lack += max(np.float32(0), y[i] - one[x]) + max(np.float32(0), y[i] - two[x])
            for step in (1, -1):
                j = i + step
                while 0 <= j < n and abs(P[j, 0] - P[i, 0]) < y[i] + high:
                    if j != mate[i] and _far(P, i, j) < y[i] + y[j]:
                        z = dist[x, ev[j]] - y[j]
                        near = min(near, z)
                        lack += max(np.float32(0), y[i] - z)
                    j += step
            if turn < 3 and y[i] > near + 1e-3 and mate[i] >= 0:
                y[mate[i]] += y[i] - near
                high = max(high, y[mate[i]])
                y[i], moved = near, True
        if not moved:
            break
    best = min(np.float32(top), across)
    leave, todo = np.full(n, np.float32(1e9)), np.zeros(n, dtype=np.bool_)            # leave[i]: cheapest way to stand at event i with its pair given up
    left = 0
    for i in range(n):
        z, q = one[ev[i]] - y[i], mate[i]
        if q == -1:
            if not todo[i]:
                todo[i], left = True, left + 1
            leave[i] = 0.0
        elif q == -2:
            best = min(best, z)
        elif z < best + lack and z < leave[q]:
            if not todo[q]:
                todo[q], left = True, left + 1
            leave[q] = z
    count = 0
    while left and count < 8 * n + 32:
        i, low = -1, np.float32(1e9)
        for j in range(n):                                                            # the cheapest one first
            if todo[j] and leave[j] < low:
                i, low = j, leave[j]
        todo[i], left, count = False, left - 1, count + 1
        if low >= best + lack:
            break
        x, at = ev[i], low - y[i]
        best = min(best, at + two[x])
        for step in (1, -1):
            j = i + step
            while 0 <= j < n and at + abs(P[j, 0] - P[i, 0]) - high < best + lack:
                q = mate[j]
                if q != i and q != -1 and at + _far(P, i, j) - y[j] < best + lack:
                    z = at + dist[x, ev[j]] - y[j]
                    if q == -2:
                        best = min(best, z)
                    elif z < leave[q] - 1e-3 and z < best + lack:
                        if not todo[q]:
                            todo[q], left = True, left + 1
                        leave[q] = z
                j += step
    if count >= 8 * n + 32:                                                           # a closed path that seems to gain: no answer, the usual way must be asked
        best = np.float32(-1e6)
    return best, side1


@nb.njit(cache=True)
def _ways(pairs, m, dist, one, two):
    """for every detector u the least that an explanation with u turned over costs more than the lightest one, if the difference is a path from the side of `one` to u; a lower bound, as in _gap"""
    ev, mate, back, n = np.empty(2 * m, dtype=np.int64), np.empty(2 * m, dtype=np.int64), np.empty(2 * m, dtype=np.float32), 0
    for i in range(m):
        a, b = pairs[i, 0], pairs[i, 1]
        if b < 0:
            ev[n] = a
            mate[n], back[n] = (-1, one[a]) if one[a] < two[a] else (-2, two[a])
            n += 1
        else:
            ev[n], ev[n + 1], mate[n], mate[n + 1] = a, b, n + 1, n
            back[n] = back[n + 1] = dist[a, b]
            n += 2
    leave, new = np.full(n, np.float32(1e9)), np.zeros(n, dtype=np.bool_)
    for i in range(n):
        q = mate[i]
        if q == -1:
            leave[i], new[i] = min(leave[i], -back[i]), True
        elif q >= 0 and one[ev[i]] - back[i] < leave[q]:
            leave[q], new[q] = one[ev[i]] - back[i], True
    for _round in range(12):                                                          # a dozen pairs one after the other: more than any path worth looking at
        some = False
        for i in range(n):
            if not new[i]:
                continue
            new[i] = False
            row = dist[ev[i]]
            for j in range(n):
                q = mate[j]
                if j != i and q >= 0 and q != i and leave[i] + row[ev[j]] - back[j] < leave[q] - 1e-3:
                    leave[q], new[q], some = leave[i] + row[ev[j]] - back[j], True, True
        if not some:
            break
    out = one.copy()
    for i in range(n):
        if leave[i] < 1e8:
            row = dist[ev[i]]
            for u in range(len(out)):
                out[u] = min(out[u], leave[i] + row[u])                                # u = ev[i] itself: the path ends where the pair was given up
    return out


@nb.njit(cache=True)
def _ways_rows(pairs, m, row_of, dist, one, two):
    """_ways with the distances from the events alone: dist[row_of[a], u]"""
    ev, mate, back, n = np.empty(2 * m, dtype=np.int64), np.empty(2 * m, dtype=np.int64), np.empty(2 * m, dtype=np.float64), 0
    for i in range(m):
        a, b = pairs[i, 0], pairs[i, 1]
        if b < 0:
            ev[n] = a
            mate[n], back[n] = (-1, one[a]) if one[a] < two[a] else (-2, two[a])
            n += 1
        else:
            ev[n], ev[n + 1], mate[n], mate[n + 1] = a, b, n + 1, n
            back[n] = back[n + 1] = dist[row_of[a], b]
            n += 2
    leave, new = np.full(n, 1e9), np.zeros(n, dtype=np.bool_)
    for i in range(n):
        q = mate[i]
        if q == -1:
            leave[i], new[i] = min(leave[i], -back[i]), True
        elif q >= 0 and one[ev[i]] - back[i] < leave[q]:
            leave[q], new[q] = one[ev[i]] - back[i], True
    for _round in range(12):
        some = False
        for i in range(n):
            if not new[i]:
                continue
            new[i] = False
            row = dist[row_of[ev[i]]]
            for j in range(n):
                q = mate[j]
                if j != i and q >= 0 and q != i and leave[i] + row[ev[j]] - back[j] < leave[q] - 1e-3:
                    leave[q], new[q], some = leave[i] + row[ev[j]] - back[j], True, True
        if not some:
            break
    out = one.copy()
    for i in range(n):
        if leave[i] < 1e8:
            row = dist[row_of[ev[i]]]
            for u in range(len(out)):
                out[u] = min(out[u], leave[i] + row[u])
    return out


@nb.njit(cache=True)
def _many(pairs, at, dist, one, two, marks, across, top, D, side):
    for i in range(len(at) - 1):
        D[i], k = _gap(pairs[at[i]:at[i + 1]], at[i + 1] - at[i], dist, one, two, marks, across, top)
        side[i] = k & 1


def forced(M):
    """matching on the graph of the bit with the answer as an extra detector; weights only"""
    import pymatching
    X = pymatching.Matching()
    for a, b, x in zip(M.u.tolist(), M.v.tolist(), M.w.tolist()):
        if b == M.n + 1:
            X.add_boundary_edge(a, weight=x, merge_strategy="disallow")
        else:
            X.add_edge(a, b, weight=x, merge_strategy="disallow")
    return X


class Gap(object):
    def __init__(self, model):
        """model: exact_draw.Exact or ladder.Model"""
        import pymatching
        import scipy.sparse as sp
        from scipy.sparse.csgraph import dijkstra
        M, n = model, model.n
        self.n, self.bit, self.parity = n, np.asarray(M.graph.detectors), np.asarray(M.graph.parity).astype(np.int64)
        self.match = pymatching.Matching()
        one, two = np.full(n, np.inf), np.full(n, np.inf)
        r, c, x = [], [], []
        for a, b, w in zip(M.u.tolist(), M.v.tolist(), M.w.tolist()):
            if b < n:
                self.match.add_edge(a, b, weight=w, merge_strategy="disallow")
                r.append(a), c.append(b), x.append(w)
            else:
                z = one if b == n else two
                z[a] = min(z[a], w)
        near = np.minimum(one, two)
        for a in np.flatnonzero(np.isfinite(near)):
            self.match.add_boundary_edge(int(a), weight=float(near[a]))
        A = sp.csr_matrix((x, (r, c)), shape=(n, n))
        dist = dijkstra(A, directed=False)
        self.one, self.two = (np.min(dist + z[None, :], axis=1) for z in (one, two))
        self.across = float(np.min(self.one + two))
        self.dist = dist.astype(np.float32)
        self.one, self.two = self.one.astype(np.float32), self.two.astype(np.float32)
        k = [int(np.argmax(self.one))]                                                # places far from each other
        for _ in range(MARKS - 1):
            k.append(int(np.argmax(np.min(self.dist[k], axis=0))))
        k.sort(key=lambda a: -float(np.std(self.dist[a])))                            # the first one tells the events apart best
        self.marks = np.ascontiguousarray(self.dist[k].T)

    def pairs(self, S):
        """the pairs of matching for the runs S (events of the graph of the bit), one after the other, and where those of each run begin"""
        f = self.match.decode_to_matched_dets_array
        P = [f(x) for x in S]
        return np.concatenate(P) if P else np.zeros((0, 2), dtype=np.int64), np.cumsum([0] + [len(x) for x in P])

    def doubts(self, pairs, at, top=1e8):
        D, side = np.zeros(len(at) - 1, dtype=np.float32), np.zeros(len(at) - 1, dtype=np.int64)
        _many(pairs, at, self.dist, self.one, self.two, self.marks, np.float32(self.across), top, D, side)
        return D, side

    def lines(self, events):
        """for every detector u the cost of the cheapest line from side to side through u: how much more the explanation on its other side costs than the lightest one.  Never too much; the least of all is D
        or, rarely, less (a path that goes through a pair in both directions)"""
        p = self.match.decode_to_matched_dets_array(events)
        a, b = _ways(p, len(p), self.dist, self.one, self.two), _ways(p, len(p), self.dist, self.two, self.one)
        return a + b

    def __call__(self, dets, top=1e8):
        """for every run: the answer of matching and the smaller of D and `top`"""
        S = dets[:, self.bit]
        D, side = self.doubts(*self.pairs(S), top)
        return ((S @ self.parity) & 1) ^ side, D


class Told(object):
    """lines between the sides with the weights that the other kind of events suggests.  The lightest explanation of the other kind is found first; a mechanism that touches both kinds then has the
    probability SURE p / P(its pieces there) if all of these pieces are in that explanation, and MISS p if not (conditional.py).  An edge that many shared faults speak for is cheap in these weights although it is dear in
    those of its own graph alone, and the best decoder knows it."""
    SURE, MISS, LEAST = 0.9, 0.3, 0.05

    def __init__(self, model, edges, joint):
        """edges: {pieces of the other kind: number}, joint: [[probability, ...], ...] of these numbers (full_odds.Full)"""
        import scipy.sparse as sp
        g, n, m = model.graph, model.n, model.m
        self.M, self.n = model, n
        e, p, k, own = [], [], [], []
        for (q, _pieces), a, rest in zip(g.mechanisms, g.of_mechanism, g.rest):
            if a < 0:
                continue
            z = [edges[tuple(sorted(x))] for x in rest]
            e.append(a), p.append(q), k.append((z + [-1, -1])[:2]), own.append(len(z))
        self.e, self.p, self.k = np.array(e), np.array(p), np.array(k)
        # the probability of the whole set of pieces: of one piece from `joint`, of two the sum over the mechanisms that have both
        P = np.array([z[0] for z in joint] + [1.0])
        self.of = np.where(np.array(own) == 1, P[self.k[:, 0]], 1.0)
        two = np.array(own) >= 2
        if two.any():
            key = np.sort(self.k[two], axis=1)
            _u, i = np.unique(key, axis=0, return_inverse=True)
            self.of[two] = np.bincount(i.ravel(), weights=self.p[two])[i.ravel()]
        self.own = np.array(own) == 0
        r = np.concatenate([model.u, model.v])
        c = np.concatenate([np.arange(m)] * 2)
        q = r < n
        self.H = sp.csc_matrix((np.ones(int(q.sum()), dtype=np.uint8), (r[q], c[q])), shape=(n, m))
        self.inner = np.flatnonzero((model.u < n) & (model.v < n))
        self.side = [np.flatnonzero(model.v == n), np.flatnonzero(model.v == n + 1)]

    def weights(self, other):
        """weights of the edges for a run whose lightest explanation of the other kind is `other` (one number for each of its pieces)"""
        on = np.append(np.asarray(other) != 0, True)
        yes = on[self.k].all(axis=1)
        p = np.where(self.own, self.p, np.where(yes, np.minimum(self.SURE * self.p / self.of, 0.9), self.MISS * self.p))
        s = np.bincount(self.e, weights=np.log(np.abs(1 - 2 * np.minimum(p, 0.499999))), minlength=self.M.m)
        q = np.minimum((1 - np.exp(s)) / 2, 0.49)
        return np.maximum(np.log((1 - q) / q), self.LEAST)

    def lines(self, events, other, top=40.0):
        """for every detector the cost of the cheapest line between the sides through it, less that of the best of all"""
        import pymatching
        import scipy.sparse as sp
        from scipy.sparse.csgraph import dijkstra
        M, n, w = self.M, self.n, self.weights(other)
        pairs = pymatching.Matching.from_check_matrix(self.H, weights=w).decode_to_matched_dets_array(events)
        i = self.inner
        G = sp.csr_matrix((np.concatenate([w[i], w[i]]), (np.concatenate([M.u[i], M.v[i]]), np.concatenate([M.v[i], M.u[i]]))), shape=(n, n))
        ev = np.flatnonzero(events)
        side = []
        for s in self.side:                                                          # distances from a side: one more node for it
            A = sp.csr_matrix((np.concatenate([G.data, w[s]]), np.concatenate([G.indices, M.u[s]]), np.concatenate([G.indptr, [G.nnz + len(s)]])), shape=(n + 1, n + 1))
            side.append(dijkstra(A, directed=True, indices=n)[:n])
        dist = dijkstra(G, directed=False, indices=ev, limit=top) if len(ev) else np.zeros((0, n))
        dist = np.minimum(dist, 1e6)
        row = np.full(n, -1, dtype=np.int64)
        row[ev] = np.arange(len(ev))
        p = np.asarray(pairs, dtype=np.int64)
        c = _ways_rows(p, len(p), row, dist, side[0], side[1]) + _ways_rows(p, len(p), row, dist, side[1], side[0])
        return c - c.min()


def check(pt, shots, seed=1):
    import exact_draw as ED
    model = ED.Exact(pt)
    t = time.time()
    G = Gap(model)
    t_table = time.time() - t
    dets, obs = model.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    dets = np.ascontiguousarray(dets.astype(np.uint8))
    G(dets[:20])
    t = time.time()
    ans, D = G(dets)
    t1 = time.time() - t
    t = time.time()
    _a, D13 = G(dets, 13.0)
    t4 = time.time() - t
    S = dets[:, G.bit]
    t = time.time()
    for i in range(shots):
        G.match.decode_to_matched_dets_array(S[i])
    t2 = time.time() - t
    q, w, Z = forced(model), [], np.zeros((shots, model.n + 1), dtype=np.uint8)
    Z[:, :-1] = S
    t = time.time()
    for z in (0, 1):
        Z[:, -1] = z
        w.append(q.decode_batch(Z, return_weights=True)[1])
    t3 = time.time() - t
    own = ((S @ G.parity) & 1) ^ (w[1] < w[0])
    d = np.abs(w[1] - w[0])
    e = D - d
    print("only up to 13: %.1f us; asked again %d of %d, with D <= 13 %d, missed %d" % (1e6 * t4 / shots, (D13 < 13).sum(), shots, (d < 13).sum(), ((D13 >= 13) & (d < 12.99)).sum()))
    print("lower by more than 0.01: %d (with D <= 13: %d; mean of these %.2f), higher: %d" % ((e < -.01).sum(), ((e < -.01) & (d <= 13)).sum(), e[e < -.01].mean() if (e < -.01).any() else 0, (e > .01).sum()))
    print("d=%d p=%g, %.1f events: D differs by at most %.2g (mean %.2g), more than 0.01 in %d of %d, answers %d; matching once %.1f us, with the doubt %.1f us, the usual way %.1f us; table %.1f s, %.0f MB; |D| <= 13: %d" % (
        pt["d"], pt["p"], S.sum(axis=1).mean(), np.abs(D - d).max(), np.abs(D - d).mean(), (np.abs(D - d) > .01).sum(), shots, ((own != ans) & (d > .01)).sum(), 1e6 * t2 / shots, 1e6 * t1 / shots, 1e6 * t3 / shots, t_table, G.dist.nbytes / 1e6, (d <= 13).sum()))


if __name__ == "__main__":
    check(json.loads(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 20000)
