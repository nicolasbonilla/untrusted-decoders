#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fastgap.py -- the least weight of an explanation with the answer 0 and with the answer 1, exactly, for many shots, each with its OWN
weights (conditional.py: the weights depend on the shot through the other kind of checks).  conditional.explain builds one matching
graph per shot; here, for few events, the same two numbers come from shortest paths and a sum over subsets of the events:

  1. dist0, dist1 = distance of every check to the two sides (S0, S1), D = distance between the sides;
  2. from every event a search that stops at the checks u with g(u) >= min(b0 + dist0[u], b1 + dist1[u]) (b0, b1: distances of the event
     itself): behind them no pair of events is cheaper than sending both to the same side, which gives the same answer;
  3. events joined by a useful pair form groups; in each group f[subset][parity of the events sent to S1] by dynamic programming;
  4. the groups are added up parity by parity; a path from side to side (cost D) changes the parity.

A group with more than TOP events is not summed over its subsets: the matching program gets that shot as a small problem, the events and
the two sides with the distances of steps 1 and 2 (some twenty nodes instead of the whole graph).
Test: selftest() against conditional.explain, same shots, same weights.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:
    raise SystemExit("this program needs numba: pip install -r requirements-all.txt")

TOP = 13
FLOOR = 0.02


@njit(cache=False)
def _push(heap_d, heap_u, size, d, u):
    i = size
    while i > 0:
        j = (i - 1) >> 1
        if heap_d[j] <= d:
            break
        heap_d[i], heap_u[i] = heap_d[j], heap_u[j]
        i = j
    heap_d[i], heap_u[i] = d, u
    return size + 1


@njit(cache=False)
def _pop(heap_d, heap_u, size):
    d0, u0 = heap_d[0], heap_u[0]
    size -= 1
    if size > 0:
        d, u = heap_d[size], heap_u[size]
        i = 0
        while True:
            j = 2 * i + 1
            if j >= size:
                break
            if j + 1 < size and heap_d[j + 1] < heap_d[j]:
                j += 1
            if heap_d[j] >= d:
                break
            heap_d[i], heap_u[i] = heap_d[j], heap_u[j]
            i = j
        heap_d[i], heap_u[i] = d, u
    return d0, u0, size


@njit(cache=False)
def _side(side_u, side_e, n, ptr, nbr, eid, w, dist, hd, hu):
    """distance of every check from a side"""
    for u in range(n):
        dist[u] = np.inf
    size = 0
    for k in range(len(side_u)):
        c = w[side_e[k]]
        if c < dist[side_u[k]]:
            dist[side_u[k]] = c
            size = _push(hd, hu, size, c, side_u[k])
    while size > 0:
        d, u, size = _pop(hd, hu, size)
        if d > dist[u]:
            continue
        for k in range(ptr[u], ptr[u + 1]):
            v = nbr[k]
            if v >= n:
                continue
            c = d + w[eid[k]]
            if c < dist[v]:
                dist[v] = c
                size = _push(hd, hu, size, c, v)


@njit(cache=False)
def _near(ev, m, n, ptr, nbr, eid, u0, e0, u1, e1, w, dist0, dist1, g, stamp, tick, hd, hu, pair, place):
    """distances to the sides, between the sides (returned) and between the events (pair; infinite = no use); ev = the m events"""
    _side(u0, e0, n, ptr, nbr, eid, w, dist0, hd, hu)
    D = np.inf
    for k in range(len(u1)):
        c = dist0[u1[k]] + w[e1[k]]
        if c < D:
            D = c
    if m == 0:
        return D, tick
    _side(u1, e1, n, ptr, nbr, eid, w, dist1, hd, hu)
    for i in range(m):
        place[ev[i]] = i
        for j in range(m):
            pair[i, j] = np.inf
    for i in range(m):
        tick += 1
        s = ev[i]
        b0, b1 = dist0[s], dist1[s]
        g[s], stamp[s] = 0.0, tick
        size = _push(hd, hu, 0, 0.0, s)
        while size > 0:
            d, u, size = _pop(hd, hu, size)
            if d > g[u] or d >= min(b0 + dist0[u], b1 + dist1[u]):
                continue
            j = place[u]
            if j >= 0 and j != i and d < pair[i, j]:
                pair[i, j] = d
                pair[j, i] = d
            for k in range(ptr[u], ptr[u + 1]):
                v = nbr[k]
                if v >= n:
                    continue
                c = d + w[eid[k]]
                if stamp[v] != tick or c < g[v]:
                    g[v], stamp[v] = c, tick
                    size = _push(hd, hu, size, c, v)
    for i in range(m):
        place[ev[i]] = -1
    return D, tick


@njit(cache=False)
def _shot(ev, m, n, ptr, nbr, eid, u0, e0, u1, e1, w, dist0, dist1, g, stamp, tick, hd, hu, pair, place, f, comp, todo, members):
    """(W with an even number of edges into S1, W with an odd one, D, done 1/0, tick)"""
    D, tick = _near(ev, m, n, ptr, nbr, eid, u0, e0, u1, e1, w, dist0, dist1, g, stamp, tick, hd, hu, pair, place)
    if m == 0:
        return 0.0, D, D, 1, tick
    for i in range(m):
        comp[i] = -1
    A, B = 0.0, np.inf
    ok = 1
    for i in range(m):
        if comp[i] >= 0:
            continue
        top, k = 1, 0                                                      # one group
        todo[0] = i
        comp[i] = i
        while top > 0:
            top -= 1
            a = todo[top]
            members[k] = a
            k += 1
            for j in range(m):
                if comp[j] < 0 and pair[a, j] < np.inf:
                    comp[j] = i
                    todo[top] = j
                    top += 1
        if k > TOP:
            ok = 0
            break
        f[0, 0], f[0, 1] = 0.0, np.inf
        for mask in range(1, 1 << k):
            low = 0
            while not (mask >> low) & 1:
                low += 1
            rest = mask ^ (1 << low)
            a = members[low]
            x0, x1 = dist0[ev[a]], dist1[ev[a]]
            p = min(f[rest, 0] + x0, f[rest, 1] + x1)
            q = min(f[rest, 1] + x0, f[rest, 0] + x1)
            r, j = rest, 0
            while r:
                if r & 1:
                    c = pair[a, members[j]]
                    if c < np.inf:
                        z = rest ^ (1 << j)
                        p = min(p, f[z, 0] + c)
                        q = min(q, f[z, 1] + c)
                r >>= 1
                j += 1
            f[mask, 0], f[mask, 1] = p, q
        full = (1 << k) - 1
        p, q = f[full, 0], f[full, 1]
        A, B = min(A + p, B + q), min(A + q, B + p)
    return min(A, B + D), min(B, A + D), D, ok, tick


@njit(cache=False)
def _many(events, lab, n, ptr, nbr, eid, u0, e0, u1, e1, base, basew, F, fptr, fsig, slen, sptr, sedge, sval, W, explicit, out, D, done):
    """W: explicit weights per shot if `explicit`, else they are made from F, the matched edges of the other kind"""
    N, m = len(events), len(basew)
    dist0, dist1, g = np.empty(n), np.empty(n), np.empty(n)
    stamp = np.zeros(n, np.int64)
    hd, hu = np.empty(4 * len(nbr) + 16), np.empty(4 * len(nbr) + 16, np.int64)
    pair = np.empty((n, n))
    place = np.full(n, -1, np.int64)
    f = np.empty((1 << TOP, 2))
    comp, todo, members, ev = np.empty(n, np.int64), np.empty(n * 4, np.int64), np.empty(n, np.int64), np.empty(n, np.int64)
    cnt = np.zeros(len(slen), np.int64)
    x, w = base.copy(), basew.copy()
    hit = np.empty(m * 4, np.int64)
    tick = 0
    for s in range(N):
        k, par = 0, 0
        for u in range(n):
            if events[s, u]:
                ev[k] = u
                k += 1
                par ^= lab[u]
        h = 0
        if explicit:
            w[:] = W[s]
        else:
            for q in range(F.shape[1]):
                if F[s, q]:
                    for a in range(fptr[q], fptr[q + 1]):
                        j = fsig[a]
                        cnt[j] += 1
                        if cnt[j] == slen[j]:
                            for b in range(sptr[j], sptr[j + 1]):
                                x[sedge[b]] += sval[b]
                                hit[h] = sedge[b]
                                h += 1
            for b in range(h):
                e = hit[b]
                y = min(max(np.exp(min(x[e], 0.0)), 0.0), 1 - 1e-9)
                w[e] = max(np.log((1 + y) / (1 - y)), FLOOR)
        c0, c1, D[s], done[s], tick = _shot(ev, k, n, ptr, nbr, eid, u0, e0, u1, e1, w, dist0, dist1, g, stamp, tick, hd, hu, pair, place, f, comp, todo, members)
        out[par, s], out[1 - par, s] = c0, c1                              # answer = (edges into S1) + (labels of the events), mod 2
        if not explicit:
            for q in range(F.shape[1]):                                    # back to the weights without the other kind
                if F[s, q]:
                    for a in range(fptr[q], fptr[q + 1]):
                        cnt[fsig[a]] = 0
            for b in range(h):
                x[hit[b]], w[hit[b]] = base[hit[b]], basew[hit[b]]


@njit(cache=False)
def _pairs(ev, n, ptr, nbr, eid, u0, e0, u1, e1, w):
    """one shot: (distances of the events to S0 and to S1, between the events, between the sides)"""
    m = len(ev)
    dist0, dist1, g = np.empty(n), np.empty(n), np.empty(n)
    hd, hu = np.empty(4 * len(nbr) + 16), np.empty(4 * len(nbr) + 16, np.int64)
    pair = np.empty((m, m))
    D, _t = _near(ev, m, n, ptr, nbr, eid, u0, e0, u1, e1, w, dist0, dist1, g, np.zeros(n, np.int64), 0, hd, hu, pair, np.full(n, -1, np.int64))
    return dist0[ev], dist1[ev], pair, D


class Fast(object):
    """the two weights for the shots of a conditional.Conditional object"""

    def __init__(self, C):
        self.C, g = C, C.g
        self.g = g
        inc = [[] for _ in range(g.n)]
        for e in range(g.m):
            inc[int(g.a[e])].append((int(g.b[e]), e))
            if g.b[e] < g.n:
                inc[int(g.b[e])].append((int(g.a[e]), e))
        self.ptr = np.cumsum([0] + [len(x) for x in inc]).astype(np.int64)
        self.nbr = np.array([j for x in inc for j, _e in x], dtype=np.int64)
        self.eid = np.array([e for x in inc for _j, e in x], dtype=np.int64)
        self.e0, self.e1 = np.flatnonzero(g.b == g.S0), np.flatnonzero(g.b == g.S1)
        self.u0, self.u1 = g.a[self.e0], g.a[self.e1]
        self.base = np.asarray(C.base, dtype=np.float64)
        y = np.clip(np.exp(np.minimum(self.base, 0.0)), 0.0, 1 - 1e-9)
        self.basew = np.maximum(np.log((1 + y) / (1 - y)), FLOOR)
        by = [[] for _ in range(C.nf)]
        for j, fs in enumerate(C.sig):
            for f in fs:
                by[f].append(j)
        self.fptr = np.cumsum([0] + [len(x) for x in by]).astype(np.int64)
        self.fsig = np.array([j for x in by for j in x], dtype=np.int64)
        self.slen = np.array([len(fs) for fs in C.sig], dtype=np.int64)
        d = C.delta.tocsr()
        self.sptr, self.sedge, self.sval = d.indptr.astype(np.int64), d.indices.astype(np.int64), d.data.astype(np.float64)
        self.lab = g.lab.astype(np.int64)

    def costs(self, ev, F=None, W=None):
        """(costs of the answers 0 and 1 (2, N), D (N), by_matching: how many shots the matching program did)"""
        N = len(ev)
        out, D, done = np.empty((2, N)), np.empty(N), np.empty(N, np.int64)
        if W is None:
            F = np.ascontiguousarray(F.astype(np.uint8))
            W = np.zeros((1, 1))
            ex = False
        else:
            W, ex = np.ascontiguousarray(np.asarray(W, dtype=np.float64)), True
            F = np.zeros((1, 0), dtype=np.uint8)
        _many(np.ascontiguousarray(ev.astype(np.uint8)), self.lab, self.g.n, self.ptr, self.nbr, self.eid, self.u0, self.e0, self.u1, self.e1, self.base, self.basew,
              F, self.fptr, self.fsig, self.slen, self.sptr, self.sedge, self.sval, W, ex, out, D, done)
        bad = np.flatnonzero(done == 0)
        if len(bad):
            w = W[bad] if ex else self.weights(F[bad])
            for i, k in enumerate(bad):
                out[:, k] = self.small(ev[k], w[i])
        return out, D, len(bad)

    def small(self, ev, w):
        """the two costs of one shot: the matching program on the events and the two sides only"""
        import pymatching
        e = np.flatnonzero(ev).astype(np.int64)
        b0, b1, pair, D = _pairs(e, self.g.n, self.ptr, self.nbr, self.eid, self.u0, self.e0, self.u1, self.e1, np.ascontiguousarray(w))
        m = len(e)
        M = pymatching.Matching()                                          # S0 = the boundary, S1 = node m
        for i in range(m):
            M.add_boundary_edge(i, weight=float(b0[i]))
            M.add_edge(i, m, weight=float(b1[i]))
            for j in range(i):
                if pair[i, j] < np.inf:
                    M.add_edge(i, j, weight=float(pair[i, j]))
        M.add_boundary_edge(m, weight=float(D))
        s = np.ones(m + 1, dtype=np.uint8)
        lab, c = int(self.lab[e].sum()) & 1, [0.0, 0.0]
        for q in (0, 1):
            s[m] = q
            c[q ^ lab] = M.decode(s, return_weight=True)[1]
        return c

    def weights(self, F):
        """the weights of conditional.weights, from the matched edges of the other kind"""
        import scipy.sparse as sp
        S = np.ones((len(F), len(self.C.sig)))
        for j, fs in enumerate(self.C.sig):
            for f in fs:
                S[:, j] *= F[:, f]
        x = np.exp(np.minimum(self.base[None, :] + (sp.csr_matrix(S) @ self.C.delta).toarray(), 0.0))
        x = np.clip(x, 0.0, 1 - 1e-9)
        return np.maximum(np.log((1 + x) / (1 - x)), FLOOR)


def compare(C, dets, tol=1e-2, step=250):
    """against conditional.explain on the same shots: (shots, largest difference of a cost, other class with a gap above tol)"""
    q, worst, other = Fast(C), 0.0, 0
    ev = dets[:, C.g.dets]
    for s in range(0, len(ev), step):
        F = C.other_kind(dets[s:s + step])
        a, _D, _k = q.costs(ev[s:s + step], F)
        _x, b = C.explain(ev[s:s + step], C.weights(dets[s:s + step]))
        worst = max(worst, float(np.abs(a - b).max()))
        other += int((((a[1] < a[0]) != (b[1] < b[0])) & (np.abs(b[1] - b[0]) > tol)).sum())
    return len(ev), worst, other
