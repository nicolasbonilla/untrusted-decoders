#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exact_draw.py -- independent draws from the runs that the worst decoder behind the check gets wrong, at error rates far below what can be counted.

The proof bounds the error of every decoder behind the check with margin G by a sum over pairs (L, A): L a path between the two sides of the code, A the faults on it, with a cost
c = w(L without A) - w(A) of at most G.  Here the same list is used to DRAW runs.

  1. Draw a pair (L, A) with probability  Pr(the faults on L are A) exp(-s c) / Z , and keep it with probability exp(s (c - G)) if c <= G; otherwise start again.
  2. Draw the faults off L from the noise.  This gives a run E.
  3. Find the lightest explanation X of its events with the wrong answer.  Where E and X differ there is a path between the sides.  Take one by a fixed rule (fewest edges, then smallest
     numbers).  Keep the run if this path is L and if the doubt D(E) is at most G.

Every run with D <= G has exactly one path of step 3, and the pair that belongs to it is on the list (the lemma of the proof: no piece of it costs more than another way between its ends,
or X would not be the lightest).  So a run is kept with a probability proportional to its own, kept runs are independent, and

     W(G) = Pr(D <= G) = Z exp(s G) x (runs kept in step 3) / (pairs drawn in step 1),        without bias, with the error of a coin toss.

These are all the runs on which some decoder can err behind the check with a margin up to G: the error of a decoder behind the check is W(G) times the share of these runs that it gets wrong.

Ties: the matcher works with weights that are larger than those of the check by less than 1e-4, a fixed draw for every edge, so that no two explanations are equally light; the list is made
with the same weights (and a little slack for the rounding of the matcher).  D is computed with the weights of the check.

    python exact_draw.py test                                    small codes against counting
    python exact_draw.py all                                     distance 3 against the enumeration of all sets of up to six faults
    python exact_draw.py one '{"code": "ours", ...}' G RUNS SEED OUT.json
Job task, kind "draw": tag, points (as in ladder.py, with "G", "limit_s", "most", "batch"), workers, seed.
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
import ladder as LA                                                                  # noqa: E402

TIE, SLACK, ABOVE = 1e-4, 2e-5, 0.02                                                  # ABOVE: the tie breaks add less than this to the cost of a path
TILTS = (0.36, 0.40, 0.44, 0.48, 0.52)
MARGINS = LA.MARGINS


class Exact(LA.Model):
    """the model of ladder.py with one matcher whose weights break all ties"""

    def build(self, copies=1):
        import pymatching
        self.wm = self.w + TIE * np.random.default_rng(20261225).random(self.m)
        M = pymatching.Matching()
        for i, (a, b, x) in enumerate(zip(self.u.tolist(), self.v.tolist(), self.wm.tolist())):
            a, b = min(a, b), max(a, b)
            if b == self.n + 1:
                M.add_boundary_edge(a, weight=x, fault_ids=i, merge_strategy="disallow")
            else:
                M.add_edge(a, b, weight=x, fault_ids=i, merge_strategy="disallow")
        self.match = [M]


def spread(cnt):
    """0 .. cnt[0]-1, 0 .. cnt[1]-1, ... and the number of the group of each"""
    i = np.repeat(np.arange(len(cnt)), cnt)
    return i, np.arange(len(i)) - np.repeat(np.cumsum(cnt) - cnt, cnt)


class Walks(object):
    """the list of the proof: walks from side 0 to side 1 with their faults, no piece of up to three steps dearer than the lightest way of up to three edges between its ends"""

    def __init__(self, M, G, tilts=TILTS, chunk=2_000_000):
        self.M, self.G, n = M, G, M.n
        self.S1, self.S0 = n, n + 1
        e = np.arange(M.m)
        tail, head, edge = np.concatenate([M.u, M.v]), np.concatenate([M.v, M.u]), np.concatenate([e, e])
        ok = (head != self.S0) & (tail != self.S1)
        tail, head, edge = tail[ok], head[ok], edge[ok]
        o = np.argsort(tail, kind="stable")
        tail, head, edge = tail[o], head[o], edge[o]
        self.near(tail, head, M.wm[edge])
        # words of one step: a step and its fault bit
        z, b = np.repeat(np.arange(len(tail)), 2), np.tile([0, 1], len(tail))
        x, y, f = tail[z], head[z], edge[z]
        c = np.where(b == 1, -M.wm[f], M.wm[f])
        ok = c <= self.way(x, y) + SLACK
        x, y, f, b, c = (q[ok] for q in (x, y, f, b, c))
        self.edge, self.bit, self.cost, self.x, self.y = f, b, c, x, y
        share = np.where(b == 1, M.p[f], 1 - M.p[f])
        # words of two steps are the states
        lo, hi = np.searchsorted(x, y), np.searchsorted(x, y, side="right")
        i, k = spread(np.where(y == self.S1, 0, hi - lo))
        j = lo[i] + k
        c2 = c[i] + c[j]
        ok = (x[i] != y[j]) & (c2 <= self.way(x[i], y[j]) + SLACK)
        i, j, c2 = i[ok], j[ok], c2[ok]
        self.first, self.last, N = i, j, len(i)
        self.states = N
        end = y[j] == self.S1
        # a state may follow if it begins with the last step and the three steps obey the rule
        lo, hi = np.searchsorted(i, j), np.searchsorted(i, j, side="right")
        cnt = np.where(end, 0, hi - lo)
        cut = np.searchsorted(np.cumsum(cnt), np.arange(chunk, cnt.sum() + chunk, chunk))
        rows, cols = [], []
        for a0, a1 in zip(np.concatenate([[0], np.minimum(cut + 1, N)]), np.concatenate([np.minimum(cut + 1, N), [N]])):
            if a1 <= a0:
                continue
            r, k = spread(cnt[a0:a1])
            r = r + a0
            q = lo[r] + k
            ok = (x[i[r]] != y[j[q]]) & (c2[r] + c[j[q]] <= self.way(x[i[r]], y[j[q]]) + SLACK)
            rows.append(r[ok].astype(np.int32)), cols.append(q[ok].astype(np.int32))
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        ptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=N))])
        del rows
        begin, best = x[i] == self.S0, None
        for t in tilts:                                                              # the tilt with the smallest bound for the margin G: fewest draws in vain
            let = share * np.exp(-t * c)
            T = sp.csr_matrix((let[j][cols], cols, ptr), shape=(N, N))
            V, it = self.future(T, end)
            if V is None:
                continue
            q = np.where(begin, let[i] * let[j], 0.0) * V
            Z = float(q.sum())
            if best is None or Z * math.exp(t * (G + ABOVE)) < best[0]:
                best = (Z * math.exp(t * (G + ABOVE)), t, Z, V, q, let, it)
        if best is None:
            raise SystemExit("the sum over all paths does not converge for any of the tilts: stop")
        self.scale, self.s, self.Z, V, q, let, self.rounds = best
        self.begin = np.cumsum(q) / q.sum()
        rows = np.repeat(np.arange(N), np.diff(ptr))
        with np.errstate(all="ignore"):
            step = np.where(V[rows] > 0, let[j][cols] * V[cols] / V[rows], 0.0)
        run = np.cumsum(step)
        base = np.concatenate([[0.0], run])[ptr[:-1]]
        self.cum = rows + np.minimum(run - base[rows], 1.0)
        self.to, self.ptr, self.end = cols, ptr, end

    @staticmethod
    def future(T, end, most=5000):
        """the sum over all ways to go on from every state to side 1, of any length"""
        V = end.astype(float)
        for it in range(most):
            U = end + T @ V
            gap = np.max(np.abs(U - V) / np.maximum(U, 1e-300))
            V = U
            if not np.isfinite(V).all() or V.max() > 1e60:
                return None, it
            if gap < 1e-13:
                return V, it + 1
        return None, most

    def near(self, tail, head, w):
        n = self.M.n
        inner = (tail != self.S0) & (head != self.S1)
        x, y, v = tail[inner], head[inner], w[inner]
        at = np.searchsorted(x, np.arange(n + 1))
        side = [np.full(n, np.inf), np.full(n, np.inf)]
        np.minimum.at(side[0], head[tail == self.S0], w[tail == self.S0])
        np.minimum.at(side[1], tail[head == self.S1], w[head == self.S1])

        def least(X, Y, V):
            k = X * n + Y
            o = np.lexsort((V, k))
            first = o[np.concatenate([[True], k[o][1:] != k[o][:-1]])]
            return X[first], Y[first], V[first]
        L = [least(x, y, v)]
        for _ in range(2):
            X, Y, V = L[-1]
            i, k = spread((at[1:] - at[:-1])[Y])
            j = at[Y[i]] + k
            L.append(least(X[i], y[j], V[i] + v[j]))
        self.side = []
        for m in (0, 1):
            z = side[m].copy()
            for X, Y, V in L[:2]:
                np.minimum.at(z, X, V + side[m][Y])
            self.side.append(z)
        X, Y, V = least(*[np.concatenate(q) for q in zip(*L)])
        self.pairs, self.least = X * n + Y, V

    def way(self, x, y):
        out = np.full(len(x), np.inf)
        a, b = x == self.S0, y == self.S1
        q = a & ~b
        out[q] = self.side[0][y[q]]
        q = b & ~a
        out[q] = self.side[1][x[q]]
        q = np.flatnonzero(~a & ~b)
        X, Y = x[q], y[q]
        k = X * self.M.n + Y
        i = np.minimum(np.searchsorted(self.pairs, k), len(self.pairs) - 1)
        out[q] = np.minimum(np.where(self.pairs[i] == k, self.least[i], np.inf), np.minimum(self.side[0][X] + self.side[0][Y], self.side[1][X] + self.side[1][Y]))
        return out

    def draw(self, N, rng):
        """N draws of step 1.  Returns the kept ones: row, edge, fault bit of their steps, and their number"""
        s = np.searchsorted(self.begin, rng.random(N), side="right")
        s = np.minimum(s, self.states - 1)
        who, w, c = np.arange(N), [self.first[s], self.last[s]], self.cost[self.first[s]] + self.cost[self.last[s]]
        W = [np.full(N, -1, dtype=np.int64) for _ in range(2)]
        W[0][:], W[1][:] = w
        live = ~self.end[s]
        who, s = who[live], s[live]
        while len(who):
            k = np.searchsorted(self.cum, s + rng.random(len(s)), side="right")
            k = np.minimum(k, self.ptr[s + 1] - 1)
            s = self.to[k].astype(np.int64)
            z = self.last[s]
            c[who] += self.cost[z]
            col = np.full(N, -1, dtype=np.int64)
            col[who] = z
            W.append(col)
            live = ~self.end[s]
            who, s = who[live], s[live]
        top = self.G + ABOVE
        keep = np.flatnonzero((c <= top) & (rng.random(N) < np.exp(np.minimum(self.s * (c - top), 0.0))))
        W = np.stack([q[keep] for q in W], axis=1)
        r, k = np.nonzero(W >= 0)
        z = W[r, k]
        # a walk that comes back to a detector is no path
        key = np.sort(r * (self.M.n + 2) + self.y[z])
        bad = np.zeros(len(keep), dtype=bool)
        bad[key[1:][key[1:] == key[:-1]] // (self.M.n + 2)] = True
        new = np.cumsum(~bad) - 1
        q = ~bad[r]
        return new[r[q]], self.edge[z[q]], self.bit[z[q]], int((~bad).sum())


def first_path(ends, S0, S1):
    """ends: {edge: (a, b)}.  The path from S0 to S1 with the fewest edges, among those the one with the smallest numbers from S0 on; a set of edges"""
    near = {}
    for e, (a, b) in ends.items():
        near.setdefault(a, []).append((e, b))
        near.setdefault(b, []).append((e, a))
    far, line = {S1: 0}, [S1]
    while line and S0 not in far:
        new = []
        for a in line:
            for _e, b in near.get(a, ()):
                if b not in far:
                    far[b] = far[a] + 1
                    new.append(b)
        line = new
    if S0 not in far:
        raise SystemExit("no path between the sides: stop")
    a, out = S0, []
    while a != S1:
        e, b = min((e, b) for e, b in near[a] if far.get(b, 1 << 30) == far[a] - 1)
        out.append(e)
        a = b
    return set(out)


class Draw(object):
    """W(G) = walks.scale x kept / pairs"""

    def __init__(self, model, G, seed, tilts=TILTS):
        self.M, self.G, self.rng = model, G, np.random.default_rng(seed)
        self.walks = Walks(model, G, tilts)
        lam = -np.log1p(-model.p)
        self.total, self.cum = float(lam.sum()), np.cumsum(lam)
        self.pairs, self.runs, self.kept = 0, 0, 0
        self.odd = 0                                                                 # runs in which the path had to be looked for

    def off_path(self, n):
        """the noise in n runs: an edge has a fault if one of a Poisson number of hits falls on it, so all edges are independent and have their own probabilities"""
        k = self.rng.poisson(self.total * n)
        r, x = self.rng.integers(n, size=k), self.rng.random(k) * self.total
        return np.unique(r * self.M.m + np.minimum(np.searchsorted(self.cum, x, side="right"), self.M.m - 1))

    def some(self, pairs):
        """`pairs` draws of step 1 and what follows.  Returns the faults of the kept runs (row, edge), their doubts and their events"""
        M, m = self.M, self.M.m
        r, e, b, n = self.walks.draw(pairs, self.rng)
        self.pairs += pairs
        self.runs += n
        if n == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros((0, M.n + 1), dtype=np.uint8)
        path = r * m + e
        F = np.sort(np.concatenate([np.setdiff1d(self.off_path(n), path, assume_unique=True), path[b == 1]]))
        fr, fe = F // m, F % m
        S = (np.bincount(np.concatenate([fr * (M.n + 2) + M.u[fe], fr * (M.n + 2) + M.v[fe]]), minlength=n * (M.n + 2)).reshape(n, M.n + 2)[:, :-1] & 1).astype(np.uint8)
        S[:, -1] ^= 1
        xr, xe = np.nonzero(M.match[0].decode_batch(S))
        S[:, -1] ^= 1
        X = xr * m + xe
        both = np.setxor1d(F, X, assume_unique=True)                                 # where the run and the wrong explanation differ
        yes = np.bincount(path[np.isin(path, both, assume_unique=True)] // m, minlength=n) == np.bincount(r, minlength=n)
        # one path only if both sides are touched once and no detector four times
        br, be = both // m, both % m
        deg = np.bincount(np.concatenate([br * (M.n + 2) + M.u[be], br * (M.n + 2) + M.v[be]]), minlength=n * (M.n + 2)).reshape(n, M.n + 2)
        plain = (deg[:, M.n] == 1) & (deg[:, M.n + 1] == 1) & (deg[:, :M.n].max(axis=1) <= 2)
        for i in np.flatnonzero(yes & ~plain).tolist():
            self.odd += 1
            a, z = np.searchsorted(both, [i * m, (i + 1) * m])
            ends = {q: (int(M.u[q]), int(M.v[q])) for q in (both[a:z] % m).tolist()}
            yes[i] = first_path(ends, M.n + 1, M.n) == set(e[r == i].tolist())
        k = np.flatnonzero(yes)
        S = S[k]
        rr, re = np.nonzero(M.match[0].decode_batch(S))
        light = np.bincount(rr, weights=M.w[re], minlength=len(k))
        heavy = np.bincount(xr, weights=M.w[xe], minlength=n)[k]
        D = heavy - light
        D = np.where(np.abs(D) < 1e-9, 0.0, D)
        q = D <= self.G + 1e-9
        self.kept += int(q.sum())
        new = np.full(n, -1, dtype=np.int64)
        new[k[q]] = np.arange(int(q.sum()))
        z = new[fr] >= 0
        return new[fr[z]], fe[z], D[q], S[q]


def reading(D, draws, scale, whole):
    """P, W, B from the doubts of the kept runs; `scale`: the probability that one draw of step 1 stands for"""
    a = scale / draws
    tie = (np.abs(D) < 1e-9).sum()
    P = ((D < -1e-9).sum() + 0.5 * tie)
    W = np.array([(D <= g + 1e-9).sum() if whole else (D < g).sum() for g in MARGINS], dtype=float)
    B = np.array([(D < -g - 1e-9).sum() for g in MARGINS], dtype=float)
    return {"P": a * P, "nP": float(P), "W/P": (W / P).tolist(), "B/P": (B / P).tolist(), "WB/P2": (W * B / P ** 2).tolist()}


def counted(model, runs, seed, batch=20000):
    """the same by counting"""
    rng, out = np.random.default_rng(seed), []
    for _ in range(runs // batch):
        F = rng.random((batch, model.m)) < model.p[None, :]
        r, e = np.nonzero(F)
        S = (np.bincount(np.concatenate([r * (model.n + 2) + model.u[e], r * (model.n + 2) + model.v[e]]), minlength=batch * (model.n + 2)).reshape(batch, model.n + 2)[:, :-1] & 1).astype(np.uint8)
        out.append(model.doubt(S)[0])
    return np.concatenate(out)


def enumerated(model, most=6, chunk=200000):
    """the exact law of D of a very small code: every set of up to `most` faults"""
    from itertools import combinations, islice
    law, odds, none = {}, model.p / (1 - model.p), float(np.prod(1 - model.p))
    for k in range(most + 1):
        it = combinations(range(model.m), k)
        while True:
            c = list(islice(it, chunk))
            if not c:
                break
            c = np.array(c, dtype=np.int64).reshape(len(c), k)
            r = np.repeat(np.arange(len(c)), k)
            e = c.reshape(-1)
            S = (np.bincount(np.concatenate([r * (model.n + 2) + model.u[e], r * (model.n + 2) + model.v[e]]), minlength=len(c) * (model.n + 2)).reshape(len(c), model.n + 2)[:, :-1] & 1).astype(np.uint8)
            D, w = np.round(model.doubt(S)[0], 3), none * np.prod(odds[c], axis=1)
            for x in np.unique(D):
                law[float(x)] = law.get(float(x), 0.0) + float(w[D == x].sum())
    return law


def test_all(kept=1500000):
    """a code of distance 3: the drawn doubts against the enumeration of all sets of up to six faults"""
    ok, out = True, []
    for pt, G in (({"code": "ours", "d": 3, "T": 3, "basis": "X", "p": 0.001, "unit": 0.5}, 8.0), ({"code": "stim", "d": 3, "T": 3, "basis": "Z", "p": 0.001}, 8.0)):
        t, M = time.time(), Exact(pt)
        law = {x: q for x, q in enumerated(M).items() if x <= G + 1e-9}
        t1, A, D = time.time() - t, Draw(M, G, 11), []
        while A.kept < kept:
            D.append(np.round(A.some(100000)[2], 3))
        D, one = np.concatenate(D), A.walks.scale / A.pairs
        W = sum(law.values())
        n = A.kept
        z = (one * n - W) / (one * math.sqrt(n * (1 - n / A.pairs)))
        x = np.array(sorted(law))
        cut = np.arange(-60.0, G + 0.6, 0.25) + 0.105                                  # no value of D near the end of a bin
        have, want = np.histogram(D, cut)[0], np.histogram(x, cut, weights=np.array([law[y] / W * n for y in x]))[0]
        big = want > 20
        chi, dof = float(((have - want)[big] ** 2 / want[big]).sum()), int(big.sum()) - 1
        good = abs(z) < 4 and abs(chi - dof) < 5 * math.sqrt(2 * dof) and have.sum() == n
        ok &= good
        P = {"drawn": one * ((D < -1e-9).sum() + .5 * (np.abs(D) < 1e-9).sum()), "exact": sum(q * (1.0 if y < -1e-9 else .5 if abs(y) < 1e-9 else 0.0) for y, q in law.items())}
        print("%s d=3 p=%g: exact W(%g) %.6e, drawn %.6e (%.1f standard errors, %d runs); P exact %.5e, drawn %.5e; %d values of D, chi2 of the histogram %.1f for %d; %.0f + %.0f s" % (
            pt["code"], pt["p"], G, W, one * n, z, n, P["exact"], P["drawn"], len(x), chi, dof, t1, time.time() - t - t1))
        out.append(dict(pt, G=G, sets=sum(math.comb(M.m, k) for k in range(7)), exact=W, drawn=one * n, deviation=z, runs=n, P=P, chi2=chi, dof=dof, good=bool(good)))
    print("OK" if ok else "FAILED")
    return out


def test():
    ok, out = True, []
    for pt, G, pairs, runs in (({"code": "ours", "d": 3, "T": 3, "basis": "X", "p": 0.0025, "unit": 0.5}, 6.0, 400000, 2000000),
                               ({"code": "stim", "d": 3, "T": 3, "basis": "Z", "p": 0.002}, 6.0, 400000, 2000000),
                               ({"code": "ours", "d": 5, "T": 5, "basis": "X", "p": 0.0025, "unit": 0.5}, 6.0, 400000, 1000000)):
        t = time.time()
        M = Exact(pt)
        A = Draw(M, G, 1)
        D = np.concatenate([A.some(50000)[2] for _ in range(pairs // 50000)])
        q, t1 = reading(D, A.pairs, A.walks.scale, pt["code"] == "ours"), time.time() - t
        C = counted(M, runs, 2)
        z = reading(C, len(C), 1.0, pt["code"] == "ours")
        print("%s d=%d p=%g: states %d, Z %.4g, pairs %d, runs %d, kept %d (looked for %d), %.0f s" % (pt["code"], pt["d"], pt["p"], A.walks.states, A.walks.Z, A.pairs, A.runs, A.kept, A.odd, t1))
        for name, f in (("P", lambda h: h["P"]),) + tuple(("%s %g" % (k, g), lambda h, k=k, g=g: h["P"] * h[k + "/P"][MARGINS.index(g)]) for k, gs in (("W", (1.0, 3.0, 6.0)), ("B", (1.0, 3.0))) for g in gs):
            a, b = f(q), f(z)
            na, nb = a / (A.walks.scale / A.pairs), b * len(C)
            dev = (a - b) / math.hypot(a / math.sqrt(max(na, 1)), b / math.sqrt(max(nb, 1)))
            ok &= abs(dev) < 4
            print("   %-4s drawn %.5g (%d)  counted %.5g (%d)  difference %.1f standard errors" % (name, a, na, b, nb, dev))
            out.append(dict(pt, what=name, drawn=a, counted=b, n=[na, nb], runs=len(C), deviation=dev))
    print("OK" if ok else "FAILED")
    return out


_K = {}


def _work(a):
    i, pt, seed, limit = a
    key = json.dumps({k: pt[k] for k in pt if k in ("code", "d", "m", "T", "basis", "p", "unit", "spoil", "G", "tilts")}, sort_keys=True)
    t = time.time()
    if key not in _K:
        _K.clear()
        _K[key] = Draw(Exact(pt), pt["G"], seed, tuple(pt.get("tilts", TILTS)))
    A = _K[key]
    A.rng, A.pairs, A.runs, A.kept, A.odd = np.random.default_rng(seed), 0, 0, 0, 0
    t1, D = time.time(), []
    while time.time() - t1 < limit and A.kept < pt.get("most", 1 << 60):
        D.append(A.some(pt.get("batch", 20000))[2])
    D = np.concatenate(D)
    x, n = np.unique(np.round(D * 32).astype(np.int64), return_counts=True)
    return i, {"seed": seed, "pairs": A.pairs, "runs": A.runs, "kept": A.kept, "looked for": A.odd, "Z": A.walks.Z, "tilt": A.walks.s, "scale": A.walks.scale, "states": A.walks.states, "bins": x.tolist(), "n": n.tolist(),
               "seconds": [t1 - t, time.time() - t1]}


def run(job, task, out_dir, log=print):
    t0, jobs = time.time(), []
    for i, pt in enumerate(task["points"]):
        for k in range(pt.get("parts", task.get("workers", 4))):
            jobs.append((i, pt, task["seed"] + 1000 * i + k, pt.get("limit_s", 1800)))
    res = [dict({k: pt[k] for k in pt if k != "parts"}, parts=[]) for pt in task["points"]]
    path = os.path.join(out_dir, "%s_exact.json" % task["tag"])

    def save(end):
        json.dump({"bin": 1 / 32, "points": res, "complete": end, "seconds": time.time() - t0}, open(path, "w", encoding="utf-8"))
    with mp.get_context("spawn").Pool(task.get("workers", 4), maxtasksperchild=1) as pool:
        for i, q in pool.imap_unordered(_work, jobs):
            res[i]["parts"].append(q)
            save(False)
            log("exact %s d=%d p=%g G=%g: kept %d of %d runs from %d pairs, W(G) %.4g, %.0f + %.0f s" % (
                res[i]["code"], res[i]["d"], res[i]["p"], res[i]["G"], q["kept"], q["runs"], q["pairs"], q["scale"] * q["kept"] / q["pairs"], q["seconds"][0], q["seconds"][1]))
    save(True)
    return {"files": [os.path.basename(path)]}


if __name__ == "__main__":
    if sys.argv[1:2] == ["test"]:
        test()
    elif sys.argv[1:2] == ["all"]:
        test_all()
    elif sys.argv[1:2] == ["one"]:
        pt = dict(json.loads(sys.argv[2]), G=float(sys.argv[3]), most=int(sys.argv[4]))
        _i, r = _work((0, pt, int(sys.argv[5]), pt.get("limit_s", 600)))
        json.dump(dict(pt, parts=[r]), open(sys.argv[6], "w", encoding="utf-8"))
        D = np.repeat(np.array(r["bins"]) / 32, r["n"])
        q = reading(D, r["pairs"], r["scale"], pt["code"] == "ours")
        print({k: r[k] for k in ("pairs", "runs", "kept", "looked for", "Z", "tilt", "states", "seconds")}, "P %.5g (%d)" % (q["P"], q["nP"]), "W/P at 3 %.4f" % q["W/P"][6], "B/P %.4f" % q["B/P"][6], "WB/P2 %.4f" % q["WB/P2"][6])
