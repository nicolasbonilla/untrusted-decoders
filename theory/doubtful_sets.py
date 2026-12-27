#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
doubtful_sets.py -- two checks in the limit of low noise, Theorem S3(iii), computed directly at small distances.

Odd d, k = (d + 1) / 2, faults with probabilities kappa_e p, p -> 0.  k faults are the least number for which matching errs.  Look at all records (events of both kinds) that k faults cause.  For
either answer let `least` be the least number of faults that explain the record.  Fewer than k - 1 and k for the two answers are not possible, so that a run with k faults ends in one of three ways:

  the right answer needs fewer faults than the other one       the inner check insists on it;
  both need k faults                                           the inner check that counts faults leaves the run open;
  the other answer needs fewer, k - 1                          it insists on the wrong answer.

The sum of the products of the kappa_e over the sets of k faults of the second and the third kind, times p^k, is the error rate of the worst decoder behind the two checks.  With m_k p^k for matching that
counts faults (low_noise.py) the quotient has a limit, and the theorem says that it falls exponentially with d.  With the products themselves instead of the numbers of faults we get the worst decoder behind
an inner check that knows the exact odds, with any margin g, and the best possible decoder.

d = 3: all pairs of faults.  d >= 5: draws.  By the proof one of the two explanations of such a record has its edges on a path of d edges from side to side, or on one of d + 1 edges of which one stays in
its column.  All sets of k edges of this kind are drawn in proportion to the product of their kappa_e (with sums over chains, from edge to edge), then for every edge one of the faults that cause it.  For
the record that comes out, a search over all faults finds every explanation with at most k faults for both answers, and the record counts with their weight over the weight with which it was drawn.

usage: python doubtful_sets.py OUT.json CIRCUIT BASIS DISTANCE DRAWS [SEED [all | along]]     (adds one row to the file)
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "runs"), os.path.join(HERE, "..", "runs"), HERE]
P, G, U = 1e-5, (1.0, 2.0, 3.0), np.uint64


def all_faults(code, basis, d, T):
    """[(kappa, events of the kind that sees the answer, events of the other kind, 1 if the answer flips)], column of every detector, detectors of the first kind"""
    import stim
    from one_kind_graph import Graph
    if code == "A":
        import circuit as C
        dem, w = C.dem_for_matching(C.build_circuit(d, T, basis, p=P)), C.detector_layout(d, T, basis)
        xy = np.c_[w["x"], w["y"]].astype(float)
    else:
        c = stim.Circuit.generated("surface_code:rotated_memory_" + basis.lower(), distance=d, rounds=T - 1, after_clifford_depolarization=P, before_measure_flip_probability=P,
                                   after_reset_flip_probability=P, before_round_data_depolarization=P)
        dem, w = c.detector_error_model(decompose_errors=True), c.get_detector_coordinates()
        xy = np.array([w[i][:2] for i in range(len(w))], dtype=float)
    g, out = Graph(dem), {}
    first = sorted(int(x) for x in g.detectors)
    for q, pieces in g.mechanisms:
        s, flip = set(), 0
        for a, f in pieces:
            s ^= set(int(x) for x in a)
            flip ^= int(f)
        key = (tuple(sorted(s & set(first))), tuple(sorted(s - set(first))), flip)
        out[key] = out.get(key, 0.0) + q / P
    on = [i for i in (0, 1) if xy[first, i].min() > 0 and xy[first, i].max() < 2 * d]                  # the crossing goes along this axis
    assert len(on) == 1
    return [(w, a, b, f) for (a, b, f), w in out.items()], np.rint(xy[:, on[0]] / 2).astype(int), first


class Search:
    """all sets of r members (faults or edges) with given events and a given answer.  Events and answer of a set are one number of 64 bits, the xor of random numbers of its members"""

    def __init__(self, kappa, events, flips, number, flip, pairs=True):
        self.kappa, self.events, self.flips, self.flip = np.asarray(kappa, dtype=float), [frozenset(a) for a in events], list(flips), flip
        self.code = np.array([np.bitwise_xor.reduce(number[list(a)]) if len(a) else U(0) for a in events], dtype=U) ^ np.where(np.asarray(flips) == 1, flip, U(0))
        self.cause = {}
        for i, a in enumerate(self.events):
            for x in a:
                self.cause.setdefault(x, []).append(i)
        self.cause = {x: np.array(v) for x, v in self.cause.items()}
        self.order = np.argsort(self.code)
        self.one, n = self.code[self.order], len(self.code)
        assert (self.one[1:] != self.one[:-1]).all(), "two members with the same events and answer"
        self.two, at = np.empty(n * (n - 1) // 2 if pairs else 0, dtype=U), 0
        for i in range(n - 1 if pairs else 0):
            self.two[at:at + n - 1 - i] = self.code[i] ^ self.code[i + 1:]
            at += n - 1 - i
        self.two.sort()

    def sets(self, e, t, r):
        """the sets of exactly r members with the events e and the number t"""
        if r == 0:
            return {frozenset()} if t == 0 else set()
        if not e or len(e) > 4 * r:                                                    # without events a smaller set would do
            return set()
        if r == 1:
            j = min(int(np.searchsorted(self.one, t)), len(self.one) - 1)
            return {frozenset([int(self.order[j])])} if self.one[j] == t else set()
        near = self.cause[min(e, key=lambda x: len(self.cause[x]))]                    # one of these is a member
        if r == 3:
            q = self.code[near] ^ t
            j = np.minimum(np.searchsorted(self.two, q), len(self.two) - 1)
            near = near[self.two[j] == q]
        elif r == 2:
            q = self.code[near] ^ t
            j = np.minimum(np.searchsorted(self.one, q), len(self.one) - 1)
            return {frozenset((int(i), int(self.order[m]))) for i, m, z in zip(near, j, self.one[j] == q) if z and self.order[m] != i}
        return {s | {int(i)} for i in near for s in self.sets(e ^ self.events[i], t ^ self.code[i], r - 1) if int(i) not in s}

    def least(self, e, t, top):
        """least number of members, up to `top`, and all sets of this size"""
        for r in range(top + 1):
            s = self.sets(e, t, r)
            if s:
                return r, s
        return top + 1, set()

    def sum(self, members):
        """events and number of a set"""
        e, t = frozenset(), U(0)
        for i in members:
            e, t = e ^ self.events[i], t ^ self.code[i]
        return e, t

    def weight(self, s):
        return math.prod(self.kappa[i] for i in s)


class Chains:
    """sets of n edges that lie on a path of d edges (kind 0), or, with one place more to go or one edge that stays in its column, on one of d + 1 edges (kind 1): sums over all of them, and draws"""

    def __init__(self, edges, kappa, column, first, d):
        node = {x: i + 1 for i, x in enumerate(first)}
        self.n, self.name = len(first) + 2, {}
        col, last = np.r_[0, column[first], d], self.n - 1
        K, S = np.zeros((self.n, self.n)), np.zeros((self.n, self.n))                  # one column ahead; within a column
        for i, ((a, _f), k) in enumerate(zip(edges, kappa)):
            if len(a) == 1:
                u = node[a[0]]
                u, v = (0, u) if col[u] == 1 else (u, last)
            else:
                u, v = sorted((node[x] for x in a), key=lambda y: col[y])
            assert col[v] - col[u] in (0, 1)
            if col[v] > col[u]:
                K[u, v], self.name[u, v] = k, i
            else:
                S[u, v] = S[v, u] = k
                self.name[u, v] = self.name[v, u] = i
        one, near = (K > 0).astype(float), np.eye(self.n)
        self.K, self.S, self.straight, self.col = K, S, np.eye(self.n), col
        for _ in range(d):
            near = ((near @ one) > 0).astype(float)
            self.straight = np.maximum(self.straight, near)                             # can the second place be reached from the first by edges that all lead ahead
        self.bent = ((self.straight @ (S > 0).astype(float) @ self.straight) > 0).astype(float)      # and with one edge more, which stays in its column
        (self.a, self.b), (self.c, self.e) = np.nonzero(K), np.nonzero(S)
        self.k, self.s = K[self.a, self.b], S[self.c, self.e]
        self.place = {}                                                                # edge -> its two places, as it leads ahead
        for (u, v), i in self.name.items():
            self.place.setdefault(i, (u, v))

    def sums(self, top):
        """after[m, b][u]: weight of all ways to go on from the place u with m edges, b = 1 if the bend is still to come"""
        after = {(0, 0): self.straight[:, -1], (0, 1): self.bent[:, -1]}
        for m in range(1, top + 1):
            after[m, 0] = self.straight @ (self.K @ after[m - 1, 0])
            after[m, 1] = self.straight @ (self.K @ after[m - 1, 1]) + self.bent @ (self.K @ after[m - 1, 0]) + self.straight @ (self.S @ after[m - 1, 0])
        self.after = after
        return after[top, 0][0], after[top, 1][0]

    def draw(self, n, bend, rng):
        u, out = 0, []
        for m in range(n, 0, -1):
            way = [self.straight[u, self.a] * self.k * self.after[m - 1, bend][self.b]]
            if bend:
                way += [self.bent[u, self.a] * self.k * self.after[m - 1, 0][self.b], self.straight[u, self.c] * self.s * self.after[m - 1, 0][self.e]]
            c = np.cumsum(np.concatenate(way))
            i = int(np.searchsorted(c, rng.random() * c[-1], side="right"))
            j, bend = i // len(self.a) if i < 2 * len(self.a) else 2, bend * (i < len(self.a))
            i -= j * len(self.a)
            x, u = (self.a[i], self.b[i]) if j < 2 else (self.c[i], self.e[i])
            out.append(self.name[x, u])
        return out

    def ways(self, members):
        """(is it a set of kind 0, in how many ways is it drawn as one of kind 1)"""
        p = sorted((self.place[i] for i in members), key=lambda x: (self.col[x[0]] + self.col[x[1]], self.col[x[0]]))
        flat = [i for i, (u, v) in enumerate(p) if self.col[u] == self.col[v]]
        if len(flat) > 1:
            return False, 0
        kind0, count = False, 0
        for q in ([p] if not flat else [p, [x[::-1] if i == flat[0] else x for i, x in enumerate(p)]]):
            step = [(0, q[0][0])] + [(q[i][1], q[i + 1][0]) for i in range(len(q) - 1)] + [(q[-1][1], self.n - 1)]
            s, b = np.array([self.straight[x] for x in step]), np.array([self.bent[x] for x in step])
            if flat:
                count += int(s.all())
            else:
                kind0 = bool(s.all())
                count += sum(int(b[i] and np.delete(s, i).all()) for i in range(len(step)))
        return kind0, count


try:
    from numba import njit
except ImportError:                                                                   # without numba only the search over all faults
    def njit(f=None, **_k):
        return f if f else (lambda g: g)


@njit(cache=True)
def _fill(ev, n, r, want, free, loose, col, start, item, events, gap, flip, out):
    """all sets of r faults with the n events ev and the answer `want`: every fault crosses a free gap of its own, but for at most `loose` that cross none.  Always the leftmost event that is left is
    mended first.  Returns the number of sets in `out` (a set can occur more than once)"""
    left = np.empty((r + 1, 4 * r + len(ev) + 8), np.int64)
    many, at, stop, chosen = np.zeros(r + 1, np.int64), np.zeros(r + 1, np.int64), np.zeros(r + 1, np.int64), np.full(r + 1, -1)
    free, found, s, bit = free.copy(), 0, 0, np.zeros(r + 1, np.int64)
    left[0, :n], many[0], new = ev[:n], n, True
    while s >= 0:
        if new:                                                                       # a new set of s faults: which event next
            new = False
            m = many[s]
            if m == 0 or s == r or m > 4 * (r - s):
                if m == 0 and s == r and bit[s] == want and found < len(out):
                    out[found] = chosen[:r]
                    found += 1
                at[s] = stop[s] = 0
            else:
                x = left[s, 0]
                for q in range(1, m):
                    if col[left[s, q]] < col[x]:
                        x = left[s, q]
                at[s], stop[s] = start[x], start[x + 1]
        if at[s] >= stop[s]:                                                          # nothing left here: one fault back
            s -= 1
            if s >= 0:
                g = gap[chosen[s]]
                if g >= 0:
                    free[g] = True
                else:
                    loose += 1
                chosen[s] = -1
            continue
        i = item[at[s]]
        at[s] += 1
        g = gap[i]
        if (g >= 0 and not free[g]) or (g < 0 and loose == 0):
            continue
        m = many[s]
        left[s + 1, :m] = left[s, :m]
        for q in range(4):
            x = events[i, q]
            if x < 0:
                break
            for z in range(m):
                if left[s + 1, z] == x:
                    m -= 1
                    left[s + 1, z] = left[s + 1, m]
                    break
            else:
                left[s + 1, m] = x
                m += 1
        if g >= 0:
            free[g] = False
        else:
            loose -= 1
        chosen[s], bit[s + 1], many[s + 1], new = i, bit[s] ^ flip[i], m, True
        s += 1
    return found


class Along:
    """the same for the records that matter, much faster, by their form (proof of Theorem S3(iii)): the faults with the one answer cross k of the d gaps, those with the other answer the k - 1 others,
    every gap once, and only among the latter is there room for one fault more, which crosses none"""

    def __init__(self, F, gap, column, d, k):
        self.F, self.d, self.k, n = F, d, k, len(F.code)
        self.gap, self.col = np.asarray(gap, dtype=np.int64), np.asarray(column, dtype=np.int64)
        self.events, self.flips = np.full((n, 4), -1, dtype=np.int64), np.asarray(F.flips, dtype=np.int64)
        for i, e in enumerate(F.events):
            self.events[i, :len(e)] = sorted(e)
        size = np.array([len(F.cause.get(x, ())) for x in range(len(column))])
        self.start, self.item = np.r_[0, np.cumsum(size)], np.concatenate([F.cause[x] for x in range(len(column)) if x in F.cause])
        self.out = np.zeros((20000, k + 1), dtype=np.int64)

    def fill(self, e, r, want, free, loose):
        """one row for every set"""
        e = np.array(sorted(e), dtype=np.int64)
        while True:
            n = _fill(e, len(e), r, want, free, loose, self.col, self.start, self.item, self.events, self.gap, self.flips, self.out[:, :r])
            if n < len(self.out):
                break
            self.out = np.zeros((4 * len(self.out), self.k + 1), dtype=np.int64)       # a few records have very many explanations
        s = np.sort(self.out[:n, :r], axis=1)
        return np.unique(s, axis=0) if n > 1 else s

    def record(self, members):
        """(sets of k faults that cross k gaps, sets of k faults with the other answer, can k - 1 faults give the other answer), or None if one of the two answers needs more than k faults"""
        e, _t = self.F.sum(members)
        flip, free = int(self.flips[list(members)].sum() % 2), np.zeros(self.d, dtype=np.bool_)
        free[[g for g in self.gap[list(members)] if g >= 0]] = True
        if free.sum() < self.k:
            free, flip = ~free, 1 - flip
        most = self.fill(e, self.k, flip, free, 0)
        if not len(most):
            return None
        fewer, other = len(self.fill(e, self.k - 1, 1 - flip, ~free, 0)), self.fill(e, self.k, 1 - flip, ~free, 1)
        return (most, other, fewer > 0) if fewer or len(other) else None


NAMES = ["matching, numbers", "matching, weights", "numbers"] + ["odds, g=%g" % g for g in G] + ["best"]


def verdict(k, r0, a0, r1, a1):
    """what one record adds, when one answer has the weight a0 with r0 faults and the other a1 with r1: worst decoder behind an inner check that counts, behind exact odds, the best decoder"""
    if min(r0, r1) < k:                                                               # k - 1 and k: every check insists, and the sets of k faults are wrong; or nothing at all
        w = (a1 if r1 == k else 0.0) if r0 < r1 else (a0 if r0 == k else 0.0)
        return [w] * (len(G) + 2)
    if max(r0, r1) > k:
        return [0.0] * (len(G) + 2)
    low, high = min(a0, a1), max(a0, a1)
    return [low + high] + [low + high if high <= math.exp(g) * low else low for g in G] + [low]


def by_list(F, E, edge_of, k):
    """d = 3: every pair of faults"""
    n, X, rec, total = len(F.code), F.flip, {}, np.zeros(len(NAMES))
    small = {0: 0}
    small.update({int(c): 1 for c in F.code})
    line = {0: (0, 1.0)}                                                              # number of an edge set -> least number of edges, largest product
    line.update({int(c): (1, q) for c, q in zip(E.code, E.kappa)})
    for i, j in itertools.combinations(range(len(E.code)), 2):
        c, v = int(E.code[i] ^ E.code[j]), (2, E.kappa[i] * E.kappa[j])
        if c not in line or line[c][0] > 2 or (line[c][0] == 2 and line[c][1] < v[1]):
            line[c] = v
    for i, j in itertools.combinations(range(n), 2):
        c, w = int(F.code[i] ^ F.code[j]), F.kappa[i] * F.kappa[j]
        rec[c] = rec.get(c, 0.0) + w
        e = int(edge_of[i] ^ edge_of[j])
        (r, a), (s, b) = line.get(e, (9, 0.0)), line.get(int(U(e) ^ X), (9, 0.0))
        total[0] += w * ((s < r) + 0.5 * (s == r))
        total[1] += w * ((s < r) + (s == r) * (1.0 if b > a * (1 + 1e-9) else 0.0 if b < a * (1 - 1e-9) else 0.5))
    done = set()
    for c in rec:
        o = int(U(c) ^ X)
        if c in done:
            continue
        done |= {c, o}
        r = [small.get(x, k if x in rec else k + 1) for x in (c, o)]
        total[2:] += verdict(k, r[0], rec.get(c, 0.0), r[1], rec.get(o, 0.0))
    return total, np.zeros((len(NAMES),) * 2), {}


def by_draws(F, E, chains, causes, k, draws, rng, along=None, edges_along=None):
    """d >= 5: draws from the sets of three kinds, k edges of kind 0, k edges of kind 1, k - 1 edges of kind 0 and one fault without an edge.  Mean of what a draw adds, and its covariance"""
    X, info, edge = F.flip, {}, np.full(len(F.code), -1)
    for e, c in causes.items():
        edge[c] = e
    spare = np.flatnonzero(edge < 0)
    whole = chains.sums(k)
    mass = np.array([whole[0], whole[1], chains.after[k - 1, 0][0] * F.kappa[spare].sum()])
    share = np.array([0.25, 0.25, 0.5])
    total, cov = np.zeros(len(NAMES)), np.zeros((len(NAMES),) * 2)

    def pick(c):
        w = np.cumsum(F.kappa[c])
        return int(c[min(int(np.searchsorted(w, rng.random() * w[-1])), len(c) - 1)])

    def rows(sets):
        return np.array([sorted(s) for s in sets], dtype=np.int64).reshape(len(sets), -1) if isinstance(sets, set) else sets

    def drawn(sets, weights):
        """density with which a record is drawn, all kinds together: sum over its sets of k faults, those with the same edges at once"""
        z, (lines, which) = np.zeros(3), np.unique(np.sort(edge[sets], axis=1), axis=0, return_inverse=True)
        for s, w in zip(lines, np.bincount(which.ravel(), weights)):
            e = {int(x) for x in s if x >= 0}
            if len(e) == k or (len(e) == k - 1 and s[0] < 0):                          # one fault without an edge at most, and no edge twice
                kind0, ways = chains.ways(e)
                z += w * (np.array([kind0, ways, 0]) if len(e) == k else np.array([0, 0, kind0]))
        return float((share * z / mass).sum())

    for kind in range(3):
        y = np.zeros((int(draws * share[kind]), len(NAMES)))
        for q in y:
            line = chains.draw(k - (kind == 2), int(kind == 1), rng)
            if kind == 0:
                q[:2] = mass[0] / share[0]                                            # matching errs on all of them
            elif kind == 1:
                kind0, ways = chains.ways(line)
                r = s = 0
                if edges_along and not kind0:
                    a, b, fewer = edges_along.record(line)
                    if len({g for g in edges_along.gap[line] if g >= 0}) < k:         # the edges drawn are on the side with one that stays in its column
                        a, b = b, a
                        r = s = 0 if fewer else k
                    else:
                        r = s = k
                elif not kind0:
                    e, t = E.sum(line)
                    (r, a), (s, b) = E.least(e, t, k), E.least(e, t ^ X, k)
                if r == s == k:
                    a, b = (E.kappa[rows(x)].prod(axis=1).max() for x in (a, b))
                    q[:2] = np.array([0.5, 1.0 if b > a * (1 + 1e-9) else 0.0 if b < a * (1 - 1e-9) else 0.5]) * mass[1] / share[1] / ways
            members = [pick(causes[x]) for x in line] + ([pick(spare)] if kind == 2 else [])
            e, t = F.sum(members)
            if along:
                x = along.record(members)
                if x is None:
                    continue
                r0, s0, r1, s1, z = k, x[0], k - x[2], x[1], x[:2]                    # (if k - 1 faults do it, their weight is not asked for)
            else:
                r1, s1 = F.least(e, t ^ X, k)
                if r1 > k:
                    continue                                                          # the other answer needs more faults
                r0, s0 = F.least(e, t, k)
                z = [s if r == k else F.sets(e, u, k) for r, s, u in ((r0, s0, t), (r1, s1, t ^ X))]
            z = [rows(s).reshape(-1, k) for s in z]
            w = [F.kappa[s].prod(axis=1) for s in z]                                  # for an answer that needs only k - 1 faults the verdict does not use it
            q[2:] = np.array(verdict(k, r0, w[0].sum(), r1, w[1].sum())) / drawn(np.concatenate(z), np.concatenate(w))
        total += share[kind] * y.mean(axis=0)
        cov += share[kind] ** 2 * np.cov(y.T) / len(y)
        info["sets of kind %d" % kind], info["in doubt or wrong, kind %d" % kind] = float(mass[kind]), int((y[:, 2] > 0).sum())
    return total, cov, info


def run(code, basis, d, draws, seed=1, way=None):
    t0, k, T, rng = time.time(), (d + 1) // 2, d + (code == "B"), np.random.default_rng(seed)       # d layers of detectors in circuit A, d + 1 in circuit B (d rounds)
    faults, column, first = all_faults(code, basis, d, T)
    number, flip = rng.integers(1, 1 << 63, size=len(column), dtype=U), U(rng.integers(1, 1 << 63))
    way = way or ("all" if d < 7 else "along")                                         # the search over all faults, or the one along the path
    F = Search([w for w, *_ in faults], [a + b for _, a, b, _ in faults], [f for *_, f in faults], number, flip, way == "all")
    edges, causes = {}, {}
    for i, (w, a, _b, f) in enumerate(faults):
        assert a or not f, "a fault that flips the answer and leaves no event of the first kind"
        if a:
            causes.setdefault(edges.setdefault((a, f), len(edges)), []).append(i)
    causes = {e: np.array(c) for e, c in causes.items()}
    E = Search([F.kappa[causes[e]].sum() for e in range(len(edges))], [a for a, _ in edges], [f for _, f in edges], number, flip, way == "all")

    def crosses(a):
        """the gap that an edge crosses, or -1"""
        c = sorted(column[x] for x in a)
        return -1 if not c or (len(c) == 2 and c[0] == c[1]) else c[0] if len(c) == 2 else 0 if c[0] == 1 else d - 1
    if d == 3:
        edge_of = np.zeros(len(faults), dtype=U)
        for e, c in causes.items():
            edge_of[c] = E.code[e]
        total, cov, info = by_list(F, E, edge_of, k)
    else:
        short = [Along(x, [crosses(a) for a in z], column, d, k) for x, z in ((F, [a for _, a, *_ in faults]), (E, [a for a, _ in edges]))] if way == "along" else []
        total, cov, info = by_draws(F, E, Chains(edges, E.kappa, column, first, d), causes, k, draws, rng, *short)
    r = {"circuit": code, "basis": basis, "d": d, "layers": T, "faults": len(faults), "edges": len(edges), "draws": draws if d > 3 else None, "seed": seed, "search": way if d > 3 else "all", **info,
         "sum": {n: [float(x), float(c) ** 0.5] for n, x, c in zip(NAMES, total, np.diag(cov))}}
    for under in (0, 1):
        r["over " + NAMES[under]] = {NAMES[i]: [float(total[i] / total[under]), float(abs(total[i] / total[under]) * max(0.0, cov[i, i] / total[i] ** 2 + cov[under, under] / total[under] ** 2
                                                                                                                         - 2 * cov[i, under] / total[i] / total[under]) ** 0.5)] for i in range(2, len(NAMES))}
    r["seconds"] = round(time.time() - t0)
    return r


if __name__ == "__main__":
    dst, code, basis, d = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    row = run(code, basis, d, int(sys.argv[5]) if len(sys.argv) > 5 else 0, int(sys.argv[6]) if len(sys.argv) > 6 else 1, sys.argv[7] if len(sys.argv) > 7 else None)
    print(json.dumps(row), flush=True)
    rows = json.load(open(dst, encoding="utf-8")) if os.path.exists(dst) else []
    json.dump(rows + [row], open(dst, "w", encoding="utf-8", newline="\n"), indent=1)
