#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fair_sweep.py -- the sums over all explanations of full_odds.py without a systematic error from the cut.

The sweep of full_odds.py drops every state that lies more than `width` behind the best one.  In circuits with much noise in the measurements, long memories and large codes the states that look best on the way are
often not those that end well, and every explanation of one of the answers can get lost.  Two changes:

1. FAIR CHANCES.  A state behind the line best + width is not dropped but survives by chance, with the probability e^-(what it lies behind the line), and is put on the line if it does: its mass is multiplied by the
   inverse of this probability.  Every step of the sweep is linear in the masses, so the mean of the final sum over the chances is the exact sum, whatever the width is (the rule for a cut without bias in sequential
   sampling from a discrete space: P. Fearnhead and P. Clifford, J. R. Stat. Soc. B 65, 887 (2003)).  The chances of one round share one random number, so that the number of survivors hardly scatters.  Only what lies more
   than `skip` behind the line is not looked at at all: with the defaults it is e^-10 of the best state or less.
2. GUIDES.  Light explanations of the answer are looked for first: by Markov chains (the moves of full_odds.py), and by pilot sweeps, whose best way is followed back.  States that differ from the state of a guide in at
   most `reach` detectors are measured from the mass of that state and not from the best one: they stay within `tube` of it, less `slope` for every detector (what the difference will cost at the end).  The sum stays
   without bias, because a chance may depend on everything known before, and an answer cannot get lost any more.

The width, the guides and their tubes only decide about the scatter.  Several sweeps with other chances show it, but a single sum has a heavy tail, and few sweeps can miss what a rare one would find: a longer calculation with other
guides and a larger `skip` for a sample of the runs shows how much that is.

    fair(odds, dets, width, times, seed)  ->  ln Z(bit = 0), ln Z(bit = 1) for every run and sweep (odds: a full_odds.Full); -inf: nothing survived
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import full_odds as FO                                                               # noqa: E402
from full_odds import _u, _walk, njit                                                # noqa: E402


@njit(cache=True)
def _bits(x):
    """number of ones"""
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def _light(E, n, on, may, steps, often, hot, cold, s, key, w, det, at, lst, hk, hv, mask):
    """a light set of faults with the same effect: moves of the chain of full_odds.py with weights that go from `hot` to `cold` times w; returns the lightest one that was seen, and the last one"""
    D, sets, cum = np.zeros((4, 64), dtype=np.int64), np.zeros((4096, 3), dtype=np.int64), np.zeros(4096)
    low, keep, m = 1e300, E.copy(), n
    parts = 40
    for h in range(parts):
        v = w * (hot + (cold - hot) * min(1.0, 1.25 * h / parts))
        for _ in range(max(1, steps // (parts * 25))):
            n = _walk(E, n, on, may, 25, often, s, key, v, det, at, lst, hk, hv, mask, D, sets, cum)
            e = 0.0
            for i in range(n):
                e += w[E[i]]
            if e < low - 1e-9:
                low, m = e, n
                keep[:n] = E[:n]
    return keep, m, low, n


@njit(cache=True)
def _fair(first, order, word, bit, cost, target, w, key, W, guide, width, tube, slope, reach, goal, skip, most, seed, room):
    """full_odds._sweep with fair chances and guides (guide[g, i]: fault i belongs to the light explanation g).  If more than `goal` states would stay after a detector, all lines come down by the same amount, so that
    about `goal` stay; while the faults of a detector are looked at, a line never lies below the best state, so that a survivor does not move the lines of those that come after it (their chances have to be fixed before
    the random number of the step is used).  What lies more than `skip` behind the line is not even looked up (e^-skip of a state on the line; most of it are faults in places where nothing happened).  Every state remembers the way that brought most of its mass (a list of at most `room` steps).  Returns ln Z, the largest number of states, 1 if `most` was not enough, the faults of the way that
    ended best, and whether it is known"""
    nd, ng = len(first) - 1, guide.shape[0]
    alone, wide = w.copy(), max(width, tube) + skip                                   # what a fault costs that meets nothing
    for i in range(len(w)):
        for u in range(word.shape[1]):
            if word[i, u] < 0:
                break
            alone[i] += cost[(word[i, u] << 6) + bit[i, u]]
    lit = target.copy()                                                               # what is lit in any state
    s = np.zeros(1, dtype=np.uint64)
    s[0] = np.uint64(seed)
    B, K, L, H = np.zeros((most, W), dtype=np.uint64), np.zeros(most, dtype=np.uint64), np.zeros(most), np.zeros(most)
    met, node = np.full(most, -1, dtype=np.int64), np.full(most, -1, dtype=np.int64)
    before, by, steps = np.empty(room, dtype=np.int32), np.empty(room, dtype=np.int32), 0
    way = np.zeros(guide.shape[1], dtype=np.bool_)
    size = 1
    while size < 4 * most:
        size *= 2
    mask = np.uint64(size - 1)
    tab, slot = np.full(size, -1, dtype=np.int64), np.zeros(most, dtype=np.int64)
    one = np.uint64(1)
    B[0], K[0] = target, one
    for k in range(64 * W):
        if (target[k >> 6] >> np.uint64(k & 63)) & one:
            H[0] += cost[k]
    slot[0] = np.int64(K[0] & mask)
    tab[slot[0]] = 0
    gap, heap, tail = np.zeros(most), np.zeros(801), np.zeros(802)                     # what the states lie behind their lines, and its histogram in steps of 0.1 from -40 to 40
    n, top, best, down = 1, 1, H[0], 0.0
    here, kh, mine = np.zeros((ng, W), dtype=np.uint64), np.zeros(ng, dtype=np.uint64), np.full(ng, H[0])      # the states of the guides, their keys and their places on the scale of the others
    for g in range(ng):
        here[g], kh[g] = target, one
    Wd, last = (nd - 1) // 64 + 1, ~np.uint64(0) >> np.uint64((-nd) % 64)             # only the bits of the detectors count for the distance
    for k in range(nd):
        for z in range(first[k], first[k + 1]):
            i = order[z]
            of_guide = False
            for g in range(ng):
                of_guide |= guide[g, i]
            if alone[i] > wide and not of_guide:
                meets = False
                for u in range(word.shape[1]):
                    q = word[i, u]
                    if q < 0:
                        break
                    if (lit[q] >> np.uint64(bit[i, u])) & one:
                        meets = True
                        break
                if not meets:
                    continue
            old, acc, own = n, _u(s), _u(s)
            behind = best
            for g in range(ng):
                if mine[g] < 1e299:
                    behind = max(behind, mine[g])
            limit = behind + wide if not of_guide else 1e300
            for g in range(ng):
                if guide[g, i]:
                    for u in range(word.shape[1]):
                        q = word[i, u]
                        if q < 0:
                            break
                        here[g, q] ^= one << np.uint64(bit[i, u])
                    kh[g] ^= key[i]
            for j in range(old):
                if met[j] == z:
                    continue
                x, lw = H[j], L[j] - w[i]
                for u in range(word.shape[1]):
                    q = word[i, u]
                    if q < 0:
                        break
                    b = bit[i, u]
                    x += -cost[(q << 6) + b] if (B[j, q] >> np.uint64(b)) & one else cost[(q << 6) + b]
                f = x - lw
                if f > limit:
                    continue
                kk = K[j] ^ key[i]
                a = np.int64(kk & mask)
                while tab[a] >= 0 and K[tab[a]] != kk:
                    a = (a + 1) & np.int64(mask)
                m = tab[a]
                if m >= 0:
                    if m < old:                                                       # the partner is there already: both change at once, whatever they cost
                        lj, lm, nj, nm = L[j], L[m], node[j], node[m]
                        lo, hi = min(lj, lm - w[i]), max(lj, lm - w[i])
                        L[j] = hi + math.log1p(math.exp(lo - hi))
                        lo, hi = min(lm, lj - w[i]), max(lm, lj - w[i])
                        L[m] = hi + math.log1p(math.exp(lo - hi))
                        met[m] = z
                        if steps < room:
                            if lm - w[i] > lj:
                                before[steps], by[steps], node[j] = nm, i, steps
                                steps += 1
                            elif lj - w[i] > lm:
                                before[steps], by[steps], node[m] = nj, i, steps
                                steps += 1
                    continue
                if n >= most:
                    return 0.0, n, 1, way, False
                for u in range(W):
                    B[n, u] = B[j, u]
                for u in range(word.shape[1]):
                    q = word[i, u]
                    if q < 0:
                        break
                    B[n, q] ^= one << np.uint64(bit[i, u])
                if f > best + width - down:                                           # behind the line
                    line, near = best + width, False
                    for g in range(ng):
                        far = 0
                        for u in range(k >> 6, Wd):                                   # detectors that are done are dark in all states
                            far += _bits((B[n, u] ^ here[g, u]) & (last if u == Wd - 1 else ~np.uint64(0)))
                            if far > reach:
                                break
                        if far <= reach and mine[g] < 1e299:
                            near = True
                            line = max(line, mine[g] + tube - slope * far if far else 1e299)
                    line -= down
                    if f > line:
                        if near:
                            own += math.exp(line - f)
                            if own < 1.0:
                                continue
                            own -= 1.0
                        else:
                            acc += math.exp(line - f)
                            if acc < 1.0:
                                continue
                            acc -= 1.0
                        lw += f - line
                        f = line
                tab[a], slot[n] = n, a
                for u in range(W):
                    lit[u] |= B[n, u]
                K[n], L[n], H[n], met[n], node[n] = kk, lw, x, -1, -1
                if steps < room:
                    before[steps], by[steps], node[n] = node[j], i, steps
                    steps += 1
                if f < best:
                    best = f
                n += 1
            for g in range(ng):                                                       # where the guides stand now
                a = np.int64(kh[g] & mask)
                while tab[a] >= 0 and K[tab[a]] != kh[g]:
                    a = (a + 1) & np.int64(mask)
                mine[g] = H[tab[a]] - L[tab[a]] if tab[a] >= 0 else 1e300
        if n > top:
            top = n
        q, b = k >> 6, np.uint64(k & 63)
        best = 1e300
        mine[:] = 1e300
        m = 0
        for j in range(n):
            tab[slot[j]] = -1
        for j in range(n):
            if (B[j, q] >> b) & one:
                continue
            f = H[j] - L[j]
            if f < best:
                best = f
            for g in range(ng):
                if K[j] == kh[g]:
                    mine[g] = f
            if m != j:
                for u in range(W):
                    B[m, u] = B[j, u]
                K[m], L[m], H[m], node[m] = K[j], L[j], H[j], node[j]
            m += 1
        n, m = m, 0
        met[:n] = -1
        down = 0.0
        if n > 0:
            heap[:] = 0.0
        for j in range(n):                                                            # how far every state lies behind its line
            f = H[j] - L[j]
            line = best + width
            if n > goal or f > line:
                for g in range(ng):
                    if mine[g] >= 1e299:
                        continue
                    far = 0
                    for u in range(k >> 6, Wd):
                        far += _bits((B[j, u] ^ here[g, u]) & (last if u == Wd - 1 else ~np.uint64(0)))
                        if far > reach:
                            break
                    if far <= reach:
                        line = max(line, mine[g] + tube - slope * far if far else 1e299)
            gap[j] = f - line
            if n > goal and gap[j] < 40.0:
                heap[0 if gap[j] < -40.0 else int((gap[j] + 40.0) * 10.0)] += 1.0
        if n > goal:                                                                  # the lines come down until about `goal` states are expected to stay
            tail[801] = 0.0
            for b in range(800, 0, -1):
                tail[b] = tail[b + 1] + heap[b] * math.exp(39.95 - 0.1 * b)           # sum of e^-gap from this bin on
            stay = 0.0
            for b in range(801):
                stay += heap[b]
            if stay > 0:
                b = 400                                                               # the bin of the gap 0; the states of the bins below stay for sure
                sure = 0.0
                for c in range(b):
                    sure += heap[c]
                while b > 1 and sure + math.exp(0.1 * b - 40.0) * tail[b] > goal:
                    b -= 1
                    sure -= heap[b]
                down = 40.0 - 0.1 * b
        acc = _u(s)
        top_f = 1e300
        for j in range(n):
            x = gap[j] + down
            if x > 0.0:
                acc += math.exp(-x)
                if acc < 1.0:
                    continue
                acc -= 1.0
                L[j] += x
            top_f = min(top_f, H[j] - L[j])
            if m != j:
                for u in range(W):
                    B[m, u] = B[j, u]
                K[m], L[m], H[m], node[m] = K[j], L[j], H[j], node[j]
            a = np.int64(K[m] & mask)
            while tab[a] >= 0:
                a = (a + 1) & np.int64(mask)
            tab[a], slot[m] = m, a
            m += 1
        n, best, down = m, top_f, min(down, width)
        if n == 0:
            return -np.inf, top, 0, way, False
        lit[:] = np.uint64(0)
        for j in range(n):
            for u in range(W):
                lit[u] |= B[j, u]
    j = node[0]
    while j >= 0:
        way[by[j]] = not way[by[j]]
        j = before[j]
    return L[0], top, 0, way, steps < room


class Guides(object):
    """light explanations of either class of a run, inside the region of its sweep"""

    def __init__(self, odds, dets, A, B, O):
        """call it right after odds.ready for the same run"""
        F, M = self.F, self.M = odds, odds.M
        self.may = may = odds.may_
        both = np.flatnonzero(A != B)
        path = np.array(sorted(FO.ED.first_path({int(e): (int(M.u[e]), int(M.v[e])) for e in both}, M.n + 1, M.n)))
        a, o = np.flatnonzero(A), F.pure_other[np.flatnonzero(O)]
        self.free = np.zeros(F.N, dtype=np.bool_)
        self.free[may] = True
        self.path = F.pure[path]                                                      # no events, one fault more or less at side 1: it turns an explanation of one class into one of the other
        self.two = [np.concatenate([F.pure[a], o]), np.concatenate([F.pure[np.setxor1d(a, path)], o])]                # an even and an odd number of faults at side 1
        self.rest = [k[~self.free[k]] for k in self.two]                              # what lies outside the region stays as it is
        self.low = [(1e300, None), (1e300, None)]
        self.ways = [[], []]                                                          # what the pilot sweeps found: (ln Z, faults)

    def chain(self, c, k, steps, seed, hot=0.7, cold=1.8, often=100):
        """one more piece of the chain of the class c, from the set k: the lightest set seen and its weight in the region; remembers the lightest one of the class"""
        F = self.F
        k = k[self.free[k]]
        n, on = len(k), np.zeros(F.N, dtype=np.bool_)
        on[k] = True
        on[self.rest[c]] = True
        E = np.full(2 * n + 64, -1, dtype=np.int64)
        E[:n] = k
        E, m, low, _n = _light(E, n, on, self.free, steps, often, hot, cold, np.array([seed], dtype=np.uint64), F.key, F.w, F.det, F.at, F.lst, F.hk, F.hv, F.mask)
        if low < self.low[c][0] - 1e-9:
            self.low[c] = low, E[:m].copy()
        return E[:m].copy(), low

    def warm(self, steps, seed, rounds=2):
        """both classes from the explanations of matching, then from the best set of the other class: far from the path the two have the same choices, so that what one found serves the other"""
        for c in (0, 1):
            self.chain(c, self.two[c], 2 * steps, seed + c)
        for r in range(rounds):
            for c in (0, 1):
                self.chain(c, np.setxor1d(self.low[1 - c][1], self.path), steps, seed + 10 + 2 * r + c)

    def add(self, c, z, way, steps, seed):
        """a pilot sweep of the class c ended with ln Z = z and came along `way`"""
        self.ways[c].append((z, self.chain(c, self.may[way], steps, seed, hot=1.0)[0]))
        self.ways[c].sort(key=lambda x: -x[0])

    def marks(self, c, most=3):
        """the guides of the class c: the lightest set, and the ways of the best pilots"""
        sets = [self.low[c][1]] + [k for _z, k in self.ways[c][:most - 1]]
        out = []
        for k in sets:
            g = np.zeros(self.F.N, dtype=np.bool_)
            g[k] = True
            g = g[self.may]
            if not any((g == h).all() for h in out):
                out.append(g)
        return np.array(out)


def fair(odds, dets, width=4.0, tube=4.0, slope=1.0, reach=8, goal=1500, skip=6.0, times=6, pilots=3, wide=1.0, seed=1, near=(2.1, 2.1), more=10.0, most=1 << 19, steps=20000, room=3000000, info=None):
    """ln of the sums for the bit 0 and the bit 1, shape (runs, times, 2), and the largest number of states.  `pilots` sweeps of either class, wider by `wide`, look for the best ways and are not used otherwise.  The number
    of sweeps is fixed before: to stop when they agree would favour those that miss something"""
    A, B, O, flip = odds.start(dets)
    out, top = np.full((len(dets), times, 2), np.nan), 0

    def sweep(a, g, width, goal, sd):
        size, bad = 1 << 13, 1
        while bad and size <= most:
            z, n, bad, way, known = _fair(*a, g, width, tube, slope, reach, goal, skip, size, sd ^ 0x1851F42D4C957F2D, room)
            size *= 8
        return (np.nan if bad else z), n, way, known and not bad
    for i in range(len(dets)):
        both = odds.ready(dets[i], A[i], B[i], O[i], near, more)
        sd = (((seed * 1000003 + i) & ((1 << 50) - 1)) << 11)
        G = Guides(odds, dets[i], A[i], B[i], O[i])
        G.warm(steps, sd)
        for r in range(pilots):
            for c, a in enumerate(both):
                z, n, way, known = sweep(a, G.marks(c), width + wide, 2 * goal, sd + 100 + 2 * r + c)
                if known and np.isfinite(z):
                    G.add(c, z, way, steps // 4, sd + 200 + 2 * r + c)
                if info is not None:
                    info.append((i, c ^ int(flip[i]), "pilot", z, -G.low[c][0]))
            for c in (0, 1):                                                          # what one class found serves the other
                G.chain(c, np.setxor1d(G.low[1 - c][1], G.path), steps // 2, sd + 300 + 2 * r + c)
        for c, a in enumerate(both):                                                  # even and odd number of faults at side 1
            g = G.marks(c)
            for t in range(times):
                z, n, _way, _known = sweep(a, g, width, goal, sd + 1000 + 2 * t + c)
                out[i, t, c ^ int(flip[i])], top = z, max(top, n)
    return out, top


def ln_mean(z, axis=-1):
    """ln of the mean of e^z"""
    m = z.max(axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):
        return np.squeeze(m, axis) + np.log(np.exp(z - m).mean(axis=axis))
