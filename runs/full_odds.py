#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
full_odds.py -- the odds of the two answers with everything that the circuit's noise model knows: the sum over ALL explanations of the events of both kinds, not only the lightest one.

    L = ln [ sum of the probabilities of all explanations with the right answer / the same for the wrong answer ]

No decoder can do better than the sign of L, and |L| is the best possible check.

FIRST WAY (`limit`, `sums`): for either answer one sweep from side 1 to side 0.  The answer is a detector like the others ("side 1": it sees all faults that touch that side).  The detectors are closed
one after the other; a state is the set of detectors that are still to be explained, and it carries the sum of the probabilities of all sets of faults that lead to it.  States that cannot come close to
the best one are dropped.  For this the rest of an explanation gets a lower bound that sees whole chains (`_regions`: regions that grow around what is to be explained; every fault across a border pays).
Sums over the explanations of an answer by a sweep that drops states are also used in arXiv:2612.06400.

SECOND WAY (`odds`), to check the first: a Markov chain in either class.  A state is a set of elementary faults with the events of the
run.  Moves: one or two of its faults (now and then up to three) are replaced by any other set of at most two (three) faults with the same effect, drawn with its own probability; all of these sets
are looked up on the way, and the acceptance keeps detailed balance exactly.  The two classes are joined by fixed sets C that turn an explanation of one class into one of the other: for every C

    Z_right <min(1, exp(-dE_C))>_right  =  Z_wrong <min(1, exp(-dE_C))>_wrong ,

so the ratio of the sums over many C of these means is Z_wrong / Z_right.  The sets C are differences of states of the two chains, taken before the means are; what they have away from the path
between the sides is left out.  Faults far from that path are the same in both classes and do not move.

    python full_odds.py exact                      distance 3: against the law of all syndromes (Walsh transform of 2^25 numbers)
    python full_odds.py try '{"code": ...}' G SECONDS          drawn runs: is the law of the truth the one that L says?
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import exact_draw as ED                                                              # noqa: E402
import quick_gap as QG                                                               # noqa: E402
try:
    from numba import njit
except ImportError:                                                                  # slow, for reading only
    def njit(*a, **k):
        return (lambda f: f) if not (a and callable(a[0])) else a[0]


def odd2(p, q):
    return p + q - 2 * p * q


@njit(cache=True)
def _u(s):
    s[0] = s[0] + np.uint64(0x9E3779B97F4A7C15)
    z = s[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)) * 1.1102230246251565e-16


@njit(cache=True)
def _find(k, hk, hv, mask):
    i = np.int64(k & mask)
    while hv[i] >= 0:
        if hk[i] == k:
            return hv[i]
        i = (i + 1) & np.int64(mask)
    return -1


@njit(cache=True)
def _fill(keys, hk, hv, mask):
    for g in range(len(keys)):
        i = np.int64(keys[g] & mask)
        while hv[i] >= 0:
            i = (i + 1) & np.int64(mask)
        hk[i], hv[i] = keys[g], g


@njit(cache=True)
def _join(a, na, b, det, out):
    """symmetric difference of the sorted list a[:na] and the detectors of the fault b"""
    n = i = j = 0
    top = det.shape[1]
    while True:
        x = a[i] if i < na else 1 << 60
        y = det[b, j] if j < top and det[b, j] >= 0 else 1 << 60
        if x == y:
            if x == 1 << 60:
                return n
            i += 1
            j += 1
        elif x < y:
            out[n] = x
            n += 1
            i += 1
        else:
            out[n] = y
            n += 1
            j += 1


@njit(cache=True)
def _move(E, n, on, may, three, s, key, w, det, at, lst, hk, hv, mask, D, sets, cum):
    """one move of the chain; E[:n] the faults that may move, on[] all faults as marks; three: sets of up to three faults"""
    x = _u(s)
    k = (1 if x < .34 else 2) if not three else (1 if x < .2 else 2 if x < .6 else 3)
    if n < k:
        return n
    i0 = int(_u(s) * n)
    i1 = i2 = -1
    if k > 1:
        i1 = int(_u(s) * (n - 1))
        if i1 >= i0:
            i1 += 1
    if k > 2:
        i2 = int(_u(s) * (n - 2))
        lo, hi = min(i0, i1), max(i0, i1)
        if i2 >= lo:
            i2 += 1
        if i2 >= hi:
            i2 += 1
    a = E[i0]
    K, nd = key[a], _join(D[0], 0, a, det, D[1])
    if k > 1:
        K ^= key[E[i1]]
        nd = _join(D[1], nd, E[i1], det, D[2])
        D[1, :nd] = D[2, :nd]
    if k > 2:
        K ^= key[E[i2]]
        nd = _join(D[1], nd, E[i2], det, D[2])
        D[1, :nd] = D[2, :nd]
    if nd == 0 or nd > (12 if three else 8):                                         # more events than two (three) faults can have
        return n
    first, m, tot = D[1, 0], 0, 0.0
    for z in range(at[first], at[first + 1]):
        x = lst[z]
        if not may[x]:
            continue
        r = K ^ key[x]
        if r == 0:
            tot += math.exp(-w[x])
            sets[m, 0], sets[m, 1], sets[m, 2], cum[m] = x, -1, -1, tot
            m += 1
            continue
        y = _find(r, hk, hv, mask)
        if y >= 0 and may[y]:
            tot += math.exp(-w[x] - w[y])
            sets[m, 0], sets[m, 1], sets[m, 2], cum[m] = x, y, -1, tot
            m += 1
        if three:
            q = _join(D[1], nd, x, det, D[3])
            if q > 8:
                continue
            second = D[3, 0]
            for v in range(at[second], at[second + 1]):
                y = lst[v]
                if y == x or not may[y]:
                    continue
                c = _find(r ^ key[y], hk, hv, mask)
                if c >= 0 and c != x and may[c] and m < len(cum):
                    tot += math.exp(-w[x] - w[y] - w[c])
                    sets[m, 0], sets[m, 1], sets[m, 2], cum[m] = x, y, c, tot
                    m += 1
    if m == 0:
        return n
    x, lo, hi = _u(s) * tot, 0, m - 1
    while lo < hi:
        z = (lo + hi) >> 1
        if cum[z] > x:
            hi = z
        else:
            lo = z + 1
    old = (E[i0], E[i1] if k > 1 else -1, E[i2] if k > 2 else -1)
    new = (sets[lo, 0], sets[lo, 1], sets[lo, 2])
    same = 0
    for a in new:
        if a >= 0:
            if a == old[0] or a == old[1] or a == old[2]:
                same += 1
            elif on[a]:                                                              # already there for another reason
                return n
    j = 1 + (new[1] >= 0) + (new[2] >= 0)
    if same == k and j == k:
        return n
    # how often either set is on the list: once for every fault in it that touches the first event
    mo = mn = 0
    for a in old:
        if a >= 0:
            for z in range(det.shape[1]):
                if det[a, z] == first:
                    mo += 1
    for a in new:
        if a >= 0:
            for z in range(det.shape[1]):
                if det[a, z] == first:
                    mn += 1
    N = n - k + j
    if N > len(E):
        return n
    c0 = (.34 if k == 1 else .66) if not three else (.2 if k == 1 else .4)
    c1 = (.34 if j == 1 else .66) if not three else (.2 if j == 1 else .4)
    b0 = n if k == 1 else n * (n - 1) / 2 if k == 2 else n * (n - 1) * (n - 2) / 6
    b1 = N if j == 1 else N * (N - 1) / 2 if j == 2 else N * (N - 1) * (N - 2) / 6
    if _u(s) >= (c1 / b1 * mo) / (c0 / b0 * mn):
        return n
    for a in old:
        if a >= 0:
            on[a] = False
    for a in new:
        if a >= 0:
            on[a] = True
    m = 0
    for i in range(n):                                                               # the list again: what stayed, then the new ones
        if i != i0 and i != i1 and i != i2:
            E[m] = E[i]
            m += 1
    for a in new:
        if a >= 0:
            E[m] = a
            m += 1
    return m


@njit(cache=True)
def _walk(E, n, on, may, steps, often, s, key, w, det, at, lst, hk, hv, mask, D, sets, cum):
    for i in range(steps):
        n = _move(E, n, on, may, i % often == often - 1, s, key, w, det, at, lst, hk, hv, mask, D, sets, cum)
    return n


@njit(cache=True)
def _across(C, n, key, det, flip):
    """the part of the set C (no events) that joins the two sides: its connected piece whose effect is the flip alone.  Puts it first and returns its size, 0 if there is none"""
    used = np.zeros(n, dtype=np.bool_)
    for a in range(n):
        if used[a]:
            continue
        line, m, K = np.zeros(n, dtype=np.int64), 1, np.uint64(0)
        line[0], used[a] = a, True
        i = 0
        while i < m:
            x = C[line[i]]
            K ^= key[x]
            for b in range(n):
                if not used[b]:
                    hit = False
                    for u in range(det.shape[1]):
                        for v in range(det.shape[1]):
                            if det[x, u] >= 0 and det[x, u] == det[C[b], v]:
                                hit = True
                    if hit:
                        used[b] = True
                        line[m] = b
                        m += 1
            i += 1
        if K == flip:
            out = np.zeros(m, dtype=np.int64)
            for i in range(m):
                out[i] = C[line[i]]
            C[:m] = out
            return m
    return 0


@njit(cache=True)
def _odds(start, size, may, key, flip, w, det, at, lst, hk, hv, mask, burn, sets, steps, every, often, seed):
    """start[2, *]: an explanation of either class, the faults that may move first (size[q, 0] of size[q, 1]).  Returns for the two halves of the chains the sums over the sets C of the mean acceptance
    in either class, and the lightest weight of the moving faults seen in either class"""
    N, top = len(w), start.shape[1]
    s = np.zeros(1, dtype=np.uint64)
    s[0] = np.uint64(seed)
    on = np.zeros((2, N), dtype=np.bool_)
    E = np.full((2, top), -1, dtype=np.int64)
    n = np.zeros(2, dtype=np.int64)
    D, found, cum = np.zeros((4, 64), dtype=np.int64), np.zeros((4096, 3), dtype=np.int64), np.zeros(4096)
    for q in range(2):
        n[q] = size[q, 0]
        for i in range(size[q, 1]):
            on[q, start[q, i]] = True
            if i < size[q, 0]:
                E[q, i] = start[q, i]
    low = np.full(2, 1e300)
    C = np.full((sets, 2 * top), -1, dtype=np.int64)
    nc = np.zeros(sets, dtype=np.int64)
    for k in range(sets):                                                            # the sets C, while the chains forget their beginning
        for q in range(2):
            n[q] = _walk(E[q], n[q], on[q], may, burn, often, s, key, w, det, at, lst, hk, hv, mask, D, found, cum)
        m = 0
        for q in range(2):
            for i in range(n[q]):
                if not on[1 - q, E[q, i]]:
                    C[k, m] = E[q, i]
                    m += 1
        nc[k] = _across(C[k], m, key, det, flip)
    A = np.zeros((2, 2))
    for h in range(2):
        for _ in range(steps):
            for q in range(2):
                n[q] = _walk(E[q], n[q], on[q], may, every, often, s, key, w, det, at, lst, hk, hv, mask, D, found, cum)
                e = 0.0
                for i in range(n[q]):
                    e += w[E[q, i]]
                if e < low[q]:
                    low[q] = e
                for k in range(sets):
                    if nc[k] == 0:
                        continue
                    dE = 0.0
                    for i in range(nc[k]):
                        z = C[k, i]
                        dE += -w[z] if on[q, z] else w[z]
                    A[h, q] += 1.0 if dE <= 0 else math.exp(-dE)
    return A, low, n


@njit(cache=True)
def _pay(P, c, left, grow):
    """the prices of the detectors `grow` go up together; those of a fault that is paid in full stop"""
    n, N = len(c), len(left)
    rate = np.zeros(N, dtype=np.int64)
    while True:
        step = 1e300
        for i in range(N):
            rate[i] = 0
            for u in range(P.shape[1]):
                if P[i, u] < 0:
                    break
                if grow[P[i, u]]:
                    rate[i] += 1
            if rate[i] > 0 and left[i] < step * rate[i]:
                step = left[i] / rate[i]
        if step == 1e300:
            return
        for d in range(n):
            if grow[d]:
                c[d] += step
        for i in range(N):
            if rate[i] > 0:
                left[i] = max(0.0, left[i] - step * rate[i])
                if left[i] < 1e-9:
                    for u in range(P.shape[1]):
                        if P[i, u] < 0:
                            break
                        grow[P[i, u]] = False


@njit(cache=True)
def _odd(P, i, cl, c):
    """is fault i crossed by the border of region c: does it hold an odd number of its detectors?"""
    k = 0
    for u in range(P.shape[1]):
        if P[i, u] < 0:
            break
        k += cl[P[i, u]] == c
    return k & 1


@njit(cache=True)
def _regions(P, kind, w, lit, tol, most):
    """What is still to be explained costs at least ... : regions grow around every detector that is to be explained, all with the same speed, and every fault that crosses the border of a region pays for
    it.  A region that meets another one becomes one with it; a region stops if it holds an even number of the first detectors, or if it touches a side.  A set S of detectors with an odd number of
    those that are to be explained needs a fault across its border, whatever the state; so the rest costs at least the sum of what was paid for all S with an odd number.  What is left goes to prices of
    the other single detectors.  tol: a fault counts as paid with this share of its weight left.  Returns the payments, the sets (rows of `most` x detectors), their number, and the prices"""
    n, N = len(lit), len(w)
    left, cl = w.copy(), np.full(n, -1, dtype=np.int64)
    odd, open_, cur = np.zeros(n, dtype=np.bool_), np.zeros(n, dtype=np.bool_), np.full(n, -1, dtype=np.int64)
    side = np.zeros(n, dtype=np.bool_)
    y, mem, m = np.zeros(most), np.zeros((most, n), dtype=np.bool_), 0
    for d in range(n):
        if lit[d]:
            cl[d], odd[d], open_[d] = d, True, True
    rate = np.zeros(N, dtype=np.int64)
    while True:
        step = 1e300
        for i in range(N):
            rate[i] = 0
            for u in range(P.shape[1]):
                d = P[i, u]
                if d < 0:
                    break
                c = cl[d]
                if c < 0 or not open_[c]:
                    continue
                seen = False
                for v in range(u):
                    seen |= cl[P[i, v]] == c
                if not seen and _odd(P, i, cl, c):
                    rate[i] += 1
            if rate[i] > 0 and left[i] < step * rate[i]:
                step = left[i] / rate[i]
        if step == 1e300:
            break
        full = False
        for c in range(n):
            if open_[c]:
                if cur[c] < 0:
                    if m == most:
                        full = True
                        break
                    for d in range(n):
                        mem[m, d] = cl[d] == c
                    cur[c], m = m, m + 1
        if full:
            break
        for c in range(n):
            if open_[c]:
                y[cur[c]] += step
        for i in range(N):
            if rate[i] > 0:
                left[i] = max(0.0, left[i] - step * rate[i])
        for i in range(N):
            if rate[i] == 0 or left[i] > tol * w[i] + 1e-9:
                continue
            for u in range(P.shape[1]):
                d = P[i, u]
                if d < 0:
                    break
                c = cl[d]
                if c < 0 or not open_[c] or not _odd(P, i, cl, c):
                    continue
                alone = True
                for v in range(P.shape[1]):
                    e = P[i, v]
                    if e < 0:
                        break
                    if kind[e] != kind[d] or cl[e] == c:
                        continue
                    alone = False
                    o = cl[e]
                    if o < 0:
                        cl[e] = c
                    else:
                        for x in range(n):
                            if cl[x] == o:
                                cl[x] = c
                        odd[c] ^= odd[o]
                        side[c] |= side[o]
                        open_[o] = False
                    cur[c] = -1
                if alone:                                                             # this fault ends at a side
                    side[c] = True
                open_[c] = odd[c] and not side[c]
        some = False
        for c in range(n):
            some |= open_[c]
        if not some:
            break
    price = np.zeros(n)
    _pay(P, price, left, ~lit)
    return y, mem, m, price


@njit(cache=True)
def _borders(P, mem, m, y):
    """for every fault the sets that it crosses (their numbers, after the detectors); -1 at the end"""
    N, n = P.shape[0], mem.shape[1]
    num, top = np.zeros(N, dtype=np.int64), 0
    hit = np.zeros((N, m), dtype=np.bool_)
    for i in range(N):
        for q in range(m):
            if y[q] <= 0:
                continue
            k = 0
            for u in range(P.shape[1]):
                if P[i, u] < 0:
                    break
                k += mem[q, P[i, u]]
            if k & 1:
                hit[i, q] = True
                num[i] += 1
        top = max(top, num[i])
    out = np.full((N, P.shape[1] + top), -1, dtype=np.int64)
    for i in range(N):
        k = 0
        for u in range(P.shape[1]):
            if P[i, u] < 0:
                break
            out[i, k] = P[i, u]
            k += 1
        for q in range(m):
            if hit[i, q]:
                out[i, k] = n + q
                k += 1
    return out


def _programme(X, w, on):
    """The best prices for the same bound: the linear programme  max sum of the prices of what is odd, no fault worth more than its weight.  X: for every fault the detectors and sets that it changes (-1 at the
    end); on: which of them are odd at the start.  Only these have a price in the best programme, and of the faults that change the same ones only the lightest counts: some hundreds of rows are left.  The
    grown regions reach about four fifths of the least weight, this 95 % or more, so that the best state of the sweep is the best and not only the one with the most hopeful bound.  None if not solved"""
    import scipy.sparse as sp
    from scipy.optimize import linprog
    odd = np.flatnonzero(on)
    if len(odd) == 0:
        return np.zeros(len(on))
    no = np.full(len(on) + 1, len(odd), dtype=np.int64)                               # the number of an odd one; the others and the empty places come last
    no[odd] = np.arange(len(odd))
    Y = np.sort(no[X], axis=1)                                                        # X = -1 reads the last place
    k = int((Y < len(odd)).sum(axis=1).max())
    Y = Y[:, :k]
    q = Y[:, 0] < len(odd)
    Y, v = Y[q], w[q]
    o = np.lexsort((v,) + tuple(Y[:, u] for u in range(k - 1, -1, -1)))               # equal rows together, the lightest first
    Y, v = Y[o], v[o]
    new = np.append(True, (Y[1:] != Y[:-1]).any(axis=1))
    Y, v = Y[new], v[new]
    r, c = np.nonzero(Y < len(odd))
    A = sp.csr_matrix((np.ones(len(r)), (r, Y[r, c])), shape=(len(Y), len(odd)))
    z = linprog(-np.ones(len(odd)), A_ub=A, b_ub=v, bounds=(0, None), method="highs")
    if z.x is None or z.status != 0:
        return None
    y = np.maximum(z.x, 0.0)
    over = float(((A @ y) / v).max())                                                 # rounding: no fault may be paid more than its weight
    out = np.zeros(len(on))
    out[odd] = y / max(1.0, over)
    return out


@njit(cache=True)
def _fill_up(X, y, left, may):
    """what is left of the weights goes to the prices of the detectors in `may` that have room, all with the same speed (they are even at the start: a state that makes them odd pays for it)"""
    N = len(left)
    grow, rate = may.copy(), np.zeros(N, dtype=np.int64)
    while True:
        step = 1e300
        for i in range(N):
            rate[i] = 0
            for u in range(X.shape[1]):
                if X[i, u] < 0:
                    break
                if grow[X[i, u]]:
                    rate[i] += 1
            if rate[i] > 0 and left[i] < step * rate[i]:
                step = left[i] / rate[i]
        if step == 1e300:
            return
        for d in range(len(y)):
            if grow[d]:
                y[d] += step
        for i in range(N):
            if rate[i] > 0:
                left[i] = max(0.0, left[i] - step * rate[i])
                if left[i] < 1e-9:
                    for u in range(X.shape[1]):
                        if X[i, u] < 0:
                            break
                        grow[X[i, u]] = False


@njit(cache=True)
def _sweep(first, order, word, bit, cost, target, w, key, W, width, most):
    """The sum over all sets of the faults order[first[k]:first[k+1]], k = 0, 1, ... that explain `target`: after the faults of group k the k-th detector (bit k of a state) is closed.  A state is what is
    still to be explained: target + effect of the faults taken; it carries the logarithm of the sum of the probabilities of all ways to it, and the least that the rest can cost.  The bits after those of
    the detectors: the parity of the sets of `_regions`.  A state is dropped if the two together lie more than `width` behind the best one.  Returns ln Z, the largest number of states, and 1 if `most`
    was not enough"""
    nd = len(first) - 1
    B, K, L, H = np.zeros((most, W), dtype=np.uint64), np.zeros(most, dtype=np.uint64), np.zeros(most), np.zeros(most)
    met = np.full(most, -1, dtype=np.int64)                                           # the last fault for which a state was changed together with its partner
    size = 1
    while size < 4 * most:
        size *= 2
    mask = np.uint64(size - 1)
    tab, slot = np.full(size, -1, dtype=np.int64), np.zeros(most, dtype=np.int64)     # slot: the place of a state in the table
    one = np.uint64(1)
    B[0], K[0] = target, one
    for k in range(64 * W):
        if (target[k >> 6] >> np.uint64(k & 63)) & one:
            H[0] += cost[k]
    slot[0] = np.int64(K[0] & mask)
    tab[slot[0]] = 0
    n, top, best = 1, 1, H[0]
    for k in range(nd):
        for z in range(first[k], first[k + 1]):
            i = order[z]
            old = n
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
                if f > best + width:
                    continue
                kk = K[j] ^ key[i]
                a = np.int64(kk & mask)
                while tab[a] >= 0 and K[tab[a]] != kk:
                    a = (a + 1) & np.int64(mask)
                m = tab[a]
                if m >= 0:
                    if m < old:                                                       # the partner is there already: both change at once
                        lj, lm = L[j], L[m]
                        lo, hi = min(lj, lm - w[i]), max(lj, lm - w[i])
                        L[j] = hi + math.log1p(math.exp(lo - hi))
                        lo, hi = min(lm, lj - w[i]), max(lm, lj - w[i])
                        L[m] = hi + math.log1p(math.exp(lo - hi))
                        met[m] = z
                    continue
                if n >= most:
                    return 0.0, n, 1
                tab[a], slot[n] = n, a
                for u in range(W):
                    B[n, u] = B[j, u]
                for u in range(word.shape[1]):
                    q = word[i, u]
                    if q < 0:
                        break
                    B[n, q] ^= one << np.uint64(bit[i, u])
                K[n], L[n], H[n], met[n] = kk, lw, x, -1
                if f < best:
                    best = f
                n += 1
        if n > top:
            top = n
        # close detector k, find the best again, drop what lies too far behind
        q, b = k >> 6, np.uint64(k & 63)
        best = 1e300
        m = 0
        for j in range(n):
            tab[slot[j]] = -1
        for j in range(n):
            if (B[j, q] >> b) & one:
                continue
            f = H[j] - L[j]
            if f < best:
                best = f
            if m != j:
                for u in range(W):
                    B[m, u] = B[j, u]
                K[m], L[m], H[m] = K[j], L[j], H[j]
            m += 1
        n, m = m, 0
        met[:n] = -1
        for j in range(n):
            if H[j] - L[j] > best + width:
                continue
            if m != j:
                for u in range(W):
                    B[m, u] = B[j, u]
                K[m], L[m], H[m] = K[j], L[j], H[j]
            a = np.int64(K[m] & mask)
            while tab[a] >= 0:
                a = (a + 1) & np.int64(mask)
            tab[a], slot[m] = m, a
            m += 1
        n = m
    return (L[0] if n else -1e300), top, 0                                            # nothing is left to be explained: at most one state


class Full(object):
    """all elementary faults of the circuit, joined if they do the same, and a way to find the fault with a given effect"""

    def __init__(self, model, pt=None, near=(2.1, 2.1), seed=20261225, by_round=False):
        """near: how far from the path between the sides (checks, rounds) a fault may be to take part in the sums; None, or no `pt`: everywhere.  by_round: the sweep goes along time and not from side
        to side (better if there are many more rounds than columns; the sums are the same)"""
        near, self.by_round = near if pt is not None else None, by_round
        import pymatching
        g = self.graph = model.graph
        self.M, self.nd = model, model.circuit.num_detectors
        sym, self.of = {}, []
        for p, pieces in g.mechanisms:
            s, f = set(), 0
            for a, x in pieces:
                s ^= set(a)
                f ^= x
            k = (tuple(sorted(s)), f)
            if k[0]:
                if k not in sym:
                    sym[k] = [len(sym), 0.0]
                sym[k][1] = odd2(sym[k][1], p)
            self.of.append(sym[k][0] if k[0] else -1)
        more = []                                                                     # faults that matching does not know: (probability, events, flips the bit); they take part in the sums only
        for p, s, f in getattr(model, "extra", ()):
            k = (tuple(sorted(int(x) for x in s)), int(f))
            if k in sym:
                sym[k][1] = odd2(sym[k][1], p)
            else:
                sym[k] = [len(sym), p]
                more.append((sym[k][0], k))
        self.N = N = len(sym)
        rng = np.random.default_rng(seed)
        self.dkey, self.fkey = rng.integers(1, 1 << 63, size=self.nd, dtype=np.uint64), np.uint64(rng.integers(1, 1 << 63))
        self.p, self.flip = np.array([v[1] for v in sym.values()]), np.array([k[1] for k in sym], dtype=np.int64)
        self.w = np.log((1 - self.p) / self.p)
        self.det = np.full((N, max(len(k[0]) for k in sym)), -1, dtype=np.int64)
        self.key = np.zeros(N, dtype=np.uint64)
        for i, (s, f) in enumerate(sym):
            self.det[i, :len(s)] = s
            self.key[i] = np.bitwise_xor.reduce(self.dkey[list(s)]) ^ (self.fkey if f else np.uint64(0))
        r, c = np.nonzero(self.det >= 0)
        o = np.argsort(self.det[r, c], kind="stable")
        self.lst, self.at = r[o], np.concatenate([[0], np.cumsum(np.bincount(self.det[r, c], minlength=self.nd))])
        bits = int(math.ceil(math.log2(3 * N)))
        self.hk, self.hv, self.mask = np.zeros(1 << bits, dtype=np.uint64), np.full(1 << bits, -1, dtype=np.int64), np.uint64((1 << bits) - 1)
        _fill(self.key, self.hk, self.hv, self.mask)
        # one explanation of either class to begin with: matching on either kind, every edge by the fault that does nothing else
        self.pure = np.full(model.m, -1, dtype=np.int64)
        edges, joint = {}, []
        for (p, _pieces), e, rest, i in zip(g.mechanisms, g.of_mechanism, g.rest, self.of):
            if e >= 0 and not rest:
                self.pure[e] = i
            for piece in rest:
                k = edges.setdefault(tuple(sorted(piece)), len(edges))
                if k == len(joint):
                    joint.append([0.0, -1])
                joint[k][0] = odd2(joint[k][0], p)
                if e < 0 and len(rest) == 1:
                    joint[k][1] = i
        self.other = np.array(sorted({a for k in edges for a in k}))
        node = {int(a): i for i, a in enumerate(self.other)}
        X = pymatching.Matching()
        for k, j in edges.items():
            v = float(math.log((1 - joint[j][0]) / joint[j][0]) + 1e-4 * rng.random())
            if len(k) == 2:
                X.add_edge(node[k[0]], node[k[1]], weight=v, fault_ids=j)
            else:
                X.add_boundary_edge(node[k[0]], weight=v, fault_ids=j)
        self.match, self.pure_other = X, np.array([z[1] for z in joint])
        self.told = QG.Told(model, edges, joint)                                       # lines in the weights that the other kind of events suggests
        self.place = places(model, pt) if near is not None else None
        self.near = near
        # for the sweep: the faults at side 1, and the axis from side 1 to side 0
        self.cls = np.zeros(N, dtype=np.int64)
        for e, i in zip(g.of_mechanism, self.of):
            if i >= 0 and e >= 0 and model.v[e] == model.n:
                self.cls[i] = 1
        parity = np.zeros(self.nd, dtype=np.int64)
        parity[g.detectors] = np.asarray(g.parity)
        for i, (s, f) in more:                                                        # the bit is the parity of these events and of the faults at side 1
            self.cls[i] = (f + int(parity[list(s)].sum())) & 1
        self.line = np.zeros(self.nd + 1, dtype=np.bool_)                             # side 1 is number nd
        self.line[g.detectors] = self.line[self.nd] = True
        self.tol, self.programme = 0.3, False                                         # programme: the prices of a sweep from a linear programme (_programme)
        self.gap = QG.Gap(model)                                                      # for the lines between the sides
        at = self.place if self.place is not None else (places(model, pt) if pt is not None else None)
        if at is not None:
            one, two = (at[self.graph.detectors[model.u[model.v == s]]] for s in (model.n, model.n + 1))
            x = one.mean(axis=0) - two.mean(axis=0)
            self.axis = int(np.argmax(np.abs(x)))
            self.along = -np.sign(x[self.axis]) * at[:, self.axis]
            self.at_ = at
        if (self.pure < 0).any() or (self.pure_other < 0).any():
            raise SystemExit("an edge without a fault of its own: stop")

    def start(self, dets):
        """an explanation of the events with an even and with an odd number of faults at side 1; `flip`: the value of the bit in the first"""
        M, n = self.M, len(dets)
        S = np.zeros((n, M.n + 1), dtype=np.uint8)
        S[:, :-1] = dets[:, self.graph.detectors]
        A = M.match[0].decode_batch(S)
        S[:, -1] = 1
        B = M.match[0].decode_batch(S)
        S[:, -1] = 0
        O = self.match.decode_batch(np.ascontiguousarray(dets[:, self.other]))
        flip = ((M.graph.parity[None, :] * S[:, :-1]).sum(axis=1) & 1).astype(np.int64)
        return A, B, O, flip

    def region(self, path, events=None, more=9.0, doubt=0.0, also=None):
        """the faults whose events are all near the events of the edges of `path`; with `events`: near any line between the sides that costs at most `more` more than the best one, whose cost is `doubt`"""
        M, bit = self.M, self.graph.detectors
        k = np.unique(np.concatenate([M.u[path], M.v[path]]))
        if events is not None:
            k = np.union1d(k, np.flatnonzero(self.gap.lines(events) <= doubt + more))
        if also is not None:
            k = np.union1d(k, also)
        at = self.place[bit[k[k < M.n]]]
        lo, hi = at.min(axis=0) - 1 - np.array([self.near[0]] * 2 + [self.near[1]]), at.max(axis=0) + 1 + np.array([self.near[0]] * 2 + [self.near[1]])
        c = np.flatnonzero(((self.place >= lo) & (self.place <= hi)).all(axis=1))
        ok, one = np.zeros(self.nd + 1, dtype=np.bool_), np.array([self.near[0]] * 2 + [self.near[1]])
        if len(c) * len(at) > 200000:                                                 # the same by a tree: long circuits
            from scipy.spatial import cKDTree
            ok[c[cKDTree(at / one).query(self.place[c] / one, p=np.inf, distance_upper_bound=1.0 + 1e-9)[0] <= 1]] = True
        else:
            far = np.abs(self.place[c][:, None, :] - at[None, :, :]) / one
            ok[c[(far.max(axis=2) <= 1).any(axis=1)]] = True
        ok[-1] = True                                                                 # `no detector`
        return ok[self.det].all(axis=1)

    def ready(self, events, A, B, O, near, more, told=None):
        """what the sweeps of a run need, for an even and an odd number of faults at side 1.  events: of all detectors; A, B, O: explanations (start)"""
        M = self.M
        path = np.array(sorted(ED.first_path({int(e): (int(M.u[e]), int(M.v[e])) for e in np.flatnonzero(A != B)}, M.n + 1, M.n)))
        old, self.near = self.near, near
        if near is None:
            may = np.arange(self.N)
        else:
            S = events[self.graph.detectors]
            also = np.flatnonzero(self.told.lines(S, O) <= told) if told is not None else None
            may = np.flatnonzero(self.region(path, S if more is not None else None, more, abs(float(M.w @ B.astype(float) - M.w @ A.astype(float))), also))
        self.near = old
        E = np.concatenate([self.pure[np.flatnonzero(A)], self.pure_other[np.flatnonzero(O)]])
        q = np.zeros(self.N, dtype=np.bool_)
        q[may] = True
        q = q[E]
        fixed = int((self.cls[E[~q]] == 1).sum()) & 1                                 # faults at side 1 outside the region: they stay, and count for even and odd
        E = E[q]
        D = self.det[may]
        k = np.unique(D[D >= 0])
        order = (self.at_[k, 2], self.at_[k, (1 - self.axis) if self.axis < 2 else 0], self.along[k])
        k = k[np.lexsort(order if not self.by_round else order[::-1][:1] + order[1:2] + order[:1])]                                     # the order in which the detectors are closed
        pos = np.full(self.nd + 1, -1, dtype=np.int64)
        pos[k] = np.arange(len(k))
        side = self.cls[may] == 1
        low = np.where(D >= 0, pos[D], 1 << 40).min(axis=1)
        q = low[side].max() + 1 if side.any() else 0                                  # side 1 comes after the last fault that touches it
        k = np.concatenate([k[:q], [self.nd], k[q:]])
        pos[k] = np.arange(len(k))
        D = np.concatenate([D, np.where(side, self.nd, -1)[:, None]], axis=1)
        P = np.where(D >= 0, pos[D], -1)
        P.sort(axis=1)
        P = P[:, ::-1]                                                                # -1 last
        d = self.det[E]
        u, m = np.unique(d[d >= 0], return_counts=True)
        event = np.zeros(len(k), dtype=np.bool_)
        event[pos[u[m % 2 == 1]]] = True
        effect = self.key[may] ^ np.where(self.flip[may] == 1, self.fkey, np.uint64(0)) ^ np.where(side, self.fkey, np.uint64(0))
        self.may_ = may                                                              # for fair_sweep.py
        nk, w = len(k), self.w[may]
        low = np.where(P >= 0, P, 1 << 40).min(axis=1)
        o = np.lexsort((w, low))
        begin, out = np.searchsorted(low[o], np.arange(nk + 1)), []
        for c in (0, 1):
            lit = event.copy()
            lit[q] = c != fixed
            y, mem, m, price = _regions(P, self.line[k], w, lit, self.tol, 512)
            X = _borders(P, mem, m, y)
            W = (nk + m) // 64 + 1
            cost = np.zeros(64 * W)
            cost[:nk], cost[nk:nk + m] = price, y[:m]
            on = np.concatenate([lit, mem[:m][:, lit].sum(axis=1) % 2 == 1])
            y2 = _programme(X, w, on) if self.programme else None
            if y2 is not None:
                cost[:nk + m] = y2
                left = np.maximum(0.0, w - np.where(X >= 0, y2[np.maximum(X, 0)], 0.0).sum(axis=1))
                may_ = np.concatenate([~lit, np.zeros(m, dtype=np.bool_)])
                _fill_up(X, cost[:nk + m], left, may_)
            t = np.zeros(W, dtype=np.uint64)
            for x in np.flatnonzero(on):
                t[x >> 6] |= np.uint64(1) << np.uint64(x & 63)
            out.append((begin, o, np.where(X >= 0, X >> 6, -1), np.where(X >= 0, X & 63, 0), cost * (1 - 1e-9), t, w, effect, W))
        return out

    @staticmethod
    def swept(both, width, most, room=1 << 13):
        """ln Z(even) - ln Z(odd) and the largest number of states; nan if there was no room, infinite if every explanation of a class was dropped (a wider sweep is needed)"""
        Z, top = [0.0, 0.0], 0
        for c, a in enumerate(both):
            bad, size = 1, min(room, most)
            while bad:                                                                # little room first
                Z[c], n, bad = _sweep(*a, width, size)
                if size == most:
                    break
                size = min(8 * size, most)
            if bad:
                return np.nan, n
            top = max(top, n)
        if min(Z) < -1e299:
            return (np.inf if Z[0] > Z[1] else -np.inf), top
        return Z[0] - Z[1], top

    def sums(self, dets, width=12.0, most=1 << 21, near="own", more=9.0):
        """ln Z(bit = 0) - ln Z(bit = 1) by one sweep from side 1 to side 0 for every run, and the largest number of states"""
        A, B, O, flip = self.start(dets)
        L, top = np.zeros(len(dets)), np.zeros(len(dets), dtype=np.int64)
        for i in range(len(dets)):
            x, top[i] = self.swept(self.ready(dets[i], A[i], B[i], O[i], self.near if near == "own" else near, more), width, most)
            L[i] = x if flip[i] == 0 else -x                                          # the class with an even number of faults at side 1 has the bit `flip`
        return L, top

    def limit(self, dets, widths=(9.0, 11.0, 13.0, 15.0, 17.0), tol=0.05, most=1 << 18, near="auto", sure=None, more=16.0, again=None, own=None):
        """L of every run, with wider and wider sweeps until two of them agree; also the last difference (nan: no two could be compared) and the last width.  near "auto": in circuits with more than 8000 faults only
        those near a line between the sides that costs, for one kind of events, at most `more` more than the best one (what is farther away is the same for both answers).  sure: a run with |L| above this at the first width is done (enough if only
        the sign is wanted).  again: with `sure`, for every run whether it is swept again however sure it is, so that a sample shows what the others would have got; a run of which one answer has no state left at the
        first width then counts as sure.  The values at the first width are kept in self.first.  own: (faults, weights of these faults for every run), if the weights of a run depend on what was read in it (readings.py)"""
        n = len(dets)
        near = near if near != "auto" else (2.1, 2.1) if self.N > 8000 else None
        A, B, O, flip = self.start(dets)
        L, err, last, first = np.zeros(n), np.full(n, np.nan), np.full(n, widths[0]), np.zeros(n)
        plain_w = self.w
        for i in range(n):
            if own is not None:
                self.w = plain_w.copy()
                self.w[own[0]] = own[1][i]
            both = self.ready(dets[i], A[i], B[i], O[i], near, more)
            self.w = plain_w
            L[i], _top = self.swept(both, widths[0], most)
            for w in (widths[0] - 2, widths[0] - 4):                                  # no room even at the first width
                if np.isnan(L[i]) and w > 0:
                    L[i], last[i] = self.swept(both, w, most)[0], w
            first[i] = L[i]
            plain = sure is not None and abs(L[i]) > sure and (again is not None or not np.isinf(L[i]))
            if last[i] == widths[0] and (not plain or (again is not None and again[i])):
                for w in widths[1:]:
                    x, _top = self.swept(both, w, most)
                    if np.isnan(x):                                                   # no room at this width: a wider one will not have it either
                        break
                    err[i], L[i], last[i] = x - L[i], x, w
                    if abs(err[i]) <= tol:
                        break
            if flip[i]:
                L[i], err[i], first[i] = -L[i], -err[i], -first[i]
        self.first = first
        return L, err, last

    def odds(self, dets, seed=1, burn=300, sets=12, steps=1000, every=4, often=100):
        """ln Z(bit = 0) - ln Z(bit = 1) for every run, the same from the two halves of the chains, and the lightest joint explanation seen of either (without the faults that do not move)"""
        M = self.M
        A, B, O, flip = self.start(dets)
        n = len(dets)
        L, halves, low = np.zeros(n), np.zeros((n, 2)), np.zeros((n, 2))
        want = np.array([np.bitwise_xor.reduce(self.dkey[np.flatnonzero(x)]) if x.any() else np.uint64(0) for x in dets], dtype=np.uint64)
        for i in range(n):
            # the lightest explanation of either answer differ by a path between the sides (and by loops of no weight, which are left out)
            both = np.flatnonzero(A[i] != B[i])
            path = np.array(sorted(ED.first_path({int(e): (int(M.u[e]), int(M.v[e])) for e in both}, M.n + 1, M.n)))
            may = self.region(path) if self.near is not None else np.ones(self.N, dtype=np.bool_)
            a, o = np.flatnonzero(A[i]), self.pure_other[np.flatnonzero(O[i])]
            two = [np.concatenate([self.pure[a], o]), np.concatenate([self.pure[np.setxor1d(a, path)], o])]
            if flip[i]:
                two = two[::-1]                                                       # first the class with the bit 0
            for q in (0, 1):
                k = np.bitwise_xor.reduce(self.key[two[q]]) if len(two[q]) else np.uint64(0)
                if k != want[i] ^ (self.fkey if q else np.uint64(0)):
                    raise SystemExit("the first explanation does not have the events of the run: stop")
                two[q] = two[q][np.argsort(~may[two[q]], kind="stable")]              # those that may move come first
            free = [int(may[z].sum()) for z in two]
            top = max(max(len(z) for z in two), 2 * max(free) + 24)
            st = np.full((2, top), -1, dtype=np.int64)
            for q in (0, 1):
                st[q, :len(two[q])] = two[q]
            a, lo, _n = _odds(st, np.array([[free[q], len(two[q])] for q in (0, 1)]), may, self.key, self.fkey, self.w, self.det, self.at, self.lst, self.hk, self.hv, self.mask,
                              burn, sets, steps, every, often, (seed * 1000003 + i) & 0x7FFFFFFFFFFF)
            a = np.maximum(a, 1e-300)
            L[i] = math.log(a[:, 1].sum() / a[:, 0].sum())                            # Z0 <a>_0 = Z1 <a>_1
            halves[i], low[i] = np.log(a[:, 1] / a[:, 0]), lo
        return L, halves, low


def places(model, pt):
    """column, row and round of every detector; neighbouring checks are one apart"""
    if pt["code"] == "device":                                                        # read with the data (device_odds.py)
        return model.place
    if pt["code"] == "ours":                                                          # this circuit carries no coordinates
        import circuit as C
        L = C.detector_layout(pt["d"], pt["T"], pt["basis"])
        return np.stack([L["x"] / 2, L["y"] / 2, L["round"]], axis=1).astype(float)
    xy = model.circuit.get_detector_coordinates()
    return np.array([[float(z) for z in xy[i]][:3] for i in range(model.circuit.num_detectors)]) / np.array([2.0, 2.0, 1.0])


def law_of_all(F):
    """the probability of every set of events with either value of the bit (few detectors): two Walsh transforms"""
    n = F.nd + 1
    x = np.zeros(1 << n)
    at = np.zeros(F.N, dtype=np.int64)
    for i in range(F.N):
        d = F.det[i][F.det[i] >= 0]
        at[i] = (1 << d).sum() + (F.flip[i] << F.nd)
    c = np.log1p(-2 * F.p)
    x[at] = c

    def walsh(x):
        for b in range(n):
            y = x.reshape(-1, 2, 1 << b)
            u = y[:, 0] + y[:, 1]
            y[:, 1] = y[:, 0] - y[:, 1]
            y[:, 0] = u
        return x
    walsh(x)
    np.subtract(c.sum(), x, out=x)
    x *= .5
    np.exp(x, out=x)
    walsh(x)
    x /= len(x)
    return x.reshape(2, -1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["exact"]:
        import drawn_decoders as DD
        import inner as IN
        pt = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {"code": "ours", "d": 3, "T": 3, "basis": "X", "p": 0.004, "unit": 0.5}
        t = time.time()
        M = ED.Exact(pt)
        F = Full(M, near=None)
        print("%d faults, %d detectors, %.0f s" % (F.N, F.nd, time.time() - t), flush=True)
        t = time.time()
        Q = law_of_all(F)
        print("law of all %d syndromes: sum %.12f, smallest %.3g, %.0f s; errors of the best decoder %.6g" % (Q.shape[1], Q.sum(), Q.min(), time.time() - t, np.minimum(Q[0], Q[1]).sum()), flush=True)
        rng = np.random.default_rng(5)
        s = np.sort(rng.choice(Q.shape[1], size=60000, p=Q.sum(axis=0) / Q.sum()))
        L = np.log(Q[0, s] / Q[1, s])
        k = np.unique(s[np.abs(L) < 5])[:400]
        L = np.log(Q[0, k] / Q[1, k])
        dets = ((k[:, None] >> np.arange(F.nd)[None, :]) & 1).astype(np.uint8)
        F.odds(dets[:2])
        for width in (8.0, 12.0, 16.0):
            G = Full(M, pt)
            G.sums(dets[:1], width, near=None)
            t = time.time()
            l, top = G.sums(dets, width, near=None)
            e = l - L
            print("sweep, width %g: %.1f ms each, states %d (most %d); error of L: mean %.5f, root mean square %.5f, largest %.4f" % (width, 1e3 * (time.time() - t) / len(k), np.median(top), top.max(), e.mean(),
                  math.sqrt((e ** 2).mean()), np.abs(e).max()), flush=True)
        for kw in ({}, {"steps": 6000}):
            t = time.time()
            l, h, _low = F.odds(dets, **kw)
            e = l - L
            print("%d open syndromes, %s: %.1f ms each; error of L: mean %.4f, root mean square %.4f, largest %.3f; from the halves %.4f; same sign %.4f" % (
                len(k), kw, 1e3 * (time.time() - t) / len(k), e.mean(), math.sqrt((e ** 2).mean()), np.abs(e).max(), math.sqrt(((h[:, 0] - h[:, 1]) ** 2).mean()) / 2, np.mean((l > 0) == (L > 0))))
        # the simple rules on all syndromes that matter
        a = np.argsort(-np.minimum(Q[0], Q[1]))[:200000]
        dets = ((a[:, None] >> np.arange(F.nd)[None, :]) & 1).astype(np.uint8)
        C = DD.Classical(M.circuit)(dets)
        T = IN.Inner(M).weights(dets)
        A, B, _O, flip = F.start(dets)
        d = (B.astype(float) - A.astype(float)) @ M.w
        for name, one in (("the graph of the bit alone", ((d < 0) ^ flip.astype(bool))), ("matching with correlations", C["correlated"] == 1), ("sign of J", (((T[:, 1] - T[:, 0] + d) < 0) ^ flip.astype(bool)))):
            print("   %-30s errors %.6g (%.4f times the best possible)" % (name, np.where(one, Q[0, a], Q[1, a]).sum(), np.where(one, Q[0, a], Q[1, a]).sum() / np.minimum(Q[0, a], Q[1, a]).sum()))
        print("   share of the best decoder's errors in these syndromes: %.5f" % (np.minimum(Q[0, a], Q[1, a]).sum() / np.minimum(Q[0], Q[1]).sum()))
