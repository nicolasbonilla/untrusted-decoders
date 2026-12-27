#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frontier.py -- the check and the margin in a code that has no decoding graph (colour codes: a fault can trigger three to five detectors
of one kind).  Exact, by dynamic programming over the detectors (a trellis), many shots at once.

A set of mechanisms explains the events if it triggers exactly them.  For the kind of checks that sees the observable:
  sweep      detectors are opened and closed one after the other; a state is the parity on the open detectors and on the observable;
             every mechanism joins two states; what is kept is the least weight.  Gives the lightest explanation with each answer.
  outside    the same sweep without events, with the mechanisms of a set R free: least weight outside R of a set that flips the observable and
             triggers nothing (a logical set).  With R empty: D, the least weight of a logical set.
  proof      2 * outside(R) >= D.  The lightest explanation always has one (theorem; checked wherever proofs are computed).
  weights of the shot   the other kind is explained first, by its own lightest explanation G; then, as in conditional.py, a mechanism of
             probability p whose part g on the other kind is in G counts 0.9 p / P(g), one whose part is not in G 0.1 p, one without part p.

Nothing here is a program of others.  Tests against an integer programme: selftest().
"""
from __future__ import annotations

import collections

import numpy as np

try:
    from numba import njit, uint64
except ImportError:
    raise SystemExit("this program needs numba: pip install -r requirements-all.txt")

SURE, MISS, FLOOR, TOP = 0.9, 0.1, 0.02, 0.49                              # conditional.py, unchanged
LEAST = 1e-6                                                               # a mechanism that the calibration set to zero keeps this probability
OPEN, JOIN, CLOSE = 0, 1, 2
TOL, BIG = 1e-4, 1e9


def read_dem(text):
    """(number of detectors, kind of every detector: 0 for X checks and 1 for Z checks, coordinates, list of (p, detectors, observable))"""
    import stim
    dem = stim.DetectorErrorModel(text).flattened()
    n = dem.num_detectors
    kind, coord, mech = np.full(n, -1, np.int64), np.zeros((n, 4)), []
    for ins in dem:
        if ins.type == "detector":
            a = ins.args_copy()
            for t in ins.targets_copy():
                kind[t.val], coord[t.val] = int(a[3]) // 3, a
        elif ins.type == "error":
            D, ob = set(), 0
            for t in ins.targets_copy():
                if t.is_relative_detector_id():
                    D ^= {t.val}
                elif t.is_logical_observable_id():
                    ob ^= 1
            mech.append((float(ins.args_copy()[0]), frozenset(D), ob))
    if (kind < 0).any():
        raise SystemExit("a detector without its kind: stop")
    return n, kind, coord, mech


def cost_of(sets, touch, order):
    done, pos, c, w = bytearray(len(sets)), set(), 0, 0
    for x in order:
        pos.add(x)
        todo = [i for i in touch[x] if not done[i]]
        while todo:
            i = todo.pop(min(range(len(todo)), key=lambda q: (sum(y not in pos for y in sets[todo[q]]), todo[q])))
            pos.update(sets[i])
            c += 1 << len(pos)
            w = max(w, len(pos))
            done[i] = 1
        pos.discard(x)
    return c, w


def face_order(sets, coord, offsets):
    """detectors by (rank of the round) + (offset of the face)"""
    rank = {v: i for i, v in enumerate(sorted(set(coord[:, 2])))}
    return [int(i) for i in np.argsort([rank[c[2]] + offsets.get("%g,%g" % (c[0], c[1]), 0.0) for c in coord], kind="stable")]


def search_offsets(sets, coord, seconds, seed=1):
    """offsets of the faces that make the sweep cheap: hill climbing with restarts"""
    import time
    touch = collections.defaultdict(list)
    for i, s in enumerate(sets):
        for x in s:
            touch[x].append(i)
    faces, rng, best, t0 = sorted({"%g,%g" % (c[0], c[1]) for c in coord}), np.random.default_rng(seed), None, time.time()
    while time.time() - t0 < seconds:
        a, fail = rng.random(len(faces)) * rng.choice([1.0, 1.5, 2.0, 3.0]), 0
        cur = cost_of(sets, touch, face_order(sets, coord, dict(zip(faces, a))))
        while fail < 60 and time.time() - t0 < seconds:
            b, i = a.copy(), rng.integers(len(faces))
            b[i] = rng.random() * 3 if rng.random() < .5 else b[i] + rng.normal() * .4
            q = cost_of(sets, touch, face_order(sets, coord, dict(zip(faces, b))))
            a, cur, fail = (b, q, 0) if q[0] < cur[0] else (a, cur, fail + 1)
        if best is None or cur[0] < best[0][0]:
            best = (cur, dict(zip(faces, [round(float(x), 6) for x in a])))
    return best


class Sweep(object):
    """the list of steps for a family of sets of detectors (positions 0..n-1) and an order of the detectors; the observable is bit 0"""

    def __init__(self, sets, obs, n, order, with_obs=True):
        self.n, self.m, self.with_obs = n, len(sets), with_obs
        touch, done, pos, steps, shift = collections.defaultdict(list), bytearray(len(sets)), [], [], int(with_obs)
        for i, s in enumerate(sets):
            for x in s:
                touch[x].append(i)
        self.cost, self.width, size, off, tot = 0, 0, 1 << shift, [], 0
        for x in order:
            if x not in pos:
                pos.append(x)
                steps.append((OPEN, x, 0))
                off.append(0)
                size *= 2
            todo = [i for i in touch[x] if not done[i]]
            while todo:                                                    # first the mechanisms that open nothing
                i = todo.pop(min(range(len(todo)), key=lambda q: (sum(y not in pos for y in sets[todo[q]]), todo[q])))
                for y in sets[i]:
                    if y not in pos:
                        pos.append(y)
                        steps.append((OPEN, y, 0))
                        off.append(0)
                        size *= 2
                mask = int(obs[i]) if with_obs else 0
                for y in sets[i]:
                    mask |= 1 << (pos.index(y) + shift)
                steps.append((JOIN, mask, i))
                off.append(tot)
                tot += size
                self.cost += size
                self.width = max(self.width, len(pos))
                done[i] = 1
            k = pos.index(x)
            steps.append((CLOSE, k + shift, x))
            off.append(0)
            pos.pop(k)
            size //= 2
        if pos or not all(done):
            raise SystemExit("a detector stays open: stop")
        s = np.array(steps, dtype=np.int64).reshape(-1, 3)
        self.code, self.arg, self.idx, self.off, self.room = s[:, 0].copy(), s[:, 1].copy(), s[:, 2].copy(), np.array(off, dtype=np.int64), tot


@njit(cache=False, boundscheck=False, fastmath=True)
def _run(code, arg, idx, off, first, ev, w, F, dec, keep, p, r):
    """ev[detector, lane], w[mechanism, lane] -> F[state * lanes + lane] least weights of the last states; dec: decisions if keep"""
    B, n = w.shape[1], first
    for q in range(n * B):
        F[q] = BIG
    for b in range(B):
        F[b] = 0.0
    for k in range(len(code)):
        c = code[k]
        if c == 0:                                                         # open: one more bit on top
            for q in range(n * B, 2 * n * B):
                F[q] = BIG
            n *= 2
        elif c == 2:                                                       # close: only the states with the observed parity stay
            z = arg[k]
            low = (1 << z) - 1
            n //= 2
            e = ev[idx[k]]
            for s in range(n):
                s0 = ((s >> z) << (z + 1)) | (s & low)
                i, j, t = uint64(s0 * B), uint64((s0 | (1 << z)) * B), uint64(s * B)
                for b in range(B):
                    p[b] = F[j + uint64(b)] if e[b] else F[i + uint64(b)]
                for b in range(B):
                    F[t + uint64(b)] = p[b]
        else:
            m, x, o = arg[k], w[idx[k]], off[k]
            h = 0
            while (m >> (h + 1)) != 0:
                h += 1
            step = 1 << h
            for base in range(0, n, 2 * step):
                for s in range(base, base + step):
                    i, j = uint64(s * B), uint64((s ^ m) * B)
                    if keep:
                        d, f = uint64((o + s) * B), uint64((o + (s ^ m)) * B)
                        for b in range(B):
                            q = uint64(b)
                            a, c1 = F[i + q], F[j + q]
                            u, v = c1 + x[q], a + x[q]
                            dec[d + q] = u < a
                            dec[f + q] = v < c1
                            F[i + q] = u if u < a else a
                            F[j + q] = v if v < c1 else c1
                    else:
                        for b in range(B):
                            q = uint64(b)
                            a, c1 = F[i + q], F[j + q]
                            p[q] = min(a, c1 + x[q])
                            r[q] = min(c1, a + x[q])
                        for b in range(B):
                            F[i + uint64(b)] = p[uint64(b)]
                        for b in range(B):
                            F[j + uint64(b)] = r[uint64(b)]
    return n


@njit(cache=False, boundscheck=False)
def _back(code, arg, idx, off, dec, B, ev, lane, s, out):
    """the set of mechanisms behind the final state s, one byte per mechanism and lane; returns the state at the start (must be 0)"""
    for k in range(len(code) - 1, -1, -1):
        c = code[k]
        if c == 2:
            p = arg[k]
            s = ((s >> p) << (p + 1)) | (s & ((1 << p) - 1)) | (int(ev[idx[k], lane]) << p)
        elif c == 1:
            if dec[(off[k] + s) * B + lane]:
                out[idx[k], lane] = 1
                s ^= arg[k]
    return s


@njit(cache=False, boundscheck=False)
def _check(X, ptr, det, obs, ev, v, tmp):
    """lanes whose set does not explain the events with the answer v (-1: any answer), from the sets themselves"""
    bad = 0
    for b in range(X.shape[1]):
        tmp[:] = 0
        a = 0
        for i in range(X.shape[0]):
            if X[i, b]:
                a ^= obs[i]
                for k in range(ptr[i], ptr[i + 1]):
                    tmp[det[k]] ^= 1
        ok = v < 0 or a == v
        for c in range(ev.shape[0]):
            ok = ok and tmp[c] == ev[c, b]
        bad += not ok
    return bad


@njit(cache=False, boundscheck=False)
def _weights(G, base, wbase, ptr, col, val, floor, W, x, seen):
    for b in range(G.shape[1]):
        for e in range(len(base)):
            W[e, b] = wbase[e]
        n = 0
        for g in range(G.shape[0]):
            if G[g, b]:
                for k in range(ptr[g], ptr[g + 1]):
                    e = col[k]
                    if x[e] == 0.0:
                        x[e] = base[e]
                        seen[n] = e
                        n += 1
                    x[e] += val[k]
        for i in range(n):
            e = seen[i]
            y = min(np.exp(min(x[e], 0.0)), 1 - 1e-9)
            W[e, b] = max(np.log((1 + y) / (1 - y)), floor)
            x[e] = 0.0


def flat(sets):
    return np.cumsum([0] + [len(s) for s in sets]).astype(np.int64), np.array([x for s in sets for x in s], dtype=np.int64)


class Colour(object):
    """one experiment: the kind of checks that sees the observable, and the other kind"""

    def __init__(self, text, offsets=None, lanes=32):
        n, kind, coord, mech = read_dem(text)
        k = None
        for q in (0, 1):                                                   # the kind whose events alone fix the observable
            ok, seen = True, {}
            for _p, D, ob in mech:
                E = tuple(sorted(x for x in D if kind[x] == q))
                if seen.setdefault(E, ob) != ob or (not E and ob):
                    ok = False
                    break
            if ok:
                k = q if k is None else k
        if k is None or not any(ob for _p, _D, ob in mech):
            raise SystemExit("no kind of checks fixes the observable: stop")
        self.kind, self.B = k, lanes
        self.mine, self.others = np.flatnonzero(kind == k), np.flatnonzero(kind != k)
        a, b = {int(x): i for i, x in enumerate(self.mine)}, {int(x): i for i, x in enumerate(self.others)}
        own, oth, rows = {}, {}, []
        for p, D, ob in mech:
            E, G = tuple(sorted(a[x] for x in D if x in a)), tuple(sorted(b[x] for x in D if x in b))
            e = own.setdefault(E, (len(own), ob))[0] if E else -1
            g = oth.setdefault(G, len(oth)) if G else -1
            rows.append((max(p, LEAST), e, g))
        self.m, self.mo = len(own), len(oth)
        self.obs = np.array([ob for _e, (_i, ob) in sorted(own.items(), key=lambda q: q[1][0])], dtype=np.int64)
        self.sets, self.osets = list(own), list(oth)
        offsets = offsets or {}
        self.S = Sweep(self.sets, self.obs, len(self.mine), face_order(self.sets, coord[self.mine], offsets.get("own", {})), True)
        self.O = Sweep(self.osets, np.zeros(self.mo, np.int64), len(self.others), face_order(self.osets, coord[self.others], offsets.get("other", {})), False)
        # probabilities
        x, y = np.zeros(self.mo), np.zeros(self.m)
        for p, e, g in rows:
            if g >= 0:
                x[g] += np.log(1 - 2 * min(p, TOP))
            if e >= 0:
                y[e] += np.log(1 - 2 * min(p, TOP))
        self.pg, self.pe = (1 - np.exp(x)) / 2, (1 - np.exp(y)) / 2
        self.wo = np.maximum(np.log((1 - self.pg) / self.pg), FLOOR)
        self.w1 = np.maximum(np.log((1 - self.pe) / self.pe), FLOOR)       # weights of the noise, one kind of checks
        base, by = np.zeros(self.m), [[] for _ in range(self.mo)]
        for p, e, g in rows:
            if e < 0:
                continue
            if g < 0:
                base[e] += np.log(1 - 2 * min(p, TOP))
                continue
            away = np.log(1 - 2 * MISS * p)
            base[e] += away
            by[g].append((e, np.log(1 - 2 * min(TOP, SURE * p / self.pg[g])) - away))
        if (base >= 0).any():
            raise SystemExit("a set of detectors without probability: stop")
        z = np.minimum(np.exp(base), 1 - 1e-9)
        self.base, self.wbase = base, np.maximum(np.log((1 + z) / (1 - z)), FLOOR)
        self.ptr, self.col, self.val = np.cumsum([0] + [len(q) for q in by]), np.array([e for q in by for e, _v in q], dtype=np.int64), np.array([v for q in by for _e, v in q])
        self.fs, self.fo = flat(self.sets), flat(self.osets)
        self.count = {"detectors": int(n), "mechanisms": len(mech), "zero": int(sum(1 for q in mech if q[0] < LEAST)), "sets": self.m, "sets_other_kind": self.mo,
                      "width": self.S.width, "steps": int(self.S.cost), "width_other": self.O.width, "steps_other": int(self.O.cost)}
        self.F = np.empty((1 << (max(self.S.width + 1, self.O.width) + 1)) * lanes, np.float32)
        self.dec = np.empty(max(self.S.room, self.O.room) * lanes, np.uint8)
        self.p, self.r, self.none = np.empty(lanes, np.float32), np.empty(lanes, np.float32), np.empty(0, np.uint8)
        self.x, self.seen, self.tmp = np.zeros(self.m), np.zeros(self.m, np.int64), np.zeros(max(len(self.mine), len(self.others)), np.uint8)

    # -- one batch of shots (lanes); every array has the lane last ------------------------------------------------------------------------------
    def other_kind(self, ev):
        s, B = self.O, self.B
        _run(s.code, s.arg, s.idx, s.off, 1, ev, np.repeat(self.wo[:, None].astype(np.float32), B, axis=1), self.F, self.dec, True, self.p, self.r)
        G = np.zeros((self.mo, B), np.uint8)
        for b in range(B):
            if self.F[b] >= BIG / 2 or _back(s.code, s.arg, s.idx, s.off, self.dec, B, ev, b, 0, G) != 0:
                raise SystemExit("the events of the other kind have no explanation: stop")
        if _check(G, self.fo[0], self.fo[1], np.zeros(self.mo, np.int64), ev, -1, self.tmp):
            raise SystemExit("a traced set does not explain the events of the other kind: stop")
        return G

    def weights(self, G):
        W = np.empty((self.m, self.B))
        _weights(G, self.base, self.wbase, self.ptr, self.col, self.val, FLOOR, W, self.x, self.seen)
        return W

    def explain(self, ev, W):
        """lightest explanation with the answer 0 and with the answer 1; their weights (64 bit, summed over the sets)"""
        s, B = self.S, self.B
        _run(s.code, s.arg, s.idx, s.off, 2, ev, W.astype(np.float32), self.F, self.dec, True, self.p, self.r)
        X = np.zeros((2, self.m, B), np.uint8)
        for v in (0, 1):
            for b in range(B):
                if self.F[v * B + b] >= BIG / 2 or _back(s.code, s.arg, s.idx, s.off, self.dec, B, ev, b, v, X[v]) != 0:
                    raise SystemExit("an answer without explanation: stop")
            if _check(X[v], self.fs[0], self.fs[1], self.obs, ev, v, self.tmp):
                raise SystemExit("a traced set does not explain the events with its answer: stop")
        cost = np.stack([(X[v] * W).sum(axis=0) for v in (0, 1)])
        if np.abs(cost - self.F[:2 * B].reshape(2, B)).max() > 1e-2:
            raise SystemExit("the traced sets do not have the weight of the sweep: stop")
        return X, cost

    def outside(self, free, W):
        """least weight of a logical set outside the sets 'free' (one per lane)"""
        s, B = self.S, self.B
        _run(s.code, s.arg, s.idx, s.off, 2, np.zeros((s.n, B), np.uint8), np.where(free > 0, 0.0, W).astype(np.float32), self.F, self.none, False, self.p, self.r)
        return self.F[B:2 * B].astype(np.float64)

    def shots(self, dets, rule="shot", full=None, reach=3.0):
        """for every shot: answer of the lightest explanation (a0), difference of the two weights (gap); for the first 'full' shots (all, if
        None) and for every shot with gap <= reach also: has the other answer a proof (both), D, least weights outside the two explanations"""
        n, B = len(dets), self.B
        full = n if full is None else min(full, n)
        o = {"a0": np.zeros(n, np.uint8), "gap": np.zeros(n, np.float32), "cost": np.zeros(n, np.float32), "both": np.full(n, 255, np.uint8),
             "D": np.full(n, np.nan, np.float32), "out_light": np.full(n, np.nan, np.float32), "out_other": np.full(n, np.nan, np.float32)}
        wait = []

        def prove(q):
            idx, W, L, H = [x[0] for x in q], np.stack([x[1] for x in q], axis=1), np.stack([x[2] for x in q], axis=1), np.stack([x[3] for x in q], axis=1)
            if len(q) < B:
                pad = [0] * (B - len(q))
                W, L, H = (np.concatenate([y, y[:, pad]], axis=1) for y in (W, L, H))
            D, l, h = self.outside(np.zeros_like(L), W), self.outside(L, W), self.outside(H, W)
            if not (2 * l >= D - 2 * TOL).all():
                raise SystemExit("a lightest explanation without a proof: stop")
            k = len(q)
            o["both"][idx], o["D"][idx], o["out_light"][idx], o["out_other"][idx] = (2 * h >= D - 2 * TOL)[:k], D[:k], l[:k], h[:k]
        for i in range(0, n, B):
            d, k = dets[i:i + B], min(B, n - i)
            if k < B:                                                      # the last batch is filled up with copies of its first shot
                d = np.concatenate([d, np.repeat(d[:1], B - k, axis=0)])
            W = self.weights(self.other_kind(np.ascontiguousarray(d[:, self.others].T))) if rule == "shot" else np.repeat(self.w1[:, None], B, axis=1)
            X, cost = self.explain(np.ascontiguousarray(d[:, self.mine].T), W)
            a, gap = (cost[1] < cost[0]).astype(np.int64), np.abs(cost[1] - cost[0])
            o["a0"][i:i + k], o["gap"][i:i + k], o["cost"][i:i + k] = a[:k], gap[:k], cost[a, np.arange(B)][:k]
            for b in range(k):
                if i + b < full or gap[b] <= reach:
                    wait.append((i + b, W[:, b].copy(), X[a[b], :, b].copy(), X[1 - a[b], :, b].copy()))
            while len(wait) >= B:
                prove(wait[:B])
                wait = wait[B:]
        if wait:
            prove(wait)
        return o


def selftest(text, shots=24, seed=5, offsets=None, lanes=8, log=print):
    """the same numbers from an integer programme (scipy, HiGHS) on shots drawn from the model"""
    import scipy.sparse as sp
    import stim
    from scipy.optimize import Bounds, LinearConstraint, milp
    C = Colour(text, offsets, lanes)
    dets, _obs, _ = stim.DetectorErrorModel(text).compile_sampler(seed=seed).sample(shots)
    dets = dets.astype(np.uint8)

    def matrix(sets, r, extra=None):
        H = np.zeros((r, len(sets)), np.uint8)
        for i, E in enumerate(sets):
            H[list(E), i] = 1
        return H if extra is None else np.vstack([H, extra.astype(np.uint8)[None, :]])
    H1, HO = matrix(C.sets, len(C.mine), C.obs), matrix(C.osets, len(C.others))

    def least(H, b, w):
        r, m = H.shape
        M = sp.hstack([sp.csr_matrix(H.astype(float)), -2 * sp.identity(r)]).tocsr()
        z = milp(np.concatenate([w, np.zeros(r)]), constraints=LinearConstraint(M, b.astype(float), b.astype(float)), integrality=np.ones(m + r),
                 bounds=Bounds(0, np.concatenate([np.ones(m), H.sum(axis=1) // 2])), options={"mip_rel_gap": 1e-9})
        if z.status != 0:
            raise SystemExit("the integer programme did not finish: stop")
        return z.fun
    worst = 0.0
    for i in range(0, shots, lanes):
        d = dets[i:i + lanes]
        ev = np.ascontiguousarray(d[:, C.mine].T)
        G = C.other_kind(np.ascontiguousarray(d[:, C.others].T))
        W = C.weights(G)
        X, cost = C.explain(ev, W)
        D, o = C.outside(np.zeros_like(X[0]), W), [C.outside(X[v], W) for v in (0, 1)]
        for j in range(lanes):
            w, zero = W[:, j], np.append(np.zeros(len(C.mine)), 1)
            q = [abs(least(HO, d[j, C.others], C.wo) - (G[:, j] * C.wo).sum()), abs(least(H1, zero, w) - D[j])]
            q += [abs(least(H1, np.append(d[j, C.mine], v), w) - cost[v, j]) for v in (0, 1)]
            q += [abs(least(H1, zero, np.where(X[v][:, j] > 0, 0.0, w)) - o[v][j]) for v in (0, 1)]
            worst = max(worst, max(q))
    log("integer programme against the sweep, %d shots, six numbers each: largest difference %.2g; %s" % (shots, worst, C.count))
    return worst
