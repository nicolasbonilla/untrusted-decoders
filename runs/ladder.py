#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ladder.py -- the law of the doubt D near a tie for whole surface codes under circuit noise, at error rates far below what can be counted.

D is the weight of the lightest explanation with the wrong answer less that of the lightest one with the right answer: two matchings.  The reference errs if D < 0, the worst
decoder behind the check with margin g if D <= g, the best one if D < -g.  Sets of faults F are drawn with a probability proportional to

    pi(F) exp(-t D(F)),     pi: the noise,

for a ladder of tilts t = 0 ... t_max.  At t = 0 this is the noise itself, and near t_max ties are typical.  Three kinds of steps, all accepted by the rule of Metropolis and
Hastings.  "One": a fault is added, chosen in proportion to its odds, or a fault is taken away.  "Path": the two lightest explanations differ by a set of edges X(F), the critical path; one of its edges is chosen and changed (fault or no fault).  X(F) depends on how the
matching breaks ties; it is asked with one of several copies of the graph whose weights differ by less than 1e-4, the same copy before and after the step, and D itself is computed
with the true weights.  "Refresh": a random part of the edges is drawn anew from the noise.  Neighbors on the ladder change places by the usual rule of replica exchange; at t = 0
every set is drawn afresh every few steps, so that nothing remembers where it began.  The histograms of all tilts together give the law of D with its absolute scale
(multiple-histogram method); they are kept apart for the first and the second half of the run, to see whether anything still drifts.

The noise: one edge of the decoding graph of one kind of detectors for all mechanisms with the same effect.  Depolarizing channels are products of independent Pauli errors with a
suitable probability, so these edges are independent and nothing is approximated; for circuit A (whose text lists the 3 or 15 Pauli errors of a place) the text is rewritten so.

Points: {"code": "ours", "d", "T", "basis", "p", "unit"}            circuit A, the weights of the check in whole multiples of `unit`, as in the sums of the proof (margin_sample.py)
        {"code": "stim", "d", "T", "basis", "p"}                    circuit B on a square patch, weights ln((1 - q) / q)
        {"code": "si1000", "d", "T", "basis": "Z", "p"}             XZZX code with CZ gates and the noise SI1000, weights ln((1 - q) / q)
        {"code": "strip", "d", "m", "T", "p"}                       circuit B on d columns and m rows, the same weights (strip_circuit.py)
Any of them with "spoil": [F, draw]     a check that is wrong about the noise: the odds of every edge are multiplied by F^u, u uniform between -1 and 1, one draw for each edge
and for every point: tilts (list), ladders (per process), steps, burn.   Job task, kind "ladder": tag, points, workers, seed, limit_s.

    python ladder.py test
    python ladder.py one '{"code": ...}' SEED OUT.json
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
BIN, LOW, HIGH = 1.0 / 32, -40.0, 400.0                                             # bins centered on multiples of 1/32
PATH = 400                                                                           # most edges of a critical path
MARGINS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]


# ------------------------------------------------------------------------------------------------------------------------------------ model

def as_depolarizing(text):
    """a channel that lists 3 or 15 equal probabilities is a depolarizing channel; stim takes that one apart into independent errors exactly"""
    out = []
    for line in text.splitlines():
        s = line.strip()
        for name, k, new in (("PAULI_CHANNEL_1(", 3, "DEPOLARIZE1"), ("PAULI_CHANNEL_2(", 15, "DEPOLARIZE2")):
            if s.startswith(name):
                a, rest = s[len(name):].split(")", 1)
                x = [float(q) for q in a.split(",")]
                if len(x) != k or max(x) - min(x) > 1e-15:
                    raise SystemExit("the errors of a place are not equally likely: stop")
                line = "%s(%r)%s" % (new, k * x[0], rest)
        out.append(line)
    return "\n".join(out)


class Model(object):
    """edges u[e]--v[e] with probability p[e] and weight w[e] of the check; nodes 0..n-1 are detectors, n is side 1 (its parity is the answer), n + 1 is side 0"""

    def __init__(self, pt):
        import stim
        from one_kind_graph import Graph
        if pt["code"] == "ours":
            import common as K
            import proofgraph as PG
            c = K.World(pt["d"], pt["basis"], pt["p"], pt["T"], with_matcher=False).circuit
            self.circuit = exact = stim.Circuit(as_depolarizing(str(c)))
            g = Graph(exact.detector_error_model(decompose_errors=True))
            old = PG.Graph.from_dem(str(c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened()))
            unit = pt["unit"]
            W = {}
            for a, b, q in zip(old.a.tolist(), old.b.tolist(), old.p.tolist()):
                ends = tuple(sorted([int(old.dets[x]) for x in (a, b) if x < old.n] + ([("side", int(b == old.S1 or a == old.S1))] if max(a, b) >= old.n else []), key=str))
                W[ends] = unit * max(round(math.log((1 - q) / q) / unit), 1)
            node = [int(x) for x in g.detectors]
            w = np.zeros(g.m)
            sides = {}
            for e, (a, b) in enumerate(zip(g.u.tolist(), g.v.tolist())):
                if b < g.n:
                    w[e] = W[tuple(sorted([node[a], node[b]], key=str))]
                else:
                    z = [s for s in (0, 1) if tuple(sorted([node[a], ("side", s)], key=str)) in W]
                    if len(z) != 1:
                        raise SystemExit("a detector next to both sides: stop")
                    w[e] = W[tuple(sorted([node[a], ("side", z[0])], key=str))]
                    if sides.setdefault(b, z[0]) != z[0]:
                        raise SystemExit("the sides of the two graphs do not agree: stop")
            if len(W) != g.m:
                raise SystemExit("the two graphs do not have the same edges: stop")
        elif pt["code"] == "stim":
            q = pt["p"]
            c = stim.Circuit.generated("surface_code:rotated_memory_" + pt["basis"].lower(), distance=pt["d"], rounds=pt["T"] - 1, after_clifford_depolarization=q,
                                       before_measure_flip_probability=q, after_reset_flip_probability=q, before_round_data_depolarization=q)
            self.circuit = c
            g = Graph(c.detector_error_model(decompose_errors=True))
            w = g.w
        elif pt["code"] == "si1000":                                                      # XZZX code, CZ gates, SI1000 noise (si1000_circuit.py); rounds = T - 1 as for "stim"
            import si1000_circuit
            self.circuit = c = si1000_circuit.circuit(pt["d"], pt["T"] - 1, pt["p"], pt.get("ends", True))
            g = Graph(c.detector_error_model(decompose_errors=True))
            w = g.w
        else:
            import strip_circuit as SC
            c, _x = SC.circuit(pt["d"], pt["m"], pt["T"], pt["p"])
            self.circuit = c
            g = Graph(c.detector_error_model(decompose_errors=True))
            w = g.w
        if pt.get("spoil"):
            F, draw = pt["spoil"]
            w = np.maximum(np.asarray(w, dtype=float) - math.log(F) * np.random.default_rng(990000000 + int(draw)).uniform(-1, 1, g.m), 0.2)
        self.graph, self.n, self.m, self.p, self.w = g, g.n, g.m, g.p.astype(float), np.asarray(w, dtype=float)
        swap = lambda x: np.where(x == g.n + 1, g.n, np.where(x == g.n, g.n + 1, x))                                    # noqa: E731    here side 1 comes first
        self.u, self.v = swap(np.asarray(g.u)), swap(np.asarray(g.v))
        self.build()

    def build(self, copies=6):
        import pymatching
        rng = np.random.default_rng(20261224)
        self.match = []
        for _ in range(copies):
            M = pymatching.Matching()
            for i, (a, b, x) in enumerate(zip(self.u.tolist(), self.v.tolist(), (self.w + 1e-4 * rng.random(self.m)).tolist())):
                a, b = min(a, b), max(a, b)
                if b == self.n + 1:
                    M.add_boundary_edge(a, weight=x, fault_ids=i, merge_strategy="disallow")
                else:
                    M.add_edge(a, b, weight=x, fault_ids=i, merge_strategy="disallow")
            self.match.append(M)

    def doubt(self, S, j=0):
        """S: events of the faults in rows, last column the parity of the faults at side 1.  Returns D and the critical paths (edges in rows, their number)"""
        M = self.match[j]
        right = M.decode_batch(S)
        S[:, -1] ^= 1
        wrong = M.decode_batch(S)
        S[:, -1] ^= 1
        r, e = np.nonzero(right != wrong)
        k = np.bincount(r, minlength=len(S))
        D = np.bincount(r, weights=np.where(wrong[r, e] != 0, self.w[e], -self.w[e]), minlength=len(S))
        D = np.where(np.abs(D) < 1e-9, 0.0, D)
        if k.max(initial=0) > PATH:
            raise SystemExit("a critical path with too many edges: stop")
        X = np.full((len(S), PATH), -1, dtype=np.int32)
        X[r, np.arange(len(r)) - (np.cumsum(k) - k)[r]] = e
        return D, X, k


# ----------------------------------------------------------------------------------------------------------------------------------- ladder

class Ladder(object):
    def __init__(self, model, tilts, ladders, groups, rng, fresh=8, swap=2, look=2, hold=8, kinds=(0.35, 0.40, 0.25)):
        self.M, self.t, self.R, self.K, self.rng = model, np.asarray(tilts, dtype=float), ladders, len(tilts), rng
        self.groups, self.fresh, self.swap, self.look, self.hold = groups, fresh, swap, look, hold
        self.kinds = np.cumsum(kinds)                                                # shares of the steps "one", "path", "refresh"
        n = self.R * self.K
        self.rows = np.arange(n)
        self.lab = self.rows.reshape(self.R, self.K).copy()                          # row that holds ladder r, rung k
        self.level = np.tile(np.arange(self.K), self.R)
        self.lodds = np.log(model.p / (1 - model.p))
        odds = model.p / (1 - model.p)
        self.cum, self.omega = np.cumsum(odds), float(odds.sum())
        self.share = np.minimum(0.5, np.array([0.5, 1.0, 2.0, 4.0]) / model.p.sum())
        self.j = 0                                                                   # copy of the graph in use
        self.F = np.zeros((n, model.m), dtype=bool)
        self.S = np.zeros((n, model.n + 1), dtype=np.uint8)
        self.D = np.zeros(n)
        self.X = np.full((n, PATH), -1, dtype=np.int32)
        self.k = np.zeros(n, dtype=np.int64)
        self.renew(self.rows)
        self.H = np.zeros((2, groups, self.K, int(round((HIGH - LOW) / BIN)) + 1), dtype=np.int64)
        self.sum = np.zeros(self.H.shape[3])                                         # sum of D in every bin: the tilts are taken at the mean of a bin, not at its center
        self.half = 0
        self.tried, self.taken = np.zeros(3), np.zeros(3)
        self.swaps = np.zeros((2, self.K - 1))
        self.near = np.zeros(4)                                                      # sets near a tie: number, edges and faults of the critical path, all faults
        self.heat = 0.0

    def events(self, F):
        """events (and the parity at side 1) of sets of edges in rows"""
        M = self.M
        r, e = np.nonzero(F)
        S = np.bincount(np.concatenate([r * (M.n + 2) + M.u[e], r * (M.n + 2) + M.v[e]]), minlength=len(F) * (M.n + 2)).reshape(len(F), M.n + 2)
        return (S[:, :-1] & 1).astype(np.uint8)

    def renew(self, rows):
        """fresh sets of faults from the noise"""
        F = self.rng.random((len(rows), self.M.m)) < self.M.p[None, :]
        S = self.events(F)
        self.F[rows], self.S[rows] = F, S
        self.D[rows], self.X[rows], self.k[rows] = self.M.doubt(S, self.j)

    def turn(self):
        """another copy of the graph: other choices among equally light paths"""
        self.j = int(self.rng.integers(len(self.M.match)))
        D, self.X, self.k = self.M.doubt(self.S.copy(order="C"), self.j)
        if np.abs(D - self.D).max() > 0.02:
            raise SystemExit("the copies of the graph do not agree: stop")
        self.D = D

    def step(self):
        M, rng = self.M, self.rng
        i = np.flatnonzero(self.level > 0)
        n = len(i)
        kind = np.searchsorted(self.kinds, rng.random(n) * self.kinds[-1], side="right")
        o, a, b = (np.flatnonzero(kind == z) for z in range(3))
        change = np.zeros((n, M.m), dtype=bool)
        extra = np.zeros(n)
        if len(o):                                                                   # one fault more or less
            F = self.F[i[o]]
            r, f = np.nonzero(F)
            c = np.bincount(r, minlength=len(o))
            add, x = rng.random(len(o)) < 0.5, rng.random(len(o))
            new = np.minimum(np.searchsorted(self.cum, x * self.omega), M.m - 1)
            old = f[np.minimum(np.cumsum(c) - c + (x * c).astype(np.int64), max(len(f) - 1, 0))] if len(f) else np.zeros(len(o), dtype=np.int64)
            one = np.where(add, new, old)
            can = np.where(add, ~F[np.arange(len(o)), one], c > 0)
            change[o, one] = can
            extra[o] = np.where(can, np.where(add, np.log(self.omega / (c + 1.0)), np.log(np.maximum(c, 1) / self.omega)), -np.inf)
        e = self.X[i[a], (rng.random(len(a)) * self.k[i[a]]).astype(np.int64)]
        change[a, e] = True
        part = rng.random((len(b), M.m)) < self.share[rng.integers(len(self.share), size=len(b))][:, None]
        change[b] = part & (self.F[i[b]] != (rng.random((len(b), M.m)) < M.p[None, :]))
        S = self.S[i] ^ self.events(change)
        D, X, k = M.doubt(S, self.j)
        la = extra - self.heat * self.t[self.level[i]] * (D - self.D[i])
        la[a] += np.where(self.F[i[a], e], -self.lodds[e], self.lodds[e]) + np.log(self.k[i[a]] / k[a])
        la[a[~(X[a] == e[:, None]).any(axis=1)]] = -np.inf                           # no way back: not allowed
        yes = np.log(rng.random(n)) < la
        self.tried += [len(o), len(a), len(b)]
        self.taken += [yes[o].sum(), yes[a].sum(), yes[b].sum()]
        q = i[yes]
        self.F[q] ^= change[yes]
        self.S[q], self.D[q], self.X[q], self.k[q] = S[yes], D[yes], X[yes], k[yes]

    def exchange(self, odd):
        for k in range(odd, self.K - 1, 2):
            a, b = self.lab[:, k].copy(), self.lab[:, k + 1].copy()
            la = self.heat * (self.t[k] - self.t[k + 1]) * (self.D[a] - self.D[b])
            yes = np.log(self.rng.random(self.R)) < la
            self.lab[yes, k], self.lab[yes, k + 1] = b[yes], a[yes]
            self.level[b[yes]], self.level[a[yes]] = k, k + 1
            self.swaps[0, k] += self.R
            self.swaps[1, k] += yes.sum()

    def count(self, k0, k1):
        g = np.arange(self.R) * self.groups // self.R
        for k in range(k0, k1):
            i = np.clip(np.rint((self.D[self.lab[:, k]] - LOW) / BIN).astype(np.int64), 0, self.H.shape[3] - 1)
            np.add.at(self.H[self.half], (g, np.full(self.R, k), i), 1)
            np.add.at(self.sum, i, self.D[self.lab[:, k]])

    def go(self, steps, burn, warm=0.4, until=None):
        """`warm`: share of the burn-in in which the tilts grow from zero.  The rung t = 0 is counted only when its sets are new"""
        middle = None
        for s in range(-burn, steps):
            if s == 0 and until is not None:
                middle = (time.time() + until) / 2
            self.heat = min(1.0, (s + burn + 1) / max(1.0, warm * burn)) if s < 0 else 1.0
            if s >= steps // 2 or (middle is not None and s % 20 == 0 and time.time() > middle):
                self.half = 1
            if s % self.hold == 0:
                self.turn()
            self.step()
            if s % self.fresh == 0:
                self.renew(self.lab[:, 0].copy())
                if s >= 0:
                    self.count(0, 1)
            if s % self.swap == 0:
                self.exchange((s // self.swap) % 2)
            if s >= 0 and s % self.look == 0:
                self.count(1, self.K)
                if s % (8 * self.look) == 0:
                    q = np.flatnonzero((np.abs(self.D) <= 2) & (self.level > 0))
                    on = (self.F[q[:, None], np.maximum(self.X[q], 0)] & (self.X[q] >= 0)).sum() if len(q) else 0
                    self.near += [len(q), self.k[q].sum(), on, self.F[q].sum()]
            if until is not None and s % 20 == 0 and time.time() > until:
                return s + 1
        return steps


# --------------------------------------------------------------------------------------------------------------------------------- reading

def law(H, tilts, at=None, rounds=400):
    """the law of D from the histograms of all tilts: centers of the bins, probabilities (they add up to one); `at`: mean of D in every bin"""
    H = np.asarray(H, dtype=float)
    t = np.asarray(tilts, dtype=float)
    use = np.flatnonzero(H.sum(axis=0) > 0)
    x = LOW + BIN * use
    y = x if at is None else np.asarray(at)[use]
    h, N = H[:, use].sum(axis=0), H.sum(axis=1)
    keep = N > 0
    t, N = t[keep], N[keep]
    E = -t[:, None] * y[None, :]                                                    # ln of the tilt
    F = np.zeros(len(t))
    lh = np.log(h)
    for _ in range(rounds):
        A = np.log(N)[:, None] + F[:, None] + E
        top = A.max(axis=0)
        lf = lh - (top + np.log(np.exp(A - top).sum(axis=0)))
        B = lf[None, :] + E
        m = B.max(axis=1)
        G = -(m + np.log(np.exp(B - m[:, None]).sum(axis=1)))
        G -= G[0]
        if np.abs(G - F).max() < 1e-10:
            F = G
            break
        F = G
    lf = lf - (lf.max() + math.log(np.exp(lf - lf.max()).sum()))
    return x, np.exp(lf)


def numbers(H, tilts, whole, at=None):
    """ln P, and W/P, B/P and the odds at the edge for every margin.  `whole`: the weights are multiples of a unit, and a doubt equal to the margin is open; otherwise the bin at the
    margin counts one half on both sides"""
    x, f = law(H, tilts, at)
    P = f[x < -1e-9].sum() + 0.5 * f[np.abs(x) < 1e-9].sum()
    tie = f[np.abs(x) < 1e-9].sum()
    at = np.array([[f[np.abs(x - g) < 1e-9].sum(), f[np.abs(x + g) < 1e-9].sum()] for g in MARGINS])
    W = np.array([f[x < g - 1e-9].sum() for g in MARGINS]) + (1.0 if whole else 0.5) * at[:, 0]
    B = np.array([f[x < -g - 1e-9].sum() for g in MARGINS]) + (0.0 if whole else 0.5) * at[:, 1]
    up = np.array([f[(x > g - 0.5 - 1e-9) & (x <= g + 0.5 + 1e-9)].sum() for g in MARGINS])
    down = np.array([f[(x < -g + 0.5 + 1e-9) & (x >= -g - 0.5 - 1e-9)].sum() for g in MARGINS])
    return np.concatenate([[math.log(P), tie / P], W / P, B / P, up / np.maximum(down, 1e-300)])


def summary(H, tilts, whole, at=None):
    """H: groups x tilts x bins.  Values and standard errors from leaving out one group at a time"""
    H = np.asarray(H, dtype=float)
    full = numbers(H.sum(axis=0), tilts, whole, at)
    J = np.array([numbers(H.sum(axis=0) - h, tilts, whole, at) for h in H])
    se = np.sqrt((len(J) - 1) / len(J) * ((J - J.mean(axis=0)) ** 2).sum(axis=0))
    k = len(MARGINS)
    cut = lambda v: {"lnP": v[0], "tie/P": v[1], "W/P": v[2:2 + k].tolist(), "B/P": v[2 + k:2 + 2 * k].tolist(), "edge": v[2 + 2 * k:].tolist()}    # noqa: E731
    return {"margins": MARGINS, **cut(full), "se": cut(se)}


def coarse(H):
    """bins of 1/4 instead of 1/32 where |D| > 8, centered on multiples of 1/4: enough for the tilts, and small files"""
    zero = int(round(-LOW / BIN))
    i = np.arange(H.shape[-1])
    to = np.where(np.abs(i - zero) > 8 / BIN, zero + 8 * np.rint((i - zero) / 8).astype(np.int64), i)
    out = np.zeros_like(H)
    np.add.at(np.moveaxis(out, -1, 0), np.clip(to, 0, H.shape[-1] - 1), np.moveaxis(H, -1, 0))
    return out


_M = {}


def _work(a):
    i, pt, seed, limit = a
    key = json.dumps({k: pt[k] for k in pt if k in ("code", "d", "m", "T", "basis", "p", "unit", "spoil")}, sort_keys=True)
    if key not in _M:
        _M.clear()
        _M[key] = Model(pt)
    t = time.time()
    L = Ladder(_M[key], pt["tilts"], pt["ladders"], pt.get("groups", 4), np.random.default_rng(seed))
    done = L.go(pt["steps"], pt["burn"], until=t + limit)
    H, total = coarse(L.H), coarse(L.sum)
    use = np.flatnonzero(H.sum(axis=(0, 1, 2)) > 0)
    return i, {"seed": seed, "steps": int(done), "seconds": time.time() - t, "bins": use.tolist(), "sum": total[use].tolist(), "H": [h[:, :, use].tolist() for h in H], "accepted": (L.taken / np.maximum(1, L.tried)).tolist(),
               "exchanged": (L.swaps[1] / np.maximum(1, L.swaps[0])).round(3).tolist(), "near": L.near.tolist(), "detectors": _M[key].n, "edges": _M[key].m}


def together(parts, half=None):
    """histograms of several parts, groups side by side; `half`: only the first (0) or the second (1) half of the runs"""
    size = int(round((HIGH - LOW) / BIN)) + 1
    out = []
    for q in parts:
        h = np.asarray(q["H"][0]) + np.asarray(q["H"][1]) if half is None else np.asarray(q["H"][half])
        H = np.zeros((h.shape[0], h.shape[1], size))
        H[:, :, q["bins"]] = h
        out.append(H)
    return np.concatenate(out)


def means(parts):
    """mean of D in every bin, all parts together"""
    size = int(round((HIGH - LOW) / BIN)) + 1
    s, n = np.zeros(size), np.zeros(size)
    for q in parts:
        s[q["bins"]] += q["sum"]
        n[q["bins"]] += np.asarray(q["H"]).sum(axis=(0, 1, 2))
    return np.where(n > 0, s / np.maximum(n, 1), LOW + BIN * np.arange(size))


def run(job, task, out_dir, log=print):
    t0, limit = time.time(), task.get("limit_s", 36000)
    jobs = []
    for i, pt in enumerate(task["points"]):
        n = pt.get("parts", task.get("workers", 4))
        for k in range(n):
            jobs.append(((k + 0.5) / n, i, pt, task["seed"] + 1000 * i + k, pt.get("limit_s", 3 * 3600)))
    jobs.sort(key=lambda z: (z[0] if task.get("mixed") else z[1], z[1]))
    res = [dict({k: pt[k] for k in pt if k != "parts"}, parts=[]) for pt in task["points"]]
    path = os.path.join(out_dir, "%s_ladder.json" % task["tag"])

    def save(end):
        json.dump({"bin": BIN, "low": LOW, "points": res, "complete": end, "seconds": time.time() - t0}, open(path, "w", encoding="utf-8"))
    done = 0
    with mp.get_context("spawn").Pool(task.get("workers", 4)) as pool:
        it = pool.imap_unordered(_work, [z[1:] for z in jobs])
        while done < len(jobs):
            left = limit - (time.time() - t0)
            try:
                i, q = it.next(timeout=max(1.0, left))
            except (mp.TimeoutError, StopIteration):
                break
            res[i]["parts"].append(q)
            done += 1
            save(False)
            s = summary(together(res[i]["parts"]), res[i]["tilts"], res[i]["code"] == "ours", means(res[i]["parts"]))
            j = [MARGINS.index(g) for g in (1.0, 2.0, 3.0, 4.0)]
            mean = [math.sqrt(s["W/P"][k] * s["B/P"][k]) for k in j]
            log("ladder %s d=%d T=%d p=%g: %d parts, P %.3g(%.1f%%), sqrt(WB)/P %s, W/P at 3 %.3f(%.3f); steps %d, %.0f s, exchanged %s" % (
                res[i]["code"], res[i]["d"], res[i]["T"], res[i]["p"], len(res[i]["parts"]), math.exp(s["lnP"]), 100 * s["se"]["lnP"], " ".join("%.3f" % y for y in mean),
                s["W/P"][j[2]], s["se"]["W/P"][j[2]], q["steps"], q["seconds"], q["exchanged"]))
    save(done == len(jobs))
    return {"tag": task["tag"], "kind": "ladder", "complete": done == len(jobs), "seconds": time.time() - t0}


# ------------------------------------------------------------------------------------------------------------------------------------ tests

def exact_law(M, whole):
    """the same numbers from all patterns of events of a small code"""
    n = M.n + 1
    prob, least = np.zeros(1 << n), np.full(1 << n, np.inf)
    prob[0], least[0] = 1.0, 0.0
    at = np.arange(1 << n)
    for a, b, p, w in zip(M.u, M.v, M.p, M.w):
        flip = sum(1 << int(x) for x in (a, b) if x <= M.n)
        prob, least = (1 - p) * prob + p * prob[at ^ flip], np.minimum(least, least[at ^ flip] + w)
    half = 1 << M.n
    prob, least = prob.reshape(2, half), least.reshape(2, half)
    D, f = np.concatenate([least[1] - least[0], least[0] - least[1]]), prob.reshape(-1)
    H = np.zeros((1, int(round((HIGH - LOW) / BIN)) + 1))
    np.add.at(H[0], np.clip(np.rint((D - LOW) / BIN).astype(np.int64), 0, H.shape[1] - 1), f)
    return numbers(H, [0.0], whole)


def test():
    ok = True
    for pt in ({"code": "stim", "d": 3, "T": 3, "basis": "X", "p": 0.004, "spoil": [16, 1]}, {"code": "stim", "d": 3, "T": 3, "basis": "X", "p": 0.004}, {"code": "strip", "d": 5, "m": 3, "T": 2, "p": 0.003}, {"code": "ours", "d": 3, "T": 3, "basis": "Z", "p": 0.002, "unit": 0.5}):
        M = Model(pt)
        t = time.time()
        whole = pt["code"] == "ours"
        want = exact_law(M, whole)
        L = Ladder(M, [0.0, 0.12, 0.24, 0.36, 0.48], 200, 20, np.random.default_rng(5))
        L.go(6000, 500)
        h = coarse(L.H)
        n = h.sum(axis=(0, 1, 2))
        s = summary(h.sum(axis=0), L.t, whole, np.where(n > 0, coarse(L.sum) / np.maximum(n, 1), LOW + BIN * np.arange(len(n))))
        k = len(MARGINS)
        got = np.concatenate([[s["lnP"], s["tie/P"]], s["W/P"], s["B/P"], s["edge"]])
        se = np.concatenate([[s["se"]["lnP"], s["se"]["tie/P"]], s["se"]["W/P"], s["se"]["B/P"], s["se"]["edge"]])
        z = [(g - w) / e for g, w, e in list(zip(got, want, se))[:2 + 2 * k] if e > 1e-9 and w > 1e-6]
        print("%s d=%d T=%d p=%g: P %.4g(%.1f %%) exact %.4g; W/P at 3: %.3f(%.3f) exact %.3f; B/P at 3: %.4f(%.4f) exact %.4f; largest deviation %.1f standard errors, mean square %.2f; accepted %s; "
              "exchanged %s; %.0f s" % (pt["code"], pt["d"], pt["T"], pt["p"], math.exp(s["lnP"]), 100 * s["se"]["lnP"], math.exp(want[0]), s["W/P"][6], s["se"]["W/P"][6], want[2 + 6],
                                        s["B/P"][6], s["se"]["B/P"][6], want[2 + k + 6], max(map(abs, z)), np.mean(np.square(z)), (L.taken / L.tried).round(2).tolist(), (L.swaps[1] / L.swaps[0]).round(2).tolist(), time.time() - t))
        ok &= max(map(abs, z)) < 4.5
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "test":
        sys.exit(test())
    pt = json.loads(sys.argv[2])
    _i, q = _work((0, pt, int(sys.argv[3]), 1e9))
    s = summary(together([q]), pt["tilts"], pt["code"] == "ours", means([q]))
    h = [math.exp(summary(together([q], k), pt["tilts"], pt["code"] == "ours", means([q]))["lnP"]) for k in (0, 1)]
    json.dump(dict(pt, parts=[q], summary=s), open(sys.argv[4], "w", encoding="utf-8"))
    j = [MARGINS.index(g) for g in (1.0, 2.0, 3.0, 4.0, 6.0)]
    print("%s: P %.3g(%.1f %%); W/P %s; B/P %s; sqrt(WB)/P %s; edge odds %s; P of the two halves %.3g %.3g; accepted %s, exchanged %s; near a tie: path of %.1f edges, "
          "%.1f faults on it, %.1f in all; %d detectors, %d edges, %.0f s" % (
        json.dumps({k: pt[k] for k in pt if k not in ("tilts",)}), math.exp(s["lnP"]), 100 * s["se"]["lnP"], " ".join("%.3f(%.3f)" % (s["W/P"][k], s["se"]["W/P"][k]) for k in j),
        " ".join("%.4f(%.4f)" % (s["B/P"][k], s["se"]["B/P"][k]) for k in j), " ".join("%.3f" % math.sqrt(s["W/P"][k] * s["B/P"][k]) for k in j), " ".join("%.1f" % s["edge"][k] for k in j),
        h[0], h[1], [round(z, 2) for z in q["accepted"]], q["exchanged"], q["near"][1] / max(1, q["near"][0]), q["near"][2] / max(1, q["near"][0]), q["near"][3] / max(1, q["near"][0]),
        q["detectors"], q["edges"], q["seconds"]))
