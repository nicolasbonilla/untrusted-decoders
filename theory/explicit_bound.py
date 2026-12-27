#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
explicit_bound.py -- numbers for the theorem on the margin (Theorem 4): behind the check with margin g the answer
of EVERY decoder, even of one that knows the faults and lies, is wrong with probability at most

        exp(g/2) * Z,      Z = sum over the simple paths P between the two sides of  prod_{e in P} b_e,

    b_e = 2 sqrt(p_e (1 - p_e))                                 independent faults of probability at most p_e (w_e = ln((1 - p_e)/p_e)),
    b_e = sqrt(p_e / (1 - p_e)) + sqrt(p_e (1 - p_e))           any noise in which every set S of edges is faulty with probability at most
                                                                prod_{e in S} p_e (correlations of any kind inside this bound).

Z is bounded from above by the sum over the walks from side to side that do not turn back at once (memory 2) and, sharper, that do not
run around a triangle either (memory 3).  Both are the least solution of a linear system with non-negative coefficients on the actual
decoding graph of the circuit; a super-solution is checked at the end, so that the printed number is an upper bound up to the rounding of
double precision.

    python explicit_bound.py check                     small graphs: all simple paths listed, both sums compared; every decoder's worst
                                                       case enumerated over all fault sets
    python explicit_bound.py graph D T BASIS P OUT     one circuit -> OUT (json line)
    python explicit_bound.py bulk OUT                  decay per unit of distance and the noise at which the sum stops converging, from
                                                       the translation-invariant interior
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def factors(p):
    return {"independent": 2.0 * np.sqrt(p * (1 - p)), "correlated": np.sqrt(p / (1 - p)) + np.sqrt(p * (1 - p))}


class Walks(object):
    """directed edges of a graph with detectors 0..n-1 and the sides S0 = n, S1 = n + 1; no walk passes through a side"""

    def __init__(self, n, a, b):
        self.n, self.S0, self.S1 = n, n, n + 1
        a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
        m, e = len(a), np.arange(len(a))
        tail, head, edge = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([e, e])
        rev = np.concatenate([e + m, e])
        ok = (head != self.S0) & (tail != self.S1)                                    # never back to the first side, never out of the last one
        new = np.full(2 * m, -1, dtype=np.int64)
        new[ok] = np.arange(ok.sum())
        self.tail, self.head, self.edge = tail[ok], head[ok], edge[ok]
        self.rev = new[rev[ok]]                                                       # -1 where the reverse is not a step of any walk
        self.first = self.tail == self.S0
        self.last = self.head == self.S1
        self.k = len(self.tail)

    def memory2(self, b, tol=1e-13, most=20000):
        """walks that do not turn back at once -> (upper bound, rounds) or (inf, rounds)"""
        c, y = b[self.edge], np.zeros(self.k)
        inner, has = ~self.first, self.rev >= 0
        c0 = np.where(self.first, c, 0.0)

        def step(y):
            s = np.bincount(self.head, weights=y, minlength=self.n + 2)
            back = np.where(has, y[self.rev], 0.0)
            return c0 + np.where(inner, c * (s[self.tail] - back), 0.0)

        def homogeneous(y):
            s = np.bincount(self.head, weights=y, minlength=self.n + 2)
            return np.where(inner, c * (s[self.tail] - np.where(has, y[self.rev], 0.0)), 0.0)
        return self._solve(step, homogeneous, y, lambda y: float(y[self.last].sum()), tol, most)

    def prepare3(self):
        """pairs (h, i) of steps u -> v -> x with x != u; for every pair the pair that would close a triangle in front of it"""
        order = np.argsort(self.tail, kind="stable")
        start = np.searchsorted(self.tail[order], np.arange(self.n + 2))
        stop = np.searchsorted(self.tail[order], np.arange(self.n + 2), side="right")
        cnt = (stop - start)[self.head]
        cnt = np.where(self.last, 0, cnt)
        i = np.repeat(np.arange(self.k), cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        j = order[start[self.head[i]] + off]
        ok = j != self.rev[i]
        self.pi, self.pj = i[ok], j[ok]                                               # step i then step j
        self.np = len(self.pi)
        code = self.pi * self.k + self.pj
        srt = np.argsort(code, kind="stable")
        # triangle: u -> v -> x -> u is excluded, i.e. for the pair (i = u->v, j = v->x), the step h = x -> u in front of i
        dirkey = self.tail * (self.n + 2) + self.head
        dorder = np.argsort(dirkey, kind="stable")
        want = self.head[self.pj] * (self.n + 2) + self.tail[self.pi]
        at = np.searchsorted(dirkey[dorder], want)
        at = np.minimum(at, self.k - 1)
        h = dorder[at]
        found = dirkey[h] == want
        q = np.where(found, h * self.k + self.pi, -1)
        at = np.minimum(np.searchsorted(code[srt], q), self.np - 1)
        t = srt[at]
        self.tri = np.where(found & (code[t] == q), t, -1)                            # index of the pair (h, i), -1 if there is none

    def memory3(self, b, tol=1e-13, most=20000):
        if not hasattr(self, "pi"):
            self.prepare3()
        c = b[self.edge]
        direct = float(c[self.first & self.last].sum())
        cj = c[self.pj]
        y0 = np.where(self.first[self.pi], c[self.pi] * cj, 0.0)
        has = self.tri >= 0

        def step(y):
            s = np.bincount(self.pj, weights=y, minlength=self.k)                      # all walks whose last step is j
            back = np.where(has, y[self.tri], 0.0)
            return y0 + cj * (s[self.pi] - back)

        def homogeneous(y):
            return cj * (np.bincount(self.pj, weights=y, minlength=self.k)[self.pi] - np.where(has, y[self.tri], 0.0))
        val, rounds = self._solve(step, homogeneous, np.zeros(self.np), lambda y: float(y[self.last[self.pj]].sum()), tol, most)
        return val + direct, rounds

    @staticmethod
    def _solve(step, homogeneous, y, value, tol, most):
        """least solution of y = step(y) = b + B y by iteration from zero; then a super-solution z = y + eps u with u about (1 - B)^-1 1,
        checked by z >= step(z), so that value(z) is an upper bound"""
        old = 0.0
        for r in range(1, most + 1):
            y = step(y)
            v = value(y)
            if not np.isfinite(v) or v > 1e12:
                return math.inf, r
            if r > 5 and r % 5 == 0:
                if v - old <= tol * v and v > 0:
                    break
                old = v
        else:
            return math.inf, r
        u, rest = np.ones(len(y)), np.ones(len(y))
        for _ in range(4 * r + 50):
            rest = homogeneous(rest)
            u = u + rest
            if rest.max() < 1e-3:
                break
        else:
            return math.inf, r
        eps = 4.0 * max(float(np.abs(step(y) - y).max()), 1e-16 * float(y.max()))
        for _ in range(12):
            z = y + eps * u
            if (step(z) <= z).all():
                return value(z), r
            eps *= 4.0
        return math.inf, r


# ------------------------------------------------------------------------------------------------ small graphs against exhaustive lists
def simple_paths(n, a, b):
    """all simple paths from S0 to S1 as lists of edges"""
    inc = [[] for _ in range(n + 2)]
    for e, (u, v) in enumerate(zip(a, b)):
        inc[u].append((v, e))
        inc[v].append((u, e))
    out, S0, S1 = [], n, n + 1

    def go(x, seen, path):
        for y, e in inc[x]:
            if y == S1:
                out.append(path + [e])
            elif y != S0 and y not in seen:
                go(y, seen | {y}, path + [e])
    go(S0, {S0}, [])
    return out


def random_graph(rng, n, extra):
    edges = {(0, n), (n - 1, n + 1)}
    for i in range(n - 1):
        edges.add((i, i + 1))
    while len(edges) < n + 1 + extra:
        u, v = sorted(rng.choice(n + 2, 2, replace=False).tolist())
        if (u, v) != (n, n + 1):
            edges.add((u, v))
    e = sorted(edges)
    return np.array([x[0] for x in e]), np.array([x[1] for x in e])


def worst_case(n, a, b, p, g):
    """probability that SOME answer behind the check with margin g is wrong: all fault sets, lightest explanations of both answers"""
    m = len(a)
    w = np.log((1 - p) / p)
    best, prob = {}, {}
    rows = np.zeros((m, n + 2), dtype=np.int64)
    rows[np.arange(m), a] ^= 1
    rows[np.arange(m), b] ^= 1
    code = np.array([int("".join(map(str, r)), 2) for r in rows[:, :n]], dtype=np.int64)
    side = rows[:, n + 1]
    for F in range(1 << m):
        idx = [i for i in range(m) if F >> i & 1]
        s, v = 0, 0
        for i in idx:
            s ^= int(code[i])
            v ^= int(side[i])
        wt = float(w[idx].sum()) if idx else 0.0
        pr = float(np.prod([p[i] if F >> i & 1 else 1 - p[i] for i in range(m)]))
        best[(s, v)] = min(best.get((s, v), math.inf), wt)
        prob[(s, v)] = prob.get((s, v), 0.0) + pr
    bad = 0.0
    for (s, v), pr in prob.items():                                                   # truth v: the liar wins if the answer 1 - v may be given
        other, own = best.get((s, 1 - v), math.inf), best[(s, v)]
        if other <= own + g + 1e-12:
            bad += pr
    return bad


def check():
    rng, seen = np.random.default_rng(20261224), {"graphs": 0, "paths": 0, "memory2_below_list": 0, "memory3_below_list": 0, "memory3_above_memory2": 0,
                                                  "worst_cases": 0, "worst_case_above_bound": 0}
    slack = []
    for k in range(260):
        n = int(rng.integers(3, 8))
        a, b = random_graph(rng, n, int(rng.integers(1, 5)))
        m = len(a)
        p = 10 ** rng.uniform(-3.2, -0.75, m)
        W, P = Walks(n, a, b), simple_paths(n, a, b)
        f = factors(p)
        for name, c in f.items():
            Z = sum(float(np.prod(c[q])) for q in P)
            z2, z3 = W.memory2(c)[0], W.memory3(c)[0]
            seen["memory2_below_list"] += z2 < Z * (1 - 1e-9)
            seen["memory3_below_list"] += z3 < Z * (1 - 1e-9)
            seen["memory3_above_memory2"] += z3 > z2 * (1 + 1e-9)
            if name == "independent" and m <= 12:
                for g in (0.0, 1.0, 3.0):
                    bad = worst_case(n, a, b, p, g)
                    seen["worst_cases"] += 1
                    seen["worst_case_above_bound"] += bad > math.exp(g / 2) * Z * (1 + 1e-9)
                    slack.append(bad / (math.exp(g / 2) * Z))
        seen["graphs"] += 1
        seen["paths"] += len(P)
    seen["largest_worst_case_over_bound"] = float(max(slack))
    print(json.dumps(seen, indent=1))
    return seen


# ------------------------------------------------------------------------------------------------------------------- the graph of a circuit
NOISE = None                                                                          # another noise: function (p, common) -> 25 parameters


def full_readout_noise(p, K):
    """as the noise of the paper, but preparation and measurement flip with probability p instead of 2p/3 (as in the earlier threshold proof)"""
    n = dict(K.C.noise_from_single_p(p))
    for k in ("p_prep_X", "p_prep_Z", "p_meas_X", "p_meas_Z"):
        n[k] = p
    return n


EFFECT = os.environ.get("EFFECT", "whole")      # whole: a mechanism is the whole effect of one error on the detectors of one kind; pieces: as stim splits it next to the sides


def whole_effects(circuit, own, p):
    """model with one line for each effect of a single error on the detectors `own` and the observable.  The number q_e of the theorem is the SUM, over all places of
    the circuit, of the probabilities of the errors with this effect; here a whole multiple of p/15.  The line holds (1 - exp(-2 q))/2, so that -ln(1 - 2 x)/2 gives q back."""
    tot, keep = {}, []
    for ins in circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened():
        if ins.type != "error":
            keep.append(str(ins))
            continue
        d, o = set(), 0
        for t in ins.targets_copy():
            if t.is_relative_detector_id():
                if t.val in own:
                    d ^= {t.val}
            elif t.is_logical_observable_id():
                o ^= 1
        if not d:
            if o:
                raise SystemExit("an error that flips the observable and no detector: stop")
            continue
        if len(d) > 2:
            raise SystemExit("an error with more than two detectors of one kind: stop")
        k = (tuple(sorted(d)), o)
        tot[k] = tot.get(k, 0.0) - 0.5 * math.log1p(-2 * ins.args_copy()[0])
    lines = []
    for (d, o), x in sorted(tot.items()):
        n = round(15 * x / p)
        if NOISE is None and abs(15 * x / p - n) > 0.2:                               # what is left is of second order in p
            raise SystemExit("not a multiple of p/15: %r" % (15 * x / p))
        q = n * p / 15 if NOISE is None else x
        lines.append("error(%.17g) %s%s" % (-0.5 * math.expm1(-2 * q), " ".join("D%d" % t for t in d), " L0" if o else ""))
    return "\n".join(lines + keep) + "\n"


def circuit_graph(d, T, basis, p):
    sys.path.insert(0, os.path.join(HERE, "..", "runs"))
    import common as K
    import proofgraph as PG
    circuit = K.World(d, basis, p, T, with_matcher=False).circuit if NOISE is None else K.C.build_circuit(d, T, basis, noise=NOISE(p, K))
    dem = str(circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened())
    g = PG.Graph.from_dem(dem)
    if EFFECT == "whole":
        g = PG.Graph.from_dem(whole_effects(circuit, set(int(x) for x in g.dets), p))
    if g.faults["two_edges_or_more"] or g.faults["not_one_edge_with_its_observable"]:
        raise SystemExit("a mechanism is not one edge of the graph: stop")
    return g


def one(d, T, basis, p):
    t = time.time()
    g = circuit_graph(d, T, basis, p)
    W = Walks(g.n, g.a, g.b)
    rec = {"d": d, "T": T, "basis": basis, "p": p, "detectors": int(g.n), "edges": int(g.m), "distance_in_edges": int(g.d),
           "largest_degree": int(np.bincount(np.concatenate([g.a, g.b]), minlength=g.n + 2)[:g.n].max()), "w_min": float(g.w.min()), "w_max": float(g.w.max())}
    for name, c in factors(g.p).items():
        z2, r2 = W.memory2(c)
        z3, r3 = W.memory3(c)
        rec[name] = {"memory2": z2, "memory3": z3, "rounds": [r2, r3]}
    rec["seconds"] = time.time() - t
    return rec


def bulk(p, basis="X", d=9):
    """steps of the interior: (displacement towards the other side, factor) for the edges of the detectors in the middle of the volume"""
    g = circuit_graph(d, d, basis, p)
    from common import C
    import reopen as RO
    lat, geo = RO.Lattice(d, d, basis), C.geometry(d)
    xy = np.asarray(geo.x_coords if lat.own == 0 else geo.z_coords, dtype=float)
    node_of = np.full(lat.nd, -1, dtype=np.int64)
    node_of[lat.det[lat.has]] = lat.has
    node = node_of[g.dets]
    if (node // ((d + 1) * lat.h) != lat.own).any():
        raise SystemExit("a detector of the other kind in the graph: stop")
    xyt = np.concatenate([xy[node % lat.h], ((node // lat.h) % (d + 1))[:, None].astype(float)], axis=1)
    mid = xyt.min(axis=0) / 2 + xyt.max(axis=0) / 2
    deg = np.bincount(np.concatenate([g.a, g.b]), minlength=g.n + 2)[:g.n]
    cand = np.flatnonzero(deg == deg.max())
    c = int(cand[np.argmin(np.abs(xyt[cand] - mid).sum(axis=1))])
    steps = []
    for u, v, q in zip(g.a, g.b, g.p):
        if c in (u, v):
            o = int(v if u == c else u)
            if o >= g.n:
                raise SystemExit("the middle detector touches a side: stop")
            steps.append((tuple((xyt[o] - xyt[c]).tolist()), float(q)))
    # direction between the sides: the coordinate in which the detectors next to S0 and S1 differ
    s0, s1 = xyt[g.a[g.b == g.S0]].mean(axis=0), xyt[g.a[g.b == g.S1]].mean(axis=0)
    ax = int(np.argmax(np.abs(s0 - s1)))
    return steps, ax


def decay(steps, ax, kind="independent"):
    """largest rate kappa such that the walks with memory 2, each step weighted with exp(kappa * advance), still have growth <= 1"""
    D = np.array([s[0] for s in steps])
    c = factors(np.array([s[1] for s in steps]))[kind]
    unit = np.abs(D[:, ax]).max()
    x = D[:, ax] / unit
    anti = np.array([int(np.flatnonzero((np.abs(D + D[i]) < 1e-9).all(axis=1))[0]) for i in range(len(D))])

    def growth(kap):
        f = c * np.exp(kap * x)
        M = np.tile(f, (len(f), 1))                                                   # from step i to step j
        M[np.arange(len(f)), anti] = 0.0
        return float(np.abs(np.linalg.eigvals(M)).max())
    g0 = min(growth(k) for k in np.linspace(-0.2, 0.2, 9))
    if growth(0.0) >= 1:
        return growth(0.0), 0.0, g0
    lo, hi = 0.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if growth(mid) < 1 else (lo, mid)
    return growth(0.0), lo, g0


def main(argv):
    if argv[1] == "check":
        r = check()
        bad = r["memory2_below_list"] + r["memory3_below_list"] + r["memory3_above_memory2"] + r["worst_case_above_bound"]
        print("exceptions:", bad)
        return 1 if bad else 0
    if argv[1] == "graph":
        r = one(int(argv[2]), int(argv[3]), argv[4], float(argv[5]))
        with open(argv[6], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
        print("d=%d T=%d %s p=%g: independent %.3g (memory 2), %.3g (memory 3); correlated %.3g; %.0f s" % (
            r["d"], r["T"], r["basis"], r["p"], r["independent"]["memory2"], r["independent"]["memory3"], r["correlated"]["memory3"], r["seconds"]))
        return 0
    if argv[1] == "bulk":
        out = []
        for basis in ("X", "Z"):
            for p in (0.0002, 0.0005, 0.0008, 0.001, 0.0012, 0.0015, 0.002, 0.003):
                steps, ax = bulk(p, basis)
                row = {"basis": basis, "p": p, "steps": len(steps), "axis": ax}
                for kind in ("independent", "correlated"):
                    gr, kap, _ = decay(steps, ax, kind)
                    row[kind] = {"growth": gr, "decay_per_step": math.exp(-kap) if kap > 0 else None}
                out.append(row)
                print(row)
        with open(argv[2], "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
