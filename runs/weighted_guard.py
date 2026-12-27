#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
weighted_guard.py -- the proof between neighbours with any weights, on a decoding graph with two sides (proofgraph.Graph).

Rule: numbers phi, 0 on S0 and D on S1 (D = least weight of a path between the sides), equal across every edge of the correction R and
different by at most 2 w(e) across every other edge.  Then an answer of R that is wrong needs faults of weight D/2 on ONE path; the
lightest explanation always has such numbers (Supplemental Material).  w = 1 counts faults; the
weights of the noise give every decoder the guarantee of matching, and matching itself is the fallback.

whole(g, bits): whole-number weights, proportional to the ones of the graph, with D at most 2^bits - 1: what a check has to store.
"""
from __future__ import annotations

import numpy as np

TOL = 1e-6


class Weighted(object):
    def __init__(self, g, w=None):
        self.g = g
        self.w = np.asarray(g.w if w is None else w, dtype=np.float64)
        src, dst = np.concatenate([g.a, g.b]), np.concatenate([g.b, g.a])
        e = np.concatenate([np.arange(g.m)] * 2)
        keep = dst < g.n                                                    # messages into checks; S1 is read at the end
        o = np.argsort(dst[keep], kind="stable")
        self.src, self.dst, self.e = src[keep][o], dst[keep][o], e[keep][o]
        self.nodes, self.start = np.unique(self.dst, return_index=True)
        if len(self.nodes) != g.n:
            raise SystemExit("a check without edges: stop")
        zero = np.zeros((1, g.m), dtype=np.uint8)
        far = self.flood(zero)[0]
        self.D = float(far[g.S1])
        self.col = np.minimum(far, self.D)
        if np.abs(self.col[g.a] - self.col[g.b]).max() > self.w.max() + TOL or (np.abs(self.col[g.a] - self.col[g.b]) > self.w + TOL).any():
            raise SystemExit("the column numbers break their own rule: stop")
        self.light = g._matcher(self.w, True)
        self.side = None

    def flood(self, R):
        """least weight outside R from S0 to every check and to S1 (nothing passes through S1)"""
        g = self.g
        c = np.where(R[:, self.e] > 0, 0.0, self.w[self.e])
        x = np.full((len(R), g.n + 2), np.inf)
        x[:, g.S0] = 0.0
        live = self.src != g.S1
        c[:, ~live] = np.inf
        while True:
            y = np.minimum(x[:, :g.n], np.minimum.reduceat(x[:, self.src] + c, self.start, axis=1))
            if (y >= x[:, :g.n] - 1e-12).all():
                break
            x[:, :g.n] = y
        x[:, g.S1] = (x[:, g.n1] + np.where(R[:, g.e1] > 0, 0.0, self.w[g.e1])).min(axis=1)
        return x

    def outside(self, R):
        return self.flood(R)[:, self.g.S1]

    def proven(self, R):
        return 2 * self.outside(R) >= self.D - TOL

    def lightest(self, ev):
        k = self.light.num_detectors
        return self.g._full(self.light.decode_batch(np.ascontiguousarray(ev[:, :k].astype(np.uint8))))

    def forced(self, ev, ans):
        """lightest explanation with the wanted answer (see proofgraph.Graph.forced)"""
        import pymatching
        g = self.g
        if self.side is None:
            m = pymatching.Matching()
            for e in range(g.m):
                if g.b[e] == g.S0:
                    m.add_boundary_edge(int(g.a[e]), fault_ids={e}, weight=float(self.w[e]), merge_strategy="smallest-weight")
                else:
                    m.add_edge(int(g.a[e]), g.n if g.b[e] == g.S1 else int(g.b[e]), fault_ids={e}, weight=float(self.w[e]), merge_strategy="smallest-weight")
            self.side = m
        need = (np.asarray(ans, dtype=np.int64) + ev.astype(np.int64) @ g.lab.astype(np.int64)) & 1
        return g._full(self.side.decode_batch(np.ascontiguousarray(np.concatenate([ev.astype(np.uint8), need[:, None].astype(np.uint8)], axis=1))))

    def holds(self, phi, R):
        g = self.g
        dif = np.abs(phi[:, g.a] - phi[:, g.b])
        return np.where(R > 0, dif <= TOL, dif <= 2 * self.w + TOL).all(axis=1) & (phi[:, g.S0] == 0) & (phi[:, g.S1] == self.D)

    def rounds(self, R, ladder=(0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48)):
        """least r of the ladder for which the two sweeps of r rounds find a proof; 99 = none of them"""
        g, out = self.g, np.full(len(R), 99, dtype=np.int16)
        idx = np.arange(len(R))
        up, done = None, 0
        for r in ladder:
            if not len(idx):
                break
            c = np.where(R[idx][:, self.e] > 0, 0.0, 2 * self.w[self.e])
            if up is None:
                up = np.full((len(idx), g.n + 2), -np.inf)
                up[:, g.S1] = self.D
            into0, into1 = np.where(self.src == g.S0, np.inf, 0.0), np.where(self.src == g.S1, np.inf, 0.0)
            for _ in range(done, r):
                up[:, :g.n] = np.maximum(up[:, :g.n], np.maximum.reduceat(up[:, self.src] - c - into0, self.start, axis=1))
            done = r
            phi = np.maximum(up, self.col)
            phi[:, g.S0], phi[:, g.S1] = 0.0, self.D
            for _ in range(r):
                phi[:, :g.n] = np.minimum(phi[:, :g.n], np.minimum.reduceat(phi[:, self.src] + c + into1, self.start, axis=1))
            ok = self.holds(phi, R[idx])
            out[idx[ok]] = r
            idx, up = idx[~ok], up[~ok]
        return out

    def guard(self, ev, ans, own=None, light=None, count=None):
        """(kept 0/1, guarded answer, number of answers that needed a search): witnesses = the lightest explanation (if it has that answer),
        the decoder's own correction, the lightest explanation with that answer; else the answer of the lightest explanation"""
        g = self.g
        R = self.lightest(ev) if light is None else light
        a0 = g.answer(R)
        kept = a0 == ans
        idx = np.flatnonzero(~kept)
        if own is not None and len(idx):
            kept[idx[self.proven(own[idx])]] = True
            idx = np.flatnonzero(~kept)
        if len(idx):
            F = self.forced(ev[idx], ans[idx])
            if not g.explains(F, ev[idx]).all() or (g.answer(F) != ans[idx]).any():
                raise SystemExit("a witness does not explain the events with the wanted answer: stop")
            kept[idx[self.proven(F)]] = True
        return kept, np.where(kept, ans, a0).astype(np.uint8), a0


def whole(g, bits):
    """whole-number weights with D <= 2^bits - 1, as fine as possible"""
    top = 2 ** bits - 1
    far = Weighted(g).D
    best = None
    for D in np.linspace(top + 2.0, 2.0, 400):                              # unit = far / D
        w = np.maximum(1, np.rint(g.w * D / far))
        got = Weighted(g, w).D
        if got <= top:
            best = (w, got)
            break
    if best is None:
        raise SystemExit("no whole weights fit in %d bits: stop" % bits)
    return best[0]


def selftest(d=5, p=0.01, shots=2000, seed=1):
    """against the exact unit program, and the statements that must hold"""
    import proofgraph as PG
    import stim
    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=d, after_clifford_depolarization=p, before_measure_flip_probability=p,
                               after_reset_flip_probability=p, before_round_data_depolarization=p)
    g = PG.Graph.from_dem(str(c.detector_error_model(decompose_errors=True).flattened()))
    x, _o = c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    ev = np.asarray(x, dtype=np.uint8)[:, g.dets]
    one, own = Weighted(g, np.ones(g.m)), Weighted(g)
    R = g.correction(ev)
    F = g.forced(ev, 1 - g.answer(R))
    for q in (R, F):
        if (one.outside(q).astype(int) != g.other_edges(q)).any() or (one.rounds(q) != g.rounds(q)).any():
            raise SystemExit("the weighted program with weights 1 is not the unit program: stop")
        r = own.rounds(q)
        if ((r < 99) != own.proven(q)).any():
            raise SystemExit("the sweeps with weights do not agree with the exact criterion: stop")
    if not own.proven(R).all():
        raise SystemExit("a lightest explanation without a proof: stop")
    kept, ans, a0 = own.guard(ev, 1 - g.answer(R))
    if not ((ans == 1 - g.answer(R)) == kept).all():
        raise SystemExit("the guard is not 'keep or give the other one': stop")
    k = {b: whole(g, b) for b in (4, 5, 6)}
    return {"checks": g.n, "edges": g.m, "D": own.D, "kept_of_the_wrong_answers": int(kept.sum()), "whole": {b: (sorted(set(int(v) for v in w)), Weighted(g, w).D) for b, w in k.items()}}


if __name__ == "__main__":
    for dd in (3, 5, 7):
        print(dd, selftest(dd))
