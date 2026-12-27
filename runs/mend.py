#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mend.py -- a correction that fails the check is mended by the check itself, without a second decoder.

A correction A has a proof if every path between the sides weighs at least D/2 outside it.  If not, the search for the lightest way from
side to side (listed edges free) ends on a path P with less than D/2 outside A, so with more than D/2 inside: A + P explains the same
events, has the other answer and is lighter.  Flip, search again.  This ends, because the weight falls, and it ends with a proof
(Supplemental Material).

mend(g, A, w, D): A (shots, edges) is changed in place; w (shots, edges) or (edges,), D (shots,); returns the number of flips per shot.
"""
from __future__ import annotations

import numpy as np

from fastgap import _pop, _push, njit

TOL = 1e-6


@njit(cache=False)
def _one(A, w, D, n, S0, S1, ptr, nbr, eid, dist, pu, pe, hd, hu, cap):
    flips = 0
    while True:
        for u in range(n + 2):
            dist[u] = np.inf
        dist[S0] = 0.0
        size = _push(hd, hu, 0, 0.0, S0)
        while size > 0:
            d, u, size = _pop(hd, hu, size)
            if d > dist[u]:
                continue
            if u == S1:
                break
            for k in range(ptr[u], ptr[u + 1]):
                v, e = nbr[k], eid[k]
                if v == S0:
                    continue
                c = d if A[e] else d + w[e]
                if c < dist[v]:
                    dist[v], pu[v], pe[v] = c, u, e
                    size = _push(hd, hu, size, c, v)
        if 2 * dist[S1] >= D - TOL:
            return flips
        if flips >= cap:
            return -1
        v = S1
        while v != S0:
            A[pe[v]] ^= 1
            v = pu[v]
        flips += 1


def arrays(g):
    a, b = np.concatenate([g.a, g.b]), np.concatenate([g.b, g.a])
    e = np.concatenate([np.arange(g.m)] * 2)
    o = np.argsort(a, kind="stable")
    ptr = np.concatenate([[0], np.cumsum(np.bincount(a, minlength=g.n + 2))]).astype(np.int64)
    return ptr, b[o].astype(np.int64), e[o].astype(np.int64)


def mend(g, A, w, D, cap=100000):
    if not hasattr(g, "mend_arrays"):
        g.mend_arrays = arrays(g)
    ptr, nbr, eid = g.mend_arrays
    dist, pu, pe = np.zeros(g.n + 2), np.zeros(g.n + 2, dtype=np.int64), np.zeros(g.n + 2, dtype=np.int64)
    hd, hu = np.zeros(4 * g.m + 16), np.zeros(4 * g.m + 16, dtype=np.int64)
    out = np.zeros(len(A), dtype=np.int32)
    for i in range(len(A)):
        out[i] = _one(A[i], (w[i] if w.ndim == 2 else w).astype(np.float64), float(D[i]), g.n, g.S0, g.S1, ptr, nbr, eid, dist, pu, pe, hd, hu, cap)
    if (out < 0).any():
        raise SystemExit("a correction could not be mended: the statement or the program is wrong: stop")
    return out


def selftest(d=5, T=8, p=0.02, shots=1500, seed=11):
    import stim
    import places as PL
    import proofgraph as PG
    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=T, after_clifford_depolarization=p, before_measure_flip_probability=p,
                               after_reset_flip_probability=p, before_round_data_depolarization=p)
    dem = str(c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened())
    g = PG.Graph.from_dem(dem)
    x, ob = c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    dets, rng = np.asarray(x, dtype=np.uint8), np.random.default_rng(seed)
    C, ev = PL.Shotwise(g, dem), dets[:, g.dets]
    w = C.weights(dets)
    D = C.flood(np.zeros((shots, g.m), dtype=np.uint8), w)
    # a bad correction: a lightest one plus random edges, what that breaks matched again
    junk = (rng.random((shots, g.m)) < 0.03).astype(np.uint8)
    A = junk ^ g.correction(ev ^ g.events(junk))
    before = (C.flood(A, w), (A * w).sum(axis=1), g.answer(A))
    M = A.copy()
    k = mend(g, M, w, D)
    after = (C.flood(M, w), (M * w).sum(axis=1), g.answer(M))
    if not g.explains(M, ev).all() or not (2 * after[0] >= D - TOL).all():
        raise SystemExit("a mended correction does not explain the events, or has no proof")
    if ((k > 0) != (2 * before[0] < D - TOL)).any() or ((before[2] ^ after[2]) != (k & 1)).any() or (after[1] > before[1] + 1e-6).any() or (after[1][k > 0] >= before[1][k > 0]).any():
        raise SystemExit("flips, answers and weights do not fit together")
    return {"shots": shots, "mended": int((k > 0).sum()), "flips": int(k.sum()), "most": int(k.max()), "errors_before": int((before[2] != ob[:, 0]).sum()), "errors_after": int((after[2] != ob[:, 0]).sum()),
            "errors_lightest": int((g.answer(C.lightest(ev, w)) != ob[:, 0]).sum())}


if __name__ == "__main__":
    for q in ((3, 3, 0.02), (5, 5, 0.01), (5, 20, 0.01), (7, 14, 0.008)):
        print(q, selftest(*q))
