#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
any_code.py -- the one-line bound for every code and every decoder behind the check (lean/AnyDecoder/Graph.lean):
    if at every detector the factors b_e = 2 sqrt(p_e (1 - p_e)) of the mechanisms that trigger it, one of them left out, add up to at most q < 1, then
    P(wrong) <= exp(g/2) * S * q^(d-1),    S = sum of b_e over the mechanisms that flip an observable,  d = size of the smallest logical set.
Mechanisms may trigger any number of detectors.  Printed: the noise p* below which q < 1, for circuits of three families.  Mechanisms are read from
the error model of stim (depolarizing channels are exact products of independent mechanisms); one kind of detectors or both.

    python any_code.py OUT
"""
import json
import math
import sys

import numpy as np
import stim


def model(circuit, keep=None):
    """list of (p, detectors, observables), equal effects merged; only the detectors of `keep`"""
    out = {}
    for ins in circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=False).flattened():
        if ins.type != "error":
            continue
        p = ins.args_copy()[0]
        d, o = set(), set()
        for t in ins.targets_copy():
            if t.is_relative_detector_id():
                if keep is None or t.val in keep:
                    d ^= {t.val}
            elif t.is_logical_observable_id():
                o ^= {t.val}
        if not d and not o:
            continue
        k = (tuple(sorted(d)), tuple(sorted(o)))
        q = out.get(k, 0.0)
        out[k] = q * (1 - p) + p * (1 - q)
    return out


def q_and_S(m):
    at, S = {}, 0.0
    for (d, o), p in m.items():
        b = 2 * math.sqrt(p * (1 - p))
        if o:
            S += b
        for v in d:
            at.setdefault(v, []).append(b)
        if not d:
            raise SystemExit("a mechanism without any detector")
    return max(sum(b) - min(b) for b in at.values()), S, max(len(b) for b in at.values()), max(len(k[0]) for k in m)


def critical(make, lo=1e-6, hi=0.02):
    for _ in range(18):
        p = math.sqrt(lo * hi)
        if q_and_S(make(p))[0] < 1:
            lo = p
        else:
            hi = p
    return lo


# ---------------------------------------------------------------------- circuits
def surface(d, T, one=True):
    def make(p):
        c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=T, after_clifford_depolarization=p, before_measure_flip_probability=p,
                                   after_reset_flip_probability=p, before_round_data_depolarization=p)
        keep = None
        if one:                                                                       # detectors of the measured basis: those connected with the observable
            keep = component(c)
        return model(c, keep)
    return make


def component(c):
    m = c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened()
    adj, start = {}, set()
    for ins in m:
        if ins.type != "error":
            continue
        part, obs = [], False
        for t in ins.targets_copy() + [stim.target_separator()]:
            if t.is_separator():
                for x in part:
                    adj.setdefault(x, set()).update(part)
                if obs:
                    start.update(part)
                part, obs = [], False
            elif t.is_relative_detector_id():
                part.append(t.val)
            else:
                obs = True
    seen, todo = set(start), list(start)
    while todo:
        for y in adj[todo.pop()]:
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return seen


def color(d, T):
    def make(p):
        return model(stim.Circuit.generated("color_code:memory_xyz", distance=d, rounds=T, after_clifford_depolarization=p, before_measure_flip_probability=p,
                                            after_reset_flip_probability=p, before_round_data_depolarization=p))
    return make


def rank2(M):
    M = M.copy() % 2
    r = 0
    for c in range(M.shape[1]):
        piv = np.flatnonzero(M[r:, c])
        if not len(piv):
            continue
        M[[r, r + piv[0]]] = M[[r + piv[0], r]]
        for i in np.flatnonzero(M[:, c]):
            if i != r:
                M[i] ^= M[r]
        r += 1
        if r == M.shape[0]:
            break
    return r, M


def kernel(M):
    r, R = rank2(M)
    n = M.shape[1]
    piv = [int(np.flatnonzero(R[i])[0]) for i in range(r)]
    free = [c for c in range(n) if c not in piv]
    K = np.zeros((len(free), n), dtype=np.uint8)
    for k, f in enumerate(free):
        K[k, f] = 1
        for i, c in enumerate(piv):
            K[k, c] = R[i, f]
    return K


def bicycle(l, m, T, one=True):
    """bivariate bicycle code, A = x^3 + y + y^2, B = y^3 + x + x^2, memory in the Z basis, syndrome cycle of depth eight of its authors"""
    n2 = l * m
    ix = lambda a, b: (a % l) * m + b % m
    sh = lambda i, da, db: ix(i // m + da, i % m + db)
    A, B = [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]
    HX, HZ = np.zeros((n2, 2 * n2), dtype=np.uint8), np.zeros((n2, 2 * n2), dtype=np.uint8)
    for i in range(n2):
        for a in A:
            HX[i, sh(i, *a)] ^= 1
            HZ[i, n2 + sh(i, -a[0], -a[1])] ^= 1
        for b in B:
            HX[i, n2 + sh(i, *b)] ^= 1
            HZ[i, sh(i, -b[0], -b[1])] ^= 1
    assert not ((HX @ HZ.T) % 2).any()
    K = kernel(HX)                                                                    # Z logicals: commute with HX, not in the row space of HZ
    base, r = HZ.copy(), rank2(HZ)[0]
    logs = []
    for z in K:
        t = np.vstack([base, z])
        r1 = rank2(t)[0]
        if r1 > r:
            logs.append(z)
            base, r = t, r1
    q = {"X": 0, "L": n2, "R": 2 * n2, "Z": 3 * n2}
    N = 4 * n2

    def make(p):
        c = stim.Circuit()
        L, R = list(range(q["L"], q["L"] + n2)), list(range(q["R"], q["R"] + n2))
        X, Z = list(range(0, n2)), list(range(q["Z"], q["Z"] + n2))
        c.append("RZ", L + R + Z)
        c.append("RX", X)
        c.append("X_ERROR", L + R + Z, p)
        c.append("Z_ERROR", X, p)

        def layer(pairs, idle):
            t = [v for pr in pairs for v in pr]
            c.append("CX", t)
            c.append("DEPOLARIZE2", t, p)
            if idle:
                c.append("DEPOLARIZE1", idle, p)
            c.append("TICK")
        xl = lambda i, a: (X[i], q["L"] + sh(i, *a))
        xr = lambda i, b: (X[i], q["R"] + sh(i, *b))
        zr = lambda i, a: (q["R"] + sh(i, -a[0], -a[1]), Z[i])
        zl = lambda i, b: (q["L"] + sh(i, -b[0], -b[1]), Z[i])
        I = range(n2)
        for t in range(T):
            layer([zr(i, A[0]) for i in I], L)
            layer([xl(i, A[1]) for i in I] + [zr(i, A[2]) for i in I], [])
            layer([xr(i, B[1]) for i in I] + [zl(i, B[0]) for i in I], [])
            layer([xr(i, B[0]) for i in I] + [zl(i, B[1]) for i in I], [])
            layer([xr(i, B[2]) for i in I] + [zl(i, B[2]) for i in I], [])
            layer([xl(i, A[0]) for i in I] + [zr(i, A[1]) for i in I], [])
            layer([xl(i, A[2]) for i in I], R)
            c.append("X_ERROR", Z, p)
            c.append("Z_ERROR", X, p)
            c.append("MZ", Z)
            c.append("MX", X)
            for i in I:                                                               # records: Z checks at -2 n2 + i, X checks at -n2 + i
                c.append("DETECTOR", [stim.target_rec(-2 * n2 + i)] + ([stim.target_rec(-4 * n2 + i)] if t else []), (0,))
            if t:
                for i in I:
                    c.append("DETECTOR", [stim.target_rec(-n2 + i), stim.target_rec(-3 * n2 + i)], (1,))
            c.append("DEPOLARIZE1", L + R, p)
            if t < T - 1:
                c.append("RZ", Z)
                c.append("RX", X)
                c.append("X_ERROR", Z, p)
                c.append("Z_ERROR", X, p)
            c.append("TICK")
        c.append("X_ERROR", L + R, p)
        c.append("MZ", L + R)
        for i in I:
            s = [stim.target_rec(-2 * n2 + int(k)) for k in np.flatnonzero(HZ[i])]
            c.append("DETECTOR", s + [stim.target_rec(-2 * n2 - 2 * n2 + i)], (0,))
        for k, z in enumerate(logs):
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-2 * n2 + int(j)) for j in np.flatnonzero(z)], k)
        keep = {d for d, x in c.get_detector_coordinates().items() if x[0] == 0} if one else None
        return model(c, keep)
    make.k = len(logs)
    return make


def main(out):
    res = []
    for name, make, d in (("surface code, standard circuit, one kind", surface(7, 7), 7), ("surface code, standard circuit, both kinds", surface(5, 5, False), 5),
                          ("color code, xyz circuit", color(5, 5), 5), ("bicycle code [[72,12,6]], one kind", bicycle(6, 6, 6), 6), ("bicycle code [[144,12,12]], one kind", bicycle(12, 6, 6), 12)):
        p = critical(make)
        q, S, most, size = q_and_S(make(p / 2))
        res.append({"circuit": name, "p*": p, "at p*/2": {"q": q, "S": S}, "mechanisms at a detector": most, "largest mechanism": size, "observables": getattr(make, "k", 1)})
        print("%-44s p* = %.3f %%   mechanisms at one detector %d, detectors of one mechanism %d, answers of %d bits; at p*/2: q = %.3f" % (name, 100 * p, most, size, getattr(make, "k", 1), q), flush=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
