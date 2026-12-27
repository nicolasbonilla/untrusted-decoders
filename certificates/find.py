#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
find.py -- makes a certificate for verify.py.  Nothing in here has to be trusted: verify.py checks the result; what it takes from here is the list of the kinds of
surroundings of a detector, which "kinds" reads off the circuits.

    python find.py kinds CIRCUIT BASIS OUT.json                      CIRCUIT: ours (the noise of the paper) or stim (stim's rotated memory, all four strengths p)
    python find.py table KINDS.json P S R K OUT.json [SIDE]          P, S, R decimal numbers; SIDE 0 or 1: which side is the first one (default 0)
    python find.py best  KINDS.json P S K                            the least r (floating point, to 0.001)

GRID=500 in the environment rounds the weights to multiples of 500/1000 instead of 1/1000.
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import verify as VF  # noqa: E402

SIZES = [(3, 2), (3, 3), (3, 4), (3, 6), (5, 2), (5, 3), (5, 5), (7, 2), (7, 4), (9, 2), (9, 4), (11, 4), (13, 3), (13, 5), (15, 4)]



def circuit(which, d, T, basis, p):
    """T layers of detectors that can be triggered: T - 1 cycles and the readout in stim's circuit; T cycles in ours, whose readout group follows a last cycle without noise"""
    import stim
    if which == "stim":
        return stim.Circuit.generated("surface_code:rotated_memory_" + basis.lower(), distance=d, rounds=T - 1, after_clifford_depolarization=p,
                                      after_reset_flip_probability=p, before_measure_flip_probability=p, before_round_data_depolarization=p)
    sys.path.insert(0, os.path.join(UP, "..", "runs"))
    if os.path.isdir(os.path.join(HERE, "..", "runs")):                                         # the place of the circuit in the public record
        sys.path.insert(0, os.path.join(HERE, "..", "runs"))
    import common
    return common.World(d, basis, p, T, with_matcher=False).circuit


def places(which, c, d, T, basis):
    """coordinates (x, y, layer) of the detectors of the kind that the memory measures"""
    if which == "stim":
        X = {i: tuple(int(round(a)) for a in x) for i, x in c.get_detector_coordinates().items()}
        own = {x[:2] for x in X.values() if x[2] == 0}
        return {i: x for i, x in X.items() if x[:2] in own}
    import reopen as RO
    from common import C
    lat, geo = RO.Lattice(d, T, basis), C.geometry(d)
    xy = np.rint(np.asarray(geo.x_coords if lat.own == 0 else geo.z_coords, dtype=float)).astype(int)
    out = {}
    for det, node in zip(lat.det[lat.has].tolist(), lat.has.tolist()):
        if node // ((T + 1) * lat.h) == lat.own:
            out[det] = (int(xy[node % lat.h][0]), int(xy[node % lat.h][1]), (node // lat.h) % (T + 1))
    seen = {t.val for e in c.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened() if e.type == "error" for t in e.targets_copy()
            if t.is_relative_detector_id()}
    assert all((i in seen) == (x[2] < T) for i, x in out.items()), "the readout group is triggered: stop"
    return {i: x for i, x in out.items() if x[2] < T}


def graph(which, d, T, basis):
    """{(place, place or side): k}: the total probability, in units p/15, of the single errors with this whole effect on the detectors of one kind"""
    p = 1.5e-6                                                                                 # p/15, p/3 and 2p/3 are short decimal numbers, which the text of our circuit needs
    c = circuit(which, d, T, basis, p)
    X, G = places(which, c, d, T, basis), {}
    for e in c.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened():
        if e.type != "error":
            continue
        q = e.args_copy()[0]
        D = sorted(X[t.val] for t in e.targets_copy() if t.is_relative_detector_id() and t.val in X)
        flips = sum(1 for t in e.targets_copy() if t.is_logical_observable_id()) % 2
        if not D:
            assert not flips, "an error that nobody sees flips the answer: stop"
            continue
        assert len(D) <= 2, "an error triggers more than two detectors of the kind: stop"
        if len(D) == 2:
            assert not flips, "an edge between two detectors flips the answer: stop"
        key = (D[0], D[1]) if len(D) == 2 else (D[0], "side %d" % (0 if flips else 1))
        G[key] = G.get(key, 0.0) + q
    K = {}
    for k, q in G.items():
        K[k] = int(round(q * 15 / p))
        assert abs(q * 15 / p - K[k]) < 0.02, "not a multiple of p/15: stop"
    return X, K


def kinds(which, basis, path):
    t, seen, steps, first = time.time(), {}, None, {}
    for d, T in SIZES:
        X, K = graph(which, d, T, basis)
        places_, near = set(X.values()), {}
        for (a, b), k in K.items():
            if isinstance(b, str):
                near.setdefault(a, {})[b] = k
            else:
                near.setdefault(a, {})[tuple(y - x for x, y in zip(a, b))] = k
                near.setdefault(b, {})[tuple(x - y for x, y in zip(a, b))] = k
        cols = [sorted({a[ax] for a in near}) for ax in (0, 1)]
        ax = [ax for ax in (0, 1) if len({a[ax] for a in near if "side 0" in near[a]}) == 1]
        assert len(ax) == 1
        ax, unit = ax[0], 2
        c0, c1 = {a[ax] for a in near if "side 0" in near[a]}, {a[ax] for a in near if "side 1" in near[a]}
        assert len(c0) == len(c1) == 1 and {min(cols[ax]), max(cols[ax])} == c0 | c1
        c0, c1 = c0.pop(), c1.pop()
        scale = [min(y - x for x, y in zip(cols[i], cols[i][1:])) for i in (0, 1)]
        assert abs(c1 - c0) == (d - 2) * scale[ax] or d == 3
        n0 = sum("side 0" in near[a] for a in near)
        assert n0 == T * (d + 1) // 2 and len(near) == len(places_)
        D = {k for a in near for k in near[a] if not isinstance(k, str)}
        if steps is None:
            pass
        for a in near:
            z = {tuple(q // u if q % u == 0 else None for q, u in zip(k, (scale[0], scale[1], 1))) if not isinstance(k, str) else k: v for k, v in near[a].items()}
            assert all(isinstance(k, str) or None not in k for k in z)
            f = tuple(sorted(z.items(), key=str))
            if f not in seen:
                seen[f] = z
                first["%d,%d" % (d, T)] = first.get("%d,%d" % (d, T), 0) + 1
        # two detectors whose displacement is listed are joined
        S = {k for z in seen.values() for k in z if not isinstance(k, str)}
        for a in near:
            for k in S:
                b = (a[0] + k[0] * scale[0], a[1] + k[1] * scale[1], a[2] + k[2])
                assert (b in places_) == (tuple(y - x for x, y in zip(a, b)) in near[a]), "an edge is missing: stop"
        # the detectors are all points of a lattice in a box: a point that is a detector in one layer is one in every layer, and in the plane they are a full pattern
        plane = {a[:2] for a in places_}
        assert places_ == {(x, y, t) for x, y in plane for t in range(T)}
        lat = {(x, y) for x in cols[0] for y in cols[1] if ((x - cols[0][0]) // scale[0] + (y - cols[1][0]) // scale[1]) % 2 == ((min(plane)[0] - cols[0][0]) // scale[0] + (min(plane)[1] - cols[1][0]) // scale[1]) % 2}
        assert plane == lat, "the detectors of one layer are not every second point of a box: stop"
        toward = 1 if c1 > c0 else -1
        assert first.setdefault("direction", toward) == toward and first.setdefault("axis", ax) == ax
        steps = S
    v = sorted(steps)
    assert len(v) == 12
    out = {"circuit": which, "basis": basis, "unit": "p/15", "displacements": v, "axis": first.pop("axis"), "direction": first.pop("direction"),
           "kinds": sorted({tuple(z.get(k, 0) for k in v) + (z.get("side 0", 0), z.get("side 1", 0)) for z in seen.values()}), "new_kinds_by_size": first}
    json.dump(out, open(path, "w", encoding="utf-8"))
    inner = max(out["kinds"], key=lambda k: sum(1 for a in k[:12] if a))
    print("%s %s: %d kinds of surroundings, new ones by size (d, layers): %s; interior %s; %.0f s" % (which, basis, len(out["kinds"]), first, [k for k in out["kinds"] if all(k[:12])][:3], time.time() - t))


class Table(object):
    def __init__(self, kinds_file, p, s, K, side=0, order=None):
        self.x = x = json.load(open(kinds_file, encoding="utf-8"))
        self.v = v = [tuple(a) for a in x["displacements"]]
        self.k = np.array(x["kinds"], dtype=np.int64)
        self.direction = x["direction"] if side == 0 else -x["direction"]
        if side == 1:
            self.k = self.k[:, list(range(12)) + [13, 12]]
        self.p, self.s, self.K = float(p), float(s), K
        neg = [v.index(tuple(-a for a in u)) for u in v]
        cls, n = [None] * 12, 0
        for j in range(12):
            if cls[j] is None:
                cls[j] = cls[neg[j]] = n
                n += 1
        self.neg, self.cls = neg, cls
        inside = [k for k in self.k.tolist() if all(k[:12]) and not k[12] and not k[13]]
        q = [max(k[j] for k in inside) * self.p / 15 for j in range(12)]
        grid = int(os.environ.get("GRID", "1"))
        self.W = [grid * int(round(1000 * math.log((1 - q[cls.index(c)]) / q[cls.index(c)]) / grid)) for c in range(6)]
        qs = [max(self.k[:, 12 + a]) * self.p / 15 for a in (0, 1)]
        self.side = [grid * int(round(1000 * math.log((1 - a) / a) / grid)) for a in qs]
        self.A = order or [[0, 0, 0]] * 6
        self.words = VF.allowed_words(v, cls, self.W, self.A, K)
        self.states = sorted(self.words[K - 1])
        at = {z: i for i, z in enumerate(self.states)}
        T = sorted(self.words[K])
        self.src, self.dst = np.array([at[u[:-1]] for u in T]), np.array([at[u[1:]] for u in T])
        self.let = np.array([u[-1] for u in T])
        back = np.array([neg[z[-1] // 2] for z in self.states])
        self.here = (self.k[:, back] > 0)                                                      # kind x state: the state can end at such a detector

    def letters(self, r):
        s, w = self.s, np.array(self.W)[self.cls] / 1000
        x = np.array([self.direction * u[self.x["axis"]] for u in self.v])
        q = self.k[:, :12] * self.p / 15
        J = np.zeros((len(self.k), 24))
        J[:, 0::2] = np.where(q > 0, np.exp(-s * w / 2) * r ** (-x.astype(float)), 0)
        J[:, 1::2] = q * np.exp(s * w / 2) * r ** (-x.astype(float))
        a = self.side[1] / 1000
        S = np.where(self.k[:, 13] > 0, np.exp(-s * a / 2) + self.k[:, 13] * self.p / 15 * np.exp(s * a / 2), 0.0)
        return J, S

    def solve(self, r, most=30000, tol=1e-11, extra=2e-5):
        J, S = self.letters(r)
        J, S, n = J * (1 + extra), S * (1 + extra), len(self.states)
        V = np.zeros(n)
        for it in range(most):
            z = V[self.dst]
            N = np.zeros(n)
            for i in range(len(self.k)):
                np.maximum(N, np.where(self.here[i], np.bincount(self.src, weights=J[i][self.let] * z, minlength=n) + S[i], 0.0), out=N)
            done, V = np.abs(N - V).max(), N
            if done < tol * max(1.0, V.max()):
                return V
            if V.max() > 1e7:
                return None
        return None

    def growth(self, r, rounds=400, tol=1e-7):
        J, _S = self.letters(r)
        n, V, old = len(self.states), np.ones(len(self.states)), 0.0
        for it in range(rounds):
            z, N = V[self.dst], np.zeros(n)
            for i in range(len(self.k)):
                np.maximum(N, np.where(self.here[i], np.bincount(self.src, weights=J[i][self.let] * z, minlength=n), 0.0), out=N)
            g = N.max()
            V = N / g
            if abs(g - old) < tol:
                break
            old = g
        return g


def order_of(x):
    """the third number by class, in the order of the classes of verify.py"""
    v = [tuple(a) for a in x["displacements"]]
    o = os.path.join(HERE, "order_%s_%s.json" % (x["circuit"], x["basis"]))
    if os.path.exists(o):
        return json.load(open(o))["order"]
    return [[0, 0, 0]] * 6


def main(a):
    if a[1] == "kinds":
        return kinds(a[2], a[3], a[4])
    if a[1] == "best":
        T = Table(a[2], a[3], a[4], int(a[5]), order=order_of(json.load(open(a[2]))))
        g1 = T.growth(1.0)
        lo, hi = 0.05, 1.0
        if g1 < 1:
            while hi - lo > 0.0005:
                m = (lo + hi) / 2
                lo, hi = (lo, m) if T.growth(m, tol=1e-6) < 1 else (m, hi)
        print("%s p=%s s=%s K=%s: %d states, growth %.5f, least r %s" % (a[2], a[3], a[4], a[5], len(T.states), g1, "%.3f" % hi if g1 < 1 else "none"), flush=True)
        return 0
    if a[1] == "table":
        t, side = time.time(), int(a[8]) if len(a) > 8 else 0
        T = Table(a[2], a[3], a[4], int(a[6]), side, order=order_of(json.load(open(a[2]))))
        V = T.solve(float(a[5]))
        if V is None:
            print("no table for r = %s" % a[5])
            return 1
        x = T.x
        name = "%s %s, first side %d" % ({"ours": "circuit of the paper", "stim": "stim's rotated memory"}[x["circuit"]], x["basis"], side)
        out = {"name": name, "p": a[3], "s": a[4], "r": a[5], "K": int(a[6]), "displacements": x["displacements"], "axis": x["axis"], "direction": T.direction, "kinds": T.k.tolist(),
               "weights": T.W, "side_weights": T.side, "order": T.A, "C": "9.999", "table": [max(int(math.ceil(z * VF.V1)), 1) for z in V]}
        json.dump(out, open(a[7], "w", encoding="utf-8"))
        n, C = VF.check(a[7])                                                                  # the constant, rounded up
        out["C"] = "%.3f" % (math.ceil(float(C) * 1000 + 1e-6) / 1000)
        json.dump(out, open(a[7], "w", encoding="utf-8"))
        print("%s: %d states, largest V %.3f, C = %s; %.0f s" % (name, len(V), V.max(), out["C"], time.time() - t), flush=True)
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
