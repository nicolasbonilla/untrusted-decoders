#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_ways.py -- does the rule of dangerous_ways.py forbid a piece that a real wrong path has?

Shots are drawn on the graph of a finite experiment, all probabilities multiplied by P_SHOTS / P_WEIGHTS (the rule must hold for EVERY set of faults, and more
faults try more pieces).  For each shot the lightest explanation with the wrong answer is computed exactly, ties decided by the order of dangerous_ways.py
(whole-number weights 2^19 W + b); a simple path between the sides is taken from S + R_a, and every piece of up to K steps is looked up in the table of allowed
words:

    finite   the table made for the graph of this experiment, with its own weights;
    strip    the table of the endless strip, in which a way may only use rounds that the piece itself visits; the check then has the weights of the strip in every
             round, the first and the last ones included.  Also: every edge of the experiment is an edge of the strip, with a probability no larger.

A forbidden piece would be a mistake in the rule or in the program.  Control (the test must have power): with one half unit less room, or with ties decided the other
way round, pieces of two and more steps must be found forbidden.

    python check_ways.py finite|strip D T BASIS P_WEIGHTS P_SHOTS K UNIT SHOTS SEED
"""
import collections
import json
import sys

import numpy as np

import dangerous_ways as DW


class Lower(DW.Ways):
    """the control: the rule with less room than it may take, for pieces of two steps and more"""
    take = 0

    def way(self, x, y, s, lo, hi):
        z = super().way(x, y, s, lo, hi)
        if self.take and self.not_first:
            z = z - self.take
        self.not_first = True
        return z


def tables(h, E, q, unit, K, take=0):
    w = Lower(h, E, q, unit)
    w.take, w.not_first = take, False
    names = [set() for _ in range(K + 1)]
    for m, L in enumerate(w.words(K), start=1):
        names[m] = set(map(tuple, np.concatenate([L["i"], L["b"]], axis=1).tolist()))
    return w, names


def places(d, T, basis, p):
    """round and position in the round of every detector of the finite graph"""
    import explicit_bound as EB
    g = EB.circuit_graph(d, T, basis, p)
    import reopen as RO
    lat = RO.Lattice(d, T, basis)
    node_of = np.full(lat.nd, -1, dtype=np.int64)
    node_of[lat.det[lat.has]] = lat.has
    node = node_of[g.dets]
    return (node // lat.h) % (T + 1), node % lat.h


def main(a):
    import pymatching
    kind, d, T, basis, pw, ps, K, unit, shots, seed = a[1], int(a[2]), int(a[3]), a[4], float(a[5]), float(a[6]), int(a[7]), float(a[8]), int(a[9]), int(a[10])
    h, E, q = DW.finite_edges(d, T, basis, pw)
    q2 = np.minimum(q * ps / pw, 0.4)
    m, ends = len(q), [(int(x), int(y)) for x, y, _ in E]
    if kind == "finite":
        args = (h, E, q)
    else:
        H, F, f = DW.strip_edges(d, basis, pw, anywhere=True)
        args = (H, F, f)
        t, pos = places(d, T, basis, pw)
    w, ok = tables(*args, unit, K)
    ties = tables(*args, unit, K, 1)[1]
    less = tables(*args, unit, K, DW.ONE)[1]
    if kind == "finite":
        weight, order = w.W, w.b
        step = {(int(x), int(y), int(e)): n for n, (x, y, e) in enumerate(zip(w.tail, w.head, w.edge))}
    else:
        of = {(int(x), int(y), int(s)): n for n, (x, y, s) in enumerate(zip(w.tail, w.head, w.disp))}
        assert len(of) == w.k, "two edges with the same ends: stop"
        side, step, weight, order, larger = {h: H, h + 1: H + 1}, {}, np.zeros(m, dtype=np.int64), np.zeros(m, dtype=np.int64), 0
        for e, (x, y) in enumerate(ends):
            for u, v in ((x, y), (y, x)):
                if u == h + 1 or v == h:
                    continue
                dt = int(t[v] - t[u]) if u < h and v < h else 0
                n = of[side.get(u, int(pos[u]) if u < h else -1), side.get(v, int(pos[v]) if v < h else -1), dt]      # a missing edge would stop here
                step[u, v, e] = n
                weight[e], order[e] = w.W[w.edge[n]], w.b[w.edge[n]]
                larger += q[e] > f[w.edge[n]] * (1 + 1e-9)
        assert larger == 0, "an edge with a larger probability than in the strip: stop"
    rng, count, bad = np.random.default_rng(seed), collections.Counter(), collections.Counter()
    M, W = pymatching.Matching(), (weight << 19) + order                               # whole numbers below 2^24 are used as they are
    assert W.max() < 2 ** 24 - 2 and order.max() < 1 << 10
    for e, (x, y) in enumerate(ends):
        if y == h + 1:
            M.add_boundary_edge(x, fault_ids={e}, weight=float(W[e]), merge_strategy="disallow")
        else:
            M.add_edge(x, y, fault_ids={e}, weight=float(W[e]), merge_strategy="disallow")
    F = rng.random((shots, m)) < q2
    wrong = np.zeros((shots, h + 1), dtype=np.uint8)                                   # the last column: parity of the edges at the first side
    for e, (x, y) in enumerate(ends):
        for v in (x, y):
            if v <= h:
                wrong[:, v] ^= F[:, e]
    wrong[:, h] ^= 1
    R = M.decode_batch(wrong).astype(bool)
    for S, D in zip(F, F ^ R):
        near = collections.defaultdict(list)
        for e in np.flatnonzero(D):
            x, y = ends[e]
            near[x].append((y, e))
            near[y].append((x, e))
        back, line = {h: None}, collections.deque([h])                                 # breadth first from the first side to the last one
        while line and (h + 1) not in back:
            x = line.popleft()
            for y, e in near[x]:
                if y not in back:
                    back[y] = (x, e)
                    if y != h + 1:
                        line.append(y)
        assert (h + 1) in back, "no path between the sides: stop"
        path, y = [], h + 1
        while back[y] is not None:
            x, e = back[y]
            path.append((step[x, y, int(e)], int(S[e])))
            y = x
        path.reverse()
        count["paths"] += 1
        count["steps"] += len(path)
        for r in range(1, K + 1):
            for j in range(len(path) - r + 1):
                word = tuple(z[0] for z in path[j:j + r]) + tuple(z[1] for z in path[j:j + r])
                count["pieces"] += 1
                bad["rule"] += word not in ok[r]
                if r > 1:
                    bad["ties the other way"] += word not in ties[r]
                    bad["one unit less"] += word not in less[r]
    print(json.dumps({"kind": kind, "d": d, "T": T, "basis": basis, "p_weights": pw, "p_shots": ps, "K": K, "unit": unit, "seed": seed, **count,
                      "forbidden": {k: int(v) for k, v in bad.items()}}), flush=True)


if __name__ == "__main__":
    main(sys.argv)
