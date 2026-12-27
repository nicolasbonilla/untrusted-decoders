#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
proofgraph.py -- the proof between neighbours on ANY decoding graph with two sides: from a detector error model (text), or from
the graph of one of our simulated experiments.

    Graph.from_dem(text)          every 'error(p) D.. L.. ^ D..' line; pieces separated by ^ are edges, as their authors decompose them
    g.correction(ev)              a lightest explanation of the events (weights of the error model), as a set of edges
    g.forced(ev, answer)          the lightest explanation that gives a wanted answer: with it, ANY answer can be put to the proof,
                                  also one of a decoder that returns nothing but the answer
    g.other_edges(R)              least number of edges outside R on a path between the sides; a proof exists iff 2 * that >= d
    g.rounds(R)                   least r for which two sweeps of r rounds between neighbours find the numbers (99 = none tried did)
    g.check(phi, R)               the check itself: one round

THE PROOF (a corollary of Theorem 4): numbers phi on the checks, 0 on S0 and d on S1, equal across every edge of
the correction R and different by at most 2 across every other edge.  They exist -> a wrong answer needs at least d/2 faults on one
path between the sides, whatever decoder made R.
"""
from __future__ import annotations

import re

import numpy as np
import pymatching

BIG = 10000
LADDER = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48)


def parse_dem(text):
    """(number of detectors, list of (probability, [pieces]), coordinates); a piece = (tuple of detectors, observable bit)"""
    out, coords, nd = [], {}, 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("error("):
            m = re.match(r"error\(([^)]*)\)\s*(.*)$", line)
            p, pieces = float(m.group(1)), []
            for part in m.group(2).split("^"):
                ds, ob = [], 0
                for tok in part.split():
                    if tok[0] == "D":
                        ds.append(int(tok[1:]))
                    elif tok[0] == "L":
                        if tok != "L0":
                            raise SystemExit("more than one observable: stop")
                        ob ^= 1
                    else:
                        raise SystemExit("unknown target %r" % tok)
                pieces.append((tuple(sorted(ds)), ob))
                nd = max([nd] + [k + 1 for k in ds])
            out.append((p, pieces))
        elif line.startswith("detector"):
            m = re.match(r"detector(?:\(([^)]*)\))?\s+D(\d+)$", line)
            if not m:
                raise SystemExit("cannot read %r" % line[:60])
            k = int(m.group(2))
            coords[k] = tuple(float(x) for x in m.group(1).split(",")) if m.group(1) else ()
            nd = max(nd, k + 1)
        elif line.startswith("logical_observable"):
            continue
        else:
            raise SystemExit("unknown line %r: this reader wants a flat model" % line[:60])
    return nd, out, coords


class Graph(object):
    """The component of a decoding graph that carries the observable."""

    def __init__(self, nd, edge, faults=None):
        """edge: dict (u, v) with v = -1 for a boundary edge -> [probability, observable bit]; faults: list of whole mechanisms"""
        self.nd = nd
        # component of the observable
        parent = list(range(nd))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for (u, v) in edge:
            if v >= 0:
                parent[root(u)] = root(v)
        carry = {root(u) for (u, v), (_p, ob) in edge.items() if ob}
        if len(carry) != 1:
            raise SystemExit("the observable lives on %d components: stop" % len(carry))
        carry = carry.pop()
        self.dets = np.array([i for i in range(nd) if root(i) == carry], dtype=np.int64)
        pos = np.full(nd, -1, dtype=np.int64)
        pos[self.dets] = np.arange(len(self.dets))
        self.pos, self.n = pos, len(self.dets)
        E = [(int(pos[u]), int(pos[v]) if v >= 0 else -1, p, ob) for (u, v), (p, ob) in sorted(edge.items()) if pos[u] >= 0]
        self.m = len(E)
        self.p = np.array([e[2] for e in E])
        self.par = np.array([e[3] for e in E], dtype=np.uint8)
        self.w = np.log((1 - self.p) / self.p)
        if (self.w <= 0).any():
            raise SystemExit("an edge is more likely than not: stop")
        # a label for every check such that the observable of an edge is the sum of the labels of its ends; the sides have label 0, 1
        adj = [[] for _ in range(self.n)]
        for k, (u, v, _p, ob) in enumerate(E):
            if v >= 0:
                adj[u].append((v, ob))
                adj[v].append((u, ob))
        lab = np.full(self.n, -1, dtype=np.int64)
        lab[0] = 0
        todo = [0]
        while todo:
            i = todo.pop()
            for j, ob in adj[i]:
                if lab[j] < 0:
                    lab[j] = lab[i] ^ ob
                    todo.append(j)
                elif lab[j] != lab[i] ^ ob:
                    raise SystemExit("a closed path flips the observable: this graph has no two sides: stop")
        if (lab < 0).any():
            raise SystemExit("the component is not connected without the boundary: stop")
        self.lab = lab.astype(np.uint8)
        self.S0, self.S1 = self.n, self.n + 1
        self.a = np.array([e[0] for e in E], dtype=np.int64)
        self.b = np.array([e[1] if e[1] >= 0 else (self.S1 if (lab[e[0]] ^ e[3]) else self.S0) for e in E], dtype=np.int64)
        if not (self.b == self.S0).any() or not (self.b == self.S1).any():
            raise SystemExit("one of the two sides is missing: stop")
        inc = [[] for _ in range(self.n + 2)]
        for e in range(self.m):
            inc[int(self.a[e])].append((int(self.b[e]), e))
            inc[int(self.b[e])].append((int(self.a[e]), e))
        deg = max(len(x) for x in inc[:self.n])
        self.nb = np.full((self.n, deg), self.S0, dtype=np.int64)
        self.ed = np.full((self.n, deg), self.m, dtype=np.int64)            # edge m = padding with an infinite cost
        for i in range(self.n):
            for k, (j, e) in enumerate(inc[i]):
                self.nb[i, k], self.ed[i, k] = j, e
        self.n1 = np.array([j for j, _e in inc[self.S1]], dtype=np.int64)
        self.e1 = np.array([e for _j, e in inc[self.S1]], dtype=np.int64)
        c = self.other_all(np.zeros((1, self.m), dtype=np.uint8))[0]
        self.d = int(c[self.S1])
        self.col = np.minimum(c, self.d).astype(np.int16)
        if int(np.abs(self.col[self.a].astype(int) - self.col[self.b].astype(int)).max()) > 1:
            raise SystemExit("an edge moves by more than one column: stop")
        # every single mechanism must be at most ONE edge here, with its observable: otherwise 'edges' does not mean 'faults'
        self.faults = {"mechanisms": 0, "not_one_edge_with_its_observable": 0, "two_edges_or_more": 0}
        if faults is not None:
            key = {(int(u), int(v)): int(ob) for u, v, _p, ob in E}
            for dets, ob in faults:
                own = tuple(int(pos[k]) for k in dets if pos[k] >= 0)
                own = tuple(sorted(own))
                k = own if len(own) == 2 else ((own[0], -1) if len(own) == 1 else None)
                self.faults["mechanisms"] += 1
                if len(own) > 2:
                    self.faults["two_edges_or_more"] += 1
                if (not own and ob) or (own and (k is None or key.get(k) != ob)):
                    self.faults["not_one_edge_with_its_observable"] += 1
        self.match = self._matcher(self.w, True)
        self.free_side = None

    @classmethod
    def from_dem(cls, text):
        nd, errs, coords = parse_dem(text)
        edge, faults = {}, []
        for p, pieces in errs:
            tot, ob = {}, 0
            for ds, o in pieces:
                if len(ds) == 0 or len(ds) > 2:
                    raise SystemExit("a piece with %d detectors: this is not a graph: stop" % len(ds))
                k = ds if len(ds) == 2 else (ds[0], -1)
                if k in edge:
                    q, o2 = edge[k]
                    if o2 != o:
                        raise SystemExit("two edges with the same ends and different observables: stop")
                    edge[k] = [q * (1 - p) + p * (1 - q), o]
                else:
                    edge[k] = [p, o]
                for x in ds:
                    tot[x] = tot.get(x, 0) ^ 1
                ob ^= o
            faults.append((tuple(sorted(k for k, v in tot.items() if v)), ob))
        g = cls(nd, edge, faults)
        g.coords = coords
        return g

    def _matcher(self, w, ids):
        m = pymatching.Matching()
        for e in range(self.m):
            f = {e} if ids else ({0} if self.par[e] else set())
            if self.b[e] >= self.n:
                m.add_boundary_edge(int(self.a[e]), fault_ids=f, weight=float(w[e]), merge_strategy="smallest-weight")
            else:
                m.add_edge(int(self.a[e]), int(self.b[e]), fault_ids=f, weight=float(w[e]), merge_strategy="smallest-weight")
        return m

    def _full(self, R):
        R = np.asarray(R, dtype=np.uint8)
        if R.shape[1] < self.m:
            R = np.concatenate([R, np.zeros((len(R), self.m - R.shape[1]), dtype=np.uint8)], axis=1)
        return R

    def correction(self, ev):
        k = self.match.num_detectors
        if k < self.n and ev[:, k:].any():
            raise SystemExit("an event on a check without edges: stop")
        return self._full(self.match.decode_batch(np.ascontiguousarray(ev[:, :k].astype(np.uint8))))

    def forced(self, ev, ans, unit=False):
        """lightest explanation of the events with the wanted answer: side S1 becomes a check that must see the right parity"""
        if self.free_side is None:
            self.free_side = {}
        if unit not in self.free_side:
            w = np.ones(self.m) if unit else self.w
            m = pymatching.Matching()
            for e in range(self.m):
                if self.b[e] == self.S0:
                    m.add_boundary_edge(int(self.a[e]), fault_ids={e}, weight=float(w[e]), merge_strategy="smallest-weight")
                else:
                    j = self.n if self.b[e] == self.S1 else int(self.b[e])
                    m.add_edge(int(self.a[e]), j, fault_ids={e}, weight=float(w[e]), merge_strategy="smallest-weight")
            self.free_side[unit] = m
        m = self.free_side[unit]
        # answer = (edges into S1, mod 2) + (labels of the events, mod 2)
        need = (np.asarray(ans, dtype=np.int64) + ev.astype(np.int64) @ self.lab.astype(np.int64)) & 1
        s = np.concatenate([ev.astype(np.uint8), need[:, None].astype(np.uint8)], axis=1)
        return self._full(m.decode_batch(np.ascontiguousarray(s)))

    def set_list(self, edges):
        """the edges that a first stage can put on its list; prepares the matching in which the listed ones are free.  Every such edge
        is cut in three pieces of weight 1/4, 1/2, 1/4; listing it puts an event on both new checks, and then using it costs as much
        as not using it.  The edge is used exactly when its first piece is used."""
        self.listable = np.asarray(edges, dtype=np.int64)
        cut = np.full(self.m, -1, dtype=np.int64)
        cut[self.listable] = np.arange(len(self.listable))
        m = pymatching.Matching()

        def add(a, c, w, fid):
            if c >= self.n and c in (self.S0, self.S1):
                m.add_boundary_edge(int(a), fault_ids=fid, weight=float(w), merge_strategy="smallest-weight")
            else:
                m.add_edge(int(a), int(c), fault_ids=fid, weight=float(w), merge_strategy="smallest-weight")
        off = self.n + 2
        for e in range(self.m):
            a, c, w, k = int(self.a[e]), int(self.b[e]), float(self.w[e]), int(cut[e])
            if k < 0:
                add(a, c, w, {e})
            else:
                x, y = off + 2 * k, off + 2 * k + 1
                add(a, x, w / 4.0, {e})
                m.add_edge(x, y, fault_ids=set(), weight=w / 2.0, merge_strategy="smallest-weight")
                add(y, c, w / 4.0, set())
        self.free = m

    def with_list(self, ev, listed):
        """lightest explanation of the events with the listed edges free; listed: (shots, number of listable edges) 0/1"""
        S = np.zeros((len(ev), self.n + 2 + 2 * len(self.listable)), dtype=np.uint8)
        S[:, :self.n] = ev
        S[:, self.n + 2::2] = listed
        S[:, self.n + 3::2] = listed
        return self._full(self.free.decode_batch(np.ascontiguousarray(S[:, :self.free.num_detectors])))

    def unit(self, ev):
        """an explanation with the fewest faults: its answer always has a proof"""
        if not hasattr(self, "unit_match"):
            self.unit_match = self._matcher(np.ones(self.m), True)
        return self._full(self.unit_match.decode_batch(np.ascontiguousarray(ev[:, :self.unit_match.num_detectors].astype(np.uint8))))

    def events(self, R):
        x = np.zeros((self.n + 2, len(R)), dtype=np.int64)
        for ends in (self.a, self.b):
            np.add.at(x, ends, R.T.astype(np.int64))
        return (x[:self.n].T & 1).astype(np.uint8)

    def answer(self, R):
        return (R.astype(np.int64) @ self.par.astype(np.int64) & 1).astype(np.uint8)

    def cost(self, R):
        return R @ self.w

    def explains(self, R, ev):
        return (self.events(R) == ev).all(axis=1)

    # ------------------------------------------------------------------------------------------- the exact criterion and the sweeps
    def _costs(self, R, unit):
        c = np.where(R > 0, 0, unit).astype(np.int16)
        c = np.concatenate([c, np.full((len(R), 1), BIG, dtype=np.int16)], axis=1)
        return c[:, self.ed]                                                # (B, n, degree)

    def other_all(self, R, rounds=100000):
        """least number of edges outside R from S0 to every check and to S1"""
        C = self._costs(R, 1)
        phi = np.full((len(R), self.n + 2), BIG, dtype=np.int16)
        phi[:, self.S0] = 0
        for _ in range(rounds):
            new = np.minimum(phi[:, :self.n], (phi[:, self.nb] + C).min(axis=2))
            if np.array_equal(new, phi[:, :self.n]):
                break
            phi[:, :self.n] = new
        phi[:, self.S1] = (phi[:, self.n1] + np.where(R[:, self.e1] > 0, 0, 1)).min(axis=1)
        return phi

    def other_edges(self, R):
        return self.other_all(R)[:, self.S1].astype(np.int32)

    def check(self, phi, R):
        dif = np.abs(phi[:, self.a].astype(np.int32) - phi[:, self.b].astype(np.int32))
        return np.where(R > 0, dif == 0, dif <= 2).all(axis=1) & (phi[:, self.S0] == 0) & (phi[:, self.S1] == self.d)

    def sweeps(self, R, r, up=None, done=0):
        """numbers after two sweeps of r rounds each; `up` = state of the first sweep after `done` rounds"""
        C = self._costs(R, 2)
        if up is None:
            up = np.full((len(R), self.n + 2), -BIG, dtype=np.int16)
            up[:, self.S1] = self.d
        for _ in range(done, r):
            up[:, :self.n] = np.maximum(up[:, :self.n], np.maximum(up[:, self.nb].astype(np.int32) - C, -BIG).max(axis=2).astype(np.int16))
        phi = np.maximum(up, self.col)
        phi[:, self.S0], phi[:, self.S1] = 0, self.d
        for _ in range(r):
            phi[:, :self.n] = np.minimum(phi[:, :self.n], (phi[:, self.nb] + C).min(axis=2))
        return phi, up

    def rounds(self, R, ladder=LADDER):
        """least r of the ladder for which the sweeps of r rounds find a proof; 99 = none of them"""
        out = np.full(len(R), 99, dtype=np.int16)
        idx, up, done = np.arange(len(R)), None, 0
        for r in ladder:
            if not len(idx):
                break
            phi, up = self.sweeps(R[idx], r, up, done)
            done = r
            ok = self.check(phi, R[idx])
            out[idx[ok]] = r
            idx, up = idx[~ok], up[~ok]
        return out
