#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
margin_sample.py -- the worst decoder behind the check with margin g, SAMPLED on the circuits whose bound is computed by dangerous_paths.py, with
the same weights of the check (whole multiples of UNIT nats).  A shot counts for the margin g if the lightest explanation with the wrong
answer weighs at most g more than the lightest one with the right answer: a decoder that knows the faults and always tries the wrong answer
is wrong on exactly these shots, and no decoder behind the check is wrong on more.  Shots come from the circuit itself.

Most shots need one matching only.  If the lightest explanation R of the events weighs less than (D - g)/2, D the lightest path between the
sides, then no explanation with the other answer is within g of it: a path P between the sides that lowers or keeps the weight up to g has
weight at least D, so its part in R weighs at least (D - g)/2.

Job task, kind "margin": tag, points [[d, T, basis, p, shots], ...], unit, workers, seed, limit_s.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time

import numpy as np

MARGINS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)


class Point(object):
    def __init__(self, d, T, basis, p, unit):
        import pymatching
        import common as K
        import proofgraph as PG
        self.circuit = K.World(d, basis, p, T, with_matcher=False).circuit
        self.g = g = PG.Graph.from_dem(str(self.circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened()))
        if g.faults["two_edges_or_more"] or g.faults["not_one_edge_with_its_observable"]:
            raise SystemExit("a mechanism is not one edge of the graph: stop")
        self.unit = unit
        self.W = np.maximum(np.rint(np.log((1 - g.p) / g.p) / unit).astype(np.int64), 1)
        self.two, self.one = pymatching.Matching(), pymatching.Matching()              # answer forced by the parity at S1; answer free
        for e, (x, y) in enumerate(zip(g.a.tolist(), g.b.tolist())):
            if x >= g.n:
                x, y = y, x
            w = float(self.W[e])
            if y == g.S0:
                self.two.add_boundary_edge(x, weight=w, merge_strategy="disallow")
                self.one.add_boundary_edge(x, weight=w, merge_strategy="disallow")
            elif y == g.S1:
                self.two.add_edge(x, g.n, weight=w, merge_strategy="disallow")
                self.one.add_edge(x, g.n, weight=w, fault_ids=0, merge_strategy="disallow")
            else:
                self.two.add_edge(x, y, weight=w, merge_strategy="disallow")
                self.one.add_edge(x, y, weight=w, merge_strategy="disallow")
        self.one.set_boundary_nodes({g.n})
        x = np.zeros((1, g.n + 1), dtype=np.uint8)
        x[0, g.n] = 1
        self.D = int(round(float(self.two.decode_batch(x, return_weights=True)[1][0])))
        self.k = np.array([int(np.floor(m / unit + 1e-9)) for m in MARGINS])
        if self.D <= self.k[-1]:
            raise SystemExit("a path without any event is within the margin")

    def count(self, shots, seed, everything=False):
        """-> worst decoder for every margin, matching wrong, ties, shots that needed both matchings"""
        det, obs = self.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
        x = np.zeros((shots, self.g.n + 1), dtype=np.uint8)
        x[:, :self.g.n] = det[:, self.g.dets]
        truth = obs[:, 0].astype(np.int64)
        ans, w0 = self.one.decode_batch(x, return_weights=True)
        w0 = np.rint(w0).astype(np.int64)
        easy = 2 * w0 < self.D - self.k[-1]
        if everything:
            easy[:] = False
        bad = easy & (ans[:, 0].astype(np.int64) != truth)
        worst = np.full(len(self.k), int(bad.sum()), dtype=np.int64)
        wrong, ties = int(bad.sum()), 0
        h = np.flatnonzero(~easy)
        if len(h):
            w = []
            for side in (0, 1):
                x[:, self.g.n] = side
                w.append(np.rint(self.two.decode_batch(x[h], return_weights=True)[1]).astype(np.int64))
            w, r, t = np.stack(w, axis=1), np.arange(len(h)), truth[h]
            if (w.min(axis=1) != w0[h]).any():
                raise SystemExit("the two matchings and the free one do not agree: stop")
            more = w[r, 1 - t] - w[r, t]
            worst += (more[:, None] <= self.k[None, :]).sum(axis=0)
            wrong += int((more < 0).sum())
            ties += int((more == 0).sum())
        return worst, wrong, ties, len(h)


_P = {}


def _work(a):
    i, point, unit, shots, seed = a
    key = tuple(point[:4])
    if key not in _P:
        _P.clear()
        _P[key] = Point(point[0], point[1], point[2], point[3], unit)
    t = time.time()
    worst, wrong, ties, hard = _P[key].count(shots, seed)
    return i, shots, worst.tolist(), wrong, ties, hard, time.time() - t


def run(job, task, out_dir, log=print):
    unit, chunk, t0 = task["unit"], task.get("chunk", 50000), time.time()
    limit = task.get("limit_s", 36000)
    todo, seed = [], task["seed"]
    most = max(int(np.ceil(pt[4] / chunk)) for pt in task["points"])
    for c in range(most):                                                              # all points advance together
        for i, pt in enumerate(task["points"]):
            n = int(np.ceil(pt[4] / chunk))
            if c < n:
                todo.append((c / n, i, seed + 1000000 * i + c))
    todo.sort()
    jobs = [(i, task["points"][i], unit, chunk, s) for _f, i, s in todo]
    res = [{"d": pt[0], "T": pt[1], "basis": pt[2], "p": pt[3], "unit": unit, "shots": 0, "worst": [0] * len(MARGINS), "wrong": 0, "ties": 0, "both_matchings": 0,
            "core_seconds": 0.0} for pt in task["points"]]
    path = os.path.join(out_dir, "%s_margin.json" % task["tag"])

    def save(end):
        json.dump({"margins": MARGINS, "points": res, "seconds": time.time() - t0, "complete": end}, open(path, "w", encoding="utf-8"), indent=1)
    with mp.get_context("spawn").Pool(task.get("workers", 4)) as pool:
        last, done = time.time(), 0
        for i, n, worst, wrong, ties, hard, sec in pool.imap_unordered(_work, jobs, chunksize=1):
            r = res[i]
            r["shots"] += n
            r["worst"] = [x + y for x, y in zip(r["worst"], worst)]
            r["wrong"] += wrong
            r["ties"] += ties
            r["both_matchings"] += hard
            r["core_seconds"] += sec
            done += 1
            if time.time() - last > 300:
                save(False)
                last = time.time()
                log("margin %s: %d of %d parts, %.0f s" % (task["tag"], done, len(jobs), time.time() - t0))
            if time.time() - t0 > limit:
                pool.terminate()
                break
    save(done == len(jobs))
    for r in res:
        log("margin d=%d T=%d %s p=%g: %d shots, matching wrong %d (ties %d), worst decoder at 0, 1, 3, 6: %d %d %d %d; %.0f core seconds" % (
            r["d"], r["T"], r["basis"], r["p"], r["shots"], r["wrong"], r["ties"], r["worst"][0], r["worst"][2], r["worst"][6], r["worst"][10], r["core_seconds"]))
    return {"tag": task["tag"], "kind": "margin", "complete": done == len(jobs), "seconds": time.time() - t0}
