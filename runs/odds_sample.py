#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
odds_sample.py -- the whole law of the odds D of the right answer: D = (weight of the lightest explanation with the wrong answer) - (weight of the
lightest one with the right answer), in nats, real weights ln((1-p)/p).  A histogram of D near zero holds everything that the price of an
untrusted decoder depends on: wrong answers of matching (D < 0), harm of a liar behind a check with margin g (0 < D < g), benefit of a perfect
adviser (-g < D < 0), the slope of the mirror symmetry f(-x) = exp(-a x) f(x), and the even part of the law.

Circuits: "own", the memory circuit of the study with its 25 numbers; "stim", the standard rotated memory circuit of stim with one number for
all faults.  Shots come from the circuit itself.

Job task, kind "odds": tag, points [[noise, d, T, basis, p, shots], ...], workers, seed, limit_s.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time

import numpy as np

STEP, REACH = 0.125, 16.0
BINS = int(round(2 * REACH / STEP))


class Point(object):
    def __init__(self, noise, d, T, basis, p):
        import pymatching
        import stim
        import common as K
        import proofgraph as PG
        if noise == "own":
            self.circuit = K.World(d, basis, p, T, with_matcher=False).circuit
        elif noise == "stim":
            self.circuit = stim.Circuit.generated("surface_code:rotated_memory_" + basis.lower(), distance=d, rounds=T, after_clifford_depolarization=p,
                                                  before_measure_flip_probability=p, after_reset_flip_probability=p, before_round_data_depolarization=p)
        else:
            raise SystemExit("unknown noise " + noise)
        self.g = g = PG.Graph.from_dem(str(self.circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened()))
        if g.faults["two_edges_or_more"] or g.faults["not_one_edge_with_its_observable"]:
            raise SystemExit("a mechanism is not one edge of the graph: stop")
        w = np.log((1 - g.p) / g.p)
        self.two = pymatching.Matching()                                               # answer forced by the parity at the side S1
        for e, (x, y) in enumerate(zip(g.a.tolist(), g.b.tolist())):
            if x >= g.n:
                x, y = y, x
            if y == g.S0:
                self.two.add_boundary_edge(x, weight=float(w[e]), merge_strategy="disallow")
            else:
                self.two.add_edge(x, g.n if y == g.S1 else y, weight=float(w[e]), merge_strategy="disallow")

    def count(self, shots, seed):
        det, obs = self.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
        x = np.zeros((shots, self.g.n + 1), dtype=np.uint8)
        x[:, :self.g.n] = det[:, self.g.dets]
        t, w = obs[:, 0].astype(np.int64), []
        for side in (0, 1):
            x[:, self.g.n] = side
            w.append(self.two.decode_batch(x, return_weights=True)[1])
        w, r = np.stack(w, axis=1), np.arange(shots)
        D = w[r, 1 - t] - w[r, t]
        zero = int((np.abs(D) < 1e-9).sum())
        k = np.clip(np.floor((D + REACH) / STEP).astype(np.int64) + 1, 0, BINS + 1)
        h = np.bincount(k, minlength=BINS + 2)
        v = np.clip(D, -60, 60)
        return h, zero, int((D < 0).sum()), float(v.sum()), float((v * v).sum())


_P = {}


def _work(a):
    i, point, shots, seed = a
    key = tuple(point[:5])
    if key not in _P:
        _P.clear()
        _P[key] = Point(*point[:5])
    t = time.time()
    h, zero, wrong, s1, s2 = _P[key].count(shots, seed)
    return i, shots, h.tolist(), zero, wrong, s1, s2, time.time() - t


def run(job, task, out_dir, log=print):
    chunk, t0 = task.get("chunk", 20000), time.time()
    limit = task.get("limit_s", 36000)
    todo, seed = [], task["seed"]
    need = [int(np.ceil(pt[5] / chunk)) for pt in task["points"]]
    for c in range(max(need)):                                                          # all points advance together
        for i, _pt in enumerate(task["points"]):
            if c < need[i]:
                todo.append((c / need[i], i, seed + 1000000 * i + c))
    todo.sort()
    jobs = [(i, task["points"][i], chunk, s) for _f, i, s in todo]
    res = [{"noise": pt[0], "d": pt[1], "T": pt[2], "basis": pt[3], "p": pt[4], "shots": 0, "hist": [0] * (BINS + 2), "zero": 0, "wrong": 0, "sum": 0.0, "sum2": 0.0,
            "core_seconds": 0.0} for pt in task["points"]]
    path = os.path.join(out_dir, "%s_odds.json" % task["tag"])

    def save(end):
        json.dump({"step": STEP, "reach": REACH, "bins": "0: D < -reach; k: [-reach + (k-1) step, + step); last: beyond", "points": res, "seconds": time.time() - t0,
                   "complete": end}, open(path, "w", encoding="utf-8"))
    last, done = time.time(), 0
    with mp.get_context("spawn").Pool(task.get("workers", 4)) as pool:
        for i, n, h, zero, wrong, s1, s2, sec in pool.imap_unordered(_work, jobs):
            r = res[i]
            r["shots"] += n; r["zero"] += zero; r["wrong"] += wrong; r["sum"] += s1; r["sum2"] += s2; r["core_seconds"] += sec
            r["hist"] = [a + b for a, b in zip(r["hist"], h)]
            done += 1
            if time.time() - last > 120:
                save(False); last = time.time()
                log("odds: %d of %d pieces, %.0f s" % (done, len(jobs), time.time() - t0))
            if time.time() - t0 > limit:
                log("odds: time is up after %d of %d pieces" % (done, len(jobs)))
                pool.terminate()
                break
    save(done == len(jobs))
    return path
