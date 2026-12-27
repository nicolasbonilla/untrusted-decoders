#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reach.py -- a decoder that reaches the limit of all decoders for about the price of matching: the exact odds of the two answers (full_odds.py) are only worked out for the few runs in which they matter.

    1  matching on the graph of the bit, with its doubt D for half the price of matching (quick_gap.py); D above `outer`: done
    2  the joint doubt J from two passes of matching with correlations (inner.py); |J| above `inner`: its sign is the answer
    3  the sign of the exact odds L

Every step but the first is taken by few runs, so the mean price falls towards that of matching as the error rate falls, while a run that takes all three costs milliseconds to seconds (full_odds.py).

This program counts errors on ordinary runs of the circuit, without the list of the proof and without any weighting, and the time of every step on one core.

Job task, kind "reach": tag, points [{code, d, T, basis, p, unit, limit_s, outer, inner}], workers, seed, block.
Output <tag>_reach.json: runs, errors of matching, of matching with correlations, of the sign of J (behind the outer check), of this decoder; seconds of each step.
"expected": the same four numbers with less scatter, and the sums of the squares for their errors.  A run that got its odds L errs with probability 1/(1 + exp|L|) if the decoder says what the odds say, and with
one minus this if it does not, whatever the truth was; the other runs are counted as they are.  "sure": |L| above which one width of the sum is enough (1: for the sign; None: always until two widths agree).
In runs with more than 1.4 times as many rounds as columns the sums go along time, and only faults near a line between the sides take part that costs at most "more" (10) more than the best one.
"programme", "widths", "tol": the prices of the sweep from a linear programme, its widths, and how near two of them must be (full_odds.py).

    python reach.py try '{"code": "stim", "d": 7, "T": 8, "basis": "Z", "p": 0.002}' 20000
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
import exact_draw as ED                                                              # noqa: E402
import full_odds as FO                                                               # noqa: E402
import inner as IN                                                                   # noqa: E402
import quick_gap as QG                                                               # noqa: E402

STEPS = ("matching", "doubt", "asked again", "joint", "odds", "correlated")


class Reach(object):
    def __init__(self, pt, outer=13.0, inner=4.0):
        import pymatching
        self.pt, self.M = pt, ED.Exact(pt)
        self.gap, self.joint, self.outer, self.inner = QG.Gap(self.M), IN.Inner(self.M), outer, inner
        self.long = pt["T"] - 1 > 1.4 * pt["d"]
        self.odds, self.more = FO.Full(self.M, pt, by_round=self.long), pt.get("more", 10.0 if self.long else 16.0)
        self.odds.programme = bool(pt.get("programme", False))
        self.kw = dict({"widths": tuple(pt["widths"])} if "widths" in pt else {}, **{k: pt[k] for k in ("tol",) if k in pt})
        self.corr = pymatching.Matching.from_detector_error_model(self.M.circuit.detector_error_model(decompose_errors=True), enable_correlations=True)
        self.force = QG.forced(self.M)

    def __call__(self, dets, sec=None, sure=1.0):
        """answers of matching, of the sign of J behind the outer check, of the sign of L behind both; numbers of runs that took each step; the seconds of the steps are added to `sec`.  self.asked: the runs that
        got their odds, and these"""
        g, n, clock = self.gap, len(dets), time.perf_counter
        sec = dict.fromkeys(STEPS, 0.0) if sec is None else sec
        t = clock()
        X = dets[:, g.bit]
        pairs, at = g.pairs(X)
        t1 = clock()
        D, side = g.doubts(pairs, at, self.outer)
        even = (X @ g.parity) & 1                                                     # the answer if the number of faults at side 1 is even
        one = even ^ side
        two, three = one.copy(), one.copy()
        t2 = clock()
        k = np.flatnonzero(D < self.outer)
        S = np.zeros((len(k), g.n + 1), dtype=np.uint8)
        S[:, :-1] = X[k]
        w = []
        for z in (0, 1):
            S[:, -1] = z
            w.append(self.force.decode_batch(S, return_weights=True)[1] if len(k) else np.zeros(0))
        D = w[1] - w[0]
        q = np.abs(D) < self.outer
        k, D = k[q], D[q]
        t3 = clock()
        if len(k):
            T = self.joint.weights(np.ascontiguousarray(dets[k]))
            J = (T[:, 1] - T[:, 0] + D) / 2
            two[k] = three[k] = even[k] ^ (J < 0)
        t4 = clock()
        q = k[np.abs(J) <= self.inner] if len(k) else k
        self.asked = q[:0], np.zeros(0)
        if len(q):
            L, err, _w = self.odds.limit(np.ascontiguousarray(dets[q]), sure=sure, more=self.more, **({"near": (2.1, 2.1)} if self.long else {}), **self.kw)
            ok = np.isfinite(L)
            three[q[ok]] = L[ok] < 0
            self.asked = q[ok], L[ok]
        t5 = clock()
        for a, x in zip(STEPS, (t1 - t, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
            sec[a] += x
        return one, two, three, (len(k), len(q))


_R = {}


def _block(a):
    pt, seed, shots = a
    key = json.dumps(pt, sort_keys=True)
    if key not in _R:
        _R.clear()
        _R[key] = Reach({k: v for k, v in pt.items() if k in ("code", "d", "T", "basis", "p", "unit", "more", "ends", "programme", "widths", "tol")}, pt.get("outer", 13.0), pt.get("inner", 4.0))
        s = _R[key].M.circuit.compile_detector_sampler(seed=seed + 10 ** 9).sample(pt.get("warm", 256), separate_observables=True)
        s = np.ascontiguousarray(np.asarray(s[0], dtype=np.uint8))                    # everything is compiled and warm before the clock runs
        _R[key](s)
        _R[key].odds.limit(s[:4], sure=1.0)
        _R[key].joint.weights(s[:4])
    R = _R[key]
    dets, obs = R.M.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    dets, obs = np.ascontiguousarray(np.asarray(dets, dtype=np.uint8)), np.asarray(obs, dtype=np.uint8)[:, 0]
    sec = dict.fromkeys(STEPS, 0.0)
    one, two, three, n = R(dets, sec, pt.get("sure", 1.0))
    t = time.perf_counter()
    c = np.asarray(R.corr.decode_batch(dets, enable_correlations=True), dtype=np.uint8)[:, 0]
    sec["correlated"] = time.perf_counter() - t
    e = [(x != obs) for x in (one, c, two, three)]
    k, L = R.asked
    q, x = 1 / (1 + np.exp(np.abs(L))), np.array(e, dtype=float)                       # what the odds expect of a run, in the place of what happened
    for i, a in enumerate((one, c, two, three)):
        x[i, k] = np.where((L < 0) == (a[k] != 0), q, 1 - q)
    more = [x.sum(axis=1).tolist(), (x @ x.T).tolist()]
    return shots, [int(x.sum()) for x in e], [int((e[i] & ~e[3]).sum()) for i in range(3)], [int((e[3] & ~e[i]).sum()) for i in range(3)], n, sec, more


def run(job, task, out_dir, log=print):
    t0, out = time.time(), []
    path = os.path.join(out_dir, "%s_reach.json" % task["tag"])
    workers, block = task.get("workers", 4), task.get("block", 20000)
    for i, pt in enumerate(task["points"]):
        t1, seeds = time.time(), iter(range(task["seed"] + 10 ** 7 * i, 1 << 60))
        r = {"runs": 0, "expected": np.zeros(4), "squares": np.zeros((4, 4)), "errors": np.zeros(4, dtype=np.int64), "worse than this": np.zeros(3, dtype=np.int64), "better than this": np.zeros(3, dtype=np.int64), "steps": np.zeros(2, dtype=np.int64), "seconds": dict.fromkeys(STEPS, 0.0)}
        with mp.get_context("spawn").Pool(workers) as pool:
            todo = []
            while True:
                while len(todo) < 2 * workers and time.time() - t1 < pt["limit_s"]:
                    todo.append(pool.apply_async(_block, ((pt, next(seeds), pt.get("block", block)),)))
                if not todo:
                    break
                n, e, a, b, k, sec, more = todo.pop(0).get()
                r["expected"] += more[0]
                r["squares"] += more[1]
                r["runs"] += n
                r["errors"] += e
                r["worse than this"] += a
                r["better than this"] += b
                r["steps"] += k
                for x, y in sec.items():
                    r["seconds"][x] += y
        n = r["runs"]
        rec = dict(pt, runs=n, seconds=r["seconds"], **{k: r[k].tolist() for k in ("errors", "worse than this", "better than this", "steps", "expected", "squares")})
        out.append(rec)
        json.dump({"decoders": ["matching", "correlated", "sign of J", "this decoder"], "points": out, "complete": i + 1 == len(task["points"]), "seconds": time.time() - t0}, open(path, "w", encoding="utf-8"), indent=1)
        log(line(rec))
    return {"files": [os.path.basename(path)]}


def line(r):
    n, e, us = r["runs"], r["errors"], {k: 1e6 * v / r["runs"] / r["T"] for k, v in r["seconds"].items()}
    own = sum(v for k, v in us.items() if k != "correlated")
    x, s = r["expected"], r["squares"]
    said = "expected %s; over this decoder %s" % (", ".join("%.1f(%.1f)" % (x[i], math.sqrt(s[i][i])) for i in range(4)), ", ".join("%.3f(%.3f)" % (x[i] / x[3], x[i] / x[3] * math.sqrt(max(
        0.0, s[i][i] / x[i] ** 2 + s[3][3] / x[3] ** 2 - 2 * s[i][3] / x[i] / x[3]))) for i in range(3))) if min(x) > 0 else ""
    return "d=%d T=%d p=%g: %d runs; errors: matching %d, correlated %d, sign of J %d, this decoder %d (%.3g +- %.1f%%); over this decoder %.3f, %.3f, %.3f; runs that asked for J %.2g, for L %.2g; us per round: %s; together %.2f, matching with correlations %.2f; %s" % (
        r["d"], r["T"], r["p"], n, *e, e[3] / n, 100 / math.sqrt(max(1, e[3])), *(x / max(1, e[3]) for x in e[:3]), r["steps"][0] / n, r["steps"][1] / n, ", ".join("%s %.2f" % (k, v) for k, v in us.items() if k != "correlated"), own, us["correlated"], said)


if __name__ == "__main__":
    pt = json.loads(sys.argv[2])
    a = _block((pt, 1, int(sys.argv[3])))
    print(line(dict(pt, runs=a[0], errors=a[1], steps=a[4], seconds=a[5], expected=a[6][0], squares=a[6][1])))
