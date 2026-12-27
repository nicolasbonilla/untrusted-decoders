#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
now_count.py -- one check and two checks at the noise of present machines, by plain counting: no draws, no weights, no fit.

Ordinary runs of a memory experiment.  Every run gets the gap D of matching (the events that decide the bit); where |D| is not above G it also gets the joint gap J (the events of both kinds), and every run the
answer of matching with correlations.  Stored are the runs with |D| <= G, with D, J (both for the bit 0), the true bit and the answer of correlated matching, and the errors of the others.  Everything that the
worst decoder and an all-knowing one can do behind one check or two, with any margins up to G, follows from these numbers.

    python now_count.py '{"code": "stim", "d": 5, "T": 6, "basis": "Z", "p": 0.005}' RUNS SEED OUT.npz
Job task, kind "now": tag, points [{"code", "d", "T", "basis", "p", "errors", "limit_s", "block"}], workers, seed.  A point ends after "errors" errors of matching or "limit_s" seconds.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import drawn_decoders as DD                                                          # noqa: E402
import exact_draw as ED                                                              # noqa: E402
import inner as IN                                                                   # noqa: E402
import quick_gap as QG                                                               # noqa: E402

G = 9.0
_K = {}


class Tools(object):
    def __init__(self, pt):
        self.M = ED.Exact(pt)
        self.forced, self.joint, self.both = QG.forced(self.M), IN.Inner(self.M), DD.Classical(self.M.circuit)

    def gap(self, dets):
        """D for the bit 0, and the bit that belongs to an even number of faults at side 1"""
        g = self.M.graph
        Z = np.zeros((len(dets), self.M.n + 1), dtype=np.uint8)
        Z[:, :-1] = dets[:, g.detectors]
        flip = ((Z[:, :-1] @ g.parity) & 1).astype(np.int64)
        w = []
        for z in (0, 1):
            Z[:, -1] = z
            w.append(self.forced.decode_batch(Z, return_weights=True)[1])
        D = np.where(flip == 0, 1, -1) * (w[1] - w[0])
        return np.where(np.abs(D) < 1e-6, 0.0, D), flip


def tools(pt):
    key = json.dumps({k: pt[k] for k in ("code", "d", "T", "basis", "p")}, sort_keys=True)
    if key not in _K:
        _K.clear()
        _K[key] = Tools(pt)
    return _K[key]


def failed(x, bit):
    """a gap for the bit 0 against the true bit; a tie counts half"""
    return 1.0 * (((x > 0) & (bit == 1)) | ((x < 0) & (bit == 0))) + 0.5 * (x == 0)


def piece(a):
    pt, seed = a
    A, t = tools(pt), time.time()
    bits, obs = A.M.circuit.compile_detector_sampler(seed=seed).sample(pt["block"], separate_observables=True)
    dets, obs = np.ascontiguousarray(bits.astype(np.uint8)), np.asarray(obs, dtype=np.uint8)[:, 0]
    D, flip = A.gap(dets)
    c = np.asarray(A.both.corr.decode_batch(dets, enable_correlations=True), dtype=np.uint8)[:, 0]
    far, k = failed(D, obs), np.flatnonzero(np.abs(D) <= G)
    J = A.joint.joint(np.ascontiguousarray(dets[k]), flip[k], D[k])[0] if len(k) else np.zeros(0)
    J = np.where(np.abs(J) < 1e-6, 0.0, J)
    return {"runs": len(dets), "matching": float(far.sum()), "matching far": float(far.sum() - far[k].sum()), "correlated": int((c != obs).sum()), "correlated far": int((c != obs).sum() - (c[k] != obs[k]).sum()),
            "D": D[k].astype(np.float32), "J": J.astype(np.float32), "bit": obs[k], "with": c[k], "seconds": time.time() - t}


def count(pt, seed, workers, log=print):
    pt = dict({"block": 5000, "errors": 3000, "limit_s": 600}, **pt)
    t, got, n = time.time(), [], 0
    with mp.get_context("spawn").Pool(workers) as pool:
        def todo():
            i = 0
            while time.time() - t < pt["limit_s"] and sum(r["matching"] for r in got) < pt["errors"]:
                yield pt, seed + i
                i += 1
        busy, it = [], todo()
        while True:
            while len(busy) < 2 * workers:
                a = next(it, None)
                if a is None:
                    break
                busy.append(pool.apply_async(piece, (a,)))
            if not busy:
                break
            got.append(busy.pop(0).get())
    z = {k: np.concatenate([r[k] for r in got]) for k in ("D", "J", "bit", "with")}
    z["piece"] = np.repeat(np.arange(len(got)), [len(r["D"]) for r in got]).astype(np.int32)
    z["table"] = np.array([[r[k] for k in ("runs", "matching", "matching far", "correlated", "correlated far")] for r in got], dtype=float)
    z["point"] = np.array(json.dumps(pt))
    s = z["table"].sum(axis=0)
    log("%s d %d p %g: %d runs, matching wrong %.1f, correlated %d, %d with both gaps, %.0f s" % (pt["code"], pt["d"], pt["p"], s[0], s[1], s[3], len(z["D"]), time.time() - t))
    return z


def run(job, task, out_dir, log=print):
    for i, pt in enumerate(task["points"]):
        z = count(pt, task["seed"] + 1000000 * i, task.get("workers", 4), log)
        np.savez_compressed(os.path.join(out_dir, "%s_now_%d.npz" % (task["tag"], i)), **z)
    return {"tag": task["tag"], "points": len(task["points"])}


if __name__ == "__main__":
    pt, runs, seed = json.loads(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    pt.setdefault("block", 2000)
    got = [piece((pt, seed + i)) for i in range(max(1, runs // pt["block"]))]
    z = {k: np.concatenate([r[k] for r in got]) for k in ("D", "J", "bit", "with")}
    print({k: sum(r[k] for r in got) for k in ("runs", "matching", "matching far", "correlated", "correlated far", "seconds")}, "both gaps", len(z["D"]))
    s = np.where(z["bit"] == 0, 1.0, -1.0)
    D, J, P, far = s * z["D"], s * z["J"], sum(r["matching"] for r in got), sum(r["matching far"] for r in got)
    lost = 1.0 * (J < 0) + 0.5 * (J == 0)
    print("sign of J behind %g: %.3f of matching" % (G, (far + lost.sum()) / P))
    for g in (1.0, 2.0, 3.0):
        print("g %g: one check worst %.3f, all-knowing %.3f; two checks worst %.3f, all-knowing %.3f, open %.4f" % (
            g, (P - (1.0 * (D < 0) + .5 * (D == 0)).sum() + (D <= g).sum()) / P, (P - (1.0 * (D < 0) + .5 * (D == 0)).sum() + (D < -g).sum()) / P,
            (far + (J <= g).sum()) / P, (far + (J < -g).sum()) / P, (np.abs(J) <= g).sum() / sum(r["runs"] for r in got)))
    if len(sys.argv) > 4:
        np.savez_compressed(sys.argv[4], point=np.array(json.dumps(pt)), **z)
