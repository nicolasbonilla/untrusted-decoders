#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frame.py -- a released pre-decoder on the data of a real processor, the same shots in two frames.

    c + 1 layers   c cycles of the device plus the final measurement of the data qubits: what the network saw in its training;
    c layers       the final measurement of the data dropped, as in the published evaluation arXiv:2609.04557 (their program, read as
                   text: 'final data-basis layer ... dropped'), and with it the other kind of checks of the last cycle.
Everything else is the same in both: the runner, the network, the orientation (the memory basis of the experiment, transposition), the
matching with the weights of uniform circuit noise of strength 0.001.  Per shot: the answer of the released pipeline and the one of plain
matching.  The comparison with the published outcomes shot by shot is made afterwards by processors/frame_read.py.

Task fields: sources ("PATCH:BASIS:CYCLES"), shots, batch, model, tag, limit_s.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

import common as K
import certified as CT
import device_proof as DP
from common import E, M, P

P_MATCHING = 0.001


class Frame(object):
    def __init__(self, ex, layers):
        self.ex, self.layers = ex, int(layers)
        d, T, basis = ex.d, ex.T, ex.basis
        self.w = K.World(d, basis, P_MATCHING, T=self.layers)
        lay = self.w.layout
        self.n_std = int(self.w.mechs.num_detectors)
        self.k = self.w.matcher.num_detectors
        dq = np.asarray(ex.meta["data_qubit_coords"], dtype=float)
        cx, cy = (dq[:, 0].min() + dq[:, 0].max()) / 2, (dq[:, 1].min() + dq[:, 1].max()) / 2
        X = (ex.place[:, 0] - cx) + (ex.place[:, 1] - cy)
        Y = (ex.place[:, 0] - cx) - (ex.place[:, 1] - cy)
        t = ex.place[:, 2]
        first = {(float(a), float(b)) for a, b, r in zip(X, Y, t) if r == 0}
        own = np.array([(float(a), float(b)) in first for a, b in zip(X, Y)])
        if self.layers == T + 1:
            drop = np.zeros(len(t), dtype=bool)
        elif self.layers == T:
            drop = (t == T) | ((t == T - 1) & ~own)
        else:
            raise SystemExit("a frame has c or c + 1 layers")
        a, b, c, e = DP.SYM["tr"]
        where = {(int(x) - d, int(y) - d, int(r)): i for i, (x, y, r) in enumerate(zip(lay["x"], lay["y"], lay["round"]))}
        self.m = np.array([-1 if q else where.get((int(round(a * u + b * v)), int(round(c * u + e * v)), int(r)), -2) for u, v, r, q in zip(X, Y, t, drop)], dtype=np.int64)
        good = self.m >= 0
        if (self.m == -2).any() or len(set(self.m[good].tolist())) != int(good.sum()):
            raise SystemExit("the checks of the device do not fall onto the ones of the standard experiment: stop")
        if (lay["kind"][self.m[good & own]] != (0 if basis == "X" else 1)).any():
            raise SystemExit("the kinds of checks do not agree: stop")
        # the standard experiment has (d*d - 1)/2 detectors of the other kind in its last, noise-free layer, which the device cannot
        # show, and as many that no fault can light (its own readout after that layer): these stay dark
        if self.layers == T + 1 and (not good.all() or self.n_std - len(good) != d * d - 1):
            raise SystemExit("the frame with all layers is not complete: stop")
        self.good, self.dropped = good, int(drop.sum())

    def standard(self, dets):
        s = np.zeros((len(dets), self.n_std), dtype=np.uint8)
        s[:, self.m[self.good]] = dets[:, self.good]
        return s

    def match(self, x):
        return np.asarray(self.w.matcher.decode_batch(np.ascontiguousarray(x[:, :self.k].astype(np.uint8))))[:, 0].astype(np.uint8)


def one(spec, task, net, out_dir, limit, log=print):
    if time.time() - CT._t0() > limit:
        return None
    t0, tag, batch = time.time(), task["tag"], int(task.get("batch", 250))
    ex = DP.Experiment(spec, log)
    n = min(int(task.get("shots", 50000)), len(ex.obs))
    frames = {"c1": Frame(ex, ex.T + 1), "c": Frame(ex, ex.T)}
    fwd, _exact, finfo = CT._forward(task, net, ex.d, log)
    parts, done, sec = [], 0, 0.0
    for s in range(0, n, batch):
        if time.time() - CT._t0() > limit:
            log("%s cut by the clock after %d of %d shots" % (spec, s, n))
            break
        dets = ex.dets[s:s + batch][:n - s]
        o = {"obs": ex.obs[s:s + batch][:n - s].astype(np.uint8)}
        for name, f in frames.items():
            x = f.standard(dets)
            t1 = time.time()
            enc = E.encode(x, ex.d, f.layers, ex.basis)
            dec = fwd(enc)[0]
            sec += time.time() - t1
            if not parts and int((P.threshold(M.forward(net, enc[:2])) != dec[:2]).sum()):
                raise SystemExit("the pass of the run does not reproduce the numpy pass: stop")
            pre, res = P.postprocess(x, dec, ex.d, f.layers, ex.basis)
            pre = np.asarray(pre).reshape(-1).astype(np.uint8)
            o["released_" + name] = (pre ^ f.match(res)) & 1
            o["plain_" + name] = f.match(x) & 1
            o["pre_" + name] = pre & 1
            o["left_" + name] = res.sum(axis=1).astype(np.int16)
        parts.append(o)
        done += len(dets)
    if not parts:
        return None
    a = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    err = {k: int((a[k] != a["obs"]).sum()) for k in a if k.startswith(("released", "plain"))}
    rec = {"source": spec, "sha256": hashlib.sha256(open(ex.path, "rb").read()).hexdigest(), "d": ex.d, "cycles": ex.T, "basis": ex.basis, "shots": done, "errors": err,
           "detectors_dropped": {k: f.dropped for k, f in frames.items()}, "events_dropped_per_shot": float(ex.dets[:done][:, ~frames["c"].good].sum(axis=1).mean()),
           "matching_weights": "uniform circuit noise %g" % P_MATCHING, "forward": finfo, "seconds": time.time() - t0, "network_seconds": sec}
    np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (tag, spec.replace(":", "_"))), **a)
    log("%s %s: %d shots, %.0f s (network %.0f): errors %r" % (tag, spec, done, rec["seconds"], sec, err))
    return rec


def run(job, task, out_dir, log=print):
    tag, model = task["tag"], task.get("model", job["model"])
    net = K.load_net(model)
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    out = {"tag": tag, "model": model, "net_sha256": getattr(net, "sha256", None), "experiments": [], "not_done": []}
    for spec in task["sources"]:
        rec = one(spec, task, net, out_dir, limit, log)
        (out["experiments"] if rec is not None else out["not_done"]).append(rec if rec is not None else spec)
        with open(os.path.join(out_dir, "%s_frame.json" % tag), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return out
