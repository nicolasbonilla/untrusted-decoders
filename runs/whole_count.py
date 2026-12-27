#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
whole_count.py -- all errors of a released network that no check holds, counted on ordinary runs of the circuit.

drawn_decoders.py finds the errors of a network in runs whose gap D is at most 20.  A network errs beyond that as well, in runs of which matching is sure.  Here ordinary runs are sampled, without any list.
quick_gap.py gives the gap D of every run for little more than the price of matching.  The network is asked in every run with D <= `full`; above, in a part exp(-fall (D - full)) of the runs, drawn at random, and
each of these counts for 1 / part.  Runs with D >= G are left out, so that the count is a lower limit; how many errors lie there is read off the way they fall with D.

A run enters with the gap of matching, positive if matching is right.  Everything that a network does here is what its public program does (pipeline.py), in front of plain matching.

    python whole_count.py try '{"code": "ours", "d": 9, "T": 9, "basis": "X", "p": 0.001, "unit": 0.5, "G": 30, "full": 8, "fall": 0.2}' 20000
Job task, kind "whole": tag, nets, points [{code, d, T, basis, p, unit, G, full, fall, limit_s, shots (most)}], workers, seed, block, torch.
Output <tag>_whole.json: runs, errors of matching in all of them, `seen` [[D in units of 1/2 (floor), 1 if matching errs], runs] below G, and for every decoder `table` [[D in units of 1/2 (floor), wrong], runs asked, sum of
the weights, sum of their squares]; <tag>_whole_<point>.npz: the runs that a network lost although D >= 8, with their events.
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
import quick_gap as QG                                                               # noqa: E402

_W = {}


def _block(a):
    """a worker: runs with their gap; those that the network is to be asked in, with their events"""
    pt, seed, shots = a
    key = json.dumps(pt, sort_keys=True)
    if key not in _W:
        import pymatching
        _W.clear()
        M = ED.Exact(pt)
        _W[key] = M, QG.Gap(M), pymatching.Matching.from_detector_error_model(M.circuit.detector_error_model(decompose_errors=True), enable_correlations=True)
    M, gap, corr = _W[key]
    dets, obs = M.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    dets, obs = np.asarray(dets, dtype=np.uint8), np.asarray(obs, dtype=np.uint8)[:, 0]
    said, D = gap(dets, pt["G"])
    bad = (said != obs)
    share = np.where(D <= pt["full"], 1.0, np.exp(-pt["fall"] * np.maximum(D - pt["full"], 0.0)))
    share[D >= pt["G"]] = 0.0
    k = np.flatnonzero(np.random.default_rng(seed + 10 ** 12).random(shots) < share)
    near = D < pt["G"]
    u, c = np.unique(np.stack([np.floor(2 * D[near]).astype(np.int64), bad[near].astype(np.int64)]), axis=1, return_counts=True)
    E = np.ascontiguousarray(dets[k])
    w = np.asarray(corr.decode_batch(E, enable_correlations=True), dtype=np.uint8)[:, 0] ^ obs[k] if len(k) else np.zeros(0, np.uint8)
    return {"shots": shots, "matching": int(bad.sum()), "seen": [(int(x), int(y), int(m)) for x, y, m in zip(u[0], u[1], c)], "D": D[k].astype(np.float32), "bad": bad[k], "weight": 1 / share[k],
            "dets": np.packbits(E, axis=1), "obs": obs[k], "correlated": w}


def run(job, task, out_dir, log=print):
    from drawn_decoders import Network
    t0, res = time.time(), []
    path = os.path.join(out_dir, "%s_whole.json" % task["tag"])
    workers = task.get("workers", 4)
    for z, pt in enumerate(task["points"]):
        t1 = time.time()
        model = ED.Exact(pt)
        nd = model.circuit.num_detectors
        nets = {name: Network(name, model.circuit, pt["d"], pt["T"], pt["basis"], torch=task.get("torch", True), log=log) for name in pt.get("nets", task["nets"])}
        del model
        n = {"runs": 0, "matching": 0, "asked": 0}
        seen, H, lost, spent = {}, {}, [], 0.0
        seeds = iter(range(task["seed"] + 10 ** 7 * z, 1 << 60))
        with mp.get_context("spawn").Pool(workers) as pool:
            todo, sent = [], 0
            while True:
                while len(todo) < 2 * workers and time.time() - t1 < pt["limit_s"] and sent < pt.get("shots", 1 << 60):
                    b = pt.get("block", task.get("block", 20000))
                    todo.append(pool.apply_async(_block, ((pt, next(seeds), b),)))
                    sent += b
                if not todo:
                    break
                q = todo.pop(0).get()
                n["runs"] += q["shots"]
                n["matching"] += q["matching"]
                n["asked"] += len(q["D"])
                for x, y, m in q["seen"]:
                    seen[x, y] = seen.get((x, y), 0) + m
                if not len(q["D"]):
                    continue
                t2 = time.time()
                dets = np.unpackbits(q["dets"], axis=1, count=nd)
                w = {"correlated": q["correlated"]}
                for name, net in nets.items():
                    w[name] = net(np.ascontiguousarray(dets)) ^ q["obs"]
                spent += time.time() - t2
                D = np.where(q["bad"], -q["D"], q["D"])
                b = np.floor(2 * D).astype(np.int64)
                for name, e in w.items():
                    t = H.setdefault(name, {})
                    for wrong in (0, 1):
                        k = np.flatnonzero(e == wrong)
                        u, at = np.unique(b[k], return_inverse=True)
                        for x, m, s, v in zip(u.tolist(), np.bincount(at), np.bincount(at, weights=q["weight"][k]), np.bincount(at, weights=q["weight"][k] ** 2)):
                            o = t.setdefault((x, wrong), [0, 0.0, 0.0])
                            o[0] += int(m)
                            o[1] += float(s)
                            o[2] += float(v)
                e = np.stack([w[name] for name in nets]) if nets else np.zeros((0, len(D)), np.uint8)
                k = np.flatnonzero(e.any(axis=0) & (D >= 8))
                if len(k) and sum(len(x["D"]) for x in lost) < 20000:
                    lost.append({"D": D[k].astype(np.float32), "weight": q["weight"][k], "dets": q["dets"][k], "obs": q["obs"][k], "wrong": e[:, k].T, "correlated": w["correlated"][k]})
        rec = dict(pt, **n, seen=[[x, y, m] for (x, y), m in sorted(seen.items())], decoders={name: [[x, y] + v for (x, y), v in sorted(t.items())] for name, t in H.items()},
                   precision={k: v.first for k, v in nets.items()}, seconds=time.time() - t1, seconds_networks=spent)
        res.append(rec)
        json.dump({"bin": 0.5, "points": res, "complete": z + 1 == len(task["points"]), "seconds": time.time() - t0}, open(path, "w", encoding="utf-8"))
        if lost:
            np.savez_compressed(os.path.join(out_dir, "%s_whole_%d.npz" % (task["tag"], z)), point=json.dumps(pt), nets=list(nets), detectors=nd, runs=n["runs"], **{k: np.concatenate([x[k] for x in lost]) for k in lost[0]})
        log(line(rec))
    return {"files": [os.path.basename(path)] + sorted(f for f in os.listdir(out_dir) if f.startswith(task["tag"] + "_whole_"))}


def line(r):
    out = []
    for name, t in r["decoders"].items():
        x = [v for v in t if v[1] == 1]
        out.append("%s %.0f(%.0f) from %d" % (name, sum(v[3] for v in x), math.sqrt(sum(v[4] for v in x)), sum(v[2] for v in x)))
    return "whole d=%d T=%d p=%g: %d runs, asked in %d; errors: matching %d; with D < %g: %s; %.0f s, networks %.0f s" % (
        r["d"], r["T"], r["p"], r["runs"], r["asked"], r["matching"], r["G"], ", ".join(out), r["seconds"], r["seconds_networks"])


if __name__ == "__main__":
    pt = json.loads(sys.argv[2])
    _block((pt, 1, 200))
    t = time.perf_counter()
    a = _block((pt, 2, int(sys.argv[3])))
    t = time.perf_counter() - t
    print("%d runs, matching errs in %d, asked in %d; %.1f microseconds for a run on one core" % (a["shots"], a["matching"], len(a["D"]), 1e6 * t / a["shots"]))
