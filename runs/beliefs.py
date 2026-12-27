#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
beliefs.py -- one and the same run, checked with different tables of fault probabilities.  The theorem on long codes says that the errors of the worst and of the
best decoder behind the check, W and B, keep W B = P^2 whatever the check believes about the noise; a wrong table raises P, the error of the lightest explanation.
Here the runs of a real processor are judged with weights ln[(1 - p) / p] that do not depend on the run, from

  rl     the optimized model of the record                         pij, un, si   its other models (from correlations of the events; not informed about the machine)
  day    the optimized model of ANOTHER sample in time             x4, x16       the optimized model with the odds of every edge multiplied by exp(u ln F), u uniform in [-1, 1]
  one    the same weight for every edge: the check knows the graph and nothing else (whole numbers; D lives on a lattice)

For every table the two lightest explanations, one with each answer (weighted_guard.py), and D = difference of their weights, positive if the lighter one is right.
Stored per experiment: histograms of D in ten blocks of runs, bins of 1/64 from -16 to 16 (first and last bin: all beyond), D = 0 apart, whole numbers apart.

Job task, kind "beliefs": sources ("g72:SAMPLE:PATCH:BASIS:CYCLES" or "PATCH:BASIS:CYCLES" of the larger processor), shots, workers, tag, limit_s, seed.
"""
from __future__ import annotations

import json
import os
import struct
import time
import zlib

import numpy as np

import proofgraph as PG
import weighted_guard as WG

PER, CLIP, BLOCKS, FLOOR = 64, 16, 10, 0.02
HERE = os.path.dirname(os.path.abspath(__file__))


def model(spec, which):
    """one noise model of the smaller processor, read by itself"""
    import device_pack as DV
    x = json.load(open(os.path.join(HERE, "g72_models.json")))
    m, crc, c, u, lo = x["experiments"][spec][which]
    r = DV.Remote(x["url"])
    if r.size != x["size"]:
        raise SystemExit("the archive has another size than the list says: stop")
    h = r._range(lo, min(lo + c + 2048, r.size))
    n, e = struct.unpack("<HH", h[26:30])
    if h[:4] != b"PK\x03\x04" or not h[30:30 + n].decode("utf-8").endswith("/error_model.dem"):
        raise SystemExit("the model of %s is not where the list says: stop" % spec)
    y = h[30 + n + e:30 + n + e + c]
    y = zlib.decompress(y, -15) if m == 8 else y
    if len(y) != u or zlib.crc32(y) != crc:
        raise SystemExit("the model of %s does not have its checksum: stop" % spec)
    return y.decode()


def usable(text):
    """flattened, no mechanism above 0.49, none of probability zero"""
    import records as RC
    text, n = RC.capped(RC.flat(text))
    keep = [x for x in text.splitlines() if not (x.startswith("error(") and float(x[6:x.index(")")]) <= 1e-12)]
    return "\n".join(keep), n


def signed(W, ev, obs):
    g = W.g
    R = W.lightest(ev)
    a = g.answer(R)
    F = W.forced(ev, 1 - a)
    if not g.explains(R, ev).all() or not g.explains(F, ev).all() or (g.answer(F) != 1 - a).any():
        raise SystemExit("an explanation without the wanted answer: stop")
    gap = (F * W.w).sum(axis=1) - (R * W.w).sum(axis=1)
    if gap.min() < -1e-2:
        raise SystemExit("the lightest explanation is not the lightest (%.3g): stop" % gap.min())
    gap = np.maximum(gap, 0.0)
    return np.where(a == obs, gap, -gap), a


def pack(D, blocks):
    """(histograms, counts of D = 0, counts of whole numbers -16..16) in ten blocks"""
    n = 2 * CLIP * PER
    H, zero, whole = np.zeros((BLOCKS, n), np.int32), np.zeros(BLOCKS, np.int32), np.zeros((BLOCKS, 2 * CLIP + 1), np.int32)
    k = np.rint(D)
    isw = (np.abs(D - k) < 1e-6) & (np.abs(k) <= CLIP)
    for b in range(BLOCKS):
        x = D[blocks == b]
        z = np.abs(x) < 1e-6
        zero[b] = z.sum()
        H[b] = np.bincount(np.clip(np.floor((x[~z] + CLIP) * PER), 0, n - 1).astype(np.int64), minlength=n)
        whole[b] = np.bincount((k[(blocks == b) & isw] + CLIP).astype(np.int64), minlength=2 * CLIP + 1)
    return H, zero, whole


def one(spec, task, limit, log=print):
    import certified as CT
    if time.time() - CT._t0() > limit:
        return None
    t0, shots = time.time(), int(task.get("shots", 50000))
    G, note = {}, {}
    if spec.startswith("g72:"):
        import records as RC
        ex, key = RC.Record(spec, lambda *_: None, shots), spec[4:]
        s, rest = key.split(":", 1)
        texts = {"pij": lambda: model(key, "pij"), "un": lambda: model(key, "un"), "day": lambda: model("%02d:%s" % ((int(s) + 17) % 35, rest), "rl")}
    else:
        import device_proof as DP
        ex = DP.Experiment(spec, lambda *_: None)
        texts = {"si": lambda: ex.priors["si"]}
    g = ex.g
    n = min(shots, len(ex.obs))
    for name, get in texts.items():
        text, cut = usable(get())
        try:
            G[name] = (PG.Graph.from_dem(text), None)
            note[name] = {"capped": cut, "edges": G[name][0].m}
        except SystemExit as exc:                                           # a model that is no graph with two sides: told, not hidden
            note[name] = {"capped": cut, "not usable": str(exc)}
    rng = np.random.default_rng([int(task["seed"]), zlib.crc32(spec.encode())])
    u = rng.uniform(-1, 1, g.m)
    G["rl"] = (g, None)
    for name, F in (("x4", 4.0), ("x16", 16.0)):
        G[name] = (g, np.maximum(g.w - np.log(F) * u, FLOOR))
    G["one"] = (g, np.ones(g.m))
    names, out, blocks = [k for k in ("rl", "pij", "un", "si", "day", "x4", "x16", "one") if k in G], {}, np.arange(n) % BLOCKS
    batch, rec = int(task.get("batch", 2000)), {"source": spec, "d": ex.d, "T": ex.T, "basis": ex.basis, "shots": n, "edges": g.m, "models": note, "seconds": {}, "wrong": {}}
    keep = {}
    for name in names:
        t1, (h, w) = time.time(), G[name]
        W, D = WG.Weighted(h, w), []
        for a in range(0, n, batch):
            D.append(signed(W, ex.dets[a:a + batch][:n - a][:, h.dets], ex.obs[a:a + batch][:n - a])[0])
        D = np.concatenate(D)
        keep[name] = D
        H, zero, whole = pack(D, blocks)
        out["H_" + name], out["zero_" + name], out["whole_" + name] = H, zero, whole
        rec["wrong"][name], rec["seconds"][name] = float((D < 0).sum() + 0.5 * (np.abs(D) < 1e-6).sum()), round(time.time() - t1, 1)
    rec["all_seconds"] = round(time.time() - t0, 1)
    return rec, out, keep


def _child(a):
    spec, task, out_dir, limit = a
    try:
        r = one(spec, task, limit)
        if r is None:
            return spec, None, None
        name = spec.replace(":", "_")
        np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (task["tag"], name)), **r[1])
        return spec, r[0], None
    except BaseException as exc:
        return spec, None, repr(exc)


def run(job, task, out_dir, log=print):
    import certified as CT
    import multiprocessing as mp
    tag, limit = task["tag"], min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    out = {"tag": tag, "experiments": [], "not_done": [], "stopped": []}
    CT._t0()
    with mp.get_context(task.get("start", "fork")).Pool(int(task.get("workers", 4)), maxtasksperchild=1) as pool:
        for spec, rec, bad in pool.imap_unordered(_child, [(x, task, out_dir, limit) for x in task["sources"]], chunksize=1):
            if bad:
                log("STOPPED %s: %s" % (spec, bad))
                out["stopped"].append([spec, bad])
                continue
            if rec is None:
                out["not_done"].append(spec)
                continue
            out["experiments"].append(rec)
            log("%s: %d runs, %.0f s, seconds per table %r, models %r" % (spec, rec["shots"], rec["all_seconds"], rec["seconds"], rec["models"]))
            with open(os.path.join(out_dir, "%s_beliefs.json" % tag), "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
    return {"tag": tag, "kind": "beliefs", "done": len(out["experiments"]), "not_done": out["not_done"], "stopped": out["stopped"]}
