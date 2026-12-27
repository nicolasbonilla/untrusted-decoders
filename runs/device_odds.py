#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
device_odds.py -- the exact odds of the two answers (full_odds.py) for the public runs of a processor, with the noise model that was deposited with them.

A pack (device_pack.py) holds the events of an experiment, the answers, the answers of the deposited decoders and two noise models.  For every run: matching on the graph of the bit with its doubt D, the
joint doubt J (inner.py), and, where |J| is at most `inner`, the logarithm L of the odds of the two answers given all events, summed over the explanations of both answers by a sweep along time.  Of the
runs beyond, a share `beyond` gets L as well, to see that its sign is that of J there.

Job task, kind "device_odds": tag, packs [file names] or sources ["PATCH:BASIS:CYCLES"], prior ("rl" or "si"), half ("even", "odd" or "all"), inner, beyond, widths, tol, sure (a run with |L| above this at the
first width is not swept again), room (two to this many states), programme (true: the best prices for the bound of the sweep, full_odds.py), workers, limit_s, first, last (runs).
Output <tag>_<pack>.npz: run, truth, D, J, L with the sign of the bit (positive: bit 0 is the more likely one), err, width, and the answers of the deposited decoders.

    python device_odds.py try PACK.npz 20 [rl]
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


class _Count(object):
    def __init__(self, n):
        self.num_detectors = n


class Device(ED.Exact):
    """the model of exact_draw.py from a detector error model and the places of the detectors"""

    def __init__(self, text, places, extra=()):
        """extra: faults that are not in the text, (probability, events, flips the bit)"""
        import stim
        from one_kind_graph import Graph
        dem = stim.DetectorErrorModel(text)
        self.circuit, self.extra = _Count(dem.num_detectors), list(extra)
        g = Graph(dem)
        self.graph, self.n, self.m, self.p, self.w = g, g.n, g.m, g.p.astype(float), np.maximum(np.asarray(g.w, dtype=float), 1e-3)
        swap = lambda x: np.where(x == g.n + 1, g.n, np.where(x == g.n, g.n + 1, x))  # noqa: E731    here side 1 comes first
        self.u, self.v = swap(np.asarray(g.u)), swap(np.asarray(g.v))
        r, c, t = np.asarray(places, dtype=float).T
        self.place = np.stack([(r + c) / 2, (r - c) / 2, t], axis=1)                  # the checks lie on a grid turned by 45 degrees; neighbours are one apart
        self.build()


def pack(path, prior="rl"):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(bytes(z["metadata"]).decode("utf-8"))
    nd, n = len(z["places"]), int(meta["shots"])
    dets = np.unpackbits(z["detection_events"].reshape(n, -1), axis=1, bitorder="little")[:, :nd]
    flips = {k[5:]: (z[k].reshape(n, -1)[:, 0] & 1).astype(np.uint8) for k in z.files if k.startswith("pred_")}
    return {"meta": {k: meta[k] for k in ("basis", "rounds", "shots", "distance")}, "dets": dets, "truth": (z["obs_flips_actual"].reshape(n, -1)[:, 0] & 1).astype(np.uint8), "answers": flips,
            "model": Device(bytes(z["dem_" + prior]).decode("utf-8"), z["places"])}


class Odds(object):
    def __init__(self, model):
        self.M, self.gap, self.joint, self.full = model, QG.Gap(model), IN.Inner(model), FO.Full(model, {"code": "device"}, by_round=True)

    def doubts(self, dets):
        """D and J with the sign of the bit: positive if bit 0 is the more likely one"""
        g = self.gap
        S = dets[:, g.bit]
        D, side = g.doubts(*g.pairs(S))
        even = ((S @ g.parity) & 1).astype(np.int64)                                  # the bit if the number of faults at side 1 is even
        ask = np.flatnonzero(D < 0)                                                   # the quick way gave up: matching with either answer forced
        if len(ask):
            X = np.zeros((len(ask), self.M.n + 1), dtype=np.uint8)
            X[:, :-1] = S[ask]
            w = []
            for a in (0, 1):
                X[:, -1] = a
                w.append(self.M.match[0].decode_batch(X) @ self.M.w)
            D[ask], side[ask] = np.abs(w[1] - w[0]), (w[1] < w[0]).astype(np.int64)
        D = np.where(side ^ even, -1.0, 1.0) * D                                      # `side` is the parity that matching finds
        T = self.joint.weights(dets)
        J = (np.where(even == 0, 1, -1) * (T[:, 1] - T[:, 0]) + D) / 2
        return D.astype(float), J


def _work(a):
    path, prior, rows, widths, tol, most, end, sure, programme = a
    global _HERE
    if "_HERE" not in globals() or _HERE[0] != (path, prior):
        P = pack(path, prior)
        _HERE = ((path, prior), P, Odds(P["model"]))
    _k, P, O = _HERE
    if time.time() > end:
        return rows, None
    O.full.programme = programme
    L, err, last = O.full.limit(P["dets"][rows], widths=widths, tol=tol, most=most, near=None, sure=sure)
    return rows, (L, err, last)


def run(job, task, out_dir, log=print):
    t0 = time.time()
    end = t0 + float(task.get("limit_s", 1e9))
    workers, res = int(task.get("workers", 4)), []
    with mp.get_context("spawn").Pool(workers) as pool:
        for source in task.get("packs", []) + task.get("sources", []):
            path = source
            if not os.path.exists(path):                                              # PATCH:BASIS:CYCLES, fetched from the public record
                import device_proof as DP
                path = DP.device_file(source, log)
            if time.time() > end:
                log("%s: no time left" % source)
                continue
            P = pack(path, task.get("prior", "rl"))
            O = Odds(P["model"])
            n = P["meta"]["shots"]
            rows = np.arange(n)
            rows = rows[rows % 2 == {"even": 0, "odd": 1}[task["half"]]] if task.get("half", "all") != "all" else rows
            rows = rows[int(task.get("first", 0)):int(task.get("last", n))]
            D, J = O.doubts(P["dets"][rows])
            rng = np.random.default_rng(int(task.get("seed", 1)))
            on = (np.abs(J) <= task.get("inner", 6.0)) | (rng.random(len(rows)) < task.get("beyond", 0.0))
            pick = np.flatnonzero(on)
            pick = pick[rng.permutation(len(pick))]                                   # in any order, so that a part is a fair part ...
            near = float(task.get("near", 4.5))                                       # ... of the runs with |J| <= near, which come first, then of the others
            pick = np.concatenate([pick[np.abs(J[pick]) <= near], pick[np.abs(J[pick]) > near]])
            L, err, last = np.full(len(rows), np.nan), np.full(len(rows), np.nan), np.zeros(len(rows))
            at = {int(r): i for i, r in enumerate(rows)}
            size = int(task.get("size", 8))
            todo = [(path, task.get("prior", "rl"), rows[pick[k:k + size]], tuple(task.get("widths", (9.0, 11.0, 13.0))), task.get("tol", 0.1), 1 << int(task.get("room", 19)), end, task.get("sure"), bool(task.get("programme", False))) for k in range(0, len(pick), size)]
            done, shown = 0, time.time()
            name = os.path.splitext(os.path.basename(path))[0]

            def save():
                np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (task["tag"], name)), run=rows, truth=P["truth"][rows], D=D.astype(np.float32), J=J.astype(np.float32), L=L.astype(np.float32),
                                    err=err.astype(np.float32), width=last.astype(np.float32), chosen=on, meta=np.array(json.dumps(P["meta"])), **{"pred_" + k: v[rows] for k, v in P["answers"].items()})
            for r, x in pool.imap_unordered(_work, todo):
                if x is None:
                    continue
                i = np.array([at[int(q)] for q in r])
                L[i], err[i], last[i] = x
                done += len(r)
                if time.time() - shown > 600:
                    shown = time.time()
                    save()
                    log("  %s: %d of %d runs, %.0f s" % (name, done, len(pick), time.time() - t0))
            save()
            X = np.where(np.isfinite(L), L, J)
            wrong = lambda y: int(((y < 0) != (P["truth"][rows] == 1)).sum())         # noqa: E731
            res.append({"pack": name, "runs": len(rows), "chosen": len(pick), "with the odds": int(np.isfinite(L).sum()), "seconds": time.time() - t0, "matching": wrong(D), "joint": wrong(J), "odds": wrong(X),
                        "deposited": {k: int((v[rows] != P["truth"][rows]).sum()) for k, v in P["answers"].items()}})
            log("%s: %d runs, %d of %d with the odds, %.0f s; errors: matching %d, sign of J %d, sign of the odds (J beyond) %d; deposited: %s" % (
                name, len(rows), int(np.isfinite(L).sum()), len(pick), time.time() - t0, wrong(D), wrong(J), wrong(X), ", ".join("%s %d" % (k, int((v[rows] != P["truth"][rows]).sum())) for k, v in P["answers"].items())))
    return {"tag": task["tag"], "prior": task.get("prior", "rl"), "half": task.get("half", "all"), "packs": res}


if __name__ == "__main__":
    if sys.argv[1:2] == ["try"]:
        P = pack(sys.argv[2], sys.argv[4] if len(sys.argv) > 4 else "rl")
        O = Odds(P["model"])
        print(P["meta"], "%d detectors, %d faults, %.1f events per run" % (O.full.nd, O.full.N, P["dets"].sum(1).mean()), flush=True)
        t = time.time()
        k = 5000
        D, J = O.doubts(P["dets"][:k])
        x = P["truth"][:k]
        print("%d runs, %.1f s: errors of matching %d, of the sign of J %d, deposited %s" % (k, time.time() - t, ((D < 0) != (x == 1)).sum(), ((J < 0) != (x == 1)).sum(), {a: int((b[:k] != x).sum()) for a, b in P["answers"].items()}), flush=True)
        print("share of the runs with |J| <= 2, 4, 6, 8: %s" % np.round([(np.abs(J) <= z).mean() for z in (2, 4, 6, 8)], 3), flush=True)
        o = np.flatnonzero(np.abs(J) <= 6)[:int(sys.argv[3])]
        O.full.sums(P["dets"][o[:1]], 5.0, most=1 << 19, near=None)
        for i in o:
            out = []
            for by in (True, False):
                O.full.by_round = by
                for w in (7.0, 9.0, 11.0, 13.0):
                    t = time.time()
                    L, top = O.full.sums(P["dets"][i:i + 1], w, most=1 << 19, near=None)
                    out.append("%g: %.2f (%d, %.1f s)" % (w, L[0], top[0], time.time() - t))
                    if time.time() - t > 15:
                        break
                out.append("||")
            print("bit %d D %.2f J %.2f | %s" % (x[i], D[i], J[i], " ".join(out)), flush=True)
