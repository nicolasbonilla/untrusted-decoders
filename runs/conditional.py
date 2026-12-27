#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
conditional.py -- the proof between neighbours and the guarded decoder with weights that depend on the shot through the OTHER kind of
checks.  Plan and guesses: log, 2026-12-23 22:19 UTC (first version: processors/device_conditional.py).

The rule (numbers 0 on one side, D on the other, equal across the correction, different by at most 2 w(e) elsewhere) holds for any
positive weights, so also for weights chosen shot by shot from something known that is not on the path.  Here:
  1. the events of the other kind of checks are matched on their own graph: set of edges F';
  2. a mechanism i that contains the edge e of the graph of the observable has, after that, the probability
         p_i                      if it does not touch the other kind,
         SURE * p_i / P(f)        if its piece f of the other kind is in F'  (several pieces: all in F', and P of the whole set),
         MISS * p_i               if it is not;
     the probability of e is their combination, its weight log((1 - p) / p), at least FLOOR;
  3. in those weights: least weight D of a path between the sides, lightest explanation with each answer, proof of each.
The lightest explanation always has a proof (theorem; checked on every shot, the job stops otherwise).  GUARD of an answer v: keep it
if it is the one of the lightest explanation or if the lightest explanation with v has a proof; else give the lightest one's.  So two
arrays per rule decide the guard of ANY decoder afterwards: a0 (answer of the lightest) and both (the other one has a proof too).

MARGIN (log, 2026-12-23 23:39 UTC): an answer that is not the lightest one's is kept only if it has a proof AND the difference of the two
weights is at most g.  Stored per shot for any later rule: both weights (gap), least weight outside each explanation on a path between the
sides (flood).  B(g), W(g): errors of the best and of the worst possible answerer under the guard; no decoder enters.

Job task, kind "conditional": sources (as in device_proof.py, or the other public records of records.py), shots, workers, tag, limit_s, seed.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import pymatching
import scipy.sparse as sp

import proofgraph as PG
import weighted_guard as WG

SURE, MISS, FLOOR, TOP = 0.9, 0.1, 0.02, 0.49
MARGIN = 3.0                                                               # fixed on the 13-cycle Willow shots before any other data
TOL = 1e-6


class Conditional(object):
    def __init__(self, g, dem):
        self.g = g
        _nd, errs, _c = PG.parse_dem(dem)
        own = {(int(g.a[e]), int(g.b[e]) if g.b[e] < g.n else -1): e for e in range(g.m)}
        own.update({(b, a): e for (a, b), e in list(own.items()) if b >= 0})
        other, mech = {}, []
        for p, pieces in errs:
            mine, bit, fs = set(), 0, []
            for ds, ob in pieces:                                           # pieces on the graph of the observable add up to one edge
                if g.pos[ds[0]] >= 0:
                    mine ^= {int(g.pos[k]) for k in ds}
                    bit ^= ob
                else:
                    if ob:
                        raise SystemExit("the observable on the other kind of checks: stop")
                    fs.append(other.setdefault(ds, len(other)))
            e = -1
            if mine:
                k = tuple(sorted(mine))
                e = own.get(k if len(k) == 2 else (k[0], -1), -1) if len(k) <= 2 else -1
                if e < 0 or int(g.par[e]) != bit:
                    raise SystemExit("a mechanism is not one edge of the graph of the observable: stop")
            elif bit:
                raise SystemExit("a mechanism flips the observable without events on its graph: stop")
            odd = [f for f in set(fs) if fs.count(f) % 2]
            mech.append((p, e, tuple(sorted(odd))))
        self.nf = len(other)
        x = np.ones(self.nf)
        for p, _e, fs in mech:
            for f in fs:
                x[f] *= 1 - 2 * p
        self.pf = (1 - x) / 2
        # matching of the other kind of checks
        self.odets = np.array(sorted({k for ds in other for k in ds}), dtype=np.int64)
        opos = {int(k): i for i, k in enumerate(self.odets)}
        self.m2 = pymatching.Matching()
        for ds, f in other.items():
            w = float(np.log((1 - self.pf[f]) / self.pf[f]))
            if len(ds) == 2:
                self.m2.add_edge(opos[ds[0]], opos[ds[1]], fault_ids={f}, weight=w)
            else:
                self.m2.add_boundary_edge(opos[ds[0]], fault_ids={f}, weight=w)
        # log factors
        sig, tot = {}, {}
        for p, _e, fs in mech:
            if fs:
                sig.setdefault(fs, len(sig))
                tot[fs] = tot.get(fs, 0.0) + p
        self.sig = sorted(sig, key=sig.get)
        base = np.zeros(g.m)
        rows, cols, vals = [], [], []
        for p, e, fs in mech:
            if e < 0:
                continue
            if not fs:
                base[e] += np.log(1 - 2 * p)
                continue
            away = np.log(1 - 2 * MISS * p)
            base[e] += away
            P = self.pf[fs[0]] if len(fs) == 1 else tot[fs] + float(np.prod([self.pf[f] for f in fs]))
            q = min(TOP, SURE * p / P)
            rows.append(sig[fs])
            cols.append(e)
            vals.append(np.log(1 - 2 * q) - away)
        self.base = base
        self.delta = sp.csr_matrix((vals, (rows, cols)), shape=(len(sig), g.m))
        self.many = np.array([len(fs) > 1 for fs in self.sig])
        self.count = {"mechanisms": len(mech), "on_the_graph": sum(1 for _p, e, _f in mech if e >= 0), "with_other_kind": sum(1 for _p, e, f in mech if e >= 0 and f),
                      "with_two_or_more_other_pieces": sum(1 for _p, e, f in mech if e >= 0 and len(f) > 1)}
        # check matrix of the graph of the observable with S1 as one more check
        r = np.concatenate([g.a, np.where(g.b == g.S1, g.n, g.b)])
        c = np.concatenate([np.arange(g.m)] * 2)
        k = r < g.n + 1
        k[g.m:] &= g.b != g.S0
        self.H = sp.csc_matrix((np.ones(int(k.sum()), dtype=np.uint8), (r[k], c[k])), shape=(g.n + 1, g.m))
        W = WG.Weighted(g)
        self.src, self.dst, self.e, self.start = W.src, W.dst, W.e, W.start

    def other_kind(self, dets):
        s = dets[:, self.odets].astype(np.uint8)
        k = self.m2.num_detectors
        F = np.asarray(self.m2.decode_batch(np.ascontiguousarray(s[:, :k])), dtype=np.uint8)
        return np.concatenate([F, np.zeros((len(F), self.nf - F.shape[1]), dtype=np.uint8)], axis=1) if F.shape[1] < self.nf else F

    def weights(self, dets):
        F = self.other_kind(dets)
        S = np.ones((len(F), len(self.sig)), dtype=np.float64)
        for j, fs in enumerate(self.sig):
            for f in fs:
                S[:, j] *= F[:, f]
        x = np.exp(np.minimum(self.base[None, :] + (sp.csr_matrix(S) @ self.delta).toarray(), 0.0))
        x = np.clip(x, 0.0, 1 - 1e-9)
        return np.maximum(np.log((1 + x) / (1 - x)), FLOOR)

    def flood(self, R, w):
        g = self.g
        c = np.where(R[:, self.e] > 0, 0.0, w[:, self.e])
        c[:, self.src == g.S1] = np.inf
        x = np.full((len(R), g.n + 2), np.inf)
        x[:, g.S0] = 0.0
        while True:
            y = np.minimum(x[:, :g.n], np.minimum.reduceat(x[:, self.src] + c, self.start, axis=1))
            if (y >= x[:, :g.n] - 1e-12).all():
                break
            x[:, :g.n] = y
        return (x[:, g.n1] + np.where(R[:, g.e1] > 0, 0.0, w[:, g.e1])).min(axis=1)

    def explain(self, ev, w):
        """lightest explanation with the answer 0 and with the answer 1 (two arrays of edges) and their weights"""
        g = self.g
        lab = (ev.astype(np.int64) @ g.lab.astype(np.int64)) & 1
        out = np.zeros((2, len(ev), g.m), dtype=np.uint8)
        for i in range(len(ev)):
            m = pymatching.Matching.from_check_matrix(self.H, weights=w[i])
            for a in (0, 1):
                s = np.append(ev[i], (a + lab[i]) & 1).astype(np.uint8)
                out[a, i] = m.decode(s)
        return out, np.stack([(out[a] * w).sum(axis=1) for a in (0, 1)])


def shots_of(C, W, dets, log=None):
    """for every shot, with the weights of the model (plain) and with the ones of the shot (conditional): answer of the lightest
    explanation, does the other answer have a proof, difference of the two weights, least weight D of a path between the sides"""
    g, n = C.g, len(dets)
    o = {"a0_plain": np.zeros(n, np.uint8), "both_plain": np.zeros(n, bool), "gap_plain": np.zeros(n, np.float32),
         "a0_conditional": np.zeros(n, np.uint8), "both_conditional": np.zeros(n, bool), "gap_conditional": np.zeros(n, np.float32), "D_conditional": np.zeros(n, np.float32)}
    ev = dets[:, g.dets]
    R = W.lightest(ev)
    a = g.answer(R)
    F = W.forced(ev, 1 - a)
    fl, fo = W.outside(R), W.outside(F)
    if not (2 * fl >= W.D - WG.TOL).all() or (g.answer(F) != 1 - a).any() or not g.explains(F, ev).all():
        raise SystemExit("plain weights: the lightest explanation has no proof, or the other answer was not reached: stop")
    o["a0_plain"], o["both_plain"], o["gap_plain"] = a, 2 * fo >= W.D - WG.TOL, ((F * W.w).sum(axis=1) - (R * W.w).sum(axis=1)).astype(np.float32)
    w = C.weights(dets)
    X, cost = C.explain(ev, w)
    for v in (0, 1):
        if not g.explains(X[v], ev).all() or (g.answer(X[v]) != v).any():
            raise SystemExit("an explanation without the wanted answer: stop")
    a, idx = (cost[1] < cost[0]).astype(np.uint8), np.arange(n)
    D = C.flood(np.zeros_like(R), w)
    fl, fo = C.flood(X[a, idx], w), C.flood(X[1 - a, idx], w)
    if not (2 * fl >= D - TOL).all():
        raise SystemExit("conditional weights: a lightest explanation without a proof: stop")
    o["a0_conditional"], o["both_conditional"] = a, 2 * fo >= D - TOL
    o["flood_lightest_conditional"], o["flood_other_conditional"], o["cost_lightest_conditional"] = fl.astype(np.float16), fo.astype(np.float16), cost[a, idx].astype(np.float16)
    o["gap_conditional"], o["D_conditional"] = np.abs(cost[1] - cost[0]).astype(np.float32), D.astype(np.float32)
    return o


def guarded(o, rule, v, g=float("inf")):
    """(kept, answer) of the guard for the answers v, with the margin g"""
    kept = (v == o["a0_" + rule]) | (o["both_" + rule] & (o["gap_" + rule] <= g))
    return kept, np.where(kept, v, o["a0_" + rule])


def ends(o, rule, g=float("inf")):
    """(B, W): errors of the best and of the worst possible answerer under the guard"""
    w0, free = o["a0_" + rule] != o["obs"], o["both_" + rule] & (o["gap_" + rule] <= g)
    return int((w0 & ~free).sum()), int((w0 | free).sum())


def table(o, answers):
    ob, out = o["obs"], {}
    for rule in ("plain", "conditional"):
        w0 = o["a0_" + rule] != ob
        rec = {"both_answers_proven": int(o["both_" + rule].sum()), "fallback_errors": int(w0.sum()), "fallback_errors_where_both_proven": int((w0 & o["both_" + rule]).sum()),
               "best_and_worst_answerer": {"no_margin": ends(o, rule), "margin_%g" % MARGIN: ends(o, rule, MARGIN)}, "decoders": {}}
        for name, v in answers.items():
            v = v[:len(ob)]
            kept, z = guarded(o, rule, v)
            e0, e1 = v != ob, z != ob
            k3, z3 = guarded(o, rule, v, MARGIN)
            rec["decoders"][name] = {"errors": int(e0.sum()), "kept": int(kept.sum()), "guarded_errors": int(e1.sum()), "repairs": int((e0 & ~e1).sum()), "spoils": int((~e0 & e1).sum()),
                                     "margin_kept": int(k3.sum()), "margin_errors": int((z3 != ob).sum())}
        out[rule] = rec
    return out


def one(spec, task, out_dir, limit, log=print):
    import certified as CT
    import device_proof as DP
    import stim
    if time.time() - CT._t0() > limit:
        return None
    t0, shots = time.time(), int(task.get("shots", 50000))
    head = spec.split(":")[0]
    if head == "uniform":                                                   # "...#k": part k of a long run, with its own seed;
        base, _x, cut = spec.partition("@")                                 # "...@i/k": slice i of k of one run (the same shots as another run's)
        base, _x, part = base.partition("#")
        ex = DP.Standard(base, shots, int(task["seed"]) + int(part or 0), log)
        if cut:
            i, k = (int(x) for x in cut.split("/"))
            a, b = shots * i // k, shots * (i + 1) // k
            ex.dets, ex.obs, shots = ex.dets[a:b].copy(), ex.obs[a:b].copy(), b - a
    elif head == "gen":                                                     # the circuits that stim generates (generated.py), "...#k" as above
        import generated as GN
        ex = GN.Generated(spec, shots, int(task["seed"]) + int(spec.partition("#")[2] or 0), log)
        ex.theirs = GN.answers(out_dir, task["network_tag"], spec, ex.sha) if task.get("network_tag") else {}
    elif head in ("syc", "dyn", "ibm", "g72"):
        import records as RC
        ex = RC.Record(spec, log, shots)
    elif head in ("model_rl", "model_si"):
        ex = DP.Experiment(spec.split(":", 1)[1], log, source=head[6:], shots=shots, seed=int(task["seed"]))
    else:
        ex = DP.Experiment(spec, log)
    g, n = ex.g, min(shots, len(ex.obs))
    C, W = Conditional(g, ex.priors["rl"]), WG.Weighted(g)
    parts, batch = [], int(task.get("batch", 250))
    for s in range(0, n, batch):
        if time.time() - CT._t0() > limit:
            log("%s cut by the clock after %d of %d shots" % (spec, s, n))
            break
        o = shots_of(C, W, ex.dets[s:s + batch][:n - s])
        o["obs"] = ex.obs[s:s + batch][:n - s]
        parts.append(o)
    if not parts:
        return None
    a = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    n = len(a["obs"])
    cm = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(ex.priors["rl"]), enable_correlations=True)
    k = cm.num_detectors
    a["library_correlated"] = np.asarray(cm.decode_batch(np.ascontiguousarray(ex.dets[:n, :k].astype(np.uint8)), enable_correlations=True), dtype=np.uint8)[:, 0]
    a["library_plain"] = np.asarray(cm.decode_batch(np.ascontiguousarray(ex.dets[:n, :k].astype(np.uint8))), dtype=np.uint8)[:, 0]
    ans = {"library_correlated": a["library_correlated"], "library_plain": a["library_plain"], "lightest_plain": a["a0_plain"], "lightest_conditional": a["a0_conditional"]}
    ans.update({k: v[:n] for k, v in ex.theirs.items()})
    a.update({"pub_" + k: v[:n] for k, v in ex.theirs.items()})
    a.update({k: v[:n] for k, v in getattr(ex, "extra", {}).items()})
    name = spec.replace(":", "_").replace(".", "").replace("#", "_part").replace("@", "_slice").replace("/", "of")
    np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (task["tag"], name)), **a)
    rec = {"source": spec, "sha256": hashlib.sha256(open(ex.path, "rb").read()).hexdigest() if hasattr(ex, "path") else getattr(ex, "sha", None), "note": getattr(ex, "note", None), "d": ex.d, "T": ex.T, "basis": ex.basis, "shots": n, "checks": g.n, "edges": g.m,
           "mechanisms": C.count, "constants": [SURE, MISS, FLOOR, TOP], "D_plain": W.D, "D_conditional_quantiles": [float(v) for v in np.quantile(a["D_conditional"], [0, .01, .1, .5, .9, .99, 1])],
           "seconds": time.time() - t0, "rules": table(a, ans)}
    log("%s: %d shots, %.0f s" % (spec, n, rec["seconds"]))
    for r, q in rec["rules"].items():
        log("  %-11s fallback %d errors; both proven %.2f %%; best / worst answerer with the margin %r; %s" % (r, q["fallback_errors"], 100.0 * q["both_answers_proven"] / n, q["best_and_worst_answerer"]["margin_%g" % MARGIN],
            "; ".join("%s %d -> %d, margin %d (kept %.2f, %.2f %%)" % (k, v["errors"], v["guarded_errors"], v["margin_errors"], 100.0 * v["kept"] / n, 100.0 * v["margin_kept"] / n) for k, v in q["decoders"].items())))
    return rec


def _child(a):
    spec, task, out_dir, limit = a
    lines = []
    try:
        rec = one(spec, task, out_dir, limit, log=lambda x: lines.append(str(x)))
    except BaseException as exc:                                            # told to the parent, which stops the job
        return spec, None, lines, repr(exc)
    return spec, rec, lines, None


def run(job, task, out_dir, log=print):
    import certified as CT
    import multiprocessing as mp
    tag, limit = task["tag"], min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    out = {"tag": tag, "experiments": [], "not_done": [], "stopped": []}
    CT._t0()
    if os.environ.get("LAW_REMOTE") != "1":                                 # the public archives once, before the workers start
        for rec in sorted({x.split(":")[0] for x in task["sources"]} & {"syc", "dyn", "ibm"}):
            import records as RC
            RC.local_zip(rec, log)
    with mp.get_context(task.get("start", "fork")).Pool(int(task.get("workers", 4)), maxtasksperchild=1) as pool:
        for spec, rec, lines, bad in pool.imap_unordered(_child, [(x, task, out_dir, limit) for x in task["sources"]], chunksize=1):
            for x in lines:
                log(x)
            if bad and not task.get("go_on"):
                raise SystemExit("%s: %s" % (spec, bad))
            if bad:                                                         # an experiment outside the conditions of the statement: told, not hidden
                log("STOPPED %s: %s" % (spec, bad))
                out["stopped"].append([spec, bad])
                continue
            (out["experiments"] if rec is not None else out["not_done"]).append(rec if rec is not None else spec)
            with open(os.path.join(out_dir, "%s_conditional.json" % tag), "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
    return out
