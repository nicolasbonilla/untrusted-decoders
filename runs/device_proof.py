#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
device_proof.py -- the proof between neighbours on the data of a real processor, and a released pre-decoder on that data.

DATA.  Public record of the surface-code memory experiments of Google Quantum AI (Zenodo 10.5281/zenodo.13273331, CC BY 4.0;
Nature 638, 920 (2025)): one file per experiment, packed by processors/device_pack.py: detection events, true flips of the
observable, their error models and the answers of their decoders.  Read here as data; none of their programs is used.

WHAT IS DONE, per experiment (patch, basis, number of cycles):
  1. decoding graph from their error model; every mechanism must be at most one edge of the component of the observable;
  2. their checks are put onto the checks of the standard rotated memory experiment by a symmetry of the square, the one that keeps
     the largest share of the probability of their two-ended edges (chosen before any answer is computed);
     THE LAST LAYER.  The released networks were trained on experiments whose last round is read without noise and shows only the
     checks of the memory basis: that round is the final measurement of the data qubits.  So c cycles of the device are c + 1 layers
     for the network: cycle t -> layer t, final measurement of the data -> layer c;
  3. the released network reads the events of the device as they are; its corrections become edges of the device's graph;
  4. corrections: plain matching, released pipeline (list + matching of what is left), network with its list (listed edges free),
     fewest faults, all with the weights of their error model; and for every published answer the lightest explanation that gives it;
  5. for each: does the proof exist, how many rounds find it, is the answer right;
  6. THE PROOF BELONGS TO THE ANSWER.  An answer is certified as soon as ONE correction that gives it has a proof, whoever made that
     correction.  Witnesses tried, in this order: the decoder's own correction; the lightest explanation of the events with that
     answer (weights of the error model); the one with the fewest faults with that answer.  The guarded decoder gives the answer if
     it is certified, else the one of plain matching if that is proven, else the one with the fewest faults (always proven).

SOURCES.  "PATCH:BASIS:CYCLES" = the device (the members are fetched from the public record by device_pack.py, or taken from a file
that is already there); "syc:PATCH:BASIS:ROUNDS:PARITY" = the processor of 2022 (records.py; same drawing, same last layer); "model_rl:..." and "model_si:..." = shots sampled from the error model that the authors give for that very
experiment (independent mechanisms), same graph and same program: what the device adds to its own model; "uniform:D:BASIS:T:P" = the
standard simulated experiment with uniform circuit noise, the noise of the training of the released networks.

Task fields: sources (list), shots, batch, network (True), model, tag, limit_s, seed, workers (only without a network).
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

import common as K
from common import E, M, P

import certified as CT
import proofgraph as PG

SYM = {"id": (1, 0, 0, 1), "r90": (0, -1, 1, 0), "r180": (-1, 0, 0, -1), "r270": (0, 1, -1, 0),
       "mx": (-1, 0, 0, 1), "my": (1, 0, 0, -1), "tr": (0, 1, 1, 0), "atr": (0, -1, -1, 0)}


def find(name):
    for root in (os.environ.get("LAW_DEVICE_DIR"), "data"):
        if root and os.path.isdir(root):
            for folder, _d, files in os.walk(root):
                if name in files:
                    return os.path.join(folder, name)
    raise SystemExit("data file %s not found" % name)


def text(z, key):
    return z[key].tobytes().decode("utf-8")


def device_file(spec, log=print):
    """path of the packed experiment 'PATCH:BASIS:CYCLES'; fetched from the public record if no input folder has it"""
    patch, basis, cycles = spec.split(":")
    name = "dev_%s_%s_r%03d.npz" % (patch.replace("_at_", "_"), basis, int(cycles))
    try:
        return find(name)
    except SystemExit:
        pass
    import device_pack as DV
    folder = os.path.join(os.environ.get("LAW_FETCH_DIR") or "/tmp/device_files")
    if not os.path.exists(os.path.join(folder, name)):
        t0 = time.time()
        DV.main([folder, spec])
        log("%s fetched from the public record in %.0f s" % (name, time.time() - t0))
    return os.path.join(folder, name)


class Standard(object):
    """The standard simulated experiment in the same clothes as an experiment of the device."""

    def __init__(self, spec, shots, seed, log=print):
        _u, d, basis, T, p = spec.split(":")
        self.name, self.d, self.T, self.basis = spec, int(d), int(T), basis
        w = K.World(self.d, basis, float(p), T=self.T, with_matcher=False)
        self.priors = {"rl": str(w.circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened())}
        self.g = PG.Graph.from_dem(self.priors["rl"])
        x, o = w.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
        self.dets, self.obs, self.theirs = np.asarray(x, dtype=np.uint8), np.asarray(o, dtype=np.uint8).reshape(shots, -1)[:, 0], {}
        self.layers = self.T
        self.m, self.n_std = np.arange(self.g.nd), int(w.mechs.num_detectors)
        self.sym, self.sym_table = {"standard_basis": basis, "symmetry": "id", "share_of_probability": 1.0}, []
        log("%s: %d shots, %.2f events per shot; graph of the observable: %d checks, %d edges, distance %d; mechanisms %r"
            % (spec, shots, float(self.dets.sum(axis=1).mean()), self.g.n, self.g.m, self.g.d, self.g.faults))
        if self.g.d != self.d or self.g.faults["not_one_edge_with_its_observable"] or self.g.faults["two_edges_or_more"]:
            raise SystemExit("the graph does not have the promised distance, or a mechanism is not one edge: stop")

    def onto_standard(self, log=print):
        return self.sym, self.m


class Experiment(object):
    def __init__(self, name, log=print, source="device", shots=None, seed=0):
        self.path = device_file(name, log)
        z = np.load(self.path, allow_pickle=False)
        self.name = name
        self.meta = json.loads(text(z, "metadata"))
        self.d, self.T, self.basis = int(self.meta["distance"]), int(self.meta["rounds"]), str(self.meta["basis"])
        self.priors = {k[4:]: text(z, k) for k in z.files if k.startswith("dem_")}
        self.g = PG.Graph.from_dem(self.priors["rl"])
        nd = self.g.nd
        raw = z["detection_events"].reshape(-1, (nd + 7) // 8)
        self.dets = np.unpackbits(raw, axis=1, bitorder="little")[:, :nd]
        self.obs = z["obs_flips_actual"] & 1
        self.theirs = {k[5:]: z[k] & 1 for k in z.files if k.startswith("pred_")}
        self.place = z["places"].astype(np.int64)                          # per detector: x, y of the measured check, round
        if len(self.place) != nd or len(self.obs) != len(self.dets) or any(len(v) != len(self.obs) for v in self.theirs.values()):
            raise SystemExit("the pieces of %s do not fit together: stop" % name)
        log("%s: d=%d T=%d basis %s: %d shots, %d detectors, %.2f events per shot; graph of the observable: %d checks, %d edges, distance %d; mechanisms %r"
            % (name, self.d, self.T, self.basis, len(self.obs), nd, float(self.dets.sum(axis=1).mean()), self.g.n, self.g.m, self.g.d, self.g.faults))
        if self.g.d != self.d or self.g.faults["not_one_edge_with_its_observable"] or self.g.faults["two_edges_or_more"]:
            raise SystemExit("the graph does not have the promised distance, or a mechanism is not one edge: stop")
        if source != "device":                                              # shots of the authors' own error model instead of the device
            import stim
            a, o, _e = stim.DetectorErrorModel(self.priors[source]).compile_sampler(seed=seed).sample(shots)
            self.dets = np.zeros((shots, nd), dtype=np.uint8)
            self.dets[:, :a.shape[1]] = a
            self.obs, self.theirs = np.asarray(o, dtype=np.uint8).reshape(shots, -1)[:, 0], {}
            log("%s: %d shots of the error model %r: %.2f events per shot" % (name, shots, source, float(self.dets.sum(axis=1).mean())))

    def onto_standard(self, log=print):
        """index of every detector in the standard rotated memory experiment; the symmetry keeps the most probability"""
        d, T = self.d, self.T
        self.layers = T + 1                                                # see THE LAST LAYER
        dq = np.asarray(self.meta["data_qubit_coords"], dtype=float)
        cx, cy = (dq[:, 0].min() + dq[:, 0].max()) / 2, (dq[:, 1].min() + dq[:, 1].max()) / 2
        X = (self.place[:, 0] - cx) + (self.place[:, 1] - cy)
        Y = (self.place[:, 0] - cx) - (self.place[:, 1] - cy)
        two = {}
        for p, pieces in PG.parse_dem(self.priors["rl"])[1]:
            for ds, _o in pieces:
                if len(ds) == 2:
                    q = two.get(ds, 0.0)
                    two[ds] = q * (1 - p) + p * (1 - q)
        tot, best, table = sum(two.values()), None, []
        for sb in ("X", "Z"):
            w = K.World(d, sb, 0.003, T=T + 1, with_matcher=False)
            lay = w.layout
            self.n_std = int(w.mechs.num_detectors)
            where = {(int(a) - d, int(b) - d, int(t)): i for i, (a, b, t) in enumerate(zip(lay["x"], lay["y"], lay["round"]))}
            std = set()
            for i in range(w.mechs.n):
                ds = [int(k) for k in w.mechs.dets[i]]
                for kind in (0, 1):
                    own = tuple(sorted(k for k in ds if lay["kind"][k] == kind))
                    if len(own) == 2:
                        std.add(own)
            for name, (a, b, c, e) in SYM.items():
                m = [where.get((int(round(a * u + b * v)), int(round(c * u + e * v)), int(t))) for u, v, t in zip(X, Y, self.place[:, 2])]
                if any(k is None for k in m) or len(set(m)) != len(m):
                    continue
                kinds = lay["kind"][np.asarray(m)][(self.place[:, 2] == 0) | (self.place[:, 2] == T)]
                if (kinds != (0 if sb == "X" else 1)).any():                # first and last layer: only checks of the memory basis
                    continue
                hit = [v for k, v in two.items() if tuple(sorted((m[k[0]], m[k[1]]))) in std]
                rec = {"standard_basis": sb, "symmetry": name, "edges_in_common": len(hit), "edges_of_the_device": len(two), "edges_of_the_standard": len(std), "share_of_probability": sum(hit) / tot}
                table.append(rec)
                if best is None or rec["share_of_probability"] > best[0]["share_of_probability"]:
                    best = (rec, np.asarray(m, dtype=np.int64))
        if best is None:
            raise SystemExit("no symmetry puts the device onto the standard experiment: stop")
        log("%s: onto the standard experiment: %r" % (self.name, best[0]))
        self.sym, self.sym_table, self.m = best[0], table, best[1]
        return best


def _standard(self, dets):
    """the events in the order of the standard experiment"""
    std = np.zeros((len(dets), self.n_std), dtype=np.uint8)
    std[:, self.m] = dets
    return std


Experiment.standard = Standard.standard = _standard


class ListOf(object):
    """The corrections of a network as edges of the device's graph."""

    def __init__(self, ex, log=print):
        self.ex, g = ex, ex.g
        d, T, sb = ex.d, ex.layers, ex.sym["standard_basis"]
        self.sb = sb
        b = self.b = CT.Bench(d, T, sb, 0.003, log=log)
        fx = b.fx
        inv = np.full(ex.n_std, -1, dtype=np.int64)
        inv[ex.m] = np.arange(len(ex.m))
        self.inv = inv
        own, gs = set(int(k) for k in g.dets), fx.adv.g
        used = set(int(k) for k in gs.u) | set(int(k) for k in gs.v if k >= 0)
        mine = [int(k) for k in b.cw.dets if int(k) in used]
        if set(int(inv[k]) for k in mine) != own:                           # the checks that have edges must be the same on both sides
            raise SystemExit("the component of the observable is not the same: stop")
        key = {(min(int(a), int(c)), max(int(a), int(c))) if c < g.n else (int(a), -1): e for e, (a, c) in enumerate(zip(g.a, g.b))}
        cols = b.cw.cols
        self.cols, le = cols, []
        for e in fx.sub[cols]:
            u, v = int(g.pos[inv[int(gs.u[e])]]), int(gs.v[e])
            v = int(g.pos[inv[v]]) if v >= 0 else -1
            le.append(key.get((min(u, v), max(u, v)) if v >= 0 else (u, -1), -1))
        self.le = np.asarray(le, dtype=np.int64)
        self.missing = int((self.le < 0).sum())
        if self.missing or len(set(self.le.tolist())) != len(self.le):
            raise SystemExit("%d corrections of the network are no edges of the device's graph, or two are the same edge: stop" % self.missing)
        g.set_list(self.le)

    def lists(self, dets, dec):
        """(listed 0/1 over the listable edges, events left on the component, shots with a correction that is no edge)"""
        ex, g, b = self.ex, self.ex.g, self.b
        _pre, res = P.postprocess(ex.standard(dets), dec, ex.d, ex.layers, self.sb)
        P_sub, flips, _flag, _n = b.fx.proposals(dec.reshape(len(dets), -1))
        strange = flips[:, b.cw.dets].any(axis=1)
        L = P_sub[:, self.cols].astype(np.uint8)
        R = np.zeros((len(dets), g.m), dtype=np.uint8)
        R[:, self.le] = L
        ev = dets[:, g.dets]
        left = ev ^ g.events(R)
        dif = (left != res[:, ex.m][:, g.dets]).any(axis=1) & ~strange
        if dif.any():
            raise SystemExit("the events left by the listed edges are not the ones of the runner on %d shots: stop" % int(dif.sum()))
        return L, R, left, strange, res.sum(axis=1)


def put(out, name, g, R, ev, rounds=True):
    if not g.explains(R, ev).all():
        raise SystemExit("the correction %r does not have the events of the device: stop" % name)
    out["ans_" + name] = g.answer(R)
    out["other_" + name] = g.other_edges(R).astype(np.int16)
    out["size_" + name] = R.sum(axis=1).astype(np.int16)
    if rounds:
        out["rounds_" + name] = g.rounds(R)
        if ((out["rounds_" + name] < 99) & (2 * out["other_" + name] < g.d)).any():
            raise SystemExit("a proof was accepted where none exists: the program is wrong: stop")


def certify(out, name, g, ev, own):
    """witness of the answer: 0 = the decoder's own correction, 1 = lightest with that answer, 2 = fewest faults with that answer, 9 = none"""
    ans = out["ans_" + name]
    w = np.full(len(ans), 9, dtype=np.int8)
    if own is not None:
        w[2 * out["other_" + name].astype(int) >= g.d] = 0
    for k, unit in ((1, False), (2, True)):
        idx = np.flatnonzero(w == 9)
        if len(idx):
            F = g.forced(ev[idx], ans[idx], unit=unit)
            if not g.explains(F, ev[idx]).all() or (g.answer(F) != ans[idx]).any():
                raise SystemExit("a witness does not explain the events with the wanted answer: stop")
            w[idx[2 * g.other_edges(F) >= g.d]] = k
    out["witness_" + name] = w


def table(a, d, theirs):
    ob = a["obs"]
    n = len(ob)
    out = {"shots": n, "decoders": {}}

    def row(ans, prov):
        w = ans != ob
        return {"errors": int(w.sum()), "proven": int(prov.sum()), "errors_proven": int((w & prov).sum()), "errors_not_proven": int((w & ~prov).sum())}
    for k in [x[4:] for x in a if x.startswith("ans_")]:
        prov = 2 * a["other_" + k].astype(int) >= d
        if k == "released" or k == "list":
            prov = prov & ~a["no_edge"]
        out["decoders"][k] = row(a["ans_" + k], prov)
        if "rounds_" + k in a:
            v, c = np.unique(a["rounds_" + k], return_counts=True)
            out["decoders"][k]["rounds"] = {str(int(x)): int(y) for x, y in zip(v, c)}
        h = np.bincount(np.minimum(a["other_" + k], d), minlength=d + 1)
        out["decoders"][k]["shots_by_other_edges"] = [int(x) for x in h]
    for k in [x[8:] for x in a if x.startswith("witness_")]:                # the answer with any witness, and the guarded decoder
        w = a["witness_" + k]
        ok = w < 9
        ans = np.where(ok, a["ans_" + k], np.where(2 * a["other_plain"].astype(int) >= d, a["ans_plain"], a["ans_fewest"]))
        bad = a["ans_" + k] != ob
        out["decoders"][k].update(certified=int(ok.sum()), errors_certified=int((ok & bad).sum()), errors_not_certified=int((~ok & bad).sum()),
                                  witness={str(int(x)): int(y) for x, y in zip(*np.unique(w, return_counts=True))}, guarded_errors=int((ans != ob).sum()))
    for k in ("released", "list"):
        if "ans_" + k not in a:
            continue
        ok = (2 * a["other_" + k].astype(int) >= d) & ~a["no_edge"]
        ok2 = 2 * a["other_plain"].astype(int) >= d
        ans = np.where(ok, a["ans_" + k], np.where(ok2, a["ans_plain"], a["ans_fewest"]))
        out["decoders"][k]["cascade_errors"] = int((ans != ob).sum())
        out["decoders"][k]["cascade_to_plain"], out["decoders"][k]["cascade_to_fewest"] = int((~ok & ok2).sum()), int((~ok & ~ok2).sum())
    return out


def one(spec, task, job, net, out_dir, limit, log=print):
    """one source: every decoder, every proof; writes the arrays of the shots and returns the record (None if nothing was done)"""
    tag, batch = task["tag"], int(task.get("batch", 250))
    if time.time() - CT._t0() > limit:
        log("time limit reached before %s" % spec)
        return None
    t0 = time.time()
    shots = int(task.get("shots", 50000))
    head = spec.split(":")[0]
    if head == "uniform":
        ex = Standard(spec, shots, int(task["seed"]), log)
    elif head == "syc":
        import records as RC
        ex = RC.Record(spec, log, shots)
    elif head in ("model_rl", "model_si"):
        ex = Experiment(spec.split(":", 1)[1], log, source=head[6:], shots=shots, seed=int(task["seed"]))
    else:
        ex = Experiment(spec, log)
    name = spec.replace(":", "_").replace(".", "")
    g, n = ex.g, min(shots, len(ex.obs))
    lst = fwd = finfo = None
    if net is not None:
        ex.onto_standard(log)
        lst = ListOf(ex, log)
        fwd, _exact, finfo = CT._forward(task, net, ex.d, log)
    parts, sec, done = [], {"network": 0.0, "rest": 0.0}, 0
    for s in range(0, n, batch):
        if time.time() - CT._t0() > limit:
            log("%s cut by the clock after %d of %d shots" % (name, s, n))
            break
        dets, obs = ex.dets[s:s + batch][:n - s], ex.obs[s:s + batch][:n - s]
        ev = dets[:, g.dets]
        o = {"obs": obs, "events": dets.sum(axis=1).astype(np.int16), "events_own": ev.sum(axis=1).astype(np.int16)}
        t1 = time.time()
        if net is not None:
            x = E.encode(ex.standard(dets), ex.d, ex.layers, lst.sb)
            dec = fwd(x)[0]
            if not parts:
                k = min(2, len(x))
                if int((P.threshold(M.forward(net, x[:k])) != dec[:k]).sum()):
                    raise SystemExit("the pass of the run does not reproduce the numpy pass: stop")
            sec["network"] += time.time() - t1
            t1 = time.time()
            L, R, left, strange, res_all = lst.lists(dets, dec)
            o.update(no_edge=strange, listed=L.sum(axis=1).astype(np.int16), left=left.sum(axis=1).astype(np.int16), left_both=res_all.astype(np.int16))
            put(o, "released", g, R ^ g.correction(left), ev)
            put(o, "list", g, g.with_list(ev, L), ev)
            certify(o, "released", g, ev, True)
            certify(o, "list", g, ev, True)
        put(o, "plain", g, g.correction(ev), ev)
        certify(o, "plain", g, ev, True)
        put(o, "fewest", g, g.unit(ev), ev, rounds=False)
        if (2 * o["other_fewest"].astype(int) < g.d).any():
            raise SystemExit("an explanation with the fewest faults without a proof: the statement or the program is wrong: stop")
        for k in (0, 1):                                                    # both answers, for the difference of the two weights
            o["cost_%d" % k] = g.cost(g.forced(ev, np.full(len(ev), k, dtype=np.uint8))).astype(np.float32)
        for k, v in ex.theirs.items():
            want = v[s:s + batch][:n - s]
            F = g.forced(ev, want)
            if (g.answer(F) != want).any():
                raise SystemExit("a wanted answer was not reached: stop")
            put(o, "their_" + k, g, F, ev, rounds=False)
            certify(o, "their_" + k, g, ev, True)                           # 'own' = the lightest explanation with their answer, just made
        sec["rest"] += time.time() - t1
        parts.append(o)
        done += len(obs)
    if not parts:
        return None
    a = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    tab = table(a, g.d, ex.theirs)
    rec = {"source": spec, "sha256": hashlib.sha256(open(ex.path, "rb").read()).hexdigest() if hasattr(ex, "path") else getattr(ex, "sha", None), "d": ex.d, "T": ex.T, "layers": getattr(ex, "layers", None),
           "basis": ex.basis, "checks": g.n, "edges": g.m, "mechanisms": g.faults, "standard": getattr(ex, "sym", None), "symmetries": getattr(ex, "sym_table", None),
           "events_per_shot": float(a["events"].mean()), "listed_per_shot": float(a["listed"].mean()) if "listed" in a else None, "left_per_shot": float(a["left"].mean()) if "left" in a else None,
           "events_own_per_shot": float(a["events_own"].mean()), "corrections_that_are_no_edge": int(a["no_edge"].sum()) if "no_edge" in a else None,
           "forward": finfo, "seconds": time.time() - t0, "stage_seconds": sec, "table": tab}
    np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (tag, name)), **a)
    log("%s %s: %d shots, %.0f s; " % (tag, name, tab["shots"], rec["seconds"]) + "; ".join(
        "%s errors %d proven %d (errors proven %d)%s%s" % (k, v["errors"], v["proven"], v["errors_proven"], " cascade %d" % v["cascade_errors"] if "cascade_errors" in v else "",
                                                           " CERTIFIED %d guarded errors %d" % (v["certified"], v["guarded_errors"]) if "certified" in v else "")
        for k, v in tab["decoders"].items()))
    return rec


def _child(a):
    spec, task, job, out_dir, limit = a
    lines = []
    try:
        rec = one(spec, task, job, None, out_dir, limit, log=lambda x: lines.append(str(x)))
    except BaseException as exc:                                            # told to the parent, which stops the job
        return spec, None, lines, repr(exc)
    return spec, rec, lines, None


def run(job, task, out_dir, log=print):
    tag = task["tag"]
    model = task.get("model", job["model"])
    net = K.load_net(model) if task.get("network", True) else None
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    out = {"tag": tag, "model": model if net is not None else None, "net_sha256": getattr(net, "sha256", None), "experiments": [], "not_done": []}

    def keep(spec, rec):
        (out["experiments"] if rec is not None else out["not_done"]).append(rec if rec is not None else spec)
        with open(os.path.join(out_dir, "%s_device.json" % tag), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    workers = int(task.get("workers", 1))
    if workers > 1 and net is None:
        import multiprocessing as mp
        CT._t0()
        with mp.get_context(task.get("start", "fork")).Pool(workers, maxtasksperchild=1) as pool:
            for spec, rec, lines, bad in pool.imap_unordered(_child, [(x, task, job, out_dir, limit) for x in task["sources"]], chunksize=1):
                for x in lines:
                    log(x)
                if bad:
                    raise SystemExit("%s: %s" % (spec, bad))
                keep(spec, rec)
    else:
        for spec in task["sources"]:
            try:
                rec = one(spec, task, job, net, out_dir, limit, log)
            except SystemExit as exc:                                       # an error model outside the conditions of the statement: told, not hidden
                if not task.get("go_on") or "a mechanism is not one edge" not in str(exc):
                    raise
                log("STOPPED %s: %s" % (spec, exc))
                out.setdefault("stopped", []).append([spec, str(exc)])
                continue
            keep(spec, rec)
    return out
