#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reopen_device.py -- the rules of reopen.py on the data of a real processor: how much of the decoding can a released pre-decoder do?

Same data, same frame and same controls as device_proof.py (public records, read as data); same rules, groups, zones, doubt and proof as
reopen.py.  The experiment of the device is written in the numbering of the standard experiment with one more layer (the final
measurement of the data qubits), its error model too; the STRONG matching is the library's correlated matching with the error model of the
device.  Differences from the simulated case:
  - checks that the device does not have (the other kind in the last layer) are empty and stay empty;
  - a correction of the network that touches such a check, or that is no edge of the device's graph, is always taken back ('commit'
    keeps it, as the released use does);
  - which corrections flip the observable is read from the graph of the device.

WINDOWS (winG_W), for long runs: the doubt has a round.  Take the lightest explanation of what is left (own kind, weights of the device) and
let delta(t) be the least extra weight if one path between the sides that ends in round t is exchanged in the lightest explanation of what
is left (class Places; exact, one matching per round; Supplemental Material).  Every round with delta < G, and W rounds on each side of it, is given back: the corrections of the
network that touch these rounds are taken back and the strong matching decodes the original events there together with what is left
elsewhere.  A shot without such a round keeps the answer of 'commit' (corrections that are no edge of the device taken back).

ROOM (roomG_W), the same windows with a doubt that neighbours can find and that is not blind to the network's own corrections: R = the
corrections that are kept + the lightest explanation of what is left; room(v) = least weight OUTSIDE R of a path between the sides through
check v (edges of R are free: the numbers of the proof between neighbours, one flood from each side).  A proof is room >= D/2 for every check;
an answer whose room is (D + G)/2 everywhere is wrong only if faults of this weight lie on one path.  Rounds with room(v) < (D + G)/2 are
given back.

SAFE (safeG_W): a round is given back if delta(t) < G OR room(v) < D/2 at one of its checks.  The first looks for doubt in what the network
left, the second for the mistakes that it covered itself (a wrong correction that leaves no event has a large delta, but no room).
For the rules named in the task (`proof_windows`) the proof in number of faults of the final correction is stored.

For whole shots `room` is stored too (least room of a check, in the weights of the device).  That the strong decoder is called only in windows around a doubt is the idea of decoder
switching (arXiv:2510.25222); here a released network is the first stage and the doubt is that of the matching behind it.

EVERY SHOT IS STORED: the answers of plain matching, the released pipeline, the strong matching, and of every rule (commit, box0..., all, win...);
the events left for the strong matching; the doubt (margin of the small problem) for the rules without windows, the room and the proof in
number of faults of the whole correction for commit, box0 and box1.  So any rule 'keep the answer of L if its margin is at least g (and it has a proof), else another
decoder answers on the whole shot' can be read later, with any second decoder whose answers are known for the same shots.

Task: sources (as in device_proof.py), shots, block, box, time_every, limit_s, tag.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pymatching

import common as K
from common import E, P

import certified as CT
import device_proof as DP
import proofgraph as PG
import reopen as RO


def renumber(text, m, n):
    """the error model of the device in the numbering of the standard experiment (n detectors)"""
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("error("):
            head, tail = s.split(")", 1)
            out.append(head + ") " + " ".join("D%d" % m[int(x[1:])] if x[0] == "D" else x for x in tail.split()))
    return "\n".join(out + ["detector D%d" % (n - 1)]) + "\n"


class Lattice(RO.Lattice):
    """The standard lattice with the checks, the edges and the observable of the device."""

    def __init__(self, ex, dem):
        super().__init__(ex.d, ex.layers, ex.sym["standard_basis"])
        self.mapped = np.zeros(self.nd, dtype=bool)
        self.mapped[ex.m] = True
        if self.nd != ex.n_std or (~self.mapped & ~self.hidden & (np.arange(self.nd) < (2 * self.T - 1) * self.h)).any():
            raise SystemExit("the device lacks other checks than expected: stop")
        gone = np.zeros(self.N, dtype=bool)
        gone[self.has] = ~self.mapped[self.det[self.has]]
        self.strange = self.strange | gone[self.e1] | np.where(self.e2 >= 0, gone[self.e2], False)
        g = self.g = PG.Graph.from_dem(dem)
        key = {(min(int(a), int(c)), max(int(a), int(c))) if c < g.n else (int(a), -1): e for e, (a, c) in enumerate(zip(g.a, g.b))}
        self.lg = np.zeros(self.nc, dtype=np.uint8)
        self.no_edge = 0
        for c in range(self.nc):
            u, v = self.det[self.e1[c]], (self.det[self.e2[c]] if self.e2[c] >= 0 else -1)
            if self.strange[c] or u < 0 or g.pos[u] < 0:
                continue
            a, b = int(g.pos[u]), (int(g.pos[v]) if v >= 0 else -1)
            e = key.get((min(a, b), max(a, b)) if b >= 0 else (a, -1), -1)
            if e < 0:                                                                # (none in the experiments of 2024)
                self.strange[c] = True
                self.no_edge += 1
            else:
                self.lg[c] = g.par[e]


class Places(object):
    """delta(t), Supplemental Material: least extra weight if one path between the sides that ends at side S1 in round t is exchanged in
    the lightest explanation R.  One matching per round, in which the edges to S1 of the other rounds are kept as they are in R.  The least
    delta(t) is the margin of the shot, so every doubt has a round, and a doubt in one round does not mark another."""

    def __init__(self, g, layer):
        self.g, n = g, g.n
        self.one = np.flatnonzero(g.b == g.S1)                                       # the edges to S1
        self.rounds, self.of = np.unique(layer[g.a[self.one]], return_inverse=True)
        self.m = []
        for i in range(len(self.rounds)):
            here = set(self.one[self.of == i].tolist())
            m = pymatching.Matching()
            for e in range(g.m):
                u, v, w = int(g.a[e]), int(g.b[e]), float(g.w[e])
                if v == g.S0:
                    m.add_boundary_edge(u, weight=w, merge_strategy="smallest-weight")
                elif v != g.S1:
                    m.add_edge(u, v, weight=w, merge_strategy="smallest-weight")
                elif e in here:
                    m.add_edge(u, n, weight=w, merge_strategy="smallest-weight")
            self.m.append(m)

    def __call__(self, ev, rounds):
        """ev (shots, checks) -> delta (shots, rounds), infinite where no edge to S1 exists"""
        g, out = self.g, np.full((len(ev), rounds), np.inf)
        if not len(ev):
            return out
        R = g.correction(ev)
        base, X, w = g.cost(R), R[:, self.one].astype(np.uint8), g.w[self.one]
        for i, t in enumerate(self.rounds):
            here, y = self.of == i, np.zeros((len(ev), g.n + 1), dtype=np.uint8)
            y[:, :g.n] = ev
            np.bitwise_xor.at(y.T, g.a[self.one[~here]], X[:, ~here].T)              # what the kept edges to S1 already explain
            y[:, g.n] = (X[:, here].sum(axis=1) + 1) & 1
            out[:, t] = np.asarray(self.m[i].decode_batch(np.ascontiguousarray(y), return_weights=True)[1]) + X[:, ~here] @ w[~here] - base
        return out


class Room(object):
    """room(v): least weight outside a correction R of a path between the two sides through check v"""

    def __init__(self, g):
        import weighted_guard as WG
        self.g, self.U = g, WG.Weighted(g)
        self.D, U = self.U.D, self.U
        self.in1 = np.isin(np.arange(g.m), np.flatnonzero(g.b == g.S1))
        src, dst, e = np.concatenate([g.a, g.b]), np.concatenate([g.b, g.a]), np.concatenate([np.arange(g.m)] * 2)
        keep = dst < g.n
        o = np.argsort(dst[keep], kind="stable")
        self.src, self.e = src[keep][o], e[keep][o]
        self.start = np.unique(dst[keep][o], return_index=True)[1]
        self.w = g.w.astype(np.float32)

    def flood(self, c, source, other):
        g = self.g
        x = np.full((len(c), g.n + 2), np.inf, dtype=np.float32)
        x[:, source] = 0
        c = np.where(self.src[None] == other, np.float32(np.inf), c)
        live = np.arange(len(c))
        while len(live):
            y = np.minimum.reduceat(x[live][:, self.src] + c[live], self.start, axis=1)
            go = (y < x[live, :g.n] - 1e-4).any(axis=1)
            live, y = live[go], y[go]
            x[live, :g.n] = np.minimum(x[live, :g.n], y)
        return x[:, :g.n]

    def __call__(self, R):
        c = np.where(R[:, self.e] > 0, np.float32(0), self.w[self.e])
        return self.flood(c, self.g.S0, self.g.S1) + self.flood(c, self.g.S1, self.g.S0)


def give_back(s, rounds):
    """rounds (shots, layers) bool: every group of corrections with a check in these rounds is taken back -> what is left, flips of what is kept, corrections kept"""
    lat = s.lat
    s.flat, s.pre = s.base[0].copy(), s.base[1].copy()
    hit = rounds[s.node_shot, s.node_place[:, 0]]
    now = (np.bincount(s.group_of_node, weights=hit, minlength=s.ng) > 0) | s.bad_group if s.ng else np.zeros(0, dtype=bool)
    want = now[s.group] if len(s.u) else np.zeros(0, dtype=bool)
    s.toggle(want)
    return s.residual(np.broadcast_to(rounds[:, :, None, None], s.nothing.shape)) * lat.mapped, s.pre.copy(), ~want


def one(spec, task, net, out_dir, limit, log):
    import stim
    if time.time() - CT._t0() > limit:
        log("time limit reached before %s" % spec)
        return None
    t_case, shots = time.time(), int(task.get("shots", 50000))
    if spec.startswith("syc:"):
        import records as RC
        ex = RC.Record(spec, log, shots)
    else:
        ex = DP.Experiment(spec, log)
    ex.onto_standard(log)
    d, T, sb, n = ex.d, ex.layers, ex.sym["standard_basis"], min(shots, len(ex.obs))
    dem = renumber(ex.priors["rl"], ex.m, ex.n_std)
    lat = Lattice(ex, dem)
    cm = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem), enable_correlations=True)
    strong = lambda x: np.asarray(cm.decode_batch(np.ascontiguousarray(x[:, :cm.num_detectors]), enable_correlations=True), dtype=np.uint8)[:, 0]      # noqa: E731
    plain = lambda x: lat.g.answer(lat.g.correction(x[:, lat.g.dets]))                                                                                    # noqa: E731
    prove, doubt = RO.Prover(lat, dem, cm), RO.Doubt(lat.g)
    fwd, _exact, finfo = CT._forward(task, net, d, log)
    box, B = [int(r) for r in task.get("box", [0, 1, 2, 3, 4])], int(task.get("block", 1000))
    G, GR, W = [float(x) for x in task.get("win_g", [6, 10, 15, 20])], [float(x) for x in task.get("room_g", [0, 3, 6, 10])], [int(x) for x in task.get("win_w", [2, 4])]
    boxes = ["commit"] + ["box%d" % r for r in box] + ["all"]
    GS = [float(x) for x in task.get("safe_g", [6, 10, 15])]
    levels = boxes + ["%s%g_%d" % (k, x, y) for k, q in (("win", G), ("room", GR), ("safe", GS)) for x in q for y in W]
    final = [k for k in task.get("proof_windows", ["safe10_4"]) if k in levels]
    room = Room(lat.g)
    layer = lat.kind_layer[lat.g.dets] % (T + 1)
    places, by_round = Places(lat.g, layer), [np.flatnonzero(layer == t) for t in range(T + 1)]
    names = ["plain", "released", "strong"] + levels
    nl, keep, sec, timed, cut = len(levels), [], {}, [0.0] * (len(levels) + 2), 0
    by_layer = np.zeros((nl + 1, 2 * (T + 1)), dtype=np.int64)

    def lap(key, t):
        now = time.perf_counter()
        sec[key] = sec.get(key, 0.0) + now - t
        return now

    for blk, s0 in enumerate(range(0, n, B)):
        if time.time() - CT._t0() > limit:
            log("%s cut by the clock after %d of %d shots" % (spec, s0, n))
            cut = 1
            break
        t = time.perf_counter()
        dets, obs = ex.standard(ex.dets[s0:s0 + B][:n - s0]), ex.obs[s0:s0 + B][:n - s0]
        m = len(obs)
        dec = np.asarray(fwd(E.encode(dets, d, T, sb))[0]).astype(np.uint8)
        t = lap("network", t)
        s = RO.Shots(lat, dets, dec)
        if blk % 20 == 0:                                                            # control: the events left are those of the audit's own post-processing
            res = P.postprocess(dets, dec, d, T, sb)[1]
            if ((s.first ^ res)[:, lat.mapped]).any():
                raise SystemExit("what is left is not what the audit's post-processing leaves: stop")
        time_it = blk % int(task.get("time_every", 10)) == 0
        t = lap("groups", t)
        ans = np.zeros((len(names), m), dtype=np.uint8)
        first = s.first * lat.mapped
        ans[0] = plain(dets)
        t1 = lap("plain", t)
        timed[nl + 1] += (t1 - t) * time_it
        ans[1] = s.pre ^ plain(first)
        t = lap("released", t1)
        ans[2] = strong(dets)
        t1 = lap("strong", t)
        timed[nl] += (t1 - t) * time_it
        t = t1
        n_ev = dets.sum(axis=1).astype(np.int16)
        by_layer[nl] += np.bincount(lat.kind_layer, weights=dets.sum(axis=0), minlength=2 * (T + 1)).astype(np.int64)
        left_n, mg, pf = np.zeros((nl, m), dtype=np.int16), np.zeros((nl, m), dtype=np.float32), np.zeros((nl, m), dtype=np.uint8)
        fp = np.zeros((len(final), m), dtype=np.uint8)
        own_left, rm = np.zeros((nl, m), dtype=np.int16), np.zeros((3, m), dtype=np.float32)
        order = np.argsort(s.b, kind="stable")
        lo, hi = np.searchsorted(s.b[order], np.arange(m)), np.searchsorted(s.b[order], np.arange(m), side="right")

        def whole(kept, left):
            """what is kept of the network and the lightest explanation of what is left, as edges of the device (own kind)"""
            e = prove.edge[s.c]
            x = np.bincount(s.b[kept & (e >= 0)] * lat.g.m + e[kept & (e >= 0)], minlength=m * lat.g.m).reshape(m, lat.g.m)
            return ((x + lat.g.correction(left[:, lat.g.dets])) & 1).astype(np.uint8)

        def rules():
            yield "commit", s.commit, s.base[1], None, np.ones(len(s.c), dtype=bool)
            for x in s.walk(s.left_shot, s.left_node, box):
                yield x
            for x in s.walk(s.left_shot, s.left_node, ["all"]):
                yield x
            t0 = time.perf_counter()
            none = np.zeros((m, T + 1), dtype=bool)
            left, flips, kept = give_back(s, none)                                       # (only what is no edge of the device is taken back)
            low = np.flatnonzero(np.abs(doubt(left, plain(left))) < max(G) + 0.5)            # the least delta is the margin: the other shots have no doubt anywhere
            delta = np.full((m, T + 1), np.inf)
            delta[low] = places(left[low][:, lat.g.dets], T + 1)
            free = room(whole(kept, left))
            free = np.stack([free[:, v].min(axis=1) if len(v) else np.full(m, np.inf) for v in by_round], axis=1)
            sec["places of the doubt"] = sec.get("places of the doubt", 0.0) + time.perf_counter() - t0
            half = room.D / 2 - 1e-3
            for q, find in ((G, lambda x: delta < x), (GR, lambda x: free < half + x / 2), (GS, lambda x: (delta < x) | (free < half))):
                for x in q:
                    hot = find(x)
                    for y in W:
                        z = hot.copy()
                        for k in range(1, y + 1):
                            z[:, k:] |= hot[:, :-k]
                            z[:, :-k] |= hot[:, k:]
                        left, flips, kept = give_back(s, z)
                        yield ("win", x, y), left, flips, None, kept
        t = lap("rest", t)
        for i, (_rho, left, flips, _changed, kept) in enumerate(rules()):
            left = left * lat.mapped
            t = lap("groups", t)
            a = strong(left)
            t1 = lap("strong on what is left", t)
            timed[i] += (t1 - t) * time_it
            t = t1
            ans[3 + i] = a ^ flips
            left_n[i], own_left[i] = left.sum(axis=1), left[:, lat.g.dets].sum(axis=1)
            by_layer[i] += np.bincount(lat.kind_layer, weights=left.sum(axis=0), minlength=2 * (T + 1)).astype(np.int64)
            if i >= len(boxes):                                                          # windows: answers and work; the proof of the final correction where it is asked for
                if levels[i] in final:
                    ok, good, same = prove(dets, [s.c[order[lo[j]:hi[j]]][kept[order[lo[j]:hi[j]]]] for j in range(m)], left, ans[3 + i])
                    fp[final.index(levels[i])] = ok | (~good).astype(np.uint8) << 1 | (~same).astype(np.uint8) << 2
                    t = lap("proofs", t)
                continue
            mg[i] = doubt(left, a)
            t = lap("doubt", t)
            if i < 3:
                rm[i] = room(whole(kept, left)).min(axis=1)
                t = lap("room", t)
            if i < 3:
                pf[i], good, same = prove(dets, [s.c[order[lo[j]:hi[j]]][kept[order[lo[j]:hi[j]]]] for j in range(m)], left, ans[3 + i])
                pf[i] |= (~good).astype(np.uint8) << 1 | (~same).astype(np.uint8) << 2           # bit 0: proof; bit 1: not checked (an edge is missing); bit 2: the edges give another answer
                t = lap("proofs", t)
        strange = np.bincount(s.b, weights=lat.strange[s.c], minlength=m).astype(np.int16)
        keep.append({"obs": obs.astype(np.uint8), "events": n_ev, "ans": np.packbits(ans, axis=0), "left": left_n, "left_own": own_left, "margin": mg[:len(boxes)], "proof": pf[:3], "proof_final": fp, "room": rm, "strange": strange})
        lap("rest", t)
    if not keep:
        return None
    a = {k: np.concatenate([q[k] for q in keep], axis=-1) for k in keep[0]}
    name = "%s_%s" % (task["tag"], spec.replace(":", "_").replace(".", ""))
    np.savez_compressed(os.path.join(out_dir, name + ".npz"), names=np.array(names), levels=np.array(levels), final=np.array(final), D=room.D, by_layer=by_layer, **a)
    bits = np.unpackbits(a["ans"], axis=0, count=len(names))
    err, ev = (bits != a["obs"][None]).sum(axis=1), int(a["events"].astype(np.int64).sum())
    n_t = sum(len(q["obs"]) for q in keep[::int(task.get("time_every", 10))])
    rec = {"source": spec, "name": name, "d": d, "D": room.D, "T": ex.T, "layers": T, "basis": ex.basis, "standard": ex.sym, "shots": len(a["obs"]), "cut": cut, "names": names, "errors": dict(zip(names, map(int, err))),
           "events_per_shot": ev / len(a["obs"]), "share": {k: float(a["left"][i].astype(np.int64).sum()) / ev for i, k in enumerate(levels)}, "proof": {k: float((a["proof"][i] == 1).mean()) for i, k in enumerate(boxes[:3])},
           "proof_final": {k: float((a["proof_final"][i] == 1).mean()) for i, k in enumerate(final)},
           "proof_not_checked": {k: int(((a["proof"][i] >> 1) & 1).sum()) for i, k in enumerate(boxes[:3])}, "proof_other_answer": {k: int(((a["proof"][i] >> 2) & 1).sum()) for i, k in enumerate(boxes[:3])},
           "corrections_that_are_no_edge_of_the_device": lat.no_edge, "shots_with_a_strange_correction": int((a["strange"] > 0).sum()), "microseconds_per_shot": dict(zip(levels + ["strong", "plain"], [1e6 * x / max(1, n_t) for x in timed])),
           "seconds": time.time() - t_case, "stage_seconds": sec, "forward": finfo}
    log("%s: %d shots, %.0f s (%s); errors %s; share of the events for the strong matching %s; proof %s" % (
        spec, rec["shots"], rec["seconds"], ", ".join("%s %.0f" % (k, x) for k, x in sorted(sec.items(), key=lambda q: -q[1])[:6]), ", ".join("%s %d" % x for x in rec["errors"].items()),
        ", ".join("%s %.3f" % x for x in rec["share"].items()), ", ".join("%s %.3f" % x for x in list(rec["proof"].items()) + list(rec["proof_final"].items()))))
    return rec


def run(job, task, out_dir, log=print):
    model = task.get("model", job["model"])
    net, limit = K.load_net(model), min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    CT._t0()
    out = {"tag": task["tag"], "model": model, "net_sha256": getattr(net, "sha256", None), "versions": {"pymatching": pymatching.__version__, "numpy": np.__version__}, "experiments": [], "not_done": []}
    for spec in task["sources"]:
        rec = one(spec, task, net, out_dir, limit, log)
        (out["experiments"] if rec is not None else out["not_done"]).append(rec if rec is not None else spec)
        with open(os.path.join(out_dir, "%s_reopen_device.json" % task["tag"]), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return {"tag": task["tag"], "experiments": len(out["experiments"]), "not_done": out["not_done"]}


if __name__ == "__main__":
    import sys
    # python reopen_device.py OUTDIR MODEL SHOTS SOURCE [SOURCE ...]     (a small trial on this computer; LAW_DEVICE_DIR = folder of the packed files)
    os.makedirs(sys.argv[1], exist_ok=True)
    print(run({"model": sys.argv[2], "limit_s": 3e4}, {"tag": "try", "sources": sys.argv[4:], "shots": int(sys.argv[3]), "block": 250, "torch": False}, sys.argv[1]))
