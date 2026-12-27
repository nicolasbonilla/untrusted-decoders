#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reopen.py -- how much of the decoding can a released pre-decoder do without costing accuracy, at any distance?

THE RULE.  The network corrects.  Then every GROUP of its corrections that lies NEAR an event it has left is taken back, and the
STRONG matching (the library's correlated matching, both kinds of checks) decodes what is then left: the ORIGINAL events of the
zones that were taken back, and nothing else.

  group   corrections joined by shared detectors (connected components, each kind of check by itself);
  near    some detector of the group lies within `rho` rounds, rows and columns (the largest of the three) of a SEED:
          boxR    the seeds are the events that are left, of either kind (rho = 0: such an event sits on the group itself);
          pathR   the strong matching first explains what is left, and the seeds are the detectors on its edges (rho = 0: the group and
                  the correction behind the network touch); the reopened zones then go to the strong matching once more;
  commit  nothing is taken back: the released use of the network, with the strong matching behind it;
  all     a shot in which anything is left goes whole to the strong matching (all or nothing: the 'lazy decoder' of 2001.11427
          with the network in the role of the lazy decoder).

A correction that is no edge of the decoding graph (a measurement flip in the last round: the runner moves only one of its two
events) is always taken back, except in 'commit'.  The runner hides the other kind's events of the last round from the network and from
its own matching: they take nothing back; the strong matching gets those of them that lie in a zone (all of them in the shots that
'all' hands over).

FOR EVERY SHOT, on the same shots: plain matching; the released pipeline exactly as shipped (network, then plain matching of its
residual); the strong matching of the original events; the rule for every rho.  Stored: errors, the number of events that the
strong matching gets (also by kind and by round: the first and the last rounds are special, the middle is what a long computation
sees), its measured time on some blocks, and one row for every shot on which some decoder is wrong or the rule and
the strong matching disagree.
DOUBT: in 'commit', box0, box1 the margin of the small problem is stored: with the weights of the noise and only the events that are
left (own kind), the least weight of an explanation with the other answer minus the least weight with the answer of the rule.  So the
rule 'keep the answer when the margin is at least g, else the strong matching decodes the whole shot' can be read for every g.
PROOF: for the rows where the rule at some rho disagrees with the strong matching, and for the first shots of a case, whether
the whole correction (what is kept + the edges of the strong matching) has the proof in number of faults (no logical path has
fewer than d/2 edges outside it).

CONTROLS: the events and the observable flips of 'commit' are the ones of the audit's own post-processing; every correction with
its proof explains the events and gives the stored answer; answers copied from one rho to the next are decoded again on some
blocks; single against double precision on a running sample (counted).

Task: cases [{d, T, p, shots (per basis and card), block}], seed, box, path, cards, time_every, proof_first, limit_s, tag.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pymatching

import common as K
from common import C, E, M, P


def dilate(z):
    """one more step in rounds, rows and columns: z bool (B, T, X, Y)"""
    for ax in (1, 2, 3):
        y = z.copy()
        a = [slice(None)] * 4
        b = [slice(None)] * 4
        a[ax], b[ax] = slice(1, None), slice(None, -1)
        y[tuple(a)] |= z[tuple(b)]
        y[tuple(b)] |= z[tuple(a)]
        z = y
    return z


class Lattice(object):
    """Detectors as nodes (kind, layer, check) with places; corrections of the network as links between nodes."""

    def __init__(self, d, T, basis):
        self.d, self.T, self.basis = d, T, basis
        g = C.geometry(d)
        h = self.h = g.h
        self.N, self.nd = 2 * (T + 1) * h, 2 * T * h
        node = lambda side, t, k: (side * (T + 1) + t) * h + k                       # noqa: E731
        det = np.full(self.N, -1, dtype=np.int64)
        k = np.arange(h)
        own = 0 if basis == "X" else 1
        self.own = own
        det[node(own, 0, k)] = k                                                     # group 0: the kind that is prepared
        det[node(own, T, k)] = (2 * T - 1) * h + k                                    # the readout group
        for t in range(1, T):
            det[node(0, t, k)] = (2 * t - 1) * h + k
            det[node(1, t, k)] = 2 * t * h + k
        self.det = det
        self.has = np.flatnonzero(det >= 0)
        if len(self.has) != self.nd or len(set(det[self.has].tolist())) != self.nd:
            raise SystemExit("the detectors are not numbered as expected: stop")
        self.place = np.zeros((self.N, 3), dtype=np.int64)
        for side, xy in ((0, g.x_coords), (1, g.z_coords)):
            for t in range(T + 1):
                self.place[node(side, t, k)] = np.stack([np.full(h, t), xy[:, 0] // 2, xy[:, 1] // 2], axis=1)
        # corrections in the order z_corr, x_corr (T, d*d), sx, sz (T, h)
        n = d * d
        e1, e2, lg, strange = [], [], [], []
        for side, H, L in ((0, g.hx, g.lx), (1, g.hz, g.lz)):
            for t in range(T):
                for q in range(n):
                    s = np.flatnonzero(H[:, q])
                    if len(s) not in (1, 2):
                        raise SystemExit("a data qubit with %d checks of one kind: stop" % len(s))
                    e1.append(node(side, t, s[0]))
                    e2.append(node(side, t, s[1]) if len(s) == 2 else -1)
                    lg.append(int(L[q]) if side == own else 0)
                    strange.append(False)
        for side in (0, 1):
            for t in range(T):
                for s in range(h):
                    e1.append(node(side, t, s))
                    e2.append(node(side, t + 1, s) if t + 1 < T else -1)
                    lg.append(0)
                    strange.append(t + 1 == T)
        self.e1, self.e2, self.lg, self.strange = np.array(e1), np.array(e2), np.array(lg, dtype=np.uint8), np.array(strange)
        self.nc = len(e1)
        hidden = np.zeros(self.nd, dtype=bool)                                       # the group the runner hides
        hidden[(2 * (T - 1) - (0 if own == 0 else 1)) * h + k] = True
        self.hidden = hidden
        self.hidden_node = np.zeros(self.N, dtype=bool)
        self.hidden_node[self.has] = hidden[det[self.has]]
        self.kind_layer = np.zeros(self.nd, dtype=np.int64)                          # kind * (T + 1) + layer of every detector
        self.kind_layer[det[self.has]] = np.where(self.has >= (T + 1) * h, T + 1, 0) + self.place[self.has, 0]

    def corrections(self, dec):
        c = E.corrections_from_decisions(dec, self.d)
        B = len(dec)
        return np.concatenate([c["z_corr"].reshape(B, -1), c["x_corr"].reshape(B, -1), c["sx"].reshape(B, -1), c["sz"].reshape(B, -1)], axis=1)


class Shots(object):
    """The corrections of one block of shots, their groups, and what is left when some of them are taken back."""

    def __init__(self, lat, dets, dec):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        self.lat, self.B, N = lat, len(dets), lat.N
        self.b, self.c = np.nonzero(lat.corrections(dec))
        self.u = self.b * N + lat.e1[self.c]
        v = lat.e2[self.c]
        self.v = np.where(v >= 0, self.b * N + v, -1)
        self.ev = np.zeros((self.B, N), dtype=np.uint8)
        self.ev[:, lat.has] = dets[:, lat.det[lat.has]]
        w = np.where(self.v >= 0, self.v, self.u)
        self.nodes, inv = np.unique(np.concatenate([self.u, w]), return_inverse=True)
        k, m = len(self.nodes), len(self.u)
        if m:
            g = coo_matrix((np.ones(m, dtype=np.int8), (inv[:m], inv[m:])), shape=(k, k))
            self.ng, self.group_of_node = connected_components(g, directed=False)
            self.group = self.group_of_node[inv[:m]]
        else:
            self.ng, self.group_of_node, self.group = 0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        self.node_shot, self.node_place = self.nodes // N, lat.place[self.nodes % N]
        self.bad_group = np.bincount(self.group, weights=lat.strange[self.c], minlength=self.ng) > 0
        self.flat, self.pre = self.ev.reshape(-1).copy(), np.zeros(self.B, dtype=np.uint8)
        self.toggle(np.ones(m, dtype=bool))                                          # everything committed
        self.first = self.residual()
        self.nothing = np.zeros((self.B, lat.T + 1, lat.d + 1, lat.d + 1), dtype=bool)
        self.commit = self.residual(self.nothing)                                    # what the runner hands to its matching (the own kind and the other)
        self.base = self.flat.copy(), self.pre.copy()
        left = self.flat.reshape(self.B, -1)[:, lat.has] * ~lat.hidden_node[lat.has]
        self.left_shot, j = np.nonzero(left)
        self.left_node = lat.has[j]

    def toggle(self, which):
        ids = np.concatenate([self.u[which], self.v[which & (self.v >= 0)]])
        if len(ids):
            x, n = np.unique(ids, return_counts=True)
            self.flat[x] ^= (n & 1).astype(np.uint8)
        s = self.b[which & (self.lat.lg[self.c] > 0)]
        if len(s):
            self.pre ^= (np.bincount(s, minlength=self.B) & 1).astype(np.uint8)

    def residual(self, zone=None):
        """the events left; zone: the hidden events outside of it are not handed over (None: all of them are)"""
        lat = self.lat
        x = self.flat.reshape(self.B, -1)[:, lat.has]
        if zone is not None:
            j = np.flatnonzero(lat.hidden_node[lat.has])
            q = lat.place[lat.has[j]]
            x[:, j] &= zone[:, q[:, 0], q[:, 1], q[:, 2]]
        out = np.zeros((self.B, lat.nd), dtype=np.uint8)
        out[:, lat.det[lat.has]] = x
        return out

    def walk(self, shot, node, rhos):
        """zones around the seeds (shot, node), rho growing; every walk starts from 'commit'.  rho = 'all': the whole shot of a seed.
        yields (rho, events left, observable flips of what is kept, shots that changed since the step before, corrections that are kept)"""
        lat, m = self.lat, len(self.u)
        self.flat, self.pre = self.base[0].copy(), self.base[1].copy()
        back, before, z, step = np.zeros(m, dtype=bool), self.commit, self.nothing.copy(), 0
        pl = lat.place[node]
        z[shot, pl[:, 0], pl[:, 1], pl[:, 2]] = True
        for rho in rhos:
            if rho == "all":
                some = np.zeros(self.B, dtype=bool)
                some[shot] = True
                hit = some[self.node_shot]
                z = np.broadcast_to(some[:, None, None, None], z.shape)
            else:
                while step < rho:
                    z, step = dilate(z), step + 1
                q = self.node_place
                hit = z[self.node_shot, q[:, 0], q[:, 1], q[:, 2]]
            now = (np.bincount(self.group_of_node, weights=hit, minlength=self.ng) > 0) | self.bad_group if self.ng else np.zeros(0, dtype=bool)
            want = now[self.group] if m else back
            if (back & ~want).any():
                raise SystemExit("a zone became smaller: stop")
            new = want & ~back
            self.toggle(new)
            back, now_left = want, self.residual(z)
            changed = (now_left != before).any(axis=1)
            changed[self.b[new]] = True
            before = now_left
            yield rho, now_left, self.pre.copy(), changed, ~back


def seeds_on_paths(lat, cm, left):
    """the detectors on the edges of the strong matching of what is left"""
    node_of = np.full(lat.nd, -1, dtype=np.int64)
    node_of[lat.det[lat.has]] = lat.has
    shot, node = [], []
    for i in np.flatnonzero(left.any(axis=1)):
        e = np.unique(np.asarray(cm.decode_to_edges_array(left[i], enable_correlations=True)))
        e = e[e >= 0]
        shot.append(np.full(len(e), i))
        node.append(node_of[e])
    return (np.concatenate(shot), np.concatenate(node)) if shot else (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))


class Prover(object):
    """The proof in number of faults of a whole correction (what is kept + the edges of the strong matching)."""

    def __init__(self, lat, dem, cm):
        import proofgraph as PG
        import weighted_guard as WG
        self.lat, self.cm = lat, cm
        g = self.g = PG.Graph.from_dem(dem)
        self.U = WG.Weighted(g, np.ones(g.m))
        self.key = {(min(int(a), int(c)), max(int(a), int(c))) if c < g.n else (int(a), -1): e for e, (a, c) in enumerate(zip(g.a, g.b))}
        self.edge = np.full(lat.nc, -1, dtype=np.int64)
        for c in range(lat.nc):
            if lat.strange[c]:
                continue
            u, v = lat.det[lat.e1[c]], (lat.det[lat.e2[c]] if lat.e2[c] >= 0 else -1)
            if u < 0 or g.pos[u] < 0:
                continue
            self.edge[c] = self.find(u, v)
            if self.edge[c] < 0:
                raise SystemExit("a correction of the network is no edge of the graph: stop")
            if g.par[self.edge[c]] != lat.lg[c]:                                     # (two data qubits at a side may be one edge)
                raise SystemExit("an edge and its correction do not flip the observable alike: stop")

    def find(self, u, v):
        g = self.g
        u, v = int(g.pos[u]), (int(g.pos[v]) if v >= 0 else -1)
        return self.key.get((min(u, v), max(u, v)) if v >= 0 else (u, -1), -1)

    def __call__(self, dets, kept, res, ans):
        """dets, res (n, nd), kept: list of arrays of corrections, ans: the answers -> proof (bool), edges that are missing in the graph"""
        g, R, lost = self.g, np.zeros((len(dets), self.g.m), dtype=np.uint8), np.zeros(len(dets), dtype=bool)
        for i in range(len(dets)):
            e = self.edge[kept[i]]
            for x in e[e >= 0]:
                R[i, x] ^= 1
            if res[i].any():
                for u, v in np.asarray(self.cm.decode_to_edges_array(res[i], enable_correlations=True)):
                    u, v = (int(u), int(v)) if u >= 0 else (int(v), int(u))
                    if g.pos[u] < 0:
                        continue
                    x = self.find(u, v)
                    if x < 0:
                        lost[i] = True
                    else:
                        R[i, x] ^= 1
        good = g.explains(R, dets[:, g.dets]) & ~lost
        same = g.answer(R) == ans
        proof = np.zeros(len(dets), dtype=bool)
        for s in range(0, len(dets), 100):
            proof[s:s + 100] = self.U.proven(R[s:s + 100])
        return proof & good & same, good, same


class Doubt(object):
    """the margin of the small problem: weights of the noise, events of the own kind"""

    def __init__(self, g):
        self.g, self.m = g, []
        for a in (0, 1):                                                             # side S1 as one more check: its event forces the answer
            m = pymatching.Matching()
            for e in range(g.m):
                u, v = int(g.a[e]), int(g.b[e])
                if v == g.S0:
                    m.add_boundary_edge(u, weight=float(g.w[e]), fault_ids={0} if g.par[e] else set(), merge_strategy="smallest-weight")
                else:
                    m.add_edge(u, g.n if v == g.S1 else v, weight=float(g.w[e]), fault_ids={0} if g.par[e] else set(), merge_strategy="smallest-weight")
            self.m.append(m)
        self.m = self.m[0]
        x = np.zeros((2, g.n + 1), dtype=np.uint8)
        x[1, g.n] = 1
        ans, w = self.m.decode_batch(x, return_weights=True)
        self.of_one = int(np.asarray(ans)[1, 0])                                     # the answer that the event on S1 forces when nothing else happens
        self.empty = float(w[1])

    def __call__(self, left, answer):
        """W(other answer) - W(answer), answer = the class of the correction of what is left"""
        g, n = self.g, len(left)
        ev = left[:, g.dets]
        side = np.zeros((2, n), dtype=np.float64)
        got = np.zeros((2, n), dtype=np.uint8)
        for a in (0, 1):
            y = np.concatenate([ev, np.full((n, 1), a, dtype=np.uint8)], axis=1)
            r, w = self.m.decode_batch(np.ascontiguousarray(y), return_weights=True)
            side[a], got[a] = np.asarray(w, dtype=np.float64), np.asarray(r, dtype=np.uint8)[:, 0]
        if (got[0] == got[1]).any():
            raise SystemExit("the event on the side does not force the answer: stop")
        same = got[0] == answer                                                      # which of the two explanations has the answer of the rule
        return np.where(same, side[1] - side[0], side[0] - side[1])


_CM = {}


def _start_helper(dem):
    import stim
    _CM["cm"] = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem), enable_correlations=True)


def _help(x):
    packed, nd = x
    y = np.unpackbits(packed, axis=1, count=nd)
    return np.asarray(_CM["cm"].decode_batch(np.ascontiguousarray(y[:, :_CM["cm"].num_detectors]), enable_correlations=True), dtype=np.uint8)[:, 0]


def network(net, task, log):
    """decisions of the released network in single precision; a running sample is decided again in double precision"""
    info = {"shots": 0, "sample": 0, "sample_shots_with_another_decision": 0, "sample_decisions_that_differ": 0}
    if not task.get("torch", True):
        def fwd(x):
            info["shots"] += len(x)
            return (M.forward(net, x) >= 0).astype(np.uint8)
        info["pass"] = "numpy, double precision"
        return fwd, info
    import torch
    import torch.nn.functional as F
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    W = {t: [torch.tensor(l.W, dtype=t, device=dev) for l in net.layers] for t in (torch.float32, torch.float64)}
    b = {t: [torch.tensor(l.b, dtype=t, device=dev) for l in net.layers] for t in W}
    last = len(net.layers) - 1
    info.update({"pass": "torch, single precision", "device": str(dev), "device_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"})

    def run(x, t, step):
        out = []
        with torch.no_grad():
            for s in range(0, len(x), step):
                a = torch.as_tensor(np.asarray(x[s:s + step])).to(dev).to(t)
                for li in range(last + 1):
                    a = F.conv3d(a, W[t][li], b[t][li], padding=W[t][li].shape[-1] // 2)
                    if li < last:
                        a = F.gelu(a, approximate="tanh")
                if not bool(torch.isfinite(a).all()):
                    raise FloatingPointError("non-finite logit")
                out.append((a >= 0).to(torch.uint8).cpu().numpy())
        return np.concatenate(out)

    state = {"calls": 0}

    def fwd(x):
        step = max(1, int(task.get("voxels", 1.0e6) // np.prod(x.shape[2:])))
        dec = run(x, torch.float32, step)
        if state["calls"] == 0:
            ref = (M.forward(net, x[:8]) >= 0).astype(np.uint8)
            bad = int((ref != dec[:8]).sum())
            log("pass of the run against the numpy pass on 8 shots: decisions that differ %d" % bad)
            if bad > 2:
                raise SystemExit("the pass of the run is not the network's: stop")
        if state["calls"] % 20 == 0:
            n = min(256, len(x))
            dif = (run(x[:n], torch.float64, max(1, step // 4)) != dec[:n]).reshape(n, -1).sum(axis=1)
            info["sample"] += n
            info["sample_shots_with_another_decision"] += int((dif > 0).sum())
            info["sample_decisions_that_differ"] += int(dif.sum())
        state["calls"] += 1
        info["shots"] += len(x)
        return dec
    return fwd, info


def one_case(case, task, basis, seed, fwd, out_dir, name, limit, t0, log):
    import stim
    d, T, p, B = int(case["d"]), int(case.get("T") or case["d"]), float(case["p"]), int(case.get("block", 4096))
    box, path, n_blocks = [int(r) for r in case.get("box", task["box"])], [int(r) for r in case.get("path", task["path"])], -(-int(case["shots"]) // B)
    t_case = time.time()
    lat, w = Lattice(d, T, basis), K.World(d, basis, p, T)
    dem = str(w.circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened())
    cm = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem), enable_correlations=True)
    prove = Prover(lat, dem, cm)
    strong = lambda x: np.asarray(cm.decode_batch(np.ascontiguousarray(x[:, :cm.num_detectors]), enable_correlations=True), dtype=np.uint8)[:, 0]      # noqa: E731
    doubt, with_doubt = Doubt(prove.g), ["commit", "box0", "box1"]
    helpers = None
    if int(task.get("helpers", 0)):
        from concurrent.futures import ProcessPoolExecutor
        helpers = ProcessPoolExecutor(int(task["helpers"]), mp_context=mp.get_context("spawn"), initializer=_start_helper, initargs=(dem,))

    def strong_far(x):                                                                   # the same matching, shared among helper processes
        if helpers is None or len(x) < 200:
            return strong(x)
        cuts = np.array_split(np.arange(len(x)), int(task["helpers"]))
        return np.concatenate(list(helpers.map(_help, [(np.packbits(x[c], axis=1), x.shape[1]) for c in cuts])))
    names = ["plain", "released", "strong", "commit"] + ["box%d" % r for r in box] + ["path%d" % r for r in path] + ["all"]
    nl = len(names) - 3
    rec = {"name": name, "d": d, "T": T, "basis": basis, "p": p, "seed": seed, "block": B, "names": names, "shots": 0, "blocks": 0, "events": 0,
           "events_to_strong": [0] * nl, "shots_with_nothing_to_strong": [0] * nl, "corrections": 0, "corrections_kept": [0] * nl,
           "strange_corrections": 0, "timed_shots": 0, "strong_seconds": [0.0] * (nl + 1), "plain_seconds": 0.0, "copied_answers_that_differ": 0,
           "seconds": {}, "cut": False}
    hist = np.zeros((nl + 1, 2000), dtype=np.int64)                                    # events of a shot given to the strong matching; last row: all events
    by_layer = np.zeros((nl + 1, 2 * (T + 1)), dtype=np.int64)                          # events given to the strong matching by kind and round; last row: all
    wrong_by_block, rows, proofs, margins = [], [], [], []
    m_hist = np.zeros((len(with_doubt), 3, 401), dtype=np.int64)                          # by margin (floor, from -100 to 300): shots, all their events, events given to the strong matching
    sampler = w.circuit.compile_detector_sampler(seed=seed)
    sec = rec["seconds"]
    time_every, first = int(task.get("time_every", 16)), int(task.get("proof_first", 256))

    def lap(key, t):
        now = time.perf_counter()
        sec[key] = sec.get(key, 0.0) + now - t
        return now

    def prepare():                                                                       # one thread: the shots come in the order of the sampler
        t = time.perf_counter()
        dets, obs = sampler.sample(B, separate_observables=True)
        dets, obs = np.asarray(dets, dtype=np.uint8), np.asarray(obs, dtype=np.uint8).reshape(B, -1)[:, 0]
        return dets, obs, fwd(E.encode(dets, d, T, basis)), time.perf_counter() - t

    want_proof = [i for i, r in enumerate(names[3:]) if r in task.get("proof_of", ["box1", "box2", "box3", "path0", "path1", "path2", "all"])]
    new_walk = {1, 1 + len(box), 1 + len(box) + len(path)}                               # places in the list of rules where a walk starts from 'commit' again
    ahead = ThreadPoolExecutor(1)
    nxt = ahead.submit(prepare)
    for blk in range(n_blocks):
        if time.time() - t0 > limit:
            rec["cut"] = True
            break
        t = time.perf_counter()
        dets, obs, dec, dt = nxt.result()
        sec["network and sampling, in its own thread"] = sec.get("network and sampling, in its own thread", 0.0) + dt
        t = lap("waiting for the network", t)
        timed = blk % time_every == 0
        if not timed and blk + 1 < n_blocks:                                             # on the timed blocks nothing else runs in this process
            nxt = ahead.submit(prepare)
        s = Shots(lat, dets, dec)
        t = lap("groups", t)
        if timed:                                                                    # control: the audit's own post-processing
            pre, res = P.postprocess(dets, dec, d, T, basis)
            if (s.pre != pre).any() or ((s.first ^ res)[:, ~lat.hidden]).any() or ((s.first ^ res ^ dets)[:, lat.hidden]).any():
                raise SystemExit("what is left is not what the audit's post-processing leaves: stop")
            t = lap("postprocess", t)
        ans = np.zeros((len(names), B), dtype=np.uint8)
        ans[0] = np.asarray(P.pm_decode(w.matcher, dets)).astype(np.uint8)
        dt = time.perf_counter() - t
        t = lap("plain", t)
        if timed:
            rec["plain_seconds"] += dt
        ans[1] = (s.pre ^ np.asarray(P.pm_decode(w.matcher, s.first)).astype(np.uint8)).astype(np.uint8)
        t = lap("released", t)
        ans[2] = strong(dets) if timed else strong_far(dets)
        dt = time.perf_counter() - t
        t = lap("strong", t)
        n_ev = dets.sum(axis=1).astype(np.int64)
        hist[nl] += np.bincount(np.minimum(n_ev, 1999), minlength=2000)
        rec["events"] += int(n_ev.sum())
        by_layer[nl] += np.bincount(lat.kind_layer, weights=dets.sum(axis=0), minlength=2 * (T + 1)).astype(np.int64)
        rec["corrections"] += len(s.c)
        rec["strange_corrections"] += int(lat.strange[s.c].sum())
        if timed:
            rec["timed_shots"] += B
            rec["strong_seconds"][nl] += dt
        keep_res, keep_kept, keep_changed, last = [], [], [], None
        def rules():
            yield "commit", s.commit, s.base[1], np.ones(B, dtype=bool), np.ones(len(s.c), dtype=bool)
            for x in s.walk(s.left_shot, s.left_node, box):
                yield x
            if path:
                q = time.perf_counter()
                seeds = seeds_on_paths(lat, cm, s.commit)
                sec["paths of what is left"] = sec.get("paths of what is left", 0.0) + time.perf_counter() - q
                for x in s.walk(seeds[0], seeds[1], path):
                    yield x
            for x in s.walk(s.left_shot, s.left_node, ["all"]):
                yield x
        for i, (rho, left, flips, changed, kept) in enumerate(rules()):
            t = lap("levels", t)
            if i in new_walk:
                last = committed
            n_left = left.sum(axis=1).astype(np.int64)
            if timed:
                a = strong(left)
                dt = time.perf_counter() - t
                rec["strong_seconds"][i] += dt
                whole = (left == dets).all(axis=1)
                if last is not None:
                    rec["copied_answers_that_differ"] += int((a != last)[~changed & ~whole].sum())
                rec["copied_answers_that_differ"] += int((a != ans[2])[whole].sum())
            else:
                whole = (left == dets).all(axis=1)                                     # the original events again: the answer is known
                a = np.where(whole, ans[2], 0 if last is None else last).astype(np.uint8)
                go = np.flatnonzero(changed & ~whole)
                if len(go):
                    a[go] = strong_far(left[go])
            last = a
            if i == 0:
                committed = a
            ans[3 + i] = a ^ flips
            t = lap("strong_levels", t)
            if names[3 + i] in with_doubt:
                k = with_doubt.index(names[3 + i])
                if k == 0:
                    mg = np.zeros((len(with_doubt), B))
                    go = np.arange(B)
                else:
                    mg[k] = mg[k - 1]
                    go = np.flatnonzero(changed | (a != before_a))
                before_a = a
                if len(go):
                    mg[k][go] = doubt(left[go], a[go])
                q = np.clip(np.floor(mg[k]), -100, 300).astype(np.int64) + 100
                for y, v in enumerate((None, n_ev, n_left)):
                    m_hist[k, y] += np.bincount(q, weights=v, minlength=401).astype(np.int64)
                t = lap("doubt", t)
            hist[i] += np.bincount(np.minimum(n_left, 1999), minlength=2000)
            rec["events_to_strong"][i] += int(n_left.sum())
            by_layer[i] += np.bincount(lat.kind_layer, weights=left.sum(axis=0), minlength=2 * (T + 1)).astype(np.int64)
            rec["shots_with_nothing_to_strong"][i] += int((n_left == 0).sum())
            rec["corrections_kept"][i] += int(kept.sum())
            keep_res.append(left)
            keep_kept.append(kept)
            keep_changed.append(changed)
            t = lap("strong_levels", t)
        bad = ans ^ obs[None]
        wrong_by_block.append(bad.sum(axis=1))
        look = np.flatnonzero(bad.any(axis=0) | (ans[3:] != ans[2]).any(axis=0))
        if len(look):
            mask = np.zeros(len(look), dtype=np.int64)
            for i in range(len(names)):
                mask |= bad[i][look].astype(np.int64) << i
            rows.append(np.stack([np.full(len(look), blk), look, mask, n_ev[look]], axis=1))
            margins.append(mg[:, look].T.astype(np.float32))
        # proofs: on every shot where the rule at some rho and the strong matching disagree, and on the first shots, at every rho
        at = np.flatnonzero((ans[3:] != ans[2]).any(axis=0))
        if blk == 0:
            at = np.union1d(at, np.arange(min(first, B)))
        if len(at):
            order = np.argsort(s.b, kind="stable")
            lo, hi = np.searchsorted(s.b[order], at), np.searchsorted(s.b[order], at, side="right")
            now = np.zeros((3, len(at)), dtype=bool)
            old = np.ones(len(at), dtype=bool)                                           # its correction changed since the last proof
            for i in range(nl):
                old |= keep_changed[i][at] | (i in new_walk)
                if i not in want_proof:
                    continue
                go = np.flatnonzero(old)
                old[:] = False
                if len(go):
                    kept = [s.c[order[lo[j]:hi[j]]][keep_kept[i][order[lo[j]:hi[j]]]] for j in go]
                    x = at[go]
                    now[:, go] = np.stack(prove(dets[x], kept, keep_res[i][x], ans[3 + i][x]))
                proofs.append(np.stack([np.full(len(at), blk), at, np.full(len(at), i), now[0], now[1], now[2], ans[3 + i][at] ^ obs[at], ans[2][at] ^ obs[at]], axis=1).astype(np.int64))
        lap("proofs", t)
        if timed and blk + 1 < n_blocks:
            nxt = ahead.submit(prepare)
        rec["shots"] += B
        rec["blocks"] += 1
        if (blk + 1) % max(1, n_blocks // 4) == 0:
            e = np.sum(wrong_by_block, axis=0)
            log("%s: %d of %d shots, %.0f s; errors %s" % (name, rec["shots"], n_blocks * B, time.time() - t_case, ", ".join("%s %d" % x for x in zip(names, e))))
    ahead.shutdown(wait=True)
    if helpers is not None:
        helpers.shutdown(wait=True)
    if rec["blocks"]:
        W = np.array(wrong_by_block, dtype=np.int64)
        rec["errors"] = W.sum(axis=0).tolist()
        rec["case_seconds"] = time.time() - t_case
        np.savez_compressed(os.path.join(out_dir, name + ".npz"), wrong_by_block=W, rows=np.concatenate(rows) if rows else np.zeros((0, 4), np.int64),
                            proofs=np.concatenate(proofs) if proofs else np.zeros((0, 8), np.int64), hist=hist, by_layer=by_layer, names=np.array(names),
                            margins=np.concatenate(margins) if margins else np.zeros((0, len(with_doubt)), np.float32), margin_hist=m_hist, margin_names=np.array(with_doubt))
        rec["share_to_strong"] = [x / max(1, rec["events"]) for x in rec["events_to_strong"]]
        L = by_layer.reshape(nl + 1, 2, T + 1)[:, :, T // 2 - 1:T // 2 + 2].sum(axis=(1, 2))
        rec["share_in_the_middle"] = (L[:nl] / max(1, L[nl])).tolist()                  # three rounds in the middle, both kinds
        log("%s: DONE, %d shots, %.0f s (%s); errors %s; share of the events for the strong matching %s"
            % (name, rec["shots"], rec["case_seconds"], ", ".join("%s %.0f" % (k, v) for k, v in sorted(sec.items(), key=lambda q: -q[1])[:6]),
               ", ".join("%s %d" % x for x in zip(names, rec["errors"])), ", ".join("%.4f" % x for x in rec["share_to_strong"]))
            + "; in the middle of the time %s" % ", ".join("%.4f" % x for x in rec["share_in_the_middle"]))
    return rec


def _card(card, job, task, out_dir, t0, limit):
    """one graphics card: every case, with its own shots"""
    log = lambda s: print("[card %d +%7.1fs] %s" % (card, time.time() - t0, s), flush=True)     # noqa: E731
    try:
        if task.get("torch", True) and task.get("cards", 1) > 1:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(card)
        net = K.load_net(task.get("model", job["model"]))
        fwd, info = network(net, task, log)
        out = {"tag": task["tag"], "card": card, "model": task.get("model", job["model"]), "net_sha256": getattr(net, "sha256", None), "box": task["box"], "path": task["path"],
               "versions": {"pymatching": pymatching.__version__, "numpy": np.__version__}, "cases": [], "forward": info}
        for k, case in enumerate(task["cases"]):
            for bi, basis in enumerate(case.get("bases", ["X", "Z"])):
                if time.time() - t0 > limit:
                    log("time limit reached before case %d %s" % (k, basis))
                    return 0
                name = "%s_c%d_%02d_d%d_p%s_%s" % (task["tag"], card, k, int(case["d"]), ("%g" % float(case["p"])).replace("0.", ""), basis.lower())
                seed = int(task["seed"]) + 10000 * card + 10 * k + bi
                rec = one_case(case, task, basis, seed, fwd, out_dir, name, limit, t0, log)
                out["cases"].append(rec)
                with open(os.path.join(out_dir, "%s_c%d_reopen.json" % (task["tag"], card)), "w", encoding="utf-8") as fh:
                    json.dump(out, fh, indent=1)
        return 0
    except BaseException:
        log("STOP\n" + traceback.format_exc())
        raise


def run(job, task, out_dir, log=print):
    import certified as CT
    t0, limit = CT._t0(), min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    cards = int(task.get("cards", 1))
    if cards > 1:
        import subprocess
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        have = len([x for x in r.stdout.splitlines() if x.startswith("GPU ")])
        log("graphics cards in this machine: %d" % have)
        if not have:
            raise SystemExit("no graphics card: stop")
        cards = min(cards, have)
        task = dict(task, cards=cards)
    if cards == 1:
        _card(0, job, task, out_dir, t0, limit)
        return {"tag": task["tag"], "cards": 1}
    ctx = mp.get_context(task.get("start", "fork"))
    ps = [ctx.Process(target=_card, args=(c, job, task, out_dir, t0, limit)) for c in range(cards)]
    for q in ps:
        q.start()
    for q in ps:
        q.join()
    codes = [q.exitcode for q in ps]
    log("cards finished with codes %r" % codes)
    if any(codes):
        raise SystemExit("a card stopped: %r" % codes)
    return {"tag": task["tag"], "cards": cards}


# ------------------------------------------------------------------------------------------------------------------------------ the program against slow ones
def selftest(d=5, T=5, p=0.01, shots=200, seed=3, model="fast"):
    """groups, zones and what is left against a slow program that walks from correction to correction"""
    import stim
    net = K.load_net(model)
    bad = 0
    for basis in ("X", "Z"):
        lat, w = Lattice(d, T, basis), K.World(d, basis, p, T)
        dets, _obs = w.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
        dets = np.asarray(dets, dtype=np.uint8)
        dec = (M.forward(net, E.encode(dets, d, T, basis)) >= 0).astype(np.uint8)
        s = Shots(lat, dets, dec)
        cor = lat.corrections(dec)
        dem = str(w.circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened())
        cm = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem), enable_correlations=True)
        rhos, on_path = [0, 1, 2, 3, 4], seeds_on_paths(lat, cm, s.commit)
        got = ([("commit", s.commit, s.base[1], None, None)] + list(s.walk(s.left_shot, s.left_node, rhos)) + list(s.walk(on_path[0], on_path[1], rhos[:3]))
               + list(s.walk(s.left_shot, s.left_node, ["all"])))
        for i in range(shots):
            cs = np.flatnonzero(cor[i]).tolist()
            ends = {c: [x for x in (lat.e1[c], lat.e2[c]) if x >= 0] for c in cs}
            groups, todo = [], set(cs)
            while todo:
                g, front = set(), [todo.pop()]
                while front:
                    c = front.pop()
                    g.add(c)
                    near = [x for x in todo if set(ends[x]) & set(ends[c])]
                    todo -= set(near)
                    front += near
                groups.append(g)

            def left_of(keep, zone):
                x = np.zeros(lat.N, dtype=np.uint8)
                x[lat.has] = dets[i, lat.det[lat.has]]
                f = 0
                for c in keep:
                    for y in ends[c]:
                        x[y] ^= 1
                    f ^= int(lat.lg[c])
                r, seen = np.zeros(lat.nd, dtype=np.uint8), [y for y in lat.has if x[y] and not lat.hidden_node[y]]
                for y in lat.has:
                    if x[y] and (not lat.hidden_node[y] or zone(y)):
                        r[lat.det[y]] = 1
                return r, f, seen
            r0, f0, ev = left_of(cs, lambda y: False)
            slow = [(r0, f0)]
            if sorted(s.left_node[s.left_shot == i].tolist()) != sorted(ev):
                bad += 1
            for rho, ev in [(r, ev) for r in rhos] + [(r, on_path[1][on_path[0] == i].tolist()) for r in rhos[:3]] + [("all", ev)]:
                keep = []
                for g in groups:
                    nodes = [y for c in g for y in ends[c]]
                    if rho == "all":
                        back = len(ev) > 0
                    else:
                        back = any(np.abs(lat.place[y] - lat.place[z]).max() <= rho for y in nodes for z in ev)
                    if not back and not any(lat.strange[c] for c in g):
                        keep += list(g)
                slow.append(left_of(keep, (lambda y: len(ev) > 0) if rho == "all" else (lambda y: any(np.abs(lat.place[y] - lat.place[z]).max() <= rho for z in ev)))[:2])
            for (rho, left, flips, _ch, _k), (r, f) in zip(got, slow):
                bad += int((left[i] != r).any() or flips[i] != f)
        import proofgraph as PG                                                      # the margin against the lightest explanations, edge by edge
        g = PG.Graph.from_dem(dem)
        ev = s.commit[:, g.dets]
        slow = [g.cost(g.forced(ev, np.full(shots, a, dtype=np.uint8))) for a in (0, 1)]
        a = np.asarray(cm.decode_batch(np.ascontiguousarray(s.commit[:, :cm.num_detectors]), enable_correlations=True), dtype=np.uint8)[:, 0]
        far = float(np.abs(Doubt(g)(s.commit, a) - np.where(a == 0, slow[1] - slow[0], slow[0] - slow[1])).max())
        print("   basis %s: margins, largest difference from the slow program %.2g" % (basis, far))
        bad += far > 0.05
    print("selftest d=%d T=%d p=%g: %d shots of both bases, %d levels each: cases that differ from the slow program: %d" % (d, T, p, 2 * shots, len(got), bad))
    return bad


if __name__ == "__main__":
    raise SystemExit(1 if selftest(3, 3, 0.02, 150) + selftest(5, 5, 0.01, 120) + selftest(7, 5, 0.006, 60) else 0)
