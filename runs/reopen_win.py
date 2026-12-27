#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reopen_win.py -- windows around a doubt in simulated circuit noise: how much of the decoding does a released pre-decoder do at
distances 9 to 21, what does it cost in errors against the strong matching alone, and how long does each part take?

The rules, groups, margin, proof and controls of reopen.py; the windows of reopen_device.py with the exact doubt of the Supplemental Material,
Proposition prop:place (one matching per round).  Thresholds are fractions of the weighted distance D of the error model, so that one
rule reads alike at every distance.

  plain, released, strong   as in reopen.py (strong: the library's correlated matching of all events, both kinds of checks);
  commit, boxR, all         as in reopen.py;
  back                      every correction of the network is kept except those that are no edge of the decoding graph; the strong
                            matching decodes what is left (the windows below with no round given back);
  winG_W                    every round with delta(t) < G% of D, and W rounds on each side of it, is given back: the corrections of the
                            network that touch these rounds are taken back and the strong matching decodes the original events there
                            together with what is left elsewhere;
  roomG_W                   the same for the rounds where room(v) < (D + G% of D)/2 at some check: room(v) is the least weight outside R
                            of a path between the two sides through v, R = the corrections kept + the lightest explanation of what is
                            left (the numbers of the proof between neighbours);
  safeG_W                   delta(t) < G% of D, or room(v) < D/2.

delta(t): with R the lightest explanation of what is left (own kind, weights of the noise), the least w(P minus R) - w(P and R) over the
paths P between the two sides that end at side S1 in round t.  Its least value over the rounds is the margin of the shot: a control.

TIMES.  On every `time_every`-th block (from block 1 on) nothing else runs in the process (the network of the next block waits; with two
cards the other card's process runs on other cores), and every part is timed with a wall clock (time.perf_counter): the groups of corrections, the runner's own post-processing, plain matching, the strong matching of all
events, of what each rule gives, the margin, the places of the doubt, the room and the giving back.  The network of the block after a
timed block runs alone and is timed too.  So the time behind the network of every rule is a sum of measured parts, to be set against
the strong matching of all events.

A COSTLY SECOND DECODER (task "heavy": members, sigma, every, rules): the majority of `members` correlated matchings, each with the
probabilities of the error model multiplied by its own random factors exp(sigma x normal) (harmonized ensembles, arXiv:2401.12434; member 0
has the error model itself).  On every `every`-th block it decodes all events and what the named rules give, and it is timed on the timed
blocks: the time behind the network when the second decoder costs about `members` matchings.

STORED for every shot: the answers (packed bits), the events given to the strong matching by every rule, the number of rounds given
back by every window rule, the margin of what is left and the least room; per round the least room (all shots) and delta (the shots
whose margin is below the largest threshold).

Task: cases [{d, T, p, shots, block, bases}], seed, box, win, room, safe (thresholds in % of D), windows, proof_of, proof_every,
time_every, cards, torch, limit_s, tag.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pymatching
import scipy.sparse.csgraph  # noqa: F401  (loaded here once: its first loading is not part of any timed block)

import common as K
from common import E, M, P
import reopen as RO


class Places(object):
    """delta(t), Supplemental Material: least extra weight if one path between the sides that ends at side S1 in round t is
    exchanged in the lightest explanation R.  One matching per round, in which the edges to S1 of the other rounds are kept as they are
    in R.  (The class Places of reopen_device.py, sha256 f42cabad4efb23aa..., with R as an optional argument.)"""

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

    def __call__(self, ev, rounds, R=None):
        """ev (shots, checks) -> delta (shots, rounds), infinite where no edge to S1 exists"""
        g, out = self.g, np.full((len(ev), rounds), np.inf)
        if not len(ev):
            return out
        R = g.correction(ev) if R is None else R
        base, X, w = g.cost(R), R[:, self.one].astype(np.uint8), g.w[self.one]
        for i, t in enumerate(self.rounds):
            here, y = self.of == i, np.zeros((len(ev), g.n + 1), dtype=np.uint8)
            y[:, :g.n] = ev
            np.bitwise_xor.at(y.T, g.a[self.one[~here]], X[:, ~here].T)              # what the kept edges to S1 already explain
            y[:, g.n] = (X[:, here].sum(axis=1) + 1) & 1
            out[:, t] = np.asarray(self.m[i].decode_batch(np.ascontiguousarray(y), return_weights=True)[1]) + X[:, ~here] @ w[~here] - base
        return out


class Room(object):
    """room(v): least weight outside a correction R of a path between the two sides through check v (the class Room of reopen_device.py,
    in pieces of `chunk` shots)"""

    def __init__(self, g):
        import weighted_guard as WG
        self.g = g
        self.D = WG.Weighted(g).D
        src, dst, e = np.concatenate([g.a, g.b]), np.concatenate([g.b, g.a]), np.concatenate([np.arange(g.m)] * 2)
        keep = dst < g.n
        o = np.argsort(dst[keep], kind="stable")
        self.src, self.e = src[keep][o], e[keep][o]
        self.start = np.unique(dst[keep][o], return_index=True)[1]
        if len(self.start) != g.n:
            raise SystemExit("a check without edges: stop")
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

    def __call__(self, R, chunk=256):
        out = np.empty((len(R), self.g.n), dtype=np.float32)
        for s in range(0, len(R), chunk):
            c = np.where(R[s:s + chunk][:, self.e] > 0, np.float32(0), self.w[self.e])
            out[s:s + chunk] = self.flood(c, self.g.S0, self.g.S1) + self.flood(c, self.g.S1, self.g.S0)
        return out


def give_back(s, rounds):
    """rounds (shots, layers) bool: every group of corrections with a check in these rounds is taken back, and every group with a
    correction that is no edge of the graph -> events left (the hidden events of these rounds are handed over), observable flips of
    what is kept, corrections kept"""
    s.flat, s.pre = s.base[0].copy(), s.base[1].copy()
    if s.ng:
        hit = rounds[s.node_shot, s.node_place[:, 0]]
        now = (np.bincount(s.group_of_node, weights=hit, minlength=s.ng) > 0) | s.bad_group
        want = now[s.group]
    else:
        want = np.zeros(len(s.u), dtype=bool)
    s.toggle(want)
    return s.residual(np.broadcast_to(rounds[:, :, None, None], s.nothing.shape)), s.pre.copy(), ~want


def widen(hot, W):
    """W rounds on each side of every hot round"""
    z = hot.copy()
    for k in range(1, W + 1):
        z[:, k:] |= hot[:, :-k]
        z[:, :-k] |= hot[:, k:]
    return z


LINE = re.compile(r"^(\s*)error\(([^)]*)\)(.*)$")


def perturbed(text, sigma, seed):
    """the error model with every probability multiplied by its own random factor (as in ensemble.py)"""
    rng, out = np.random.default_rng(seed), []
    for line in text.splitlines():
        m = LINE.match(line)
        if m:
            p = min(0.49, float(m.group(2)) * math.exp(sigma * rng.standard_normal()))
            line = "%serror(%.12g)%s" % (m.group(1), p, m.group(3))
        out.append(line)
    return "\n".join(out)


class Ensemble(object):
    """the majority of correlated matchings with perturbed probabilities; member 0 has the error model itself"""

    def __init__(self, dem, members, sigma, seed):
        import stim
        if members % 2 == 0:
            raise SystemExit("an even number of members: stop")
        self.m = [pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem if i == 0 else perturbed(dem, sigma, seed + i)), enable_correlations=True)
                  for i in range(members)]

    def __call__(self, x):
        v = np.zeros(len(x), dtype=np.int64)
        for m in self.m:
            v += np.asarray(m.decode_batch(np.ascontiguousarray(x[:, :m.num_detectors]), enable_correlations=True), dtype=np.uint8)[:, 0]
        return (2 * v > len(self.m)).astype(np.uint8)


def machine():
    out = {"cores": os.cpu_count()}
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            out["cpu"] = next((x.split(":", 1)[1].strip() for x in fh if x.startswith("model name")), "?")
    except OSError:
        import platform
        out["cpu"] = platform.processor() or "?"
    return out


def one_case(case, task, basis, seed, fwd, out_dir, name, limit, t0, log):
    import stim
    d, T, p, B = int(case["d"]), int(case.get("T") or case["d"]), float(case["p"]), int(case.get("block", 1024))
    n_blocks = -(-int(case["shots"]) // B)
    t_case = time.time()
    lat, w = RO.Lattice(d, T, basis), K.World(d, basis, p, T)
    dem = str(w.circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened())
    cm = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem), enable_correlations=True)
    prove = RO.Prover(lat, dem, cm)
    g = prove.g
    strong = lambda x: np.asarray(cm.decode_batch(np.ascontiguousarray(x[:, :cm.num_detectors]), enable_correlations=True), dtype=np.uint8)[:, 0]      # noqa: E731
    plain = lambda x: np.asarray(P.pm_decode(w.matcher, x)).astype(np.uint8)                                                                            # noqa: E731
    doubt, room = RO.Doubt(g), Room(g)
    D = room.D
    layer = lat.kind_layer[g.dets] % (T + 1)
    places, by_round = Places(g, layer), [np.flatnonzero(layer == t) for t in range(T + 1)]
    box = [int(r) for r in case.get("box", task.get("box", [0, 2, 4]))]
    WIN, ROOM, SAFE = ([int(x) for x in case.get(k, task.get(k, dflt))] for k, dflt in (("win", [20, 35, 50]), ("room", [0, 25]), ("safe", [20, 35, 50])))
    WS = [int(x) for x in case.get("windows", task.get("windows", [2, 4]))]
    wins = [(fam, G, W) for fam, q in (("win", WIN), ("room", ROOM), ("safe", SAFE)) for G in q for W in WS]
    names = ["plain", "released", "strong", "commit"] + ["box%d" % r for r in box] + ["all", "back"] + ["%s%d_%d" % x for x in wins]
    nl, first_win = len(names) - 3, len(names) - len(wins)
    proof_of = [k for k in case.get("proof_of", task.get("proof_of", ["back", "win35_4", "safe35_4"])) if k in names]
    proof_every, time_every = int(task.get("proof_every", 8)), int(task.get("time_every", 8))
    gmax = max([G for fam, G, W in wins if fam in ("win", "safe")] + [0]) / 100.0 * D
    hv = case.get("heavy", task.get("heavy"))
    heavy = Ensemble(dem, int(hv["members"]), float(hv["sigma"]), int(hv.get("seed", 7000)) + 100 * d) if hv else None
    heavy_of = [k for k in hv.get("rules", ["back", "win35_4", "safe35_4"]) if k in names] if hv else []
    heavy_every = int(hv.get("every", 2)) if hv else 1
    if heavy is not None and time_every % heavy_every:
        raise SystemExit("every timed block must be a block of the costly decoder: stop")
    hnames = ["heavy"] + ["heavy " + k for k in heavy_of] if hv else []
    rec = {"name": name, "d": d, "T": T, "basis": basis, "p": p, "seed": seed, "block": B, "names": names, "D": D, "graph": {"checks": int(g.n), "edges": int(g.m)},
           "thresholds_in_weights": {"%s%d_%d" % x: x[1] / 100.0 * D for x in wins}, "shots": 0, "blocks": 0, "events": 0, "events_to_strong": [0] * nl,
           "shots_with_nothing_to_strong": [0] * nl, "corrections": 0, "strange_corrections": 0, "timed_shots": 0, "seconds": {}, "timed_seconds": {},
           "network_alone": {"shots": 0, "sampling": 0.0, "encoding": 0.0, "network": 0.0}, "controls": {"postprocess_blocks": 0, "margin_checked": 0, "margin_differs": 0,
           "largest_margin_difference": 0.0, "all_rounds_back_differs": 0, "no_round_back_differs": 0}, "proof_of": proof_of, "proofs": {k: [0, 0, 0] for k in proof_of}, "heavy": hv, "heavy_names": hnames, "heavy_blocks": 0, "cut": False}
    by_layer = np.zeros((nl + 1, 2 * (T + 1)), dtype=np.int64)
    keep = []
    sampler = w.circuit.compile_detector_sampler(seed=seed)
    sec, tsec, ctl = rec["seconds"], rec["timed_seconds"], rec["controls"]

    def tick(key, t, timed):
        now = time.perf_counter()
        sec[key] = sec.get(key, 0.0) + now - t
        if timed:
            tsec[key] = tsec.get(key, 0.0) + now - t
        return now

    def prepare():                                                                       # one thread: the shots come in the order of the sampler
        t = time.perf_counter()
        dets, obs = sampler.sample(B, separate_observables=True)
        dets, obs = np.asarray(dets, dtype=np.uint8), np.asarray(obs, dtype=np.uint8).reshape(B, -1)[:, 0]
        t1 = time.perf_counter()
        x = E.encode(dets, d, T, basis)
        t2 = time.perf_counter()
        dec = fwd(x)
        return dets, obs, dec, (t1 - t, t2 - t1, time.perf_counter() - t2)

    ahead = ThreadPoolExecutor(1)
    nxt, alone = ahead.submit(prepare), False
    for blk in range(n_blocks):
        if time.time() - t0 > limit:
            rec["cut"] = True
            log("%s cut by the clock after %d blocks" % (name, blk))
            break
        t = time.perf_counter()
        dets, obs, dec, parts = nxt.result()
        t = tick("waiting for the network", t, False)
        if alone:                                                                        # this network ran with nothing else in the process
            q = rec["network_alone"]
            q["shots"] += B
            q["sampling"], q["encoding"], q["network"] = q["sampling"] + parts[0], q["encoding"] + parts[1], q["network"] + parts[2]
        timed = blk % time_every == 1 % time_every                                       # (block 0 is not timed: everything has been used once)
        hblk = heavy is not None and blk % heavy_every == 1 % heavy_every
        alone = timed
        if not timed and blk + 1 < n_blocks:
            nxt = ahead.submit(prepare)
        s = RO.Shots(lat, dets, dec)
        t = tick("groups", t, timed)
        if timed or blk % 16 == 0:                                                       # control: the audit's own post-processing
            pre, res = P.postprocess(dets, dec, d, T, basis)
            t = tick("runner's post-processing", t, timed)
            if (s.base[1] != pre).any() or ((s.first ^ res)[:, ~lat.hidden]).any() or ((s.first ^ res ^ dets)[:, lat.hidden]).any():
                raise SystemExit("what is left is not what the audit's post-processing leaves: stop")
            ctl["postprocess_blocks"] += 1
        ans = np.zeros((len(names), B), dtype=np.uint8)
        left_n = np.zeros((nl, B), dtype=np.int16)
        back_rounds = np.zeros((len(wins), B), dtype=np.uint8)
        n_ev = dets.sum(axis=1).astype(np.int64)
        ans[0] = plain(dets)
        t = tick("plain: all events", t, timed)
        ans[1] = s.base[1] ^ plain(s.first)
        t = tick("plain: what the network leaves (released)", t, timed)
        ans[2] = strong(dets)
        t = tick("strong: all events", t, timed)
        kept_of, lefts = {}, {}

        def put(i, key, left, flips, kept, t):
            a = strong(left)
            t = tick("strong: " + key, t, timed)
            ans[i] = a ^ flips
            left_n[i - 3] = left.sum(axis=1)
            by_layer[i - 3] += np.bincount(lat.kind_layer, weights=left.sum(axis=0), minlength=2 * (T + 1)).astype(np.int64)
            if key in proof_of:
                kept_of[key] = (left, kept, i)
            if key in heavy_of:
                lefts[key] = (left, flips)
            return t
        t = put(3, "commit", s.commit, s.base[1], np.ones(len(s.c), dtype=bool), t)
        i = 4
        for rho, left, flips, _ch, kept in s.walk(s.left_shot, s.left_node, box):
            t = tick("zones: box%d" % rho, t, timed)
            t = put(i, "box%d" % rho, left, flips, kept, t)
            i += 1
        for rho, left, flips, _ch, kept in s.walk(s.left_shot, s.left_node, ["all"]):
            t = tick("zones: all", t, timed)
            t = put(i, "all", left, flips, kept, t)
            i += 1
        none = np.zeros((B, T + 1), dtype=bool)
        left0, flips0, kept0 = give_back(s, none)
        t = tick("give back: back", t, timed)
        t = put(i, "back", left0, flips0, kept0, t)
        i += 1
        ev0 = left0[:, g.dets]
        R0 = g.correction(ev0)
        t = tick("lightest explanation of what is left", t, timed)
        margin = doubt(left0, g.answer(R0))
        t = tick("margin", t, timed)
        delta = np.full((B, T + 1), np.inf)
        low = np.flatnonzero(margin < gmax + 0.5)                                       # the least delta is the margin: the other shots have no doubt anywhere
        if len(low):
            delta[low] = places(ev0[low], T + 1, R0[low])
        t = tick("places of the doubt", t, timed)
        if len(low):                                                                     # control: Proposition prop:place (i)
            dif = np.abs(delta[low].min(axis=1) - margin[low])
            ctl["margin_checked"] += len(low)
            ctl["margin_differs"] += int((dif > 1e-3 * max(1.0, D)).sum())
            ctl["largest_margin_difference"] = max(ctl["largest_margin_difference"], float(dif.max()))
        e = prove.edge[s.c]
        sel = kept0 & (e >= 0)
        Rw = R0.copy()
        np.bitwise_xor.at(Rw, (s.b[sel], e[sel]), np.uint8(1))
        free_v = room(Rw)
        free = np.stack([free_v[:, v].min(axis=1) if len(v) else np.full(B, np.inf, dtype=np.float32) for v in by_round], axis=1)
        least_room = free_v.min(axis=1)
        t = tick("room", t, timed)
        half = D / 2 - 1e-3
        for k, (fam, G, W) in enumerate(wins):
            x = G / 100.0 * D
            hot = delta < x if fam == "win" else (free < half + x / 2 if fam == "room" else (delta < x) | (free < half))
            z = widen(hot, W)
            back_rounds[k] = z.sum(axis=1)
            key = "%s%d_%d" % (fam, G, W)
            left, flips, kept = give_back(s, z)
            t = tick("give back: " + key, t, timed)
            t = put(i, key, left, flips, kept, t)
            i += 1
        hans = np.zeros((len(hnames), B), dtype=np.uint8)
        if hblk:                                                                         # the costly second decoder: all events, and what the named rules give
            hans[0] = heavy(dets)
            t = tick("heavy: all events", t, timed)
            for j, key in enumerate(heavy_of):
                left, flips = lefts[key]
                hans[1 + j] = heavy(left) ^ flips
                t = tick("heavy: " + key, t, timed)
            rec["heavy_blocks"] += 1
        if blk == 0:                                                                     # controls: every round given back is the strong matching; no round is 'back'
            left, flips, _kept = give_back(s, np.ones((B, T + 1), dtype=bool))
            ctl["all_rounds_back_differs"] += int(((left != dets).any(axis=1) | (flips != 0)).sum())
            left, flips, _kept = give_back(s, none)
            ctl["no_round_back_differs"] += int(((left != left0).any(axis=1) | (flips != flips0)).sum())
            t = time.perf_counter()
        if blk % proof_every == 0 and kept_of:                                            # the proof in number of faults of the whole correction
            order = np.argsort(s.b, kind="stable")
            lo, hi = np.searchsorted(s.b[order], np.arange(B)), np.searchsorted(s.b[order], np.arange(B), side="right")
            for key, (left, kept, j) in kept_of.items():
                ok, good, same = prove(dets, [s.c[order[lo[q]:hi[q]]][kept[order[lo[q]:hi[q]]]] for q in range(B)], left, ans[j])
                c = rec["proofs"][key]
                c[0], c[1], c[2] = c[0] + B, c[1] + int(ok.sum()), c[2] + int((~good | ~same).sum())
            t = tick("proofs (not part of any rule)", t, False)
        rec["shots"] += B
        rec["blocks"] += 1
        rec["events"] += int(n_ev.sum())
        rec["corrections"] += len(s.c)
        rec["strange_corrections"] += int(lat.strange[s.c].sum())
        rec["timed_shots"] += B * timed
        for j in range(nl):
            rec["events_to_strong"][j] += int(left_n[j].astype(np.int64).sum())
            rec["shots_with_nothing_to_strong"][j] += int((left_n[j] == 0).sum())
        by_layer[nl] += np.bincount(lat.kind_layer, weights=dets.sum(axis=0), minlength=2 * (T + 1)).astype(np.int64)
        lowd = np.full((B, T + 1), np.inf, dtype=np.float32)
        lowd[low] = delta[low]
        keep.append({"obs": obs, "events": n_ev.astype(np.int32), "ans": np.packbits(ans, axis=0), "left": left_n, "rounds_back": back_rounds,
                     "margin": margin.astype(np.float32), "least_room": least_room.astype(np.float32), "room_by_round": free.astype(np.float16),
                     "low": low.astype(np.int32) + blk * B, "delta_low": lowd[low], "heavy_ans": np.packbits(hans, axis=0) if hnames else np.zeros((0, B), np.uint8),
                     "heavy_done": np.full(B, hblk, dtype=np.uint8)})
        if timed and blk + 1 < n_blocks:
            nxt = ahead.submit(prepare)
        if (blk + 1) % max(1, n_blocks // 4) == 0:
            err = sum((np.unpackbits(q["ans"], axis=0, count=len(names)) != q["obs"][None]).sum(axis=1) for q in keep)
            log("%s: %d of %d shots, %.0f s; errors %s" % (name, rec["shots"], n_blocks * B, time.time() - t_case, ", ".join("%s %d" % x for x in zip(names, err))))
    ahead.shutdown(wait=True)
    if not rec["blocks"]:
        return rec
    a = {k: np.concatenate([q[k] for q in keep], axis=-1 if k in ("ans", "left", "rounds_back", "heavy_ans") else 0) for k in keep[0]}
    bits = np.unpackbits(a["ans"], axis=0, count=len(names))
    rec["errors"] = (bits != a["obs"][None]).sum(axis=1).astype(int).tolist()
    np.savez_compressed(os.path.join(out_dir, name + ".npz"), names=np.array(names), by_layer=by_layer, D=D, **a)
    if hnames:
        hb, done = np.unpackbits(a["heavy_ans"], axis=0, count=len(hnames)), a["heavy_done"] > 0
        rec["heavy_errors"] = (hb[:, done] != a["obs"][done][None]).sum(axis=1).astype(int).tolist()
        rec["errors_on_heavy_blocks"] = (bits[:, done] != a["obs"][done][None]).sum(axis=1).astype(int).tolist()
        rec["heavy_shots"] = int(done.sum())
    rec["share_to_strong"] = [x / max(1, rec["events"]) for x in rec["events_to_strong"]]
    L = by_layer.reshape(nl + 1, 2, T + 1)[:, :, T // 2 - 1:T // 2 + 2].sum(axis=(1, 2))
    rec["share_in_the_middle"] = (L[:nl] / max(1, L[nl])).tolist()
    n_t = max(1, rec["timed_shots"])
    us = {k: 1e6 * v / n_t for k, v in tsec.items()}
    rec["microseconds_per_shot"] = us
    common = us.get("groups", 0.0) + us.get("give back: back", 0.0) + us.get("lightest explanation of what is left", 0.0)
    need = {"win": ("margin", "places of the doubt"), "room": ("room",), "safe": ("margin", "places of the doubt", "room")}

    def finding(key):                                                                    # the time of finding what a rule gives, without its second decoder
        if key == "back":
            return common
        fam = key.rstrip("0123456789_")
        return common + sum(us.get(k, 0.0) for k in need[fam]) + us.get("give back: " + key, 0.0)
    rec["microseconds_behind_the_network"] = dict(
        [("strong", us.get("strong: all events", 0.0)), ("released", us.get("runner's post-processing", 0.0) + us.get("plain: what the network leaves (released)", 0.0)),
         ("commit", us.get("groups", 0.0) + us.get("strong: commit", 0.0)), ("back", common + us.get("strong: back", 0.0))]
        + [("%s%d_%d" % (fam, G, W), common + sum(us.get(k, 0.0) for k in need[fam]) + us.get("give back: %s%d_%d" % (fam, G, W), 0.0) + us.get("strong: %s%d_%d" % (fam, G, W), 0.0))
           for fam, G, W in wins]
        + ([("heavy", us.get("heavy: all events", 0.0))] + [("heavy " + k, finding(k) + us.get("heavy: " + k, 0.0)) for k in heavy_of] if hnames else []))
    q = rec["network_alone"]
    rec["network_alone"]["microseconds_per_shot"] = {k: 1e6 * q[k] / max(1, q["shots"]) for k in ("sampling", "encoding", "network")}
    rec["case_seconds"] = time.time() - t_case
    log("%s: DONE, %d shots, %.0f s; errors %s; share for the strong matching %s; microseconds behind the network %s; controls %s" % (
        name, rec["shots"], rec["case_seconds"], ", ".join("%s %d" % x for x in zip(names, rec["errors"])),
        ", ".join("%s %.4f" % x for x in zip(names[3:], rec["share_to_strong"])), ", ".join("%s %.0f" % x for x in rec["microseconds_behind_the_network"].items()), ctl))
    return rec


def _card(card, job, task, out_dir, t0, limit):
    """one graphics card (or the processor): every case, with its own shots"""
    log = lambda s: print("[card %d +%7.1fs] %s" % (card, time.time() - t0, s), flush=True)     # noqa: E731
    try:
        if task.get("torch", True) and task.get("cards", 1) > 1:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(card)
        net = K.load_net(task.get("model", job["model"]))
        fwd, info = RO.network(net, task, log)
        out = {"tag": task["tag"], "card": card, "model": task.get("model", job["model"]), "net_sha256": getattr(net, "sha256", None), "machine": machine(),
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
                with open(os.path.join(out_dir, "%s_c%d_win.json" % (task["tag"], card)), "w", encoding="utf-8") as fh:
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


# ------------------------------------------------------------------------------------------------------------------------------ against slow programs
def selftest(d=5, T=5, p=0.01, shots=120, seed=7, model="fast"):
    """what is given back, the places of the doubt and the room against slow programs"""
    import stim
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    net, bad, rng = K.load_net(model), 0, np.random.default_rng(seed)
    for basis in ("X", "Z"):
        lat, w = RO.Lattice(d, T, basis), K.World(d, basis, p, T)
        dets, _obs = w.circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
        dets = np.asarray(dets, dtype=np.uint8)
        dec = (M.forward(net, E.encode(dets, d, T, basis)) >= 0).astype(np.uint8)
        s = RO.Shots(lat, dets, dec)
        cor = lat.corrections(dec)
        dem = str(w.circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened())
        cm = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(dem), enable_correlations=True)
        prove = RO.Prover(lat, dem, cm)
        g = prove.g
        z = rng.random((shots, T + 1)) < 0.25
        z[0], z[1] = False, True
        left, flips, kept = give_back(s, z)
        for i in range(shots):                                                           # what is given back, shot by shot
            cs = np.flatnonzero(cor[i]).tolist()
            ends = {c: [x for x in (lat.e1[c], lat.e2[c]) if x >= 0] for c in cs}
            groups, todo = [], set(cs)
            while todo:
                grp, front = set(), [todo.pop()]
                while front:
                    c = front.pop()
                    grp.add(c)
                    near = [x for x in todo if set(ends[x]) & set(ends[c])]
                    todo -= set(near)
                    front += near
                groups.append(grp)
            keep_c = [c for grp in groups if not any(z[i, lat.place[y, 0]] for c in grp for y in ends[c]) and not any(lat.strange[c] for c in grp) for c in grp]
            x = np.zeros(lat.N, dtype=np.uint8)
            x[lat.has] = dets[i, lat.det[lat.has]]
            f = 0
            for c in keep_c:
                for y in ends[c]:
                    x[y] ^= 1
                f ^= int(lat.lg[c])
            r = np.zeros(lat.nd, dtype=np.uint8)
            for y in lat.has:
                if x[y] and (not lat.hidden_node[y] or z[i, lat.place[y, 0]]):
                    r[lat.det[y]] = 1
            bad += int((r != left[i]).any() or f != flips[i])
        bad += int(((left[1] != dets[1]).any()) or flips[1] != 0)                         # every round given back: the original events
        layer = lat.kind_layer[g.dets] % (T + 1)
        places, room = Places(g, layer), Room(g)
        left0, _f, kept0 = give_back(s, np.zeros((shots, T + 1), dtype=bool))
        ev0 = left0[:, g.dets]
        R0 = g.correction(ev0)
        margin = RO.Doubt(g)(left0, g.answer(R0))
        delta = places(ev0, T + 1, R0)
        far = float(np.abs(delta.min(axis=1) - margin).max())
        bad += far > 1e-3 * max(1.0, room.D)
        e = prove.edge[s.c]
        sel = kept0 & (e >= 0)
        Rw = R0.copy()
        np.bitwise_xor.at(Rw, (s.b[sel], e[sel]), np.uint8(1))
        fast = room(Rw, chunk=17)
        worst = 0.0
        for i in range(min(shots, 25)):                                                  # the room with Dijkstra
            cost = np.where(Rw[i] > 0, 0.0, g.w) + 1e-12
            out = []
            for src, other in ((g.S0, g.S1), (g.S1, g.S0)):
                best = {}                                                                # parallel edges: the lightest one
                for k, (u, v) in enumerate(zip(g.a.tolist(), g.b.tolist())):
                    if other in (u, v):
                        continue
                    for key in ((u, v), (v, u)):
                        best[key] = min(best.get(key, np.inf), float(cost[k]))
                ks, vs = np.array(list(best.keys())), np.array(list(best.values()))
                A = coo_matrix((vs, (ks[:, 0], ks[:, 1])), shape=(g.n + 2, g.n + 2)).tocsr()
                out.append(dijkstra(A, indices=src)[:g.n])
            worst = max(worst, float(np.abs(out[0] + out[1] - fast[i]).max()))
        bad += worst > 1e-2
        print("   basis %s: D %.2f; least delta against the margin, largest difference %.2g; room against Dijkstra, largest difference %.2g" % (basis, room.D, far, worst))
    print("selftest d=%d T=%d p=%g: %d shots of both bases: cases that differ from the slow programs: %d" % (d, T, p, 2 * shots, bad))
    return bad


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "try":
        # python reopen_win.py try OUTDIR MODEL D P SHOTS     (a small trial on this computer, numpy pass of the network)
        os.makedirs(sys.argv[2], exist_ok=True)
        dd = int(sys.argv[4])
        print(run({"model": sys.argv[3], "limit_s": 3e4}, {"tag": "try", "seed": 990000, "torch": False, "time_every": 1, "proof_every": 1,
                                                          "heavy": {"members": 15, "sigma": 0.3, "every": 1},
                                                          "cases": [{"d": dd, "p": float(sys.argv[5]), "shots": int(sys.argv[6]), "block": min(int(sys.argv[6]), 100)}]}, sys.argv[2]))
    else:
        raise SystemExit(1 if selftest(3, 3, 0.02, 150) + selftest(5, 5, 0.01, 120) + selftest(7, 5, 0.006, 60) else 0)
