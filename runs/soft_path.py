#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
soft_path.py -- the released networks used as ADVICE to the matcher (plan and predictions: log of 2026-12-23 08:33 UTC).

Identity.  The released pipeline applies the corrections P of the pre-decoder and matches what is left.  For an
explanation E of the ORIGINAL events the matcher's cost is then  w(E without P) - w(E and P) + constant:  the same as
matching the original events with the weight of every predicted edge NEGATED.  So the released use is the end
tau = 2 of a family in which the weight of each predicted edge is multiplied by 1 - tau:

    tau = 0   the network is ignored (plain matching)
    tau = 1   predicted edges are free
    tau = 2   the released pipeline (checked here on every shot: it must give the same answer)

How a decision becomes an edge.  The runner's own post-processing (pipeline.postprocess) is applied to ONE decision at
a time and to no events: the detectors it flips and the observable it flips are read off.  A decision that flips the
detectors of an edge of the matcher's graph, with the same observable, is that edge.  Any other decision that changes
something is applied exactly as in the released pipeline (its detectors are flipped, its observable added) and
counted.  Two decisions on the same edge cancel, as they do in the released pipeline.

The events handed to the matcher are the runner's view of the shot with no decision at all (postprocess with zero
decisions), which differs from the raw events only by what the runner itself drops.

Extra variant 'logodds' (exploratory): every edge that has decision voxels takes the weight -logit (the network's own
log-odds; several voxels on one edge are combined as independent), clipped to +-CLIP; no decision is applied.

Graded variants (exploratory, plan in the log of 2026-12-23): 'prior blending' in the sense of arXiv:2612.34430 as
implemented here on these networks' outputs -- every edge with voxels takes (1 - beta) w + beta w_net, w_net the
network's log-odds weight (beta = 1 is the 'logodds' variant) -- and its BOUNDED form, in which the result is kept
within [a w, w]: then the answer is right for every fault set lighter than D a / (1 + a) whatever the network says.

The guard (exploratory, statement and proof in the log of 2026-12-23 11:39 UTC): D'(P) = the least weight of a logical
set when every proposed edge is multiplied by 1 - tau (0 <= tau <= 1) = the code distance LEFT by the proposals.  It
depends on the proposals alone.  The advice answer is right whenever twice the weight of the faults is below D'(P), so
'accept the advice answer if D'(P) >= phi D, otherwise decode without the network' corrects every fault set lighter
than phi D / 2 whatever the network proposes.  Here D'(P) is computed per set or per shot (a shortest route on the
doubled graph); the reading (acceptance, error rate of the guarded pipeline) is done afterwards from the stored values.

Tasks (kjob.py):  soft_path (lists of path sets)  and  soft_sampled (sampled shots, paired).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pymatching

import common as K
from common import E, M, P

import exact_matching as EM
import probe as PR

TAUS = (2.0, 1.5, 4.0 / 3.0, 1.0, 2.0 / 3.0, 0.5)
CLIP = 30.0


def tau_key(tau):
    return "%.4f" % tau


def graded_list(spec):
    """[[beta, floor or None], ...] -> [(beta, floor, key)]"""
    out = []
    for b, a in (spec or []):
        b = float(b)
        a = None if a is None else float(a)
        out.append((b, a, "b=%.4f" % b if a is None else "b=%.4f,a=%.4f" % (b, a)))
    return out


class Advice(object):
    def __init__(self, world, log=print):
        t0 = time.time()
        self.w = world
        d, T, basis = world.d, world.T, world.basis
        self.d, self.T, self.basis = d, T, basis
        self.nd = int(world.mechs.num_detectors)
        g = EM.MatchingGraph.from_matcher(world.matcher, num_detectors=self.nd)
        self.g = g
        km = g.key_map()
        self.km = km
        nvox = 4 * T * d * d
        self.nvox = nvox
        self.vox_edge = np.full(nvox, -1, dtype=np.int64)
        self.vox_null = np.zeros(nvox, dtype=bool)
        self.vox_other = {}                                    # voxel -> (detectors, observable)
        h = self.nd // (2 * T)
        big = nvox > int(os.environ.get("LAW_ADVICE_FULL_MAP_UP_TO", "70000"))
        if not big:
            entries = self._blackbox(T, np.arange(nvox))
            how = "every decision through the runner's post-processing"
        else:
            # the same map by translation in time: decisions of the first round, of a middle round and of the last
            # round are read at T0 = 5 rounds and shifted; then checked against the real T on a sample (below)
            T0, dd = 5, d * d
            src = {}
            for t0 in (0, 2, 4):
                idx0 = np.concatenate([c * T0 * dd + t0 * dd + np.arange(dd) for c in range(4)])
                for v0, ent in zip(idx0, self._blackbox(T0, idx0)):
                    src[(int(v0) // (T0 * dd), t0, int(v0) % dd)] = ent
            entries = []
            for v in range(nvox):
                c, rest = divmod(v, T * dd)
                tt, cell = divmod(rest, dd)
                t0 = 0 if tt == 0 else (4 if tt == T - 1 else 2)
                sym0, flag = src[(c, t0, cell)]
                shift = 2 * (tt - t0) * h
                if any(k // h == 2 * T0 - 1 for k in sym0):
                    raise AssertionError("a decision touches the readout group")
                entries.append((tuple(int(k) + shift for k in sym0), flag))
            rng = np.random.default_rng(20261223)
            special = np.concatenate([c * T * dd + tt * dd + rng.integers(0, dd, 4) for c in range(4) for tt in (0, 1, T - 2, T - 1)])
            sample = np.unique(np.concatenate([special, rng.integers(0, nvox, 96)]))
            bad = sum(1 for v, ent in zip(sample, self._blackbox(T, sample)) if ent != entries[int(v)])
            log("advice map by translation in time: %d sampled decisions against the real T, %d differ" % (len(sample), bad))
            if bad:
                raise SystemExit("the translated map of decisions to edges is not the runner's: stop")
            how = "by translation in time from T0 = 5, checked on %d decisions at the real T" % len(sample)
        for v, (sym, flag) in enumerate(entries):
            if not sym and not flag:
                self.vox_null[v] = True
                continue
            key = (sym[0], -1) if len(sym) == 1 else ((sym[0], sym[1]) if len(sym) == 2 else None)
            ei = km.get(key) if key is not None else None
            if ei is not None and int(g.par[ei]) == flag:
                self.vox_edge[v] = ei
            else:
                self.vox_other[v] = (sym, flag)
        self.wts = np.asarray(g.w, dtype=np.float64)
        self.kind = np.asarray(world.layout["kind"])
        # edges that have voxels (for the log-odds variant): CSR lists
        has = np.flatnonzero(self.vox_edge >= 0)
        order = np.argsort(self.vox_edge[has], kind="stable")
        self.lo_vox = has[order]
        self.lo_edges, self.lo_start = np.unique(self.vox_edge[self.lo_vox], return_index=True)
        self.info = {"voxels": int(nvox), "null": int(self.vox_null.sum()), "mapped_to_an_edge": int((self.vox_edge >= 0).sum()),
                     "other": len(self.vox_other), "edges_of_the_graph": int(g.n_edges), "edges_with_voxels": int(len(self.lo_edges)),
                     "other_examples": [[int(v), list(s), int(f)] for v, (s, f) in list(self.vox_other.items())[:6]],
                     "how": how,
                     "seconds": time.time() - t0}
        log("advice map d=%d T=%d: %r" % (d, T, self.info))

    # ------------------------------------------------------------------
    def _blackbox(self, T_use, voxels):
        """[(detectors flipped, observable flipped)] of single decisions (flat indices of the (4, T_use, d, d) grid), read
        from the runner's own post-processing applied to one decision at a time and to no events."""
        d, basis = self.d, self.basis
        h = self.nd // (2 * self.T)
        n0 = 4 * T_use * d * d
        voxels = np.asarray(voxels, dtype=np.int64)
        out = []
        step = 256 if n0 <= 120000 else 64
        for s in range(0, len(voxels), step):
            part = voxels[s:s + step]
            dec = np.zeros((len(part), n0), dtype=np.uint8)
            dec[np.arange(len(part)), part] = 1
            pre_L, res = P.postprocess(np.zeros((len(part), 2 * T_use * h), dtype=np.uint8),
                                       dec.reshape(len(part), 4, T_use, d, d), d, T_use, basis)
            for r in range(len(part)):
                out.append((tuple(int(k) for k in np.flatnonzero(res[r])), int(pre_L[r])))
        return out

    def fresh(self):
        return pymatching.Matching.from_detector_error_model(self.w.dem)

    def set_weight(self, m, ei, weight):
        g = self.g
        u, v = g.u[ei], g.v[ei]
        fid = {0} if g.par[ei] else set()
        if v < 0:
            m.add_boundary_edge(u, fault_ids=fid, weight=float(weight), merge_strategy="replace")
        else:
            m.add_edge(u, v, fault_ids=fid, weight=float(weight), merge_strategy="replace")

    def base_events(self, dets):
        """The runner's view of the shots with no decision at all."""
        B = dets.shape[0]
        _l, res = P.postprocess(dets, np.zeros((B, 4, self.T, self.d, self.d), dtype=np.uint8), self.d, self.T, self.basis)
        return res

    def split(self, dec_row):
        """flat 0/1 decisions of one shot -> (edges with an odd number of decisions, detectors to flip, observable)."""
        on = np.flatnonzero(dec_row)
        ed = self.vox_edge[on]
        edges = ed[ed >= 0]
        if len(edges):
            uq, cnt = np.unique(edges, return_counts=True)
            odd = uq[(cnt & 1) == 1]
        else:
            odd = np.zeros(0, dtype=np.int64)
        flips, flag, n_other = [], 0, 0
        for v in on[ed < 0]:
            v = int(v)
            if self.vox_null[v]:
                continue
            sym, f = self.vox_other[v]
            flips.extend(sym)
            flag ^= f
            n_other += 1
        return odd, flips, flag, n_other

    def decode(self, m, base_row, odd, flips, flag, tau):
        x = np.array(base_row, dtype=np.uint8, copy=True)
        for k in flips:
            x[k] ^= 1
        lam = 1.0 - tau
        for ei in odd:
            self.set_weight(m, int(ei), lam * self.wts[ei])
        pred = int(np.asarray(m.decode(x)).reshape(-1)[0])
        for ei in odd:
            self.set_weight(m, int(ei), self.wts[ei])
        return pred ^ flag

    def net_weights(self, logit_row):
        """The network's own log-odds weight of every edge that has decision voxels (aligned with self.lo_edges): minus the
        log-odds of 'an odd number of its voxels is on', voxels combined as independent, clipped to +-CLIP."""
        lg = np.clip(logit_row[self.lo_vox], -CLIP, CLIP)
        pr = 1.0 / (1.0 + np.exp(-lg))
        fac = np.multiply.reduceat(1.0 - 2.0 * pr, self.lo_start)
        q = np.clip(0.5 * (1.0 - fac), 1e-13, 1.0 - 1e-13)
        return np.clip(np.log((1.0 - q) / q), -CLIP, CLIP)

    def graded_weights(self, wnet, beta, floor=None):
        """(1 - beta) w + beta w_net on the edges with voxels; with `floor` = a, kept within [a w, w]."""
        w0 = self.wts[self.lo_edges]
        wt = (1.0 - beta) * w0 + beta * wnet
        if floor is not None:
            wt = np.minimum(w0, np.maximum(float(floor) * w0, wt))
        return wt

    def decode_graded(self, m, base_row, wnet, beta, floor=None, flips=(), flag=0):
        """The matcher on the original events with the graded weights; the decisions that are no edge are applied as in
        the released pipeline.  `m` must be a matcher used only for graded variants (every call rewrites all the edges
        with voxels, the other edges keep the weights of the graph)."""
        for ei, x in zip(self.lo_edges, self.graded_weights(wnet, beta, floor)):
            self.set_weight(m, int(ei), float(x))
        x = np.array(base_row, dtype=np.uint8, copy=True)
        for k in flips:
            x[k] ^= 1
        return int(np.asarray(m.decode(x)).reshape(-1)[0]) ^ int(flag)

    def decode_logodds(self, m, base_row, logit_row, flips=(), flag=0):
        """Every edge with voxels takes the weight -log-odds of 'an odd number of its voxels is on'; the decisions that
        are no edge are applied as in the released pipeline."""
        lg = np.clip(logit_row[self.lo_vox], -CLIP, CLIP)
        pr = 1.0 / (1.0 + np.exp(-lg))
        # probability of odd parity of independent bits: (1 - prod(1 - 2 p)) / 2
        fac = np.multiply.reduceat(1.0 - 2.0 * pr, self.lo_start)
        q = np.clip(0.5 * (1.0 - fac), 1e-13, 1.0 - 1e-13)
        wt = np.clip(np.log((1.0 - q) / q), -CLIP, CLIP)
        for ei, x in zip(self.lo_edges, wt):
            self.set_weight(m, int(ei), float(x))
        x = np.array(base_row, dtype=np.uint8, copy=True)
        for k in flips:
            x[k] ^= 1
        return int(np.asarray(m.decode(x)).reshape(-1)[0]) ^ int(flag)


GUARD_EPS = 1e-9          # a proposed edge at tau = 1 weighs this instead of exactly zero (routes change by < 1e-6)


def guard_setup(adv, log=print):
    """Prepares D'(P) on the matcher's graph.  Doubled graph: node (x, b), b = observable parity so far; the boundary is
    ONE node; a logical set of least weight is a shortest route from (boundary, 0) to (boundary, 1).  That is the whole
    answer only if no cycle that avoids the boundary flips the observable: checked here once by two-colouring the
    detectors along the edges between detectors."""
    from scipy.sparse import csr_matrix
    t0 = time.time()
    g = adv.g
    n_e, nd = int(g.n_edges), int(adv.nd)
    n, B = nd + 1, nd
    u = np.asarray(g.u, dtype=np.int64)
    v = np.asarray(g.v, dtype=np.int64)
    par = np.asarray(g.par, dtype=np.int64)
    nbr = [[] for _ in range(nd)]
    for e in range(n_e):
        if v[e] >= 0:
            nbr[int(u[e])].append((int(v[e]), int(par[e])))
            nbr[int(v[e])].append((int(u[e]), int(par[e])))
    col = [-1] * nd
    odd_cycles = 0
    for s in range(nd):
        if col[s] >= 0:
            continue
        col[s] = 0
        stack = [s]
        while stack:
            a = stack.pop()
            for b, fl in nbr[a]:
                if col[b] < 0:
                    col[b] = col[a] ^ fl
                    stack.append(b)
                elif col[b] != (col[a] ^ fl):
                    odd_cycles += 1
    if odd_cycles:
        raise SystemExit("the guard needs a graph in which every observable-flipping cycle passes through the boundary; "
                         "this graph has cycles between detectors that flip the observable: stop")
    vv = np.where(v < 0, B, v)
    rows = np.concatenate([u, u + n])
    cols = np.concatenate([vv + par * n, vv + (1 - par) * n])
    ids = np.arange(1, 2 * n_e + 1, dtype=np.float64)
    mat = csr_matrix((ids, (rows, cols)), shape=(2 * n, 2 * n))
    if mat.nnz != 2 * n_e:
        raise SystemExit("the doubled graph merged two edges: stop")
    pos = np.empty(2 * n_e, dtype=np.int64)
    pos[(mat.data - 1.0).astype(np.int64)] = np.arange(2 * n_e)
    w2 = np.concatenate([adv.wts, adv.wts])
    if float(w2.min()) <= 0.0:
        raise SystemExit("the guard needs positive weights in the matcher's graph: stop")
    mat.data[pos] = w2
    adv._gd = {"mat": mat, "pos": pos, "n_e": n_e, "src": B, "dst": B + n}
    adv.guard_D = guard_distance(adv, np.zeros(0, dtype=np.int64), 1.0)
    adv.guard_info = {"D": adv.guard_D, "eps_for_free_edges": GUARD_EPS, "cycles_between_detectors_that_flip_the_observable": 0,
                      "nodes_doubled": int(2 * n), "edges": n_e, "seconds_setup": time.time() - t0}
    log("guard d=%d T=%d: least weight of a logical set D = %.6f (%d edges, set-up %.1f s)" % (adv.d, adv.T, adv.guard_D, n_e, time.time() - t0))
    return adv.guard_info


def guard_distance(adv, odd, tau):
    """D'(P): the least weight of a logical set when each proposed edge (indices `odd`) weighs (1 - tau) times its weight."""
    from scipy.sparse.csgraph import dijkstra
    if not (0.0 <= tau <= 1.0):
        raise ValueError("the guard is defined here for 0 <= tau <= 1 (non-negative weights)")
    G = adv._gd
    dat, pos, n_e = G["mat"].data, G["pos"], G["n_e"]
    o = np.asarray(odd, dtype=np.int64)
    if len(o):
        wd = np.maximum((1.0 - tau) * adv.wts[o], GUARD_EPS)
        dat[pos[o]] = wd
        dat[pos[o + n_e]] = wd
    try:
        dist = dijkstra(G["mat"], directed=False, indices=G["src"])
    finally:
        if len(o):
            dat[pos[o]] = adv.wts[o]
            dat[pos[o + n_e]] = adv.wts[o]
    return float(dist[G["dst"]])


def _forward(job, task, net, log):
    """numpy pass, or the torch pass of kjob.py after its equality check on the first strings."""
    if not task.get("torch"):
        return M.forward, {"pass": "numpy"}
    import kjob as KJ
    fwd, dev, name = KJ.torch_forward_factory(net)
    info = {"pass": "torch float64", "device": dev, "device_name": name}
    if task.get("strings"):
        chk = KJ.equal_passes(job, task, fwd)
        info["equal_passes"] = chk
        log("numpy pass against %s on %d strings: max |logit difference| %.3g, decisions that differ %d"
            % (name, chk["strings"], chk["max_abs_logit_difference"], chk["decisions_that_differ"]))
        if chk["decisions_that_differ"] or chk["max_abs_logit_difference"] > 1e-9:
            log("the torch pass does not reproduce the numpy pass: the numpy pass is used instead")
            info["fallback"] = "numpy pass (the torch pass was not equal)"
            return M.forward, info
    return fwd, info


def run_lists(job, task, out_dir, log=print):
    """Every set of the list through the released pipeline and through the advice pipeline at each tau."""
    d, T = int(task["d"]), int(task.get("T") or task["d"])
    rnd, basis = int(task.get("round", 1)), "X"
    model = task.get("model", job["model"])
    taus = [float(x) for x in task.get("taus", TAUS)]
    rows = [ln.strip() for ln in open(os.path.join(job["code"], task["strings"]), encoding="utf-8") if ln.strip()]
    first, count = int(task.get("first", 0)), task.get("count")
    rows = rows[first:] if count is None else rows[first:first + int(count)]
    net = K.load_net(model)
    fwd, info = _forward(job, task, net, log)
    dg = PR.Diag(d, p=float(task.get("p", 0.006)), T=T, rnd=rnd, basis=basis)
    adv = Advice(dg.w, log=log)
    km = adv.km
    path_edges = [km[(dg.D[0], -1)]] + [km[(min(dg.D[n - 1], dg.D[n]), max(dg.D[n - 1], dg.D[n]))] for n in range(1, d - 1)] \
        + [km[(dg.D[d - 2], -1)]]
    pos_of = {int(e): n for n, e in enumerate(path_edges)}
    x_kind = adv.kind == 0
    g = adv.g
    m_soft = adv.fresh()
    m_lo = adv.fresh() if task.get("logodds") else None
    graded = graded_list(task.get("graded"))
    m_gr = adv.fresh() if graded else None
    lo_index = {int(e): j for j, e in enumerate(adv.lo_edges)}
    path_lo = [lo_index.get(int(e), -1) for e in path_edges]       # where each path edge sits among the edges with voxels
    guard_taus = [float(x) for x in task.get("guard_taus", [])]
    guard_info = guard_setup(adv, log=log) if guard_taus else None
    out = os.path.join(out_dir, "%s_records.jsonl" % task["tag"])
    head = {"header": True, "tag": task["tag"], "model": model, "d": d, "T": T, "round": rnd, "basis": basis, "p": dg.p,
            "n": len(rows), "first": first, "taus": [tau_key(t) for t in taus], "advice_map": adv.info,
            "edge_weights": [float(x) for x in dg.edge_w], "pass": info, "graded": [k for _b, _a, k in graded],
            "path_edges_with_voxels": int(sum(1 for j in path_lo if j >= 0)), "clip": CLIP,
            "guard": guard_info, "guard_taus": [tau_key(x) for x in guard_taus],
            "path_edge_ids": [int(e) for e in path_edges]}
    limit = float(job.get("limit_s", 3e4))
    t0 = time.time()
    done, control_bad = 0, 0
    batch = int(task.get("batch") or M.auto_batch(T, d, 128))
    diag = np.arange(d)
    with open(out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(head) + "\n")
        for s in range(0, len(rows), batch):
            if time.time() - K_T0() > limit:
                log("time limit reached after %d of %d sets of %s" % (done, len(rows), task["tag"]))
                break
            part = rows[s:s + batch]
            sets = [[n for n in range(d) if F[n] == "1"] for F in part]
            dets, obs = dg.events(sets)
            x = E.encode(dets, d, T, basis)
            lg = fwd(net, x)
            dec = P.threshold(lg)
            pre_L, res = P.postprocess(dets, dec, d, T, basis)
            hard = (pre_L ^ P.pm_decode(dg.w.matcher, res)).astype(np.uint8)
            plain = np.asarray(P.pm_decode(dg.w.matcher, dets)).astype(np.uint8) if guard_taus else None
            base = adv.base_events(dets)
            flat = dec.reshape(len(part), -1)
            lgf = lg.reshape(len(part), -1)
            for r, F in enumerate(part):
                odd, flips, flag, n_other = adv.split(flat[r])
                on_path = [pos_of[int(e)] for e in odd if int(e) in pos_of]
                x_off = [int(e) for e in odd if int(e) not in pos_of and x_kind[g.u[int(e)]]]
                other_x = int(flag) + sum(1 for k in flips if x_kind[k])
                rec = {"F": F, "obs": int(obs[r]), "hard": int(hard[r]), "wrong_hard": bool(int(hard[r]) != int(obs[r])),
                       "P_path": "".join("1" if n in set(on_path) else "0" for n in range(d)),
                       "x_edges_off_path": len(x_off), "other_decisions": int(n_other), "other_touching_x": int(other_x),
                       "n_edges": int(len(odd)),
                       "lp": [round(float(v), 3) for v in lg[r, 0, rnd][diag, diag]], "soft": {}}
                for tau in taus:
                    ans = adv.decode(m_soft, base[r], odd, flips, flag, tau)
                    rec["soft"][tau_key(tau)] = int(ans)
                if 2.0 in taus and rec["soft"][tau_key(2.0)] != rec["hard"]:
                    control_bad += 1
                if m_lo is not None:
                    rec["logodds"] = int(adv.decode_logodds(m_lo, base[r], lgf[r], flips, flag))
                if graded:
                    wnet = adv.net_weights(lgf[r])
                    rec["wnet_path"] = [round(float(wnet[j]), 4) if j >= 0 else None for j in path_lo]
                    rec["graded"] = {k: int(adv.decode_graded(m_gr, base[r], wnet, b, a, flips, flag)) for b, a, k in graded}
                if guard_taus:
                    rec["guard"] = {tau_key(x): round(guard_distance(adv, odd, x), 6) for x in guard_taus}
                    rec["plain"] = int(plain[r])
                    rec["w_edges"] = round(float(adv.wts[odd].sum()), 6) if len(odd) else 0.0
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done += len(part)
            if (s // batch) % 20 == 0:
                log("%s: %d of %d sets, %.0f s, control disagreements so far %d" % (task["tag"], done, len(rows), time.time() - t0, control_bad))
    res_info = {"tag": task["tag"], "sets_done": done, "sets_asked": len(rows), "d": d, "T": T, "model": model,
                "control_tau2_against_released_disagreements": control_bad, "advice_map": adv.info, "pass": info,
                "seconds": time.time() - t0}
    log("%s: done %d of %d; tau = 2 against the released pipeline: %d disagreements" % (task["tag"], done, len(rows), control_bad))
    return res_info


def K_T0():
    import kjob as KJ
    return KJ.T0


def _hexbits(a):
    return np.packbits(np.asarray(a, dtype=np.uint8)).tobytes().hex()


def run_sampled(job, task, out_dir, log=print):
    """Sampled shots, every decoder on the SAME shots: plain matching, released pipeline, advice at each tau, the
    log-odds variant, and the released pipeline with a decision threshold above zero."""
    model = task.get("model", job["model"])
    net = K.load_net(model)
    fwd, info = _forward(job, task, net, log)
    taus = [float(x) for x in task.get("taus", TAUS)]
    thresholds = [float(x) for x in task.get("thresholds", (0.5, 1.0, 2.0, 3.0, 5.0))]
    results = []
    limit = float(job.get("limit_s", 3e4))
    for case in task["cases"]:
        d, T, p, shots = int(case["d"]), int(case.get("T") or case["d"]), float(case["p"]), int(case["shots"])
        n_lo = int(case.get("logodds_shots", 0))
        graded = graded_list(task.get("graded"))
        n_gr = int(case.get("graded_shots", 0)) if graded else 0
        t0 = time.time()
        w = K.World(d, "X", p, T=T, with_matcher=True)
        adv = Advice(w, log=log)
        m_soft, m_lo = adv.fresh(), adv.fresh()
        m_gr = adv.fresh() if n_gr else None
        guard_taus = [float(x) for x in task.get("guard_taus", [])]
        n_gd = int(case.get("guard_shots", 0)) if guard_taus else 0
        guard_info = guard_setup(adv, log=log) if n_gd else None
        gd = {tau_key(x): np.full(n_gd, np.nan, dtype=np.float32) for x in guard_taus}
        gd_edges, gd_other = np.zeros(n_gd, dtype=np.uint16), np.zeros(n_gd, dtype=np.uint8)
        gd_wP = np.zeros(n_gd, dtype=np.float32)
        gd_seconds = 0.0
        sampler = w.circuit.compile_detector_sampler(seed=int(case.get("seed", 20261223)))
        dets_all, obs_all = sampler.sample(shots, separate_observables=True)
        dets_all = np.asarray(dets_all, dtype=np.uint8)
        obs_all = np.asarray(obs_all, dtype=np.uint8).reshape(shots, -1)[:, 0]
        fail = {"plain": np.zeros(shots, np.uint8), "hard": np.zeros(shots, np.uint8)}
        for tau in taus:
            fail["tau=" + tau_key(tau)] = np.zeros(shots, np.uint8)
        for L in thresholds:
            fail["threshold=%g" % L] = np.zeros(shots, np.uint8)
        fail["logodds"] = np.zeros(n_lo, np.uint8)
        for _b, _a, k in graded:
            fail["graded:" + k] = np.zeros(n_gr, np.uint8)
        # the shots are always drawn as in the full case (same seed, same number), so that the first shots of two
        # runs are the same shots; `process_shots` only limits how many of them are decoded
        todo = min(shots, int(case.get("process_shots", shots)))
        ev = {"events": 0, "residual_hard": 0, "edges_predicted": 0, "other_decisions": 0}
        ev_thr = {("%g" % L): 0 for L in thresholds}
        batch = int(case.get("batch") or M.auto_batch(T, d, 128))
        control_bad, done = 0, 0
        for s in range(0, todo, batch):
            if time.time() - K_T0() > limit:
                log("time limit reached in the sampled case d=%d p=%g after %d shots" % (d, p, done))
                break
            e = min(todo, s + batch)
            dets = dets_all[s:e]
            obs = obs_all[s:e]
            fail["plain"][s:e] = P.pm_decode(w.matcher, dets) ^ obs
            xin = E.encode(dets, d, T, "X")
            lg = fwd(net, xin)
            if s == 0 and task.get("torch"):                       # the faster pass against the audit's pass, first shots
                ref = M.forward(net, xin[:4])
                gap = float(np.abs(ref - lg[:4]).max())
                differ = int((P.threshold(ref) != P.threshold(lg[:4])).sum())
                log("sampled d=%d p=%g: numpy pass against the torch pass on 4 shots: max |logit difference| %.3g, decisions that differ %d"
                    % (d, p, gap, differ))
                if differ or gap > 1e-9:
                    raise SystemExit("the torch pass does not reproduce the numpy pass: stop")
            dec = P.threshold(lg)
            pre_L, res = P.postprocess(dets, dec, d, T, "X")
            hard = (pre_L ^ P.pm_decode(w.matcher, res)).astype(np.uint8)
            fail["hard"][s:e] = hard ^ obs
            ev["events"] += int(dets.sum())
            ev["residual_hard"] += int(res.sum())
            for L in thresholds:
                decL = (lg >= L).astype(np.uint8)
                pL, rL = P.postprocess(dets, decL, d, T, "X")
                fail["threshold=%g" % L][s:e] = (pL ^ P.pm_decode(w.matcher, rL)) ^ obs
                ev_thr["%g" % L] += int(rL.sum())
            base = adv.base_events(dets)
            flat = dec.reshape(e - s, -1)
            lgf = lg.reshape(e - s, -1)
            for r in range(e - s):
                odd, flips, flag, n_other = adv.split(flat[r])
                ev["edges_predicted"] += int(len(odd))
                ev["other_decisions"] += int(n_other)
                for tau in taus:
                    ans = adv.decode(m_soft, base[r], odd, flips, flag, tau)
                    fail["tau=" + tau_key(tau)][s + r] = ans ^ int(obs[r])
                    if tau == 2.0 and ans != int(hard[r]):
                        control_bad += 1
                if s + r < n_lo:
                    fail["logodds"][s + r] = adv.decode_logodds(m_lo, base[r], lgf[r], flips, flag) ^ int(obs[r])
                if s + r < n_gr:
                    wnet = adv.net_weights(lgf[r])
                    for b, a, k in graded:
                        fail["graded:" + k][s + r] = adv.decode_graded(m_gr, base[r], wnet, b, a, flips, flag) ^ int(obs[r])
                if s + r < n_gd:
                    tg = time.time()
                    gd_edges[s + r] = min(len(odd), 65535)
                    gd_other[s + r] = min(int(n_other), 255)
                    gd_wP[s + r] = float(adv.wts[odd].sum()) if len(odd) else 0.0
                    for x in guard_taus:
                        gd[tau_key(x)][s + r] = guard_distance(adv, odd, x)
                    gd_seconds += time.time() - tg
            done = e
            if (s // batch) % 20 == 0:
                log("sampled d=%d p=%g: %d of %d shots, %.0f s; failures plain %d, released %d; control disagreements %d"
                    % (d, p, done, shots, time.time() - t0, int(fail["plain"][:done].sum()), int(fail["hard"][:done].sum()), control_bad))
        row = {"d": d, "T": T, "p": p, "shots_asked": shots, "shots_done": done, "seed": int(case.get("seed", 20261223)),
               "model": model, "logodds_shots": min(n_lo, done), "graded_shots": min(n_gr, done), "shots_drawn": shots,
               "failures": {k: int(v[:min(done, len(v))].sum()) for k, v in fail.items()},
               "failure_bits_hex": {k: _hexbits(v[:min(done, len(v))]) for k, v in fail.items()},
               "mean_events": ev["events"] / max(done, 1), "mean_residual_events_released": ev["residual_hard"] / max(done, 1),
               "mean_residual_events_by_threshold": {k: v / max(done, 1) for k, v in ev_thr.items()},
               "mean_predicted_edges": ev["edges_predicted"] / max(done, 1), "mean_other_decisions": ev["other_decisions"] / max(done, 1),
               "control_tau2_against_released_disagreements": control_bad, "advice_map": adv.info, "seconds": time.time() - t0}
        if n_gd:
            k_gd = min(n_gd, done)
            row["guard"] = dict(guard_info, taus=[tau_key(x) for x in guard_taus], shots=k_gd, seconds=gd_seconds,
                                Dp_float32_hex={k: v[:k_gd].astype("<f4").tobytes().hex() for k, v in gd.items()},
                                edges_uint16_hex=gd_edges[:k_gd].astype("<u2").tobytes().hex(),
                                other_uint8_hex=gd_other[:k_gd].tobytes().hex(),
                                w_edges_float32_hex=gd_wP[:k_gd].astype("<f4").tobytes().hex())
            log("sampled d=%d p=%g: guard on %d shots, %.0f s; mean D'(P)/D: %s" % (d, p, k_gd, gd_seconds, {
                k: round(float(np.mean(v[:k_gd])) / guard_info["D"], 4) for k, v in gd.items()} if k_gd else {}))
        log("sampled d=%d p=%g, %d shots: failures %r; control disagreements %d" % (d, p, done, row["failures"], control_bad))
        results.append(row)
        json.dump({"tag": task["tag"], "pass": info, "cases": results},
                  open(os.path.join(out_dir, "%s_sampled.json" % task["tag"]), "w", encoding="utf-8"))
    return {"tag": task["tag"], "cases": [{k: (v if k != "guard" else {a: b for a, b in v.items() if not a.endswith("_hex")})
                                           for k, v in r.items() if k != "failure_bits_hex"} for r in results], "pass": info}
