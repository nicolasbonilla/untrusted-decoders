#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pairs_census.py -- EVERY pair of fault mechanisms of a small memory experiment (and every single one), decoded by
plain matching, by the released pipeline and by the same network used as ADVICE at each trust level.
Plan and outcome sentences: log of 2026-12-23 12:56 UTC.

Setting = the published one of arXiv:2612.11630 (Table 6): basis Z, d rounds, noise from one p, plain PyMatching with
the weights of that noise, mechanisms = the 'error' instructions of the undecomposed detector error model as Stim
writes it WITHOUT flattening (1,687 at d = 5 and 5,701 at d = 7; some symptoms appear twice in that list).  Pairs with
the same two symptoms are computed once and counted with their multiplicity in that list.

THE FIXED GRAPH OF ONE TRUST LEVEL.  With proposals P (edges of the matcher's graph) and trust tau the second stage
minimises   cost(X) = w(X without P) + (1 - tau) w(X and P)   over the explanations X of the events (soft_path.py).
Here every edge e that a decision of the network can propose is cut into three pieces
        u --[alpha]-- a_e --[beta]-- b_e --[alpha]-- v ,    alpha = (2 - tau) w / 4 ,  beta = tau w / 2 ,
and a proposal of e is entered as two extra events, on a_e and b_e.  Then
        e not proposed:  used = alpha + beta + alpha = w ,          not used = 0 ;
        e proposed:      used = 2 alpha = (2 - tau) w / 2 ,         not used = beta = tau w / 2 ,
so the cost on the fixed graph is  cost(X) + tau w(P) / 2 : the trust cost plus a constant of the shot.  All pieces
have non-negative weight for 0 <= tau <= 2, and nothing in the graph depends on the shot.  A set of pieces without
events is a set of whole edges, so the least weight of a logical set of the fixed graph is the D of the matcher's
graph at every trust level.

THE ANSWER.  The stock matcher on the fixed graph with its ordinary boundary (the observable sits on the first piece of
an edge) returns a least-cost explanation: its observable and its cost W_min.

THE OTHER CLASS.  'Least cost of a class' = the least cost over ALL sets of pieces with the given events and the given
logical class (such a set may contain a logical route that touches no event).  Two explanations of different classes
differ by a logical set, so   W_other >= D - W_min   always (weights are non-negative).  Hence
        W_min < D / 2 - margin   ==>   the other class is heavier by more than 2 margin: no tie, and the answer above
                                       is the answer of every exact minimum-weight decoder.
Only for the other shots the cost of the other class is computed exactly: the detectors can be two-coloured so that the
observable of any route between two detectors is the difference of their colours (checked); a boundary edge then has
a SIDE = colour of its detector xor its observable bit, and observable(X) = xor of the colours over the events xor
(number of side-1 boundary edges of X mod 2).  In a second fixed graph side 0 keeps the boundary and side 1 ends on ONE
ordinary node; firing that node or not forces the class.  Equal costs (within 1e-4) are reported as a tie: no
implementation resolves a tie in a defined way.

CHECKS INSIDE THE SESSION, in double precision, on every pair that is wrong or tied at some level and on a sample:
(0)   the answers are computed again from decisions taken in double precision and must be the stored ones;
then, on a part of them (cap), level by level, with BOTH class costs forced:
(i)   the audit's exact oracle (own shortest routes and exact search over pairings; no PyMatching) on the same graph
      with the side-1 node: both class costs must be equal to the stock matcher's;
(ii)  the same oracle on the fixed graph with ONE boundary and the observable on a piece (pairings only, no free
      logical route): the lighter class and its cost must be equal; its cost of the other class can only be larger;
(iii) soft_path.Advice.decode (weights replaced shot by shot on the matcher's own graph, negative above tau = 1): the
      answer must be the same;
(iv)  for trust up to 1: the two class costs can never add up to less than the distance left by the proposals.
On every shot of the main loop: W_other + W_min >= D where the other class was computed; the released pipeline against
trust 2; plain matching against trust 0; the any-advice radius D (1 - tau) / (2 - tau) below trust 1.

Task fields: d, T, basis, p, taus, expect_mechanisms, precision ("f64" or "f32+f64"), margin (logits), batch,
decision_threshold (a decision is 'yes' at logit >= this value; default 0 = the released rule; added 2026-12-23),
first/count (slice of the list of symptom pairs), sample, verify_cap, tie_margin, tag, torch (False = the numpy pass).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pymatching
from scipy import sparse

import common as K
from common import C, E, M, P

import exact_matching as EM
import soft_path as SP

EPS_TIE = 1e-4            # two class costs closer than this: a tie (decided, where possible, by the exact oracle)
TOL_W = 2e-5              # agreement asked between the stock matcher's class costs and the oracle's


def tau_key(tau):
    return "%.4f" % tau


def _decide(lg, thr):
    """uint8 decisions at the decision threshold thr; thr = 0 is the released rule (pipeline.threshold)."""
    return P.threshold(lg) if thr == 0.0 else (np.asarray(lg) >= thr).astype(np.uint8)


def _dist(lg, thr):
    """per shot, the smallest distance of a logit from the decision threshold."""
    a = np.asarray(lg, dtype=np.float64)
    return np.abs(a if thr == 0.0 else a - thr).reshape(len(a), -1).min(axis=1)


def _t0():
    import kjob as KJ
    return KJ.T0


def two_colouring(g, nd):
    """colour[detector] with colour(u) xor colour(v) = observable bit of every edge between detectors."""
    nbr = [[] for _ in range(nd)]
    for e in range(g.n_edges):
        if g.v[e] >= 0:
            nbr[g.u[e]].append((g.v[e], g.par[e]))
            nbr[g.v[e]].append((g.u[e], g.par[e]))
    col = [-1] * nd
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
                    raise SystemExit("a cycle between detectors flips the observable: the sides of the boundary are not defined")
    return np.asarray(col, dtype=np.uint8)


class Fixed(object):
    """The fixed graphs of all trust levels for one world, and the sparse maps from decisions to proposals."""

    def __init__(self, world, taus, log=print):
        t0 = time.time()
        self.w = world
        self.adv = SP.Advice(world, log=log)
        adv, g = self.adv, self.adv.g
        self.nd = nd = adv.nd
        self.col = two_colouring(g, nd)
        self.sub = np.asarray(adv.lo_edges, dtype=np.int64)            # edges that a decision can propose
        self.K = Kn = len(self.sub)
        self.sub_index = np.full(g.n_edges, -1, dtype=np.int64)
        self.sub_index[self.sub] = np.arange(Kn)
        self.n_free = nd + 2 * Kn                                      # detectors, then a_e, b_e of every cut edge
        self.B1 = nd + 2 * Kn                                          # the side-1 node of the forced graph
        self.w_sub = adv.wts[self.sub]
        self.taus = [float(t) for t in taus]
        self.keys = [tau_key(t) for t in self.taus]
        self.free = {tau_key(t): self._matcher(t, forced=False) for t in self.taus}
        self.forced = {tau_key(t): self._matcher(t, forced=True) for t in self.taus}
        # decisions -> proposals on the edges of `sub`, detectors to flip, observable to add, number of other decisions
        nvox = adv.nvox
        has = np.flatnonzero(adv.vox_edge >= 0)
        self.A_sub = sparse.csr_matrix((np.ones(len(has), dtype=np.int32), (has, self.sub_index[adv.vox_edge[has]])),
                                       shape=(nvox, Kn))
        rows, cols, flag, other = [], [], np.zeros(nvox, dtype=np.int32), np.zeros(nvox, dtype=np.int32)
        for v, (sym, f) in adv.vox_other.items():
            other[v] = 1
            flag[v] = int(f)
            for k in sym:
                rows.append(v)
                cols.append(int(k))
        self.A_flip = sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(nvox, nd))
        self.a_flag, self.a_other = flag, other
        sides = [int(self.col[g.u[e]]) ^ int(g.par[e]) for e in range(g.n_edges) if g.v[e] < 0]
        self.info = {"detectors": int(nd), "edges": int(g.n_edges), "edges_a_decision_can_propose": int(Kn),
                     "nodes_of_the_fixed_graph": int(self.n_free), "decisions_that_are_no_edge": int(other.sum()),
                     "boundary_edges_side_0": int(sides.count(0)), "boundary_edges_side_1": int(sides.count(1)),
                     "advice_map": adv.info, "seconds": time.time() - t0}
        log("fixed graphs d=%d T=%d: %r" % (world.d, world.T, {k: v for k, v in self.info.items() if k != "advice_map"}))

    def pieces(self, tau):
        """[(node, node or None = the boundary, weight, observable bit, side of a boundary piece or None)]."""
        g, nd = self.adv.g, self.nd
        out = []
        for e in range(g.n_edges):
            u, v, w, par = int(g.u[e]), int(g.v[e]), float(g.w[e]), int(g.par[e])
            side = (int(self.col[u]) ^ par) if v < 0 else None
            end = None if v < 0 else v
            k = int(self.sub_index[e])
            if k < 0:
                out.append((u, end, w, par, side))
            else:
                a, b = nd + 2 * k, nd + 2 * k + 1
                al, be = (2.0 - tau) * w / 4.0, tau * w / 2.0
                out.append((u, a, al, par, None))
                out.append((a, b, be, 0, None))
                out.append((b, end, al, 0, side))
        return out

    def _matcher(self, tau, forced):
        """forced = False: the ordinary boundary, the observable on the pieces that carry it.
        forced = True: side 0 keeps the boundary, side 1 ends on the node B1 (fault id 0 on those pieces only, so that
        the prediction is the parity that was forced)."""
        m = pymatching.Matching()
        for x, y, w, par, side in self.pieces(tau):
            if not forced:
                fid = {0} if par else set()
                if y is None:
                    m.add_boundary_edge(int(x), fault_ids=fid, weight=float(w))
                else:
                    m.add_edge(int(x), int(y), fault_ids=fid, weight=float(w))
            elif y is None and side == 1:
                m.add_edge(int(x), self.B1, fault_ids={0}, weight=float(w))
            elif y is None:
                m.add_boundary_edge(int(x), fault_ids=set(), weight=float(w))
            else:
                m.add_edge(int(x), int(y), fault_ids=set(), weight=float(w))
        want = self.n_free + (1 if forced else 0)
        if m.num_detectors != want:
            raise SystemExit("the fixed graph has %d nodes, expected %d" % (m.num_detectors, want))
        return m

    def oracle_one_boundary(self, tau):
        """The fixed graph with its ordinary boundary, for the audit's exact oracle (pairings of events only)."""
        tiny = 1e-12                                              # the oracle's graph wants positive weights
        u, v, par, w = [], [], [], []
        for x, y, ww, pp, _side in self.pieces(tau):
            if y is None:
                u.append(int(x)); v.append(-1)
            else:
                u.append(min(int(x), int(y))); v.append(max(int(x), int(y)))
            par.append(int(pp)); w.append(max(float(ww), tiny))
        graph = EM.MatchingGraph(self.n_free, u, v, par, w, source="fixed graph, one boundary")
        return EM.MatchingOracle(graph=graph, max_events=18)

    def oracle_forced(self, tau):
        """The forced graph exactly as the stock matcher gets it (side 0 = the boundary, side 1 = the node B1)."""
        tiny = 1e-12
        u, v, w = [], [], []
        for x, y, ww, _pp, side in self.pieces(tau):
            if y is None and side == 1:
                u.append(int(x)); v.append(self.B1)
            elif y is None:
                u.append(int(x)); v.append(-1)
            else:
                u.append(min(int(x), int(y))); v.append(max(int(x), int(y)))
            w.append(max(float(ww), tiny))
        graph = EM.MatchingGraph(self.n_free + 1, u, v, [0] * len(u), w, source="fixed graph, side 1 on one node")
        return EM.MatchingOracle(graph=graph, max_events=19)

    # ------------------------------------------------------------------
    def proposals(self, dec_flat):
        """(B, nvox) 0/1 decisions -> (P_sub (B, K) uint8, flips (B, nd) uint8, flag (B,) uint8, n_other (B,) int)."""
        D = sparse.csr_matrix(dec_flat.astype(np.int32))
        P_sub = (np.asarray((D @ self.A_sub).todense()) & 1).astype(np.uint8)
        flips = (np.asarray((D @ self.A_flip).todense()) & 1).astype(np.uint8)
        flag = (np.asarray(D @ self.a_flag).reshape(-1) & 1).astype(np.uint8)
        n_other = np.asarray(D @ self.a_other).reshape(-1).astype(np.int64)
        return P_sub, flips, flag, n_other

    def _events(self, x0, P_sub):
        Bn, nd, Kn = x0.shape[0], self.nd, self.K
        S = np.zeros((Bn, self.n_free + 1), dtype=np.uint8)
        S[:, :nd] = x0
        S[:, nd:nd + 2 * Kn:2] = P_sub
        S[:, nd + 1:nd + 2 * Kn:2] = P_sub
        return S

    def colour_parity(self, x0):
        return ((x0.astype(np.int64) @ self.col.astype(np.int64)) & 1).astype(np.uint8)

    def class_costs(self, x0, P_sub, D, tie_margin, both=False):
        """Per trust level: (class of the least-cost explanation, its cost, cost of the other class or nan).
        The other class is computed exactly where W_min >= D / 2 - tie_margin (or everywhere with both = True); elsewhere
        it is heavier by more than 2 tie_margin.  Classes are the parities forced at the side-1 node:
        observable(X) = colour parity of the events xor class."""
        Bn = x0.shape[0]
        S = self._events(x0, P_sub)
        S_free = np.ascontiguousarray(S[:, :self.n_free])
        kpar = self.colour_parity(x0)
        out, n_forced = {}, 0
        for key in self.keys:
            pred, wmin = self.free[key].decode_batch(S_free, return_weights=True)
            wmin = np.asarray(wmin, dtype=np.float64)
            cmin = ((np.asarray(pred).reshape(Bn, -1)[:, 0] & 1) ^ kpar).astype(np.uint8)
            woth = np.full(Bn, np.nan)
            need = np.ones(Bn, dtype=bool) if both else (wmin >= 0.5 * D - tie_margin)
            idx = np.flatnonzero(need)
            if len(idx):
                Sn = S[idx]
                Sn[:, self.B1] = 1 - cmin[idx]
                p2, w2 = self.forced[key].decode_batch(Sn, return_weights=True)
                if int(((np.asarray(p2).reshape(len(idx), -1)[:, 0] & 1) != (1 - cmin[idx])).sum()):
                    raise SystemExit("the parity forced at the side-1 node was not kept: stop")
                woth[idx] = np.asarray(w2, dtype=np.float64)
                if float((woth[idx] - wmin[idx]).min()) < -TOL_W:
                    raise SystemExit("the free decoding did not return the lighter class: stop")
                n_forced += len(idx)
            out[key] = (cmin, wmin, woth)
        return out, kpar, n_forced


def _forward_factory(net, task, log):
    """Returns fwd(x) -> (decisions uint8, smallest |logit| per shot), and an info dict.  With precision "f32+f64" every
    shot that has a logit closer to zero than the margin is decided in double precision."""
    precision = task.get("precision", "f64")
    thr = float(task.get("decision_threshold", 0.0))          # a decision is 'yes' at logit >= thr (0 = the released rule)
    if not task.get("torch", True):
        def fwd(x):
            lg = M.forward(net, x)
            return _decide(lg, thr), _dist(lg, thr)
        return fwd, {"pass": "numpy float64", "decision_threshold": thr}
    import torch
    import torch.nn.functional as F
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    W64 = [torch.tensor(l.W, dtype=torch.float64, device=dev) for l in net.layers]
    b64 = [torch.tensor(l.b, dtype=torch.float64, device=dev) for l in net.layers]
    W32 = [w.to(torch.float32) for w in W64]
    b32 = [b.to(torch.float32) for b in b64]
    last = len(W64) - 1

    def run(x, Ws, bs, dtype, step):
        outs = []
        with torch.no_grad():
            for s in range(0, len(x), step):
                a = torch.tensor(np.asarray(x[s:s + step]), dtype=dtype, device=dev)
                z = None
                for li in range(len(Ws)):
                    z = F.conv3d(a, Ws[li], bs[li], padding=1)
                    if li < last:
                        a = F.gelu(z, approximate="tanh")
                outs.append(z.cpu().numpy())
        out = np.concatenate(outs) if len(outs) > 1 else outs[0]
        if not np.isfinite(out).all():
            raise FloatingPointError("non-finite logit")
        return out

    step64, step32 = int(task.get("step64", 256)), int(task.get("step32", 2048))
    info = {"pass": "torch " + precision, "device": str(dev), "device_name": name, "rechecked_in_double": 0, "shots": 0,
            "audit_shots": 0, "audit_decisions_that_differ": 0, "decision_threshold": thr}
    if precision == "f64":
        def fwd(x):
            lg = run(x, W64, b64, torch.float64, step64)
            info["shots"] += len(lg)
            return _decide(lg, thr), _dist(lg, thr)
        return fwd, info
    state = {"margin": float(task.get("margin", 0.02)), "calls": 0, "measured": 0, "gap": 0.0}
    rng = np.random.default_rng(20261223)

    def fwd(x):
        lg = run(x, W32, b32, torch.float32, step32)
        n = len(lg)
        if state["measured"] < 4096:                              # the first shots: the two arithmetics against each other
            ref = run(x[:1024], W64, b64, torch.float64, step64)
            state["gap"] = max(state["gap"], float(np.abs(ref - lg[:len(ref)].astype(np.float64)).max()))
            state["measured"] += len(ref)
            state["margin"] = max(float(task.get("margin", 0.02)), 100.0 * state["gap"])
            info["largest_difference_single_against_double"] = state["gap"]
            info["shots_of_that_comparison"] = state["measured"]
            info["margin"] = state["margin"]
            log("single against double precision on %d shots so far: largest logit difference %.3g; margin %.3g"
                % (state["measured"], state["gap"], state["margin"]))
        mn = _dist(lg, thr)
        dec = _decide(lg, thr)
        near = np.flatnonzero(mn < state["margin"])
        if len(near):
            ref = run(x[near], W64, b64, torch.float64, step64)
            dec[near] = _decide(ref, thr)
            mn[near] = _dist(ref, thr)
            info["rechecked_in_double"] += int(len(near))
        state["calls"] += 1
        if state["calls"] % 25 == 1:                              # running audit of shots that were NOT rechecked
            far = np.setdiff1d(np.arange(n), near)
            if len(far):
                pick = rng.choice(far, size=min(256, len(far)), replace=False)
                ref = run(x[pick], W64, b64, torch.float64, step64)
                bad = int((_decide(ref, thr) != dec[pick]).sum())
                info["audit_shots"] += int(len(pick))
                info["audit_decisions_that_differ"] += bad
                if bad:
                    raise SystemExit("single precision changed a decision outside the margin: stop")
        info["shots"] += n
        return dec, mn

    return fwd, info


def _states(cc, keys, right_c):
    """(state (n, levels) uint8: 0 right, 1 wrong, 2 tie; gap (n, levels): cost of the wrong class minus the right one,
    nan where the other class was not computed; cost (n, levels) of the least-cost explanation)."""
    n = len(right_c)
    state = np.zeros((n, len(keys)), dtype=np.uint8)
    gap = np.full((n, len(keys)), np.nan)
    cost = np.zeros((n, len(keys)))
    for a, k in enumerate(keys):
        cmin, wmin, woth = cc[k]
        ok = cmin == right_c
        g = woth - wmin                                              # >= 0 or nan
        tie = np.isfinite(g) & (g <= EPS_TIE)
        state[:, a] = np.where(tie, 2, np.where(ok, 0, 1))
        gap[:, a] = np.where(ok, g, -g)
        cost[:, a] = wmin
    return state, gap, cost


def run(job, task, out_dir, log=print):
    d, T = int(task["d"]), int(task.get("T") or task["d"])
    basis, p = str(task.get("basis", "Z")).upper(), float(task["p"])
    model = task.get("model", job["model"])
    taus = [float(x) for x in task["taus"]]
    keys = [tau_key(t) for t in taus]
    tag = task["tag"]
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))     # the checks get 1800 s more
    tie_margin = float(task.get("tie_margin", 0.5))
    t_start = time.time()
    net = K.load_net(model)
    w = K.World(d, basis, p, T)
    dem_raw = w.circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
    mech = C.mechanisms_from_dem(dem_raw)                     # the published list: not flattened
    if task.get("expect_mechanisms") is not None and mech.n != int(task["expect_mechanisms"]):
        raise SystemExit("the list has %d mechanisms, the published one has %d: stop" % (mech.n, int(task["expect_mechanisms"])))
    # symptoms that appear more than once are one class
    cls_of, reps = {}, []
    for i, key in enumerate(mech.keys()):
        if key not in cls_of:
            cls_of[key] = len(reps)
            reps.append([i])
        else:
            reps[cls_of[key]].append(i)
    n_cls = len(reps)
    mult = np.array([len(r) for r in reps], dtype=np.int64)
    first = np.array([r[0] for r in reps], dtype=np.int64)
    H = mech.dense_dets(first.tolist()).astype(np.uint8)
    L = mech.dense_obs(first.tolist()).astype(np.uint8)[:, 0]
    nd = H.shape[1]
    fx = Fixed(w, taus, log=log)
    adv = fx.adv
    SP.guard_setup(adv, log=log)
    D_code = float(adv.guard_D)                                # least weight of a logical set of the matcher's graph
    MAX_ROWS = int(task.get("max_rows", 300000))
    fwd, finfo = _forward_factory(net, task, log)
    if task.get("torch", True):
        # the pass used here against the audit's numpy pass, on the first 8 single mechanisms
        x8 = E.encode(H[:8], d, T, basis)
        lg8 = M.forward(net, x8)
        dec8, mn8 = fwd(x8)
        thr8 = float(task.get("decision_threshold", 0.0))
        bad8 = int((dec8 != _decide(lg8, thr8)).sum())
        dif8 = float(np.abs(mn8 - _dist(lg8, thr8)).max())
        finfo["against_the_numpy_pass"] = {"shots": 8, "decisions_that_differ": bad8, "largest_difference_of_the_smallest_abs_logit": dif8}
        log("pass of the run against the numpy pass on 8 shots: decisions that differ %d, largest difference of the smallest |logit| %.3g"
            % (bad8, dif8))
        if bad8 or dif8 > (1e-9 if task.get("precision", "f64") == "f64" else 1e-2):
            raise SystemExit("the pass of the run does not reproduce the numpy pass: stop")
    iu, ju = np.triu_indices(n_cls, k=1)
    n_pairs_cls = len(iu)
    n_pairs_published = mech.n * (mech.n - 1) // 2
    same_class_pairs = int((mult * (mult - 1) // 2).sum())
    if int((mult[iu] * mult[ju]).sum()) + same_class_pairs != n_pairs_published:
        raise SystemExit("the multiplicities do not add up to the published number of pairs: stop")
    lo = int(task.get("first", 0))
    hi = n_pairs_cls if task.get("count") is None else min(n_pairs_cls, lo + int(task["count"]))
    batch = int(task.get("batch", 4096))
    head = {"tag": tag, "model": model, "d": d, "T": T, "basis": basis, "p": p, "taus": keys,
            "mechanisms": int(mech.n), "distinct_symptoms": int(n_cls), "pairs_published": int(n_pairs_published),
            "pairs_of_distinct_symptoms": int(n_pairs_cls), "pairs_with_the_same_symptom": same_class_pairs,
            "slice": [lo, hi], "eps_tie": EPS_TIE, "tie_margin": tie_margin, "fixed": fx.info, "detectors": int(nd),
            "D": D_code, "net_sha256": getattr(net, "sha256", None), "decision_threshold": float(task.get("decision_threshold", 0.0)),
            "versions": {"pymatching": pymatching.__version__, "numpy": np.__version__}}
    log("%s: %d mechanisms, %d distinct symptoms, %d pairs of distinct symptoms (slice %d..%d), %d trust levels, D = %.6f"
        % (tag, mech.n, n_cls, n_pairs_cls, lo, hi, len(taus), D_code))

    def new_counts():
        return {"n": 0, "published": 0, "hard_wrong": [0, 0], "plain_wrong": [0, 0],      # [symptom pairs, published pairs]
                "wrong": {k: [0, 0] for k in keys}, "tie": {k: [0, 0] for k in keys},
                "other_class_computed": {k: 0 for k in keys}}

    acc = {"pairs": new_counts(), "singles": new_counts(), "empty": new_counts(),
           "other_decisions_shots": 0, "base_differs_from_events": 0, "proposal_shots": 0,
           "control_tau2_differs": 0, "control_tau2_compared": 0,
           "control_tau0_differs": 0, "control_tau0_compared": 0, "tau0_differs_from_plain_on_all_shots": 0,
           "radius_checked": 0, "radius_violations": 0, "sum_of_class_costs_below_D": 0, "rows_dropped": 0,
           "seconds": {"network": 0.0, "released_and_plain": 0.0, "proposals": 0.0, "class_costs": 0.0}}
    interesting = []                                                   # one row per pair that is wrong or tied anywhere
    closest = {k: [] for k in keys}                                    # the smallest gaps among right pairs, per level
    KEEP = int(task.get("keep_closest", 2000))
    k_zero = "0.0000"

    def do(i_idx, j_idx, what):
        """One chunk: i_idx, j_idx class indices (j_idx = -1: single mechanisms; both -1: the empty syndrome)."""
        n = len(i_idx)
        dets = np.zeros((n, nd), dtype=np.uint8)
        obs = np.zeros(n, dtype=np.uint8)
        mu = np.ones(n, dtype=np.int64)
        okI = i_idx >= 0
        dets[okI] ^= H[i_idx[okI]]
        obs[okI] ^= L[i_idx[okI]]
        mu[okI] *= mult[i_idx[okI]]
        okJ = j_idx >= 0
        dets[okJ] ^= H[j_idx[okJ]]
        obs[okJ] ^= L[j_idx[okJ]]
        mu[okJ] *= mult[j_idx[okJ]]
        tA = time.time()
        dec, mn = fwd(E.encode(dets, d, T, basis))
        tB = time.time()
        pre_L, res = P.postprocess(dets, dec, d, T, basis)
        hard = (pre_L ^ P.pm_decode(w.matcher, res)).astype(np.uint8)
        plain = np.asarray(P.pm_decode(w.matcher, dets)).astype(np.uint8)
        base = adv.base_events(dets)
        tC = time.time()
        P_sub, flips, flag, n_other = fx.proposals(dec.reshape(n, -1))
        x0 = base ^ flips
        tD = time.time()
        cc, kpar, _nf = fx.class_costs(x0, P_sub, D_code, tie_margin)
        tE = time.time()
        for name, dt in (("network", tB - tA), ("released_and_plain", tC - tB), ("proposals", tD - tC), ("class_costs", tE - tD)):
            acc["seconds"][name] += dt
        right_c = obs ^ flag ^ kpar
        state, gap, cost = _states(cc, keys, right_c)
        hw, pw = hard != obs, plain != obs
        tgt = acc[what]
        tgt["n"] += n
        tgt["published"] += int(mu.sum())
        tgt["hard_wrong"][0] += int(hw.sum()); tgt["hard_wrong"][1] += int(mu[hw].sum())
        tgt["plain_wrong"][0] += int(pw.sum()); tgt["plain_wrong"][1] += int(mu[pw].sum())
        for a, k in enumerate(keys):
            for name, val in (("wrong", 1), ("tie", 2)):
                sel = state[:, a] == val
                tgt[name][k][0] += int(sel.sum())
                tgt[name][k][1] += int(mu[sel].sum())
            woth = cc[k][2]
            done = np.isfinite(woth)
            tgt["other_class_computed"][k] += int(done.sum())
            acc["sum_of_class_costs_below_D"] += int((done & (np.where(done, woth, 0.0) + cc[k][1] < D_code - 1e-4)).sum())
        acc["other_decisions_shots"] += int((n_other > 0).sum())
        differs = (base != dets).any(axis=1)
        acc["base_differs_from_events"] += int(differs.sum())
        acc["proposal_shots"] += int(P_sub.any(axis=1).sum())
        if "2.0000" in keys:                                           # control: the released answer
            a = keys.index("2.0000")
            dec2 = state[:, a] != 2
            acc["control_tau2_compared"] += int(dec2.sum())
            acc["control_tau2_differs"] += int((((state[:, a] == 1) != hw) & dec2).sum())
        if k_zero in keys:                                             # control: plain matching
            a = keys.index(k_zero)
            dec0 = state[:, a] != 2
            clean = (n_other == 0) & ~differs
            acc["control_tau0_compared"] += int((clean & dec0).sum())
            acc["control_tau0_differs"] += int((((state[:, a] == 1) != pw) & dec0 & clean).sum())
            acc["tau0_differs_from_plain_on_all_shots"] += int((((state[:, a] == 1) != pw) & dec0).sum())
            # any advice, trust below 1: not right (wrong or tied) only if the lightest explanation of the right class
            # weighs at least D (1 - tau) / (2 - tau).  Lower bound of that weight at trust 0: the cost itself if the
            # least-cost explanation is in the right class, else the other class's cost (or D minus the least cost).
            cmin0, wmin0, woth0 = cc[k_zero]
            wr0 = np.where(cmin0 == right_c, wmin0, np.where(np.isfinite(woth0), woth0, D_code - wmin0))
            for b, tb in enumerate(taus):
                if 0.0 < tb < 1.0:
                    bound = D_code * (1.0 - tb) / (2.0 - tb)
                    acc["radius_checked"] += int(clean.sum())
                    acc["radius_violations"] += int((clean & (state[:, b] != 0) & (wr0 < bound - 1e-4)).sum())
        keep = (state != 0).any(axis=1) | hw | pw
        for r in np.flatnonzero(keep):
            if len(interesting) >= MAX_ROWS:
                acc["rows_dropped"] += 1
                continue
            interesting.append({"what": what, "i": int(i_idx[r]), "j": int(j_idx[r]), "mult": int(mu[r]), "obs": int(obs[r]),
                                "events": int(dets[r].sum()), "proposed_edges": int(P_sub[r].sum()), "other": int(n_other[r]),
                                "hard": int(hard[r]), "plain": int(plain[r]), "min_abs_logit": float(mn[r]),
                                "state": "".join("rwt"[int(s)] for s in state[r]),
                                "gap": [None if not np.isfinite(v) else round(float(v), 6) for v in gap[r]],
                                "cost": [round(float(v), 6) for v in cost[r]],
                                "w_proposed": round(float(P_sub[r].astype(np.float64) @ fx.w_sub), 6)})
        if what == "pairs":
            for a, k in enumerate(keys):
                ok = np.flatnonzero((state[:, a] == 0) & np.isfinite(gap[:, a]))
                if len(ok) > KEEP:
                    ok = ok[np.argpartition(gap[ok, a], KEEP)[:KEEP]]
                closest[k] += [(float(gap[r, a]), int(i_idx[r]), int(j_idx[r])) for r in ok]
                if len(closest[k]) > 4 * KEEP:
                    closest[k] = sorted(closest[k])[:KEEP]

    # the empty syndrome and every single mechanism first
    do(np.array([-1], dtype=np.int64), np.array([-1], dtype=np.int64), "empty")
    for s in range(0, 0 if task.get("skip_singles") else n_cls, batch):          # skip_singles: local tests only
        e = min(n_cls, s + batch)
        do(np.arange(s, e, dtype=np.int64), np.full(e - s, -1, dtype=np.int64), "singles")
    log("%s: empty syndrome: released wrong %r, plain wrong %r; singles (%d): released wrong %r, plain wrong %r, wrong by level %r"
        % (tag, acc["empty"]["hard_wrong"], acc["empty"]["plain_wrong"], acc["singles"]["n"], acc["singles"]["hard_wrong"],
           acc["singles"]["plain_wrong"], {k: v[1] for k, v in acc["singles"]["wrong"].items()}))
    done_to = lo
    out_path = os.path.join(out_dir, "%s_census.json" % tag)

    def dump(final, checks=None):
        used = sorted(set([r["i"] for r in interesting if r["i"] >= 0] + [r["j"] for r in interesting if r["j"] >= 0]))
        body = {"header": dict(head, done_to=int(done_to), complete=bool(done_to >= hi), final=bool(final),
                               forward=finfo, seconds=time.time() - t_start),
                "counts": acc, "interesting": interesting,
                "closest": {k: [[round(g, 6), i, j] for g, i, j in sorted(v)[:KEEP]] for k, v in closest.items()},
                "class_representatives": {str(c): reps[c] for c in used},
                "checks": checks}
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(body, f)
        os.replace(tmp, out_path)

    n_chunk = 0
    for s in range(lo, hi, batch):
        if time.time() - _t0() > limit:
            log("%s: time limit reached at pair %d of %d..%d" % (tag, s, lo, hi))
            break
        e = min(hi, s + batch)
        do(iu[s:e].astype(np.int64), ju[s:e].astype(np.int64), "pairs")
        done_to = e
        n_chunk += 1
        if n_chunk % 40 == 1:
            pr = acc["pairs"]
            log("%s: %d of %d pairs, %.0f s (network %.0f, class costs %.0f); released wrong %d (published count %d), plain wrong %d (%d); "
                "trust 2 against released: %d differ; trust 0 against plain: %d differ; rows %d"
                % (tag, done_to - lo, hi - lo, time.time() - t_start, acc["seconds"]["network"], acc["seconds"]["class_costs"],
                   pr["hard_wrong"][0], pr["hard_wrong"][1], pr["plain_wrong"][0], pr["plain_wrong"][1],
                   acc["control_tau2_differs"], acc["control_tau0_differs"], len(interesting)))
        if n_chunk % 400 == 0:
            dump(False)
    dump(False)
    checks = verify(job, task, fx, net, w, H, L, interesting, iu, ju, lo, done_to, keys, taus, D_code, tie_margin, log) \
        if task.get("verify", True) else None
    dump(True, checks)
    pr = acc["pairs"]
    log("%s: done %d of %d pairs in %.0f s; released wrong %r, plain wrong %r; wrong by level %r; ties %r"
        % (tag, done_to - lo, hi - lo, time.time() - t_start, pr["hard_wrong"], pr["plain_wrong"],
           {k: v[1] for k, v in pr["wrong"].items()}, {k: v[1] for k, v in pr["tie"].items()}))
    return {"tag": tag, "header": dict(head, done_to=int(done_to), complete=bool(done_to >= hi), forward=finfo),
            "counts": acc, "interesting": len(interesting),
            "checks": None if checks is None else {k: v for k, v in checks.items() if not isinstance(v, list)}}


def verify(job, task, fx, net, w, H, L, interesting, iu, ju, lo, done_to, keys, taus, D_code, tie_margin, log):
    """See the module docstring, 'CHECKS INSIDE THE SESSION'."""
    t0 = time.time()
    adv, d, T, basis = fx.adv, w.d, w.T, w.basis
    nd = fx.nd
    rng = np.random.default_rng(20261224)
    stored = {(r["i"], r["j"]): r["state"] for r in interesting if r["what"] == "pairs"}
    rows = [(i, j, True) for (i, j) in stored]
    n_sample = int(task.get("sample", 1500))
    if done_to > lo and n_sample:
        pick = lo + rng.choice(done_to - lo, size=min(n_sample, done_to - lo), replace=False)
        rows += [(int(iu[k]), int(ju[k]), False) for k in pick if (int(iu[k]), int(ju[k])) not in stored]
    cap = int(task.get("verify_cap", 3000))
    deep = np.zeros(len(rows), dtype=bool)                      # the pairs that also get the level-by-level part
    idx_int = np.array([k for k, r in enumerate(rows) if r[2]], dtype=np.int64)
    if len(idx_int) > cap:
        idx_int = rng.choice(idx_int, size=cap, replace=False)
    deep[idx_int] = True
    deep[[k for k, r in enumerate(rows) if not r[2]]] = True
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    orc1 = {k: fx.oracle_one_boundary(t) for k, t in zip(keys, taus)}
    orc2 = {k: fx.oracle_forced(t) for k, t in zip(keys, taus)}
    m_soft = adv.fresh()
    out = {"pairs_recomputed_in_double": 0, "of_them_wrong_or_tied_somewhere": 0, "answers_that_differ_from_the_main_loop": 0,
           "pairs_compared_level_by_level": 0, "free_answer_is_not_the_lighter_class": 0,
           "oracle_same_graph_compared": 0, "oracle_same_graph_costs_differ": 0, "oracle_same_graph_largest_difference": 0.0,
           "oracle_one_boundary_compared": 0, "oracle_one_boundary_lighter_class_differs": 0,
           "oracle_one_boundary_largest_difference_of_the_lighter_cost": 0.0,
           "oracle_one_boundary_other_class_lighter_than_the_matcher": 0,
           "other_class_cheaper_through_a_free_logical_route": 0, "oracle_skipped_too_many_events": 0,
           "slow_implementation_differs": 0, "slow_implementation_compared": 0,
           "guard_checked": 0, "sum_of_class_costs_below_distance_left": 0, "wrong_although_twice_the_right_cost_is_below_it": 0,
           "exact_ties": 0, "near_ties_decided": 0, "D": float(D_code), "complete": False,
           "differing": [], "resolved": [], "double": []}
    fwd, _info = _forward_factory(net, dict(task, precision="f64"), log)
    big_left = int(task.get("oracle_big", 200))                 # level comparisons allowed with 17 or 18 events
    for s0 in range(0, len(rows), 256):
        if time.time() - _t0() > limit + 1800:
            log("verification: time limit reached after %d pairs" % out["pairs_recomputed_in_double"])
            break
        part = rows[s0:s0 + 256]
        n = len(part)
        ii = np.array([r[0] for r in part], dtype=np.int64)
        jj = np.array([r[1] for r in part], dtype=np.int64)
        dets = H[ii] ^ H[jj]
        obs = L[ii] ^ L[jj]
        dec, mn = fwd(E.encode(dets, d, T, basis))
        base = adv.base_events(dets)
        flat = dec.reshape(n, -1)
        P_sub, flips, flag, n_other = fx.proposals(flat)
        x0 = base ^ flips
        cc, kpar, _nf = fx.class_costs(x0, P_sub, D_code, tie_margin)                 # as the main loop
        state, _gap, _cost = _states(cc, keys, obs ^ flag ^ kpar)
        sel = np.flatnonzero(deep[s0:s0 + n])
        full = None
        if len(sel):
            full, _k2, _n2 = fx.class_costs(x0[sel], P_sub[sel], D_code, tie_margin, both=True)   # both classes, exactly
        pos = {int(r): q for q, r in enumerate(sel)}
        for r in range(n):
            i, j, was = part[r]
            out["pairs_recomputed_in_double"] += 1
            out["of_them_wrong_or_tied_somewhere"] += int(was)
            st = "".join("rwt"[int(v)] for v in state[r])
            want_state = stored.get((i, j), "r" * len(keys))
            if st != want_state:
                out["answers_that_differ_from_the_main_loop"] += 1
                if len(out["differing"]) < 200:
                    out["differing"].append([int(i), int(j), want_state, st, float(mn[r])])
            if was and len(out["double"]) < 400000:
                out["double"].append([int(i), int(j), st, round(float(mn[r]), 6)])
            if r not in pos:
                continue
            q = pos[r]
            out["pairs_compared_level_by_level"] += 1
            want = int(obs[r]) ^ int(flag[r])                      # observable parity the correction must have
            c_right = want ^ int(kpar[r])
            odd, fl, fg, _no = adv.split(flat[r])
            sub_on = np.flatnonzero(P_sub[r])
            if sorted(int(e) for e in odd) != sorted(int(fx.sub[z]) for z in sub_on) or int(fg) != int(flag[r]) \
                    or sorted(int(z) for z in np.flatnonzero(flips[r])) != sorted(z for z in set(fl) if list(fl).count(z) % 2):
                raise SystemExit("the sparse map of proposals differs from Advice.split: stop")
            events = [int(z) for z in np.flatnonzero(x0[r])] + [nd + 2 * int(z) for z in sub_on] + [nd + 2 * int(z) + 1 for z in sub_on]
            wP = float(P_sub[r].astype(np.float64) @ fx.w_sub)
            res_row = {"i": int(i), "j": int(j), "by_level": {}}
            for a, (k, t) in enumerate(zip(keys, taus)):
                cmin, wmin, woth = int(full[k][0][q]), float(full[k][1][q]), float(full[k][2][q])
                Wr, Ww = (wmin, woth) if cmin == c_right else (woth, wmin)
                if state[r, a] != 2 and (state[r, a] == 1) != (Ww < Wr):
                    out["free_answer_is_not_the_lighter_class"] += 1
                use_oracle = len(events) <= 16 or (len(events) <= 18 and big_left > 0)
                if use_oracle and len(events) > 16:
                    big_left -= 1
                if use_oracle:
                    # (i) the same forced graph, both classes: the events plus the side-1 node as the matcher got them
                    both = [float(orc2[k].class_weights(events=list(events) + ([fx.B1] if c else []), with_matching=False)["W"][0])
                            for c in (0, 1)]
                    Tr, Tw = (both[0], both[1]) if c_right == 0 else (both[1], both[0])
                    out["oracle_same_graph_compared"] += 1
                    dif = max(abs(Tr - Wr), abs(Tw - Ww))
                    out["oracle_same_graph_largest_difference"] = max(out["oracle_same_graph_largest_difference"], dif)
                    if dif > TOL_W:
                        out["oracle_same_graph_costs_differ"] += 1
                    # (ii) one boundary, pairings only
                    o = orc1[k].class_weights(events=events, with_matching=False)
                    Or, Ow = float(o["W"][want]), float(o["W"][1 - want])
                    out["oracle_one_boundary_compared"] += 1
                    dif = abs(min(Or, Ow) - min(Wr, Ww))
                    out["oracle_one_boundary_largest_difference_of_the_lighter_cost"] = max(
                        out["oracle_one_boundary_largest_difference_of_the_lighter_cost"], dif)
                    if dif > TOL_W or (abs(Ww - Wr) > EPS_TIE and (Ow < Or) != (Ww < Wr)):
                        out["oracle_one_boundary_lighter_class_differs"] += 1
                    if max(Or, Ow) < max(Wr, Ww) - TOL_W:
                        out["oracle_one_boundary_other_class_lighter_than_the_matcher"] += 1
                    if max(Or, Ow) > max(Wr, Ww) + TOL_W:
                        out["other_class_cheaper_through_a_free_logical_route"] += 1
                    if abs(Ww - Wr) <= EPS_TIE:                    # a near tie: the oracle's own costs decide
                        exact = "tie" if abs(Tw - Tr) <= 1e-9 else ("wrong" if Tw < Tr else "right")
                        out["exact_ties" if exact == "tie" else "near_ties_decided"] += 1
                        res_row["by_level"][k] = [exact, Tw - Tr, Ow - Or]
                else:
                    out["oracle_skipped_too_many_events"] += 1
                if abs(Ww - Wr) > EPS_TIE:
                    ans = adv.decode(m_soft, base[r], odd, fl, fg, t)
                    out["slow_implementation_compared"] += 1
                    if (int(ans) != int(obs[r])) != (Ww < Wr):
                        out["slow_implementation_differs"] += 1
                if t <= 1.0:
                    Dp = SP.guard_distance(adv, odd, t)
                    cr, cwr = Wr - 0.5 * t * wP, Ww - 0.5 * t * wP          # the trust costs of the two classes
                    out["guard_checked"] += 1
                    if cr + cwr < Dp - 1e-4:
                        out["sum_of_class_costs_below_distance_left"] += 1
                    if Ww < Wr - EPS_TIE and 2.0 * cr < Dp - 1e-4:
                        out["wrong_although_twice_the_right_cost_is_below_it"] += 1
            if res_row["by_level"]:
                out["resolved"].append(res_row)
    else:
        out["complete"] = True
    out["seconds"] = time.time() - t0
    log("verification: %r" % {k: v for k, v in out.items() if k not in ("resolved", "double", "differing")})
    return out
