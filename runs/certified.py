#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
certified.py -- a network that hands over the LIST of its corrections, and the certificate that the list makes possible.

Everything here lives in the component of the decoding graph that carries the observable (the checks of one kind): the other
component cannot change the answer, and counting its cost would make the certificate look stronger than it is.

P = the edges the network proposes there (any list whatever).  Listed edges are free:

    W(c)  = least weight, listed edges not counted, of an explanation of the ORIGINAL events whose observable is c;
    c     = the lighter value, g = W(1 - c) - W(c) the gap;
    D'    = least weight, listed edges not counted, of a logical set;      D = the same with an empty list.

WHAT IS CERTAIN (proofs in the Supplemental Material):
  (G) if the answer c is wrong for the fault set F, then w(F \\ P) >= W(1 - c).  So the rule
          'answer c when W(1 - c) >= D/2, otherwise match the original events without the network'
      corrects every fault set lighter than D/2, whatever the network proposes.  Holds for an answer c from anywhere.
  (U) the same with every edge counted as 1: W1(1 - c) >= t + 1 with t = (d - 1)/2 makes c right for every set of at most
      t faults (every fault is at most one edge of this component: checked below).  Fallback in two steps: the plain
      answer if the original events certify it in the same way, else the matching with unit weights.
  (L) if c is wrong, some logical set C has unlisted faults of weight >= (w(C \\ P) + g) / 2 >= (D' + g) / 2 on it.
      So under 'accept when D' + g >= D' a wrong accepted answer needs unlisted faults of weight D/2 on ONE logical set.

This program measures, on the real networks: how often the fast answer can be accepted, and how often the rule fails.

Task modes
  "sampled": cases [{d, T, basis, p, shots, seed, batch}]; every shot is stored (npz).
  "lists"  : every string of a strings_light_d*.txt file (path fault sets), with the weight of the set.
  "pairs"  : the pairs of single faults that an earlier census (pairs_census.py) stored because some use of the network,
             or plain matching, was wrong or tied on them.  On every other pair all of them are right, and then so is any
             rule that answers with one of them or with the matching of unit weights.
  "rows"   : the shots of an earlier low-noise run (trust_sampled.py) on which some decoder was wrong, sampled
             again from the same seeds (the stored answers must come back: control), plus all shots of the first
             `accept_blocks` blocks for the acceptance rate.

ARITHMETIC of the costs: fixed graphs in the manner of pairs_census.py (a listed edge is cut in three and two nodes switch it
to weight zero), both values of the observable forced one after the other; a second construction (listed edges with weight
zero in the matcher's own graph) repeats the first `slow_check` shots of every case in both weightings.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pymatching

import common as K
from common import C, E, M, P

import pairs_census as PC
import trust_sampled as TS

MORE = [4.0 / 3.0, 1.0, 2.0 / 3.0, 0.5]               # answers of the other trust levels on the same shots, for comparison
TOL = 1e-3                                            # tolerance on weights (one typical edge weighs 3 to 6, or 1)
FRACTIONS = [0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]


def _t0():
    import kjob as KJ
    return KJ.T0


class Costs(object):
    """Least cost of an explanation for each value of the observable, for one weighting of the edges."""

    def __init__(self, fx, weights):
        g, adv = fx.adv.g, fx.adv
        self.fx = fx
        u, v, par = np.asarray(g.u, dtype=np.int64), np.asarray(g.v, dtype=np.int64), np.asarray(g.par, dtype=np.int64)
        kind = np.asarray(adv.kind)
        own = set(int(k) for k in kind[u[par == 1]])
        if len(own) != 1 or int((kind[u[v >= 0]] != kind[v[v >= 0]]).sum()):
            raise SystemExit("the checks of the two kinds are not separate components: stop")
        self.dets = np.flatnonzero(kind == own.pop())
        pos = np.full(fx.nd, -1, dtype=np.int64)
        pos[self.dets] = np.arange(len(self.dets))
        self.edges = np.flatnonzero(pos[u] >= 0)
        inside = np.zeros(g.n_edges, dtype=bool)
        inside[self.edges] = True
        self.cols = np.flatnonzero(inside[fx.sub])                      # columns of P_sub that are edges of this component
        cut = np.full(g.n_edges, -1, dtype=np.int64)
        cut[fx.sub[self.cols]] = np.arange(len(self.cols))
        self.n, self.K = len(self.dets), len(self.cols)
        self.col = fx.col[self.dets].astype(np.int64)
        self.w = np.asarray(weights, dtype=np.float64)
        self.w_cols = self.w[fx.sub[self.cols]]
        self.last = self.n + 2 * self.K                                 # the node that forces the class (graph with cuts)
        self.m = {}
        for with_list in (True, False):
            m = pymatching.Matching()
            side1 = self.last if with_list else self.n
            for e in self.edges:
                a, b, we = int(pos[u[e]]), (int(pos[v[e]]) if v[e] >= 0 else None), float(self.w[e])
                on1 = b is None and (int(fx.col[u[e]]) ^ int(par[e])) == 1
                k = int(cut[e])
                if with_list and k >= 0:
                    x, y = self.n + 2 * k, self.n + 2 * k + 1
                    self._add(m, a, x, we / 4.0)
                    self._add(m, x, y, we / 2.0)
                    self._add(m, y, side1 if on1 else b, we / 4.0)
                else:
                    self._add(m, a, side1 if on1 else b, we)
            self.m[with_list] = m
            if m.num_detectors != side1 + 1:
                raise SystemExit("the graph has %d nodes, expected %d" % (m.num_detectors, side1 + 1))
        Z = np.zeros((1, fx.nd), dtype=np.uint8)
        self.D = float(self.forced(Z, None, 1)[0])

    @staticmethod
    def _add(m, a, b, w):
        if b is None:
            m.add_boundary_edge(a, fault_ids=set(), weight=w, merge_strategy="smallest-weight")
        else:
            m.add_edge(a, b, fault_ids=set(), weight=w, merge_strategy="smallest-weight")

    def forced(self, dets, P_sub, cls):
        B = len(dets)
        if P_sub is None:
            S = np.zeros((B, self.n + 1), dtype=np.uint8)
            off = 0.0
        else:
            S = np.zeros((B, self.last + 1), dtype=np.uint8)
            Q = P_sub[:, self.cols]
            S[:, self.n:self.last:2] = Q
            S[:, self.n + 1:self.last:2] = Q
            off = 0.5 * (Q @ self.w_cols)
        S[:, :self.n] = dets[:, self.dets]
        S[:, -1] = cls
        _p, w2 = self.m[P_sub is not None].decode_batch(S, return_weights=True)
        return np.asarray(w2, dtype=np.float64) - off

    def by_observable(self, dets, P_sub):
        """(B, 2): the least cost of an explanation with observable 0 and with observable 1."""
        kpar = (dets[:, self.dets].astype(np.int64) @ self.col) & 1
        a, b = self.forced(dets, P_sub, 0), self.forced(dets, P_sub, 1)
        out = np.stack([np.where(kpar == 0, a, b), np.where(kpar == 0, b, a)], axis=1)
        return out

    def left(self, P_sub):
        """D': the least cost of a logical set with the listed edges free."""
        return self.forced(np.zeros((len(P_sub), self.fx.nd), dtype=np.uint8), P_sub, 1)

    def slow(self, x, P_row):
        """The two costs of one shot by a second construction: the component's own graph with the listed edges at zero."""
        g, fx = self.fx.adv.g, self.fx
        free = set(int(e) for e in fx.sub[np.flatnonzero(P_row)]) if P_row is not None else set()
        pos = {int(k): i for i, k in enumerate(self.dets)}
        m = pymatching.Matching()
        for e in self.edges:
            a, w = pos[int(g.u[e])], 0.0 if int(e) in free else float(self.w[e])
            if int(g.v[e]) >= 0:
                b = pos[int(g.v[e])]
            else:
                b = self.n if (int(fx.col[g.u[e]]) ^ int(g.par[e])) == 1 else None
            self._add(m, a, b, w)
        y = np.zeros(self.n + 1, dtype=np.uint8)
        y[:self.n] = x[self.dets]
        kpar = int((x[self.dets].astype(np.int64) @ self.col) & 1)
        cost = [0.0, 0.0]
        for c in (0, 1):
            y[self.n] = c
            cost[c ^ kpar] = float(m.decode(y, return_weight=True)[1])
        return cost


class Bench(object):
    """One world with its fixed graphs; `measure` returns everything the reader needs about a batch of shots."""

    def __init__(self, d, T, basis, p, log=print):
        self.w = K.World(d, basis, p, T)
        self.fx = PC.Fixed(self.w, MORE, log=log)
        self.d, self.T, self.basis = d, T, basis
        self.sec = {}
        g = self.fx.adv.g
        self.cw, self.cu = Costs(self.fx, g.w), Costs(self.fx, np.ones(g.n_edges))
        self.D, self.Du = self.cw.D, int(round(self.cu.D))
        self.t = (self.Du - 1) // 2                                     # what the code must correct, in faults
        # every single fault must be at most ONE edge of this component, with the right observable: needed for (U)
        dem = self.w.circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
        mech = C.mechanisms_from_dem(dem)
        km, own, bad = g.key_map(), set(int(k) for k in self.cw.dets), 0
        for i in range(mech.n):
            ds = tuple(sorted(int(k) for k in mech.dets[i] if int(k) in own))
            ob = int(bool(mech.obs[i]))
            if not ds:
                bad += ob
                continue
            e = km.get((ds[0], -1) if len(ds) == 1 else ds) if len(ds) <= 2 else None
            bad += int(e is None or int(g.par[e]) != ob)
        self.faults = {"single_faults": int(mech.n), "not_one_edge_with_its_observable": int(bad)}
        log("d=%d T=%d %s p=%g: least logical set: weight D = %.6f, %d faults; component of %d detectors, %d edges, %d of them can be listed; single faults that are not one edge: %d of %d"
            % (d, T, basis, p, self.D, self.Du, self.cw.n, len(self.cw.edges), self.cw.K, bad, mech.n))

    def lap(self, name, t):
        now = time.perf_counter()
        self.sec[name] = self.sec.get(name, 0.0) + now - t
        return now

    def measure(self, dets, obs, dec):
        fx, w = self.fx, self.w
        n = len(dets)
        t = time.perf_counter()
        pre, res = P.postprocess(dets, dec, self.d, self.T, self.basis)
        P_sub, _flips, _flag, n_other = fx.proposals(dec.reshape(n, -1))
        own = self.cw.dets
        base = fx.adv.base_events(dets)
        out = {"obs": obs.astype(np.uint8), "ev_raw": dets[:, own].sum(axis=1).astype(np.int32), "ev_left": res[:, own].sum(axis=1).astype(np.int32),
               "ev_raw_both": dets.sum(axis=1).astype(np.int32), "ev_left_both": res.sum(axis=1).astype(np.int32),
               "listed": P_sub[:, self.cw.cols].sum(axis=1).astype(np.int32), "n_other": n_other.astype(np.int32),
               "view_differs": (base[:, own] != dets[:, own]).any(axis=1)}
        t = self.lap("lists", t)
        out["plain"] = np.asarray(P.pm_decode(w.matcher, dets)).astype(np.uint8)
        t = self.lap("match_raw", t)
        out["released"] = (pre ^ P.pm_decode(w.matcher, res)).astype(np.uint8)
        t = self.lap("match_left", t)
        S = np.ascontiguousarray(fx._events(dets, P_sub)[:, :fx.n_free])
        for key in fx.keys:
            pred = fx.free[key].decode_batch(S)
            out["ans_" + key] = (np.asarray(pred).reshape(n, -1)[:, 0] & 1).astype(np.uint8)
        t = self.lap("other_levels", t)
        # the certificate always refers to the ORIGINAL events; decisions that are no edge of the graph are left out
        for name, c in (("w", self.cw), ("u", self.cu)):
            t = time.perf_counter()
            out["cost_%s_list" % name] = c.by_observable(dets, P_sub).astype(np.float32)
            t = self.lap("both_costs_list_" + name, t)
            out["cost_%s_raw" % name] = c.by_observable(dets, None).astype(np.float32)
            t = self.lap("both_costs_raw_" + name, t)
            out["dprime_" + name] = c.left(P_sub).astype(np.float32)
            t = self.lap("dprime_" + name, t)
        out["list"] = (out["cost_w_list"][:, 1] < out["cost_w_list"][:, 0]).astype(np.uint8)
        # the free decoding of the whole fixed graph must agree wherever the two costs are not a near tie
        far = np.abs(out["cost_w_list"][:, 1] - out["cost_w_list"][:, 0]) > TOL
        if int(((out["list"] != out["ans_" + PC.tau_key(1.0)]) & far).sum()):
            raise SystemExit("the forced costs do not reproduce the answer at trust 1: stop")
        return out, P_sub


def against(cost, ans):
    """cost of the lightest explanation that contradicts the answer."""
    return cost[np.arange(len(ans)), 1 - ans.astype(np.int64)].astype(np.float64)


def tables(a, D, t):
    """Acceptance and errors of the rules, from the stored numbers of a set of shots."""
    n, obs = len(a["obs"]), a["obs"]
    ans, plain, rel = a["list"], a["plain"], a["released"]
    woth = against(a["cost_w_list"], ans)
    gap = woth - against(a["cost_w_list"], 1 - ans)
    bad1, bad0, badr = ans != obs, plain != obs, rel != obs
    wrel = against(a["cost_w_list"], rel)
    quiet = a["ev_left"] == 0
    out = {"shots": n, "plain": int(bad0.sum()), "released": int(badr.sum()), "list": int(bad1.sum()), "nothing_left": int(quiet.sum()), "rules": []}
    for f in FRACTIONS:
        acc = woth >= f * D - TOL
        accl = a["dprime_w"] + gap >= 2 * f * D - 2 * TOL
        accr = wrel >= f * D - TOL
        out["rules"].append({"fraction_of_D": f,
                             "G_accepted": int(acc.sum()), "G_errors": int(np.where(acc, bad1, bad0).sum()), "G_errors_accepted": int((acc & bad1).sum()),
                             "L_accepted": int(accl.sum()), "L_errors": int(np.where(accl, bad1, bad0).sum()),
                             "released_accepted": int(accr.sum()), "released_errors": int(np.where(accr, badr, bad0).sum()),
                             "G_accepted_with_nothing_left": int((acc & quiet).sum())})
    # the rule that counts faults: list -> plain -> matching with unit weights
    unit = (a["cost_u_raw"][:, 1] < a["cost_u_raw"][:, 0]).astype(np.uint8)
    ok0 = against(a["cost_u_raw"], plain) >= t + 1 - TOL
    second = np.where(ok0, plain, unit)
    out["count_rule"] = {"t": t, "unit_matching_errors": int((unit != obs).sum()), "plain_certified": int(ok0.sum()), "plain_certified_else_unit_errors": int((second != obs).sum())}
    for name, x in (("list", ans), ("released", rel)):
        ok = against(a["cost_u_list"], x) >= t + 1 - TOL
        out["count_rule"][name] = {"accepted": int(ok.sum()), "accepted_with_nothing_left": int((ok & quiet).sum()), "errors": int((np.where(ok, x, second) != obs).sum()),
                                   "errors_accepted": int((ok & (x != obs)).sum()), "not_accepted_plain_certified": int((~ok & ok0).sum()), "not_accepted_unit_used": int((~ok & ~ok0).sum())}
    return out


def count_rule(a, t):
    unit = (a["cost_u_raw"][:, 1] < a["cost_u_raw"][:, 0]).astype(np.uint8)
    ok0 = against(a["cost_u_raw"], a["plain"]) >= t + 1 - TOL
    ok = against(a["cost_u_list"], a["list"]) >= t + 1 - TOL
    return np.where(ok, a["list"], np.where(ok0, a["plain"], unit)), ok


def _forward(task, net, d, log):
    t = dict(task)
    if d >= 15:
        t.setdefault("step64", 16)
        t.setdefault("step32", 64)
    return TS.forward_factory(net, t, [0.0], log)


def _check_slow(b, a, dets, P_sub, n):
    worst = 0.0
    for r in range(min(n, len(dets))):
        for name, c in (("w", b.cw), ("u", b.cu)):
            for what, row in (("list", P_sub[r]), ("raw", None)):
                got, want = a["cost_%s_%s" % (name, what)][r], c.slow(dets[r], row)
                worst = max(worst, abs(float(got[0]) - want[0]), abs(float(got[1]) - want[1]))
    return worst


def _join(parts):
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


def run(job, task, out_dir, log=print):
    mode, tag = task["mode"], task["tag"]
    model = task.get("model", job["model"])
    net = K.load_net(model)
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    n_slow = int(task.get("slow_check", 24))
    out = {"tag": tag, "mode": mode, "model": model, "net_sha256": getattr(net, "sha256", None), "fractions": FRACTIONS, "cases": [],
           "versions": {"pymatching": pymatching.__version__, "numpy": np.__version__}}

    def dump():
        with open(os.path.join(out_dir, "%s_certified.json" % tag), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)

    def finish(name, b, a, extra, t_case, finfo):
        tab = tables(a, b.D, b.t)
        rec = dict(extra, name=name, D=b.D, least_logical_set_in_faults=b.Du, faults=b.faults, seconds=time.time() - t_case, stage_seconds=dict(b.sec), forward=finfo,
                   shots_with_decisions_that_are_no_edge=int((a["n_other"] > 0).sum()),
                   shots_where_the_runner_view_differs=int(a["view_differs"].sum()),
                   means={k: float(a[k].mean()) for k in ("ev_raw", "ev_left", "ev_raw_both", "ev_left_both", "listed")}, table=tab)
        out["cases"].append(rec)
        np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (tag, name)), D=b.D, Du=b.Du, **a)
        dump()
        half, cr = tab["rules"][1], tab["count_rule"]
        log("%s %s: %d shots; errors plain %d, released %d, list %d; certificate at D/2: accepted %d (%.3f %%), errors %d; path-wise: accepted %d, errors %d; counting faults (t = %d): accepted %d (%.3f %%), errors %d; %.0f s"
            % (tag, name, tab["shots"], tab["plain"], tab["released"], tab["list"], half["G_accepted"], 100.0 * half["G_accepted"] / tab["shots"],
               half["G_errors"], half["L_accepted"], half["L_errors"], cr["t"], cr["list"]["accepted"], 100.0 * cr["list"]["accepted"] / tab["shots"], cr["list"]["errors"], rec["seconds"]))

    if mode == "sampled":
        for c in task["cases"]:
            if time.time() - _t0() > limit:
                log("time limit reached before %r" % (c,))
                break
            t_case = time.time()
            d, T, basis, p = int(c["d"]), int(c.get("T") or c["d"]), str(c.get("basis", "X")).upper(), float(c["p"])
            b = Bench(d, T, basis, p, log=log)
            fwd, _exact, finfo = _forward(task, net, d, log)
            sampler = b.w.circuit.compile_detector_sampler(seed=int(c["seed"]))
            step, n, parts, worst = int(c.get("batch", 512)), int(c["shots"]), [], 0.0
            done = 0
            while done < n:
                if time.time() - _t0() > limit or time.time() - t_case > float(c.get("seconds", 1e12)):
                    log("%s d=%d p=%g cut by the clock after %d of %d shots" % (tag, d, p, done, n))
                    break
                dets, obs = sampler.sample(step, separate_observables=True)
                dets = np.asarray(dets, dtype=np.uint8)
                obs = np.asarray(obs, dtype=np.uint8).reshape(step, -1)[:, 0]
                t = time.perf_counter()
                dec = fwd(E.encode(dets, d, T, basis))[0]
                b.lap("network", t)
                a, P_sub = b.measure(dets, obs, dec)
                if not parts:
                    ref = P.threshold(M.forward(net, E.encode(dets[:3], d, T, basis)))
                    if int((ref != dec[:3]).sum()):
                        raise SystemExit("the pass of the run does not reproduce the numpy pass: stop")
                    worst = _check_slow(b, a, dets, P_sub, n_slow)
                    if worst > TOL:
                        raise SystemExit("the second construction of the costs differs by %.3g: stop" % worst)
                parts.append(a)
                done += step
            if parts:
                finish("d%d_p%s_%s" % (d, ("%g" % p).replace("0.", ""), basis.lower()), b, _join(parts),
                       {"d": d, "T": T, "basis": basis, "p": p, "seed": int(c["seed"]), "batch": step,
                        "second_construction": {"shots": min(n_slow, step), "largest_difference": worst}}, t_case, finfo)
    elif mode == "lists":
        import kjob as KJ
        import probe as PR
        for c in task["cases"]:
            if time.time() - _t0() > limit:
                log("time limit reached before %r" % (c,))
                break
            t_case = time.time()
            d, T, basis, p = int(c["d"]), int(c.get("T") or c["d"]), str(c.get("basis", "X")).upper(), float(c.get("p", 0.006))
            b = Bench(d, T, basis, p, log=log)
            fwd, _exact, finfo = _forward(task, net, d, log)
            dg = PR.Diag(d, p=p, T=T, rnd=int(c.get("round", 1)), basis=basis)
            here = os.path.dirname(os.path.abspath(__file__))
            rows = KJ.read_strings(os.path.join(here, c["strings"]), int(c.get("first", 0)), c.get("count"))
            step, parts, wF, worst = int(c.get("batch", 512)), [], [], 0.0
            ew = np.asarray(dg.edge_w, dtype=np.float64)
            for s in range(0, len(rows), step):
                if time.time() - _t0() > limit:
                    log("%s d=%d cut by the clock after %d of %d sets" % (tag, d, s, len(rows)))
                    break
                part = rows[s:s + step]
                sets = [[k for k in range(d) if int(F[k]) == 1] for F in part]
                dets, obs = dg.events(sets)
                dets, obs = np.asarray(dets, dtype=np.uint8), np.asarray(obs, dtype=np.uint8).reshape(-1)
                t = time.perf_counter()
                dec = fwd(E.encode(dets, d, T, basis))[0]
                b.lap("network", t)
                a, P_sub = b.measure(dets, obs, dec)
                if not parts:
                    worst = _check_slow(b, a, dets, P_sub, n_slow)
                    if worst > TOL:
                        raise SystemExit("the second construction of the costs differs by %.3g: stop" % worst)
                parts.append(a)
                wF += [float(ew[z].sum()) for z in sets]
            a = _join(parts)
            a["w_set"] = np.asarray(wF, dtype=np.float32)
            light = a["w_set"] < 0.5 * b.D - TOL
            acc = against(a["cost_w_list"], a["list"]) >= 0.5 * b.D - TOL
            bad = np.where(acc, a["list"], a["plain"]) != a["obs"]
            size = np.asarray([sum(int(ch) for ch in F) for F in rows[:len(wF)]], dtype=np.int32)
            a["n_set"] = size
            badu = (count_rule(a, b.t)[0] != a["obs"]) & (size <= b.t)
            finish("lists_d%d" % d, b, a, {"d": d, "T": T, "basis": basis, "p": p, "strings": c["strings"], "sets": len(wF),
                                           "sets_lighter_than_half": int(light.sum()), "certified_rule_wrong_on_those": int((bad & light).sum()),
                                           "sets_of_at_most_t_faults": int((size <= b.t).sum()), "count_rule_wrong_on_those": int(badu.sum()),
                                           "released_wrong_on_those": int(((a["released"] != a["obs"]) & light).sum()),
                                           "second_construction": {"shots": min(n_slow, len(wF)), "largest_difference": worst}}, t_case, finfo)
            if int((bad & light).sum()) or int(badu.sum()):
                raise SystemExit("the certified rule failed on a set lighter than D/2: the statement or the program is wrong: stop")
    elif mode == "pairs":
        here = os.path.dirname(os.path.abspath(__file__))
        src = json.load(open(os.path.join(here, task["file"]), encoding="utf-8"))
        for c in src["cases"]:
            if c["model"] != model:
                continue
            t_case = time.time()
            d, T, basis, p = int(c["d"]), int(c["T"]), c["basis"], float(c["p"])
            b = Bench(d, T, basis, p, log=log)
            fwd, _exact, finfo = _forward(task, net, d, log)
            # the classes of single faults exactly as the census numbered them
            mech = C.mechanisms_from_dem(b.w.circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True))
            seen, first = set(), []
            for i, key in enumerate(mech.keys()):
                if key not in seen:
                    seen.add(key)
                    first.append(i)
            if mech.n != int(c["mechanisms"]) or len(first) != int(c["distinct_symptoms"]):
                raise SystemExit("the list of single faults is not the one of the census: stop")
            H = mech.dense_dets(first).astype(np.uint8)
            Lo = mech.dense_obs(first).astype(np.uint8)[:, 0]
            R = np.asarray([r[:2] for r in c["rows"]], dtype=np.int64)
            dets, obs = H[R[:, 0]] ^ H[R[:, 1]], Lo[R[:, 0]] ^ Lo[R[:, 1]]
            parts, step, worst = [], int(task.get("batch", 256)), 0.0
            for s in range(0, len(dets), step):
                dec = fwd(E.encode(dets[s:s + step], d, T, basis))[0]
                a, P_sub = b.measure(dets[s:s + step], obs[s:s + step], dec)
                if not parts:
                    worst = _check_slow(b, a, dets, P_sub, n_slow)
                    if worst > TOL:
                        raise SystemExit("the second construction of the costs differs by %.3g: stop" % worst)
                parts.append(a)
            a = _join(parts)
            a["pair"], a["published_pairs"] = R, np.asarray([r[2] for r in c["rows"]], dtype=np.int32)
            for j, name in ((3, "hard"), (4, "plain")):                  # control: the answers stored by the census
                got = a["released" if name == "hard" else "plain"]
                dif = int((got != np.asarray([r[j] for r in c["rows"]], dtype=np.uint8)).sum())
                log("%s: %s differs from the answer stored by the census on %d of %d pairs" % (tag, name, dif, len(R)))
                if dif:
                    raise SystemExit("an answer stored by the census did not come back: stop")
            m = a["published_pairs"]
            wrong = {"released": int(m[a["released"] != a["obs"]].sum()), "plain": int(m[a["plain"] != a["obs"]].sum()), "list": int(m[a["list"] != a["obs"]].sum()),
                     "count_rule": int(m[count_rule(a, b.t)[0] != a["obs"]].sum())}
            finish("pairs_d%d" % d, b, a, {"d": d, "T": T, "basis": basis, "p": p, "stored_pairs": len(R), "published_pairs_wrong": wrong,
                                           "second_construction": {"shots": min(n_slow, len(R)), "largest_difference": worst}}, t_case, finfo)
            log("%s: published pairs answered wrong: %r" % (tag, wrong))
            if b.t >= 2 and wrong["count_rule"]:
                raise SystemExit("the rule that counts faults failed on a pair: the statement or the program is wrong: stop")
    elif mode == "rows":
        here = os.path.dirname(os.path.abspath(__file__))
        src = json.load(open(os.path.join(here, task["file"]), encoding="utf-8"))
        want = task.get("cases")
        for c in src["cases"]:
            name = "%s_p%s_%s" % (c["tag"], ("%g" % c["p"]).replace("0.", ""), c["basis"].lower())
            if want and name not in want:
                continue
            if time.time() - _t0() > limit:
                log("time limit reached before %s" % name)
                break
            t_case = time.time()
            d, T, basis, p, B = int(c["d"]), int(c["T"]), c["basis"], float(c["p"]), int(c["block"])
            b = Bench(d, T, basis, p, log=log)
            fwd, _exact, finfo = _forward(task, net, d, log)
            sampler = b.w.circuit.compile_detector_sampler(seed=int(c["seed"]))
            by = {}
            for blk, idx, mask in c["rows"]:
                by.setdefault(int(blk), []).append((int(idx), int(mask)))
            keep_d, keep_o, masks, first = [], [], [], []
            n_first = int(task.get("accept_blocks", 0))
            t = time.perf_counter()
            for blk in range(int(c["blocks"])):
                dets, obs = sampler.sample(B, separate_observables=True)
                if blk < n_first:
                    first.append((np.asarray(dets, dtype=np.uint8), np.asarray(obs, dtype=np.uint8).reshape(B, -1)[:, 0]))
                if blk in by:
                    ix = [i for i, _m in by[blk]]
                    keep_d.append(np.asarray(dets[ix], dtype=np.uint8))
                    keep_o.append(np.asarray(obs, dtype=np.uint8).reshape(B, -1)[ix, 0])
                    masks += [m for _i, m in by[blk]]
            b.lap("sample_again", t)
            dets, obs, masks = np.concatenate(keep_d), np.concatenate(keep_o), np.asarray(masks, dtype=np.int64)
            # control 1: plain matching on the shots sampled again must be wrong exactly where the run stored it
            names = c["decoders"]
            bit = {k: (masks >> i) & 1 for i, k in enumerate(names)}
            back = (np.asarray(P.pm_decode(b.w.matcher, dets)).astype(np.uint8) != obs).astype(np.int64)
            differ = int((back != bit["plain"]).sum())
            log("%s: %d stored shots sampled again; plain matching differs from the stored answer on %d" % (name, len(dets), differ))
            if differ:
                raise SystemExit("the shots of the run were not reproduced (stim version or processor width): stop")
            parts, step, worst = [], int(task.get("batch", 512)), 0.0
            for s in range(0, len(dets), step):
                t = time.perf_counter()
                dec = fwd(E.encode(dets[s:s + step], d, T, basis))[0]
                b.lap("network", t)
                a, P_sub = b.measure(dets[s:s + step], obs[s:s + step], dec)
                if not parts:
                    worst = _check_slow(b, a, dets, P_sub, n_slow)
                    if worst > TOL:
                        raise SystemExit("the second construction of the costs differs by %.3g: stop" % worst)
                parts.append(a)
            a = _join(parts)
            # control 2: the released pipeline and the list (trust 1) must be wrong exactly where the run stored it
            dr = int((((a["released"] != a["obs"]).astype(np.int64)) != bit["hard"]).sum())
            k1 = PC.tau_key(1.0)
            d1 = int((((a["ans_" + k1] != a["obs"]).astype(np.int64)) != bit["tau=" + k1]).sum())
            log("%s: released differs from the stored answer on %d, trust 1 on %d" % (name, dr, d1))
            a["mask"] = masks
            finish(name, b, a, {"d": d, "T": T, "basis": basis, "p": p, "seed": int(c["seed"]), "source_tag": c["tag"], "shots_of_the_session": int(c["shots"]),
                                "only_shots_with_a_wrong_decoder": True, "stored_failures": c["failures"],
                                "control_released_differs": dr, "control_trust1_differs": d1,
                                "second_construction": {"shots": min(n_slow, len(dets)), "largest_difference": worst}}, t_case, finfo)
            if dr or d1:
                raise SystemExit("an answer stored by the run did not come back: stop")
            if first:
                t_case = time.time()
                b.sec = {}
                parts = []
                for fd, fo in first:
                    for s in range(0, len(fd), step):
                        dec = fwd(E.encode(fd[s:s + step], d, T, basis))[0]
                        parts.append(b.measure(fd[s:s + step], fo[s:s + step], dec)[0])
                finish(name + "_all", b, _join(parts), {"d": d, "T": T, "basis": basis, "p": p, "source_tag": c["tag"], "blocks": n_first}, t_case, finfo)
    else:
        raise SystemExit("unknown mode %r" % mode)
    dump()
    return {"tag": tag, "mode": mode, "cases": len(out["cases"])}
