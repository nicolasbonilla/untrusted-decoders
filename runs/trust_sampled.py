#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trust_sampled.py -- MANY sampled shots at low noise, every decoder on the SAME shots:

    plain matching;
    the released pipeline (the network's corrections applied, then matching);
    the same network used as ADVICE at each trust level tau (the fixed graphs of pairs_census.py, decoded in batch);
    the released pipeline with a decision threshold above zero (exploratory: 'commit only what the network is sure of').

Plan, replication control, outcome sentences and guesses: log of 2026-12-23, entry 'PLAN, WRITTEN BEFORE ANY SESSION:
THE TRUST LEVELS AT LOW NOISE'.  The setting is the one of the audit's separate low-noise measurement (its report 46):
d = T = 9, bases X and Z, the audit's circuits, the stock matcher with the weights of the noise of the shots.

ARITHMETIC.  The network runs in single precision; every shot that has a logit closer than the margin to ANY of the
thresholds in use is decided in double precision; a running sample of the other shots is audited in double precision
(a difference stops the run); and every shot on which some decoder is wrong is decided again in double precision
at the end of its block (a difference stops the run).  So every stored failure is a failure of the double-precision
decisions.

WHAT IS STORED.  Per noise level and basis: the number of shots, the failures of every decoder, the controls, the mean
number of events each matcher sees, the seconds spent in each stage, and ONE ROW FOR EVERY SHOT ON WHICH SOME DECODER
IS WRONG (block, index in the block, mask of the decoders that are wrong, in the order of `decoders`): every paired
count can be recomputed from the rows.

CONTROLS on the shots themselves: trust 2 against the released pipeline and trust 0 against plain matching, on one
block in `control_every`; the slow implementation of soft_path.py (weights replaced shot by shot on the matcher's own
graph) against the fixed graphs on the first shots of every case.

Task fields: d, T, bases, cases [{p, shots_per_basis, seconds}], taus, control_taus, control_every, thresholds, block,
seed, margin, margin_factor, torch, slow_check, step32, step64, tag, limit_s.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pymatching

import common as K
from common import E, M, P

import pairs_census as PC


def tau_key(tau):
    return "%.4f" % tau


def _t0():
    import kjob as KJ
    return KJ.T0


def forward_factory(net, task, thr, log):
    """Returns (fwd, exact, info).  fwd(x) -> [decisions uint8 (B, 4, T, d, d) for every threshold of `thr`], exact in
    double precision for every shot with a logit within the margin of a threshold; exact(x) -> the same list from a
    double-precision pass of every shot."""
    thr = [float(t) for t in thr]
    info = {"thresholds": thr, "shots": 0, "decided_in_double": 0, "audit_shots": 0, "audit_decisions_that_differ": 0,
            "wrong_shots_decided_again": 0, "wrong_shots_decisions_that_differ": 0}

    def decide(lg):
        return [(lg >= t).astype(np.uint8) for t in thr]

    def nearest(lg):
        flat = lg.reshape(len(lg), -1)
        mn = np.abs(flat - thr[0]).min(axis=1)
        for t in thr[1:]:
            mn = np.minimum(mn, np.abs(flat - t).min(axis=1))
        return mn.astype(np.float64)

    if not task.get("torch", True):
        info["pass"] = "numpy float64"

        def fwd_np(x):
            lg = fwd_np.last = M.forward(net, x)
            info["shots"] += len(lg)
            return decide(lg)

        def exact_np(x):
            return decide(M.forward(net, x))

        return fwd_np, exact_np, info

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

    step64, step32 = int(task.get("step64", 128)), int(task.get("step32", 1024))
    base_margin, factor = float(task.get("margin", 0.004)), float(task.get("margin_factor", 50.0))
    audit_every, audit_n = int(task.get("audit_every", 25)), int(task.get("audit_n", 128))
    state = {"margin": base_margin, "calls": 0, "measured": 0, "gap": 0.0}
    info.update({"pass": "torch float32, double precision within the margin of a threshold", "device": str(dev),
                 "device_name": name})
    rng = np.random.default_rng(20261223)

    def exact(x):
        return decide(run(x, W64, b64, torch.float64, step64))

    def fwd(x):
        lg = fwd.last = run(x, W32, b32, torch.float32, step32)
        n = len(lg)
        if state["measured"] < 1024:                              # the first shots: the two arithmetics against each other
            ref = run(x[:512], W64, b64, torch.float64, step64)
            state["gap"] = max(state["gap"], float(np.abs(ref - lg[:len(ref)].astype(np.float64)).max()))
            state["measured"] += len(ref)
            state["margin"] = max(base_margin, factor * state["gap"])
            info["largest_difference_single_against_double"] = state["gap"]
            info["shots_of_that_comparison"] = state["measured"]
            info["margin"] = state["margin"]
            log("single against double precision on %d shots so far: largest logit difference %.3g; margin %.3g"
                % (state["measured"], state["gap"], state["margin"]))
        mn = nearest(lg)
        dec = decide(lg)
        near = np.flatnonzero(mn < state["margin"])
        if len(near):
            ref = decide(run(x[near], W64, b64, torch.float64, step64))
            for a in range(len(thr)):
                dec[a][near] = ref[a]
            info["decided_in_double"] += int(len(near))
        state["calls"] += 1
        if state["calls"] % audit_every == 1:                     # running audit of shots that were NOT decided in double
            far = np.setdiff1d(np.arange(n), near)
            if len(far):
                pick = rng.choice(far, size=min(audit_n, len(far)), replace=False)
                ref = decide(run(x[pick], W64, b64, torch.float64, step64))
                bad = sum(int((ref[a] != dec[a][pick]).sum()) for a in range(len(thr)))
                info["audit_shots"] += int(len(pick))
                info["audit_decisions_that_differ"] += bad
                if bad:
                    raise SystemExit("single precision changed a decision outside the margin: stop")
        info["shots"] += n
        return dec

    return fwd, exact, info


def run(job, task, out_dir, log=print):
    d, T = int(task.get("d", 9)), int(task.get("T") or task.get("d", 9))
    bases = [str(b).upper() for b in task.get("bases", ["X", "Z"])]
    model = task.get("model", job["model"])
    taus = [float(x) for x in task["taus"]]                                  # on every shot
    ctl = [float(x) for x in task.get("control_taus", [2.0, 0.0])]           # on one block in `control_every`
    ctl = [t for t in ctl if t not in taus]
    every = max(1, int(task.get("control_every", 4)))
    thr = [0.0] + [float(x) for x in task.get("thresholds", [])]
    B = int(task.get("block", 8192))
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    tag = task["tag"]
    seed0 = int(task.get("seed", 20261223))
    n_slow = int(task.get("slow_check", 48))
    t_start = time.time()
    net = K.load_net(model)
    fwd, exact, finfo = forward_factory(net, task, thr, log)
    names = ["plain", "hard"] + ["tau=" + tau_key(t) for t in taus] + ["thr=%g" % L for L in thr[1:]]
    out_path = os.path.join(out_dir, "%s_trust.json" % tag)
    head = {"tag": tag, "model": model, "d": d, "T": T, "bases": bases, "taus": [tau_key(t) for t in taus],
            "control_taus": [tau_key(t) for t in ctl], "control_every": every, "thresholds": thr, "block": B, "seed": seed0,
            "decoders": names, "net_sha256": getattr(net, "sha256", None),
            "versions": {"pymatching": pymatching.__version__, "numpy": np.__version__}}
    results = []

    def dump(final):
        body = {"header": dict(head, final=bool(final), forward=finfo, seconds=time.time() - t_start), "cases": results}
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(body, f)
        os.replace(tmp, out_path)

    checked_pass = [False]

    def do_block(w, fx, sampler, rec, m_slow, blk, basis):
        adv = fx.adv
        sec = rec["seconds"]
        t = time.perf_counter()

        def lap(name, t_prev):
            now = time.perf_counter()
            sec[name] = sec.get(name, 0.0) + (now - t_prev)
            return now

        dets, obs = sampler.sample(B, separate_observables=True)
        dets = np.asarray(dets, dtype=np.uint8)
        obs = np.asarray(obs, dtype=np.uint8).reshape(B, -1)[:, 0]
        t = lap("sample", t)
        plain = np.asarray(P.pm_decode(w.matcher, dets)).astype(np.uint8)
        t = lap("plain_decode", t)
        x = E.encode(dets, d, T, basis)
        t = lap("encode", t)
        if task.get("torch", True) and not checked_pass[0]:
            # the pass of the run against the audit's numpy pass, on the first 8 shots of the run
            ref8 = M.forward(net, x[:8])
            got8 = fwd(x[:8])
            bad8 = sum(int(((ref8 >= L).astype(np.uint8) != got8[a]).sum()) for a, L in enumerate(thr))
            finfo["against_the_numpy_pass"] = {"shots": 8, "decisions_that_differ": bad8}
            log("pass of the run against the numpy pass on 8 shots: decisions that differ %d" % bad8)
            if bad8:
                raise SystemExit("the pass of the run does not reproduce the numpy pass: stop")
            checked_pass[0] = True
            t = time.perf_counter()
        decs = fwd(x)
        t = lap("network", t)
        pre_L, res = P.postprocess(dets, decs[0], d, T, basis)
        t = lap("postprocess", t)
        hard = (pre_L ^ P.pm_decode(w.matcher, res)).astype(np.uint8)
        t = lap("released_decode", t)
        wrong = {"plain": plain ^ obs, "hard": hard ^ obs}
        ev = rec["event_sums"]
        ev["events"] += int(dets.sum())
        ev["residual_released"] += int(res.sum())
        for a in range(1, len(thr)):
            pL, rL = P.postprocess(dets, decs[a], d, T, basis)
            ansL = (pL ^ P.pm_decode(w.matcher, rL)).astype(np.uint8)
            wrong["thr=%g" % thr[a]] = ansL ^ obs
            ev["residual_thr=%g" % thr[a]] = ev.get("residual_thr=%g" % thr[a], 0) + int(rL.sum())
        t = lap("thresholds", t)
        base = adv.base_events(dets)
        flat = decs[0].reshape(B, -1)
        P_sub, flips, flag, n_other = fx.proposals(flat)
        x0 = base ^ flips
        S = np.ascontiguousarray(fx._events(x0, P_sub)[:, :fx.n_free])
        t = lap("proposals", t)
        ev["proposed_edges"] += int(P_sub.sum())
        ev["other_decisions"] += int(n_other.sum())
        ev["fixed_graph_events"] += int(S.sum())
        differs_view = (base != dets).any(axis=1)
        rec["shots_with_other_decisions"] += int((n_other > 0).sum())
        rec["shots_where_the_runner_view_differs"] += int(differs_view.sum())
        use = list(taus) + (list(ctl) if blk % every == 0 else [])
        ans = {}
        for tau in use:
            key = tau_key(tau)
            pred = fx.free[key].decode_batch(S)
            ans[key] = ((np.asarray(pred).reshape(B, -1)[:, 0] & 1) ^ flag).astype(np.uint8)
            t = lap("decode_tau=" + key, t)
            rec["shots_decoded"][key] = rec["shots_decoded"].get(key, 0) + B
        for tau in taus:
            wrong["tau=" + tau_key(tau)] = ans[tau_key(tau)] ^ obs
        c = rec["controls"]
        if "2.0000" in ans:
            c["tau2_compared"] += B
            c["tau2_differs_from_released"] += int((ans["2.0000"] != hard).sum())
        if "0.0000" in ans:
            clean = (n_other == 0) & ~differs_view
            c["tau0_compared"] += int(clean.sum())
            c["tau0_differs_from_plain"] += int(((ans["0.0000"] != plain) & clean).sum())
            c["tau0_differs_from_plain_on_all_shots"] += int((ans["0.0000"] != plain).sum())
        if blk == 0 and n_slow:                                     # the slow implementation, first shots of the case
            for r in range(min(n_slow, B)):
                odd, fl, fg, _n = adv.split(flat[r])
                for tau in use:
                    a_slow = adv.decode(m_slow, base[r], odd, fl, fg, tau)
                    c["slow_compared"] += 1
                    c["slow_differs"] += int(int(a_slow) != int(ans[tau_key(tau)][r]))
            t = lap("slow_check", t)
        mask = np.zeros(B, dtype=np.int64)
        for i, name_ in enumerate(names):
            mask |= wrong[name_].astype(np.int64) << i
            rec["failures"][name_] += int(wrong[name_].sum())
        bad = np.flatnonzero(mask)
        if len(bad):
            ref = exact(x[bad])
            differ = sum(int((ref[a] != decs[a][bad]).sum()) for a in range(len(thr)))
            finfo["wrong_shots_decided_again"] += int(len(bad))
            finfo["wrong_shots_decisions_that_differ"] += differ
            if differ:
                raise SystemExit("a decision of a stored shot changes in double precision: stop")
            rec["rows"] += [[int(blk), int(i), int(mask[i])] for i in bad]
        lap("recheck_of_wrong_shots", t)
        rec["shots"] += B
        rec["blocks"] += 1

    for ci, case in enumerate(task["cases"]):
        p = float(case["p"])
        cap = int(case["shots_per_basis"])
        budget = float(case.get("seconds", 1e12))
        t_case = time.time()
        if time.time() - _t0() > limit:
            log("%s: time limit reached before the case p = %g" % (tag, p))
            break
        setup = {}
        for bi, basis in enumerate(bases):
            w = K.World(d, basis, p, T)
            fx = PC.Fixed(w, taus + ctl, log=log)
            seed = seed0 + 1000 * ci + bi
            sampler = w.circuit.compile_detector_sampler(seed=seed)
            rec = {"p": p, "basis": basis, "d": d, "T": T, "seed": seed, "block": B, "shots_asked": cap, "shots": 0, "blocks": 0,
                   "failures": {n_: 0 for n_ in names}, "rows": [], "shots_decoded": {},
                   "controls": {"tau2_compared": 0, "tau2_differs_from_released": 0, "tau0_compared": 0,
                                "tau0_differs_from_plain": 0, "tau0_differs_from_plain_on_all_shots": 0,
                                "slow_compared": 0, "slow_differs": 0},
                   "event_sums": {"events": 0, "residual_released": 0, "proposed_edges": 0, "other_decisions": 0,
                                  "fixed_graph_events": 0},
                   "shots_with_other_decisions": 0, "shots_where_the_runner_view_differs": 0,
                   "seconds": {}, "fixed": {k: v for k, v in fx.info.items() if k != "advice_map"}, "cut_by_the_clock": False}
            setup[basis] = (w, fx, sampler, rec, fx.adv.fresh() if n_slow else None)
            results.append(rec)
        n_blocks = -(-cap // B)
        for blk in range(n_blocks):
            if time.time() - t_case > budget or time.time() - _t0() > limit:
                for basis in bases:
                    setup[basis][3]["cut_by_the_clock"] = True
                log("%s: p = %g cut by the clock after %d blocks of %d" % (tag, p, blk, n_blocks))
                break
            for basis in bases:
                w, fx, sampler, rec, m_slow = setup[basis]
                do_block(w, fx, sampler, rec, m_slow, blk, basis)
            if blk % 10 == 0:
                tot = {n_: sum(setup[b][3]["failures"][n_] for b in bases) for n_ in names}
                shots = sum(setup[b][3]["shots"] for b in bases)
                log("%s: p = %g, %d shots (two bases), %.0f s, %.0f shots/s; failures %r; trust 2 against released: %d differ; "
                    "decided in double %d of %d"
                    % (tag, p, shots, time.time() - t_case, shots / max(time.time() - t_case, 1e-9), tot,
                       sum(setup[b][3]["controls"]["tau2_differs_from_released"] for b in bases),
                       finfo["decided_in_double"], finfo["shots"]))
            if blk % 20 == 19:
                dump(False)
        dump(False)
    dump(True)
    return {"tag": tag, "header": dict(head, forward=finfo),
            "cases": [{k: v for k, v in r.items() if k != "rows"} for r in results]}
