#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ensemble.py -- what is one pass of a network worth in matchings?  An ensemble of matchings of our own, whose confidence is known: every
member sees the same shots with the probabilities of the error model multiplied by random factors exp(sigma x normal), one draw per member
and mechanism (the way of harmonized ensembles, arXiv:2401.12434), and decodes as our matching does: the other kind of checks first, then
the weights of the shot (conditional.py), then the least weight of an explanation with each answer (fastgap.py, exact).

Stored per shot and member: the signed difference w(answer 1) - w(answer 0), as float16.  Everything else (majority, mean, size of the
ensemble, the network where the ensemble is in doubt) is done afterwards from these numbers.

  part "tune": shots SAMPLED from the authors' own error model, several sigmas; no shot of the device is looked at to choose sigma
  part "real": the published shots, with the sigma that made the fewest errors on the sampled shots (rule "choose" below, no hand in it)

Job task, kind "ensemble": tag, part, sources (as in device_proof.py), sigmas or sigma_from (tag of the "tune" part), members, shots, seed,
workers, limit_s.
"""
from __future__ import annotations

import json
import math
import os
import re
import time

import numpy as np

import conditional as CD
import device_proof as DP
import fastgap as FG

LINE = re.compile(r"^(\s*)error\(([^)]*)\)(.*)$")


def perturbed(text, sigma, seed):
    """the error model with every probability multiplied by its own random factor"""
    rng, out = np.random.default_rng(seed), []
    for line in text.splitlines():
        m = LINE.match(line)
        if m:
            p = min(0.49, float(m.group(2)) * math.exp(sigma * rng.standard_normal()))
            line = "%serror(%.12g)%s" % (m.group(1), p, m.group(3))
        out.append(line)
    return "\n".join(out)


class Member(object):
    def __init__(self, g, text):
        self.C = CD.Conditional(g, text)
        self.F = FG.Fast(self.C)

    def signed(self, dets, batch=2000):
        """w(answer 1) - w(answer 0) for every shot: positive = this member answers 0"""
        out = np.empty(len(dets))
        for s in range(0, len(dets), batch):
            x = dets[s:s + batch]
            c, _D, _k = self.F.costs(x[:, self.C.g.dets], self.C.other_kind(x))
            out[s:s + batch] = c[1] - c[0]
        return out


def one(spec, task, out_dir, limit, log=print):
    import certified as CT
    if time.time() - CT._t0() > limit:
        return None
    t0, part, shots = time.time(), task["part"], int(task["shots"])
    if part == "tune":
        ex = DP.Experiment(spec, log, source=task.get("model", "rl"), shots=shots, seed=int(task["seed"]))
    else:
        ex = DP.Experiment(spec, log)
    n = min(shots, len(ex.obs))
    dets, text = ex.dets[:n], ex.priors["rl"]
    a, times = {"obs": ex.obs[:n].astype(np.uint8), "base": Member(ex.g, text).signed(dets).astype(np.float16)}, []
    for sigma in task["sigmas"]:
        M = []
        for i in range(int(task["members"])):
            if time.time() - CT._t0() > limit:
                log("%s, sigma %g: cut by the clock after %d members" % (spec, sigma, i))
                break
            t = time.time()
            M.append(Member(ex.g, perturbed(text, sigma, [int(task["seed"]), int(round(1000 * sigma)), i])).signed(dets).astype(np.float16))
            times.append(time.time() - t)
        a["m%g" % sigma] = np.array(M, dtype=np.float16)
    np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (task["tag"], spec.replace(":", "_"))), **a)
    e = lambda s: int(((s < 0) != a["obs"]).sum())                                                                                         # noqa: E731
    rec = {"source": spec, "part": part, "shots": n, "sigmas": task["sigmas"], "members": [len(a["m%g" % s]) for s in task["sigmas"]], "errors_matching": e(a["base"].astype(float)), "seconds": time.time() - t0,
           "seconds_per_member": float(np.mean(times)) if times else None, "errors": {}}
    for s in task["sigmas"]:
        m = a["m%g" % s].astype(np.float64)
        q = rec["errors"]["%g" % s] = {}
        for k in (1, 3, 5, 9, 17, 33, 65):
            if k <= len(m):
                q[str(k)] = {"majority": e(np.sign(m[:k]).sum(axis=0) + 1e-9 * m[:k].mean(axis=0)), "mean": e(m[:k].mean(axis=0))}
    if part != "tune":                                                      # nothing about the real shots in the log of the run but the count of matching
        rec.pop("errors")
    log("%s (%s): %d shots, matching %d errors, %.2f s per member; %s" % (spec, part, n, rec["errors_matching"], rec["seconds_per_member"] or 0, json.dumps(rec.get("errors", {}))))
    return rec


def choose(path):
    """(sigma, combination) with the fewest errors of nine members on all sampled shots together; ties: the smaller sigma, the majority"""
    j, tot = json.load(open(path, encoding="utf-8")), {}
    if j["not_done"]:
        raise SystemExit("the choice of sigma needs all its experiments: stop")
    for e in j["experiments"]:
        for s, q in e["errors"].items():
            for how, x in q["9"].items():
                tot[(float(s), how)] = tot.get((float(s), how), 0) + x
    k = min(tot, key=lambda z: (tot[z], z[0], z[1] != "majority"))
    return k[0], k[1], {"%g %s" % z: x for z, x in tot.items()}


def _child(a):
    spec, task, out_dir, limit = a
    lines = []
    try:
        return spec, one(spec, task, out_dir, limit, log=lambda x: lines.append(str(x))), lines, None
    except BaseException as exc:                                            # told to the parent, which stops the job
        return spec, None, lines, repr(exc)


def run(job, task, out_dir, log=print):
    import certified as CT
    import multiprocessing as mp
    tag, limit = task["tag"], min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    out = {"tag": tag, "part": task["part"], "experiments": [], "not_done": []}
    CT._t0()
    if task.get("sigma_from"):
        s, how, tot = choose(os.path.join(out_dir, "%s_ensemble.json" % task["sigma_from"]))
        task, out["sigma"], out["combination"], out["choice"] = dict(task, sigmas=[s]), s, how, tot
        log("sigma %g and %s, from sampled shots only: %s" % (s, how, json.dumps(tot)))
    with mp.get_context(task.get("start", "fork")).Pool(int(task.get("workers", 4)), maxtasksperchild=1) as pool:
        for spec, rec, lines, bad in pool.imap_unordered(_child, [(x, task, out_dir, limit) for x in task["sources"]], chunksize=1):
            for x in lines:
                log(x)
            if bad:
                raise SystemExit("%s: %s" % (spec, bad))
            (out["experiments"] if rec is not None else out["not_done"]).append(rec if rec is not None else spec)
            with open(os.path.join(out_dir, "%s_ensemble.json" % tag), "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)
    return out
