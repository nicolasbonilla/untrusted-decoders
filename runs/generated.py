#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generated.py -- memory experiments on the circuits that stim generates (rotated surface code, basis Z, one strength p for every kind of
noise): the setting in which the networks memory_d5, _d7 and _d9 of arXiv:2610.03869 were trained (50 rounds; d = 9 also 100 and 200) and
for which that paper gives its error rates with 5 to 1,000 rounds.  The shots come from the detector error model, as in their program.

Source name:  gen:<d>:<rounds>:<p>[#part]      each part has its own seed (task seed + part)

run (kind "trained_sim"): the answers of their network, with THEIR program, on those shots; only inside a private run.
    task: {"kind": "trained_sim", "tag": ..., "seed": ..., "runs": [[model, source without part, shots per part, number of parts], ...]}
The guard is put on afterwards by conditional.py with "network_tag" = the tag of this task; it makes the same shots again and compares
their SHA-256 with the one stored here.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import stim

import proofgraph as PG

MD5_D9 = "6981b03466457fd837b128ed973b6db2"                                # memory_d9.pt in the record 23335425


def clean(spec):
    return spec.replace(":", "_").replace(".", "").replace("#", "_part")


class Generated(object):
    def __init__(self, spec, shots, seed, log=print, graph=True):
        _g, d, T, p = spec.split("#")[0].split(":")
        self.name, self.d, self.T, self.basis, p = spec, int(d), int(T), "Z", float(p)
        circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=self.d, rounds=self.T, after_clifford_depolarization=p, after_reset_flip_probability=p,
                                         before_measure_flip_probability=p, before_round_data_depolarization=p)
        self.dem = circuit.detector_error_model(decompose_errors=True)
        x, o, _e = self.dem.compile_sampler(seed=seed).sample(shots)
        self.dets, self.obs, self.theirs = np.asarray(x, dtype=np.uint8), np.asarray(o, dtype=np.uint8).reshape(shots, -1)[:, 0], {}
        self.sha = hashlib.sha256(np.packbits(self.dets, axis=1).tobytes() + self.obs.tobytes()).hexdigest()
        if graph:
            self.priors = {"rl": str(self.dem.flattened())}
            self.g = PG.Graph.from_dem(self.priors["rl"])
            log("%s: %d shots, %.2f events per shot; graph of the observable: %d checks, %d edges, distance %d; mechanisms %r"
                % (spec, shots, float(self.dets.sum(axis=1).mean()), self.g.n, self.g.m, self.g.d, self.g.faults))
            if self.g.d != self.d or self.g.faults["not_one_edge_with_its_observable"] or self.g.faults["two_edges_or_more"]:
                raise SystemExit("the graph does not have the promised distance, or a mechanism is not one edge: stop")


def answers(out_dir, tag, spec, sha):
    f = os.path.join(out_dir, "%s_%s.npz" % (tag, clean(spec)))
    if not os.path.exists(f):
        return {}
    a = np.load(f)
    if str(a["sha"]) != sha:
        raise SystemExit("%s: the network saw other shots: stop" % spec)
    return {"network": a["pred"]}


def run(job, task, out_dir, log=print):
    import certified as CT
    import gnnrnn_run as GR
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    lib, versions = GR.theirs(log)
    D, tiling = lib["data"], lib["experiments"].TILING
    md5 = dict(GR.MODELS, memory_d9=MD5_D9)
    out, nets = {"tag": task["tag"], "commit": GR.COMMIT, "versions": versions, "runs": [], "not_done": []}, {}
    for name, base, shots, parts in task["runs"]:
        for k in range(int(parts)):
            spec = "%s#%d" % (base, k)
            if time.time() - CT._t0() > limit:
                out["not_done"].append([name, spec])
                continue
            t0 = time.time()
            if name not in nets:
                path = os.path.join(GR.WORK, name + ".pt")
                open(path, "wb").write(GR.get("https://zenodo.org/api/records/23335425/files/%s.pt/content" % name, md5[name], "md5"))
                nets = {name: lib["model"].load(path)}                      # one at a time; loaded with weights_only=True by their loader
            ex = Generated(spec, int(shots), int(task["seed"]) + k, log, graph=False)
            layout = D.Layout(D._stim_coords(ex.dem), tiling[ex.d], ex.d)
            decode, batch = lib["train"].nn_decoder(nets[name], layout), min(1024, max(64, 50000 // (ex.T * (ex.d // 3) ** 2)))
            ev = ex.dets.astype(bool)
            pred = np.concatenate([decode(ev[a:a + batch])[:, 0] for a in range(0, len(ev), batch)]).astype(np.uint8)
            np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (task["tag"], clean(spec))), pred=pred, obs=ex.obs, sha=ex.sha)
            rec = {"model": name, "source": spec, "shots": int(shots), "errors": int((pred != ex.obs).sum()), "sha256_of_the_shots": ex.sha, "seconds": time.time() - t0}
            out["runs"].append(rec)
            log("%s on %s: %d errors of %d shots (%.5f), %.0f s" % (name, spec, rec["errors"], rec["shots"], rec["errors"] / rec["shots"], rec["seconds"]))
            json.dump(out, open(os.path.join(out_dir, "%s_trained_sim.json" % task["tag"]), "w", encoding="utf-8"), indent=1)
    json.dump(out, open(os.path.join(out_dir, "%s_trained_sim.json" % task["tag"]), "w", encoding="utf-8"), indent=1)
    return out
