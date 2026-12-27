#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gnnrnn_run.py -- networks that another group trained on the data of real processors (arXiv:2610.03869, program under the MIT licence,
weights and ibm_berlin data in 10.5281/zenodo.23335425, CC BY 4.0), run with THEIR program, only inside a private run.

Every file is taken at a fixed commit or from the record and checked (SHA-256 of the program as it was read by us, md5 of the record).
Written: their answer for each shot, with the number of the shot in the public file, so that the guard can be put on it afterwards.
Their split (80 / 10 / 10, seed 42, separately for shots with and without events) is repeated here: 'test' = shots never used in training.

runs: list of [model, place, [rounds], which, shots]
  model  name of a file of the record without .pt         place  d7_at_q6_7 ... (Willow, basis Z)  or  memory_d3_q36 ... (ibm_berlin)
  which  'test' (their held-out shots of that experiment) or 'first' (the first SHOTS shots of the file: for networks that never saw it)
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile

import numpy as np

COMMIT = "458210ac74ed0047760b8789c169e6b9eff732b8"
RAW = "https://raw.githubusercontent.com/LangeMoritz/modular-gnn-rnn-decoder/%s/gnnrnn/%s.py"
CODE = {"circuits": "4f632d1624c1579d53a74bea30db304993ef3c89b14cd7cb7f68a95b4cea6f5d", "data": "f66462bc13b8b0374e913420349cfc260a577b6db73f578ee40f2f0087fe69b2",
        "experiments": "ee3acdd5d872a740acb1e68dba5c5e6dc02318410e755a369e2bf30a036ddad6", "graphs": "53267914dd90825b816216cf0ea2c493a015299e928d7182cbf3f94f28f8a3fe",
        "model": "b370c0e399d7f7a652af73c8b966b0a36fdf7cabd03bccf89a20d8fae201c403", "train": "6030be1da3ff780583dad4e8a08c45fc56c265ce169a51b1d3949850f2bfba41"}
MODELS = {"google_d3_q10_7": "497f0b4859eabd5b3dc7ddba840c8412", "google_d3_q2_7": "394da72b823f058ab36de981d20e74f4", "google_d3_q4_5": "20157982896be7bcc14a555bdc1d393f",
          "google_d3_q4_9": "ecb00458470c350b85c135ec9c728e1e", "google_d3_q6_11": "551d805a425ed64b1578bb493d643818", "google_d3_q6_3": "2b0d534e743e79e9db7e0886e05482f3",
          "google_d3_q6_7": "4056e3000e9ccaf9fee994bd534795e1", "google_d3_q8_5": "70bb97ef8ffecda4d69f4672ded6501d", "google_d3_q8_9": "9ba8e1df16236371a82869dc09d92873",
          "google_d5_q4_7": "bbf08f58aa6d1f3e897c3ea18e828f5c", "google_d5_q6_5": "9f38bd5b5be4a19915ac9ab3416cd946", "google_d5_q6_9": "499ae7b3f7cd3c1d5e37aa342c51e9d4",
          "google_d5_q8_7": "97d6ed455f77700962b7317dd0a074d8", "google_d7_q6_7": "d1391b078f3aab084cc33cc772170632", "google_d7_q6_7_wide": "1589104a72bddf6f7661e0cc446e1268",
          "google_si1000_d3": "9ca6226d672ba26169f6b79f0e19b083", "ibm_memory_d3_q36": "f88d201ed022782bf81f74dc12b51abb", "ibm_memory_d3_q85": "2693d739394486118de3e5264e4c6b08",
          "ibm_memory_d5_q85": "7da6b22e8897287a69ea8e69931b34e7", "memory_d3": "341edb4be8ba2d4303ab83e096b4f986", "memory_d5": "db8ae6ce47fa931ccf60e6f8a4f79977",
          "memory_d7": "8d08069bc75b4af127bd81516b164376"}
WORK = "/tmp/gnnrnn"


def get(url, check, algo):
    err = None
    for k in range(6):
        try:
            x = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=600).read()
            if hashlib.new(algo, x).hexdigest() == check:
                return x
            err = "another content"
        except Exception as exc:                                            # tried again, then stopped
            err = repr(exc)
        time.sleep(6 * (k + 1))
    raise SystemExit("%s: %s: stop" % (url.split("/")[-1], err))


def theirs(log):
    """their package, taken at the fixed commit, and torch-geometric as they ask for it"""
    if os.environ.get("LAW_RUN_THEIR_PROGRAM") != "1":
        raise SystemExit("this run fetches the program of arXiv:2610.03869 (MIT licence, fixed commit, contents checked) and its networks, and executes them; "
                         "set LAW_RUN_THEIR_PROGRAM=1 to allow it")
    try:
        importlib.import_module("torch_geometric")
    except ImportError:
        raise SystemExit("this run needs torch-geometric 2.6.1: pip install torch-geometric==2.6.1")
    folder = os.path.join(WORK, "gnnrnn")
    os.makedirs(folder, exist_ok=True)
    for name, sha in CODE.items():
        open(os.path.join(folder, name + ".py"), "wb").write(get(RAW % (COMMIT, name), sha, "sha256"))
    sys.path.insert(0, WORK)
    import torch
    import torch_geometric
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    log("torch %s, torch-geometric %s, their program at commit %s" % (torch.__version__, torch_geometric.__version__, COMMIT[:12]))
    return {k: importlib.import_module("gnnrnn." + k) for k in ("data", "model", "train", "experiments")}, {"torch": torch.__version__, "torch_geometric": torch_geometric.__version__}


class Places(object):
    """detection events, flips and their layout of one experiment, in the order of the public file"""

    def __init__(self, lib):
        self.lib, self.willow, self.ibm = lib, None, None

    def load(self, place, T, shots):
        import stim
        D, tiling = self.lib["data"], self.lib["experiments"].TILING
        if place.startswith(("memory_", "stability_")):
            import records as RC
            if self.ibm is None:
                self.ibm = zipfile.ZipFile(RC.local_zip("ibm"))
            an, xs = D.IBM_PATCHES[place]
            d = int(place.split("_d")[1][0])
            nd = 2 * (len(an) - len(xs)) + (T - 1) * len(an)
            base = "ibm_berlin/%s/T%d/" % (place, T)
            ev, ob = self.ibm.read(base + "detection_events.b8"), self.ibm.read(base + "logical_flips.b8")
            layout = D.Layout(D._ibm_coords(an, xs, T, rotate=bool(tiling[d])), tiling[d], d)
        else:
            import device_pack as DV
            if self.willow is None:
                self.willow = zipfile.ZipFile(DV.Remote(DV.URL))
            d = int(place[1])
            base = "%s/%s/Z/r%02d/" % (DV.ROOT, place, T)
            ideal = stim.Circuit(self.willow.read(base + "circuit_ideal.stim").decode())
            nd = ideal.num_detectors
            ev, ob = self.willow.read(base + "detection_events.b8"), self.willow.read(base + "obs_flips_actual.b8")
            layout = D.Layout(D._google_coords(ideal.detector_error_model()), tiling[d], d)
        w = (nd + 7) // 8
        n = len(ev) // w
        if n * w != len(ev) or n != len(ob):
            raise SystemExit("%s, %d rounds: the files do not have the expected size: stop" % (place, T))
        ev = np.unpackbits(np.frombuffer(ev, dtype=np.uint8).reshape(n, w), axis=1, bitorder="little")[:, :nd].astype(bool)
        return ev, np.frombuffer(ob, dtype=np.uint8) & 1, layout


def split(D, ev):
    """0 train, 1 validation, 2 test: their split, in the order of the file"""
    out = np.zeros(len(ev), dtype=np.uint8)
    some = ev.any(axis=1)
    for idx in (np.flatnonzero(some), np.flatnonzero(~some)):
        for k, part in ((1, "val"), (2, "test")):
            out[idx[D.split_indices(len(idx), part, 42)]] = k
    return out


def run(job, task, out_dir, log=print):
    import certified as CT
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    lib, versions = theirs(log)
    out = {"tag": task["tag"], "commit": COMMIT, "versions": versions, "runs": [], "not_done": []}
    P, nets, last = Places(lib), {}, None
    for name, place, rounds, which, shots in task["runs"]:
        for T in rounds:
            if time.time() - CT._t0() > limit:
                out["not_done"].append([name, place, T, which])
                continue
            t0 = time.time()
            if name not in nets:
                path = os.path.join(WORK, name + ".pt")
                open(path, "wb").write(get("https://zenodo.org/api/records/23335425/files/%s.pt/content" % name, MODELS[name], "md5"))
                nets = {name: lib["model"].load(path)}                      # one at a time; loaded with weights_only=True by their loader
            if last is None or last[0] != (place, T):
                last = ((place, T), P.load(place, T, shots))
            ev, ob, layout = last[1]
            part = split(lib["data"], ev)
            idx = np.flatnonzero(part == 2) if which == "test" else np.arange(min(int(shots), len(ev)))
            decode, batch, pred = lib["train"].nn_decoder(nets[name], layout), min(2048, max(128, 100000 // T)), []
            for a in range(0, len(idx), batch):
                if time.time() - CT._t0() > limit:
                    break
                pred.append(decode(ev[idx[a:a + batch]])[:, 0])
            pred = np.concatenate(pred).astype(np.uint8) if pred else np.zeros(0, np.uint8)
            idx = idx[:len(pred)]
            rec = {"model": name, "place": place, "T": T, "which": which, "shots": int(len(idx)), "errors": int((pred != ob[idx]).sum()), "wanted": int(shots) if which != "test" else int((part == 2).sum()), "seconds": time.time() - t0}
            np.savez_compressed(os.path.join(out_dir, "%s_%s__%s__%d__%s.npz" % (task["tag"], name, place, T, which)), pred=pred, index=idx.astype(np.int32), obs=ob[idx], part=part[idx])
            out["runs"].append(rec)
            log("%s on %s, %d rounds, %s: %d errors of %d shots (%.4f), %.0f s" % (name, place, T, which, rec["errors"], rec["shots"], rec["errors"] / max(1, rec["shots"]), rec["seconds"]))
            json.dump(out, open(os.path.join(out_dir, "%s_trained.json" % task["tag"]), "w", encoding="utf-8"), indent=1)
    json.dump(out, open(os.path.join(out_dir, "%s_trained.json" % task["tag"]), "w", encoding="utf-8"), indent=1)
    return out
