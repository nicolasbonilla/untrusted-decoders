#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
colour_run.py -- the check and the margin on every published shot of a colour code on hardware (public record 10.5281/zenodo.14238944,
CC BY 4.0): d = 3 (three patches) and d = 5, both bases, 3 to 29 cycles, four data sets, 50,000 shots each, with the answers of the decoders
that were published with the data (two of them by a neural network).  No decoding graph exists here; frontier.py does the exact work.

Data only: detection events, true flips, published answers, error models as text.  Plan and guesses: log, 2026-12-24.
Error model of the check: the one of the published decoder that also looks for the lightest explanation (calibrated by them with the detection
events); as a second model, for the cycles in "models2", the uncalibrated one.

Job task, kind "colour":  datasets, patches, bases, cycles, shots, workers, full (shots with all proofs, by patch), models2, limit_s, tag.
Output: one npz per data set and patch (bits packed, gaps as 16 bit numbers), <tag>.json with times and counts.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import zipfile

import numpy as np

RECORD, NAME, MD5, SIZE = "14238944", "google_superdense_color_code_d3_d5.zip", "a17f410331ddddcf8b786cd9da2e456d", 738541607
ROOT = "google_superdense_color_code_d3_d5/"
MODEL = {"cal": "decoding_results/simplex_decoder_with_frequency_calibrated_prior/error_model.dem", "si": "decoding_results/simplex_decoder_with_si1000_prior/error_model.dem"}
SHORT = {"chromobius_decoder_with_si1000_prior": "chromobius_si", "chromobius_decoder_with_rl_optimized_prior": "chromobius_rl", "simplex_decoder_with_si1000_prior": "integer_si",
         "simplex_decoder_with_frequency_calibrated_prior": "integer_cal", "neural_network_decoder_even_odd": "network", "neural_network_decoder": "network_012"}


def local_zip(log=print):
    import device_pack as DV
    folder = os.environ.get("LAW_ZIPS") or "/tmp/records"
    path = os.path.join(folder, NAME)
    if os.path.exists(path + ".ok"):
        return path
    os.makedirs(folder, exist_ok=True)
    t0, r, step, h = time.time(), DV.Remote("https://zenodo.org/api/records/%s/files/%s/content" % (RECORD, NAME)), 64 << 20, hashlib.md5()
    if r.size != SIZE:
        raise SystemExit("the archive has another size than the record says: stop")
    with open(path, "wb") as fh:
        for a in range(0, SIZE, step):
            x = r._range(a, min(SIZE, a + step))
            h.update(x)
            fh.write(x)
    if h.hexdigest() != MD5:
        raise SystemExit("the archive does not have the md5 of the record: stop")
    open(path + ".ok", "w").write(MD5)
    log("%s: %.0f MB fetched and checked in %.0f s" % (NAME, SIZE / 1e6, time.time() - t0))
    return path


def opened(path):
    """the archive; path None (LAW_REMOTE=1, small trials): its members one by one through range requests"""
    if path is None:
        import device_pack as DV
        return zipfile.ZipFile(DV.Remote("https://zenodo.org/api/records/%s/files/%s/content" % (RECORD, NAME), block=1 << 19))
    return zipfile.ZipFile(path)


def bits(raw, n):
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8).reshape(-1, (n + 7) // 8), axis=1, bitorder="little")[:, :n]


def experiment(z, spec, shots=None):
    """(detection events, true flips, {name: answers}, {model: text}, sha-256 of all that was read)"""
    ds, patch, basis, cyc = spec
    folder, h = ROOT + "dataset_%d/%s/%s/r%02d/" % (ds, patch, basis, cyc), hashlib.sha256()

    def member(n):
        x = z.read(folder + n)
        h.update(x)
        return x
    meta = json.loads(member("metadata.json"))
    if meta["rounds"] != cyc or meta["basis"] != basis:
        raise SystemExit("%s: the metadata say something else: stop" % folder)
    text = {k: member(v).decode() for k, v in MODEL.items()}
    import stim
    n = stim.DetectorErrorModel(text["cal"]).num_detectors
    dets, obs = bits(member("detection_events.b8"), n), bits(member("obs_flips_actual.b8"), 1)[:, 0]
    if len(dets) != meta["shots"] or len(obs) != meta["shots"]:
        raise SystemExit("%s: number of shots: stop" % folder)
    ans = {}
    for i in z.namelist():
        if i.startswith(folder + "decoding_results/") and i.endswith("obs_flips_predicted.b8"):
            k = i[len(folder + "decoding_results/"):].split("/")[0]
            ans[SHORT[k]] = bits(member(i[len(folder):]), 1)[:, 0]
            if len(ans[SHORT[k]]) != len(obs):
                raise SystemExit("%s: number of answers: stop" % i)
    k = slice(0, shots)
    return dets[k], obs[k], {a: v[k] for a, v in ans.items()}, text, h.hexdigest()


_Z = {}


def _child(a):
    spec, task, path, stop = a
    import frontier as FR
    if time.time() > stop:
        return spec, None, "no time"
    if path not in _Z:
        _Z[path] = opened(path)
    t0 = time.time()
    dets, obs, ans, text, sha = experiment(_Z[path], spec, task.get("shots"))
    ds, patch, basis, cyc = spec
    off = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "colour_offsets.json"))).get("%s_%s" % (patch, basis))
    out, info = {"obs": np.packbits(obs)}, {"sha256": sha, "shots": int(len(obs)), "answers": sorted(ans)}
    for k, v in ans.items():
        out["ans_" + k] = np.packbits(v)
    for model in ["cal"] + (["si"] if cyc in task.get("models2", []) else []):
        C = FR.Colour(text[model], off, int(task.get("lanes", 32)))
        t1 = time.time()
        o = C.shots(dets, full=int(task["full"][patch[:2]]), reach=float(task.get("reach", 3.0)))
        info[model] = {"model": C.count, "ms_per_shot": round(1e3 * (time.time() - t1) / len(dets), 3), "kind": C.kind}
        out[model + "_a0"], out[model + "_gap"] = np.packbits(o["a0"]), o["gap"].astype(np.float32)
        i = np.flatnonzero(o["both"] != 255)
        out[model + "_idx"], out[model + "_both"] = i.astype(np.int32), np.packbits(o["both"][i])
        out[model + "_D"], out[model + "_out"] = o["D"][i].astype(np.float16), o["out_other"][i].astype(np.float16)
    info["seconds"] = round(time.time() - t0, 1)
    return spec, info, out


def control(path, log=print):
    """the published answers of the open-source decoder of the record come out again (its own program, only in a private run)"""
    try:
        import chromobius
    except ImportError:
        log("left out: the published answers of the open-source decoder are not computed again (pip install chromobius)")
        return {"chromobius": "not installed"}
    import stim
    z, out = opened(path), {}
    for spec in ((3, "d5", "X", 9), (3, "d3_east", "Z", 9)):
        dets, _obs, ans, _t, _s = experiment(z, spec)
        folder = ROOT + "dataset_%d/%s/%s/r%02d/decoding_results/chromobius_decoder_with_si1000_prior/error_model.dem" % spec
        dec = chromobius.compile_decoder_for_dem(stim.DetectorErrorModel(z.read(folder).decode()))
        p = dec.predict_obs_flips_from_dets_bit_packed(np.packbits(dets, axis=1, bitorder="little"))
        same = int((np.asarray(p)[:, 0] == ans["chromobius_si"]).sum())
        out["%d_%s_%s_%d" % spec] = {"shots": int(len(dets)), "same_answer": same}
    log("the published answers of the open-source decoder: %s" % out)
    return out


def run(job, task, out_dir, log=print):
    import multiprocessing as mp
    import frontier as FR
    tag, t0 = task["tag"], time.time()
    stop, path = t0 + min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4))), None if os.environ.get("LAW_REMOTE") == "1" else local_zip(log)
    rec = {"tag": tag, "experiments": {}, "not_done": []}
    if task.get("control"):
        rec["control"] = control(path, log)
        with opened(path) as z:
            t = experiment(z, (3, "d5", "X", 3), 1)[3]["cal"]
        off = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "colour_offsets.json")))["d5_X"]
        rec["integer_programme_largest_difference"] = FR.selftest(t, 8, offsets=off, log=log)
    specs = [(ds, patch, b, c) for ds in task["datasets"] for c in task["cycles"] for patch in task["patches"] for b in task["bases"]]
    left, held = {}, {}
    for s in specs:
        left[s[:2]] = left.get(s[:2], 0) + 1

    def save(g):
        np.savez_compressed(os.path.join(out_dir, "%s_%d_%s.npz" % (tag, g[0], g[1])), **held.pop(g, {}))
    n = 0
    with mp.get_context(task.get("start", "fork")).Pool(int(task.get("workers", 4))) as pool:
        for spec, info, out in pool.imap_unordered(_child, [(s, task, path, stop) for s in specs], chunksize=1):
            g, name = spec[:2], "%s_r%02d" % spec[2:]
            left[g] -= 1
            if info is None:
                rec["not_done"].append(list(spec))
            else:
                rec["experiments"]["%d_%s_%s" % (g[0], g[1], name)] = info
                held.setdefault(g, {}).update({"%s_%s" % (name, k): v for k, v in out.items()})
                n += info["shots"]
            if left[g] == 0:
                save(g)
            if info is None or len(rec["experiments"]) % 8 == 0 or spec[1] == "d5":
                log("%s %s: %s; %d shots in all" % (g, name, "no time left" if info is None else "%.0f s, %.2f ms per shot" % (info["seconds"], info["cal"]["ms_per_shot"]), n))
            with open(os.path.join(out_dir, tag + ".json"), "w", encoding="utf-8") as fh:
                json.dump(rec, fh)
    for g in list(held):
        save(g)
    rec["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, tag + ".json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    return {"tag": tag, "shots": n, "not_done": len(rec["not_done"]), "seconds": rec["seconds"]}
