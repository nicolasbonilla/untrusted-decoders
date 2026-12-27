#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
search_answers.py -- a decoder that searches for the most likely faults (Tesseract, arXiv:2503.10988, the program of its authors with their two settings) on critical runs: how far its answers are from
the best possible ones, at rates that nobody can count.

near:  the stored runs of other runs with all their events and their exact odds L (<tag>_open_<k>.npz of drawn_decoders.py: |J| <= 4, where the best possible decoder makes four fifths of its errors).
       A run in which the decoder does not take the likelier answer costs tanh(|L| / 2) of its weight; nobody has to wait for an error.
far:   new critical runs with |J| > 4.  All or a share of them are decoded, and L is computed (full_odds.py) where an answer is not the sign of J.

    python search_answers.py test FILE_open_k.npz ...                    with correlated matching in the place of the search decoder (runs on a small computer)
Job task, kind "search": tag, names (settings of the program), workers, parts: a list of
    {"what": "near", "code", "basis", "p", "d", "limit_s", "most": runs of one file},
    {"what": "far", "point": a point of drawn_decoders.py, "share": [[|J| up to, share], ...], "limit_s"}
Results: <tag>_near_<i>.npz and <tag>_far_<i>.npz (one for every part) and <tag>_search.json.  Read by processors/search_read.py.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

PROGRAM = "tesseract-decoder==0.1.1.dev20261214041958"
SETTINGS = ("tesseract-long-beam", "tesseract-short-beam")
_C = {}


def install(log=print):
    """the published program and the interface it is written for; nothing else is replaced"""
    try:
        from tesseract_decoder import make_tesseract_sinter_decoders_dict
    except ImportError:
        raise SystemExit("this run needs the published decoder: pip install sinter==1.16.0 %s" % PROGRAM)
    D = make_tesseract_sinter_decoders_dict()
    out = {n: {k: str(getattr(D[n], k)) for k in ("det_beam", "beam_climbing", "no_revisit_dets", "merge_errors", "pqlimit", "det_penalty", "num_det_orders", "det_order_method", "seed", "sparsify_errors")
               if hasattr(D[n], k)} for n in SETTINGS}
    log("settings %r" % (out,))
    return out


def decoders(circuit, names):
    """{name: function of the events (runs, detectors) that gives the bit}; "correlated": matching with correlations, for control"""
    import pymatching
    out = {}
    for n in ("correlated",) + tuple(x for x in names if x != "correlated"):
        if n == "correlated":
            m = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True), enable_correlations=True)
            out[n] = lambda x, m=m: np.asarray(m.decode_batch(x, enable_correlations=True), dtype=np.uint8)[:, 0]
        else:
            from tesseract_decoder import make_tesseract_sinter_decoders_dict
            c = make_tesseract_sinter_decoders_dict()[n].compile_decoder_for_dem(dem=circuit.detector_error_model())
            out[n] = lambda x, c=c: (np.asarray(c.decode_shots_bit_packed(bit_packed_detection_event_data=np.packbits(x, axis=1, bitorder="little")), dtype=np.uint8)[:, 0] & 1)
    return out


def answers(F, dets):
    """answers and seconds of every decoder"""
    a, s = {}, {}
    x = np.ascontiguousarray(dets)
    for n, f in F.items():
        t = time.perf_counter()
        a[n] = f(x).astype(np.uint8) if len(x) else np.zeros(0, dtype=np.uint8)
        s[n] = time.perf_counter() - t
    return a, s


def _near(a):
    key, pt, names, dets, nd = a
    if key not in _C:
        _C.clear()
        import exact_draw as ED
        _C[key] = decoders(ED.Exact(pt).circuit, names)
    return answers(_C[key], np.unpackbits(dets, axis=1, count=nd))


def _far(a):
    """new critical runs of a point; those with |J| > 4 that the shares choose are decoded.  The odds L are computed where an answer is not that of the sign of J, and wherever |J| <= odds: else an error that
    a decoder has in common with the sign of J is not seen"""
    key, pt, names, shares, seed, odds = a
    import drawn_decoders as DD
    q = DD._draw((key, pt, seed, pt.get("pairs", 20000), pt["G"], True, [[-1.0, 1.0]], [], "all"))      # the odds are not computed there, but the tool for them is made
    if key not in _C:
        _C.clear()
        _C[key] = decoders(DD._K[key][1].circuit, names)
    out = {"pairs": q["pairs"], "scale": q["scale"], "drawn": len(q["D"])}
    if not len(q["D"]):
        return out
    x, share = np.abs(q["J"]), np.zeros(len(q["J"]))
    for top, y in sorted(shares, reverse=True):
        share[x <= top] = y
    share[x <= 4] = 0
    out["by J"] = np.histogram(x, [0, 4, 6, 8, 10, 14, 1e9])[0]
    at = np.flatnonzero(np.random.default_rng([seed, 11]).random(len(x)) < share)
    dets, obs = np.unpackbits(q["dets"][at], axis=1, count=DD._K[key][1].nd), q["obs"][at]
    b, s = answers(_C[key], dets)
    likely = np.where(obs == 0, q["J"][at], -q["J"][at]) < 0                          # the bit that the sign of J gives (J has the sign of the truth)
    odd = x[at] <= odds
    for v in b.values():
        odd |= v != likely
    L, E, k = np.full(len(at), np.nan), np.full(len(at), np.nan), np.flatnonzero(odd)
    if len(k):
        y, e, _w = DD._K[key][4].limit(dets[k])
        L[k], E[k] = np.where(obs[k] == 0, y, -y), e
    out.update({"D": q["D"][at], "J": q["J"][at], "L": L, "E": E, "V": 1 / share[at], "obs": obs, "wrong": {n: v ^ obs for n, v in b.items()}, "seconds": s, "J wrong": likely.astype(np.uint8) ^ obs})
    return out


def _pool(fun, jobs, workers):
    """results in the order of the jobs; at most two jobs for each worker wait, so that a list may end when its time is over"""
    with mp.get_context("spawn").Pool(workers) as pool:
        todo, it = [], iter(jobs)
        while True:
            while len(todo) < 2 * workers:
                a = next(it, None)
                if a is None:
                    break
                todo.append((a[0], pool.apply_async(fun, (a[1],))))
            if not todo:
                return
            k, r = todo.pop(0)
            yield k, r.get()


def near(part, names, where, workers, out, log):
    t0, files = time.time(), []
    for top, _d, fs in os.walk(where):
        for f in sorted(fs):
            if "_open_" in f and f.endswith(".npz"):
                z = np.load(os.path.join(top, f), allow_pickle=False)
                pt = json.loads(str(z["point"]))
                if all(pt[k] == part[k] for k in ("code", "basis", "p", "d")):
                    files.append((float(pt["G"]), f[:-4], pt, {k: z[k] for k in z.files}))
    if not files:
        raise SystemExit("no stored runs for %r: stop" % (part,))
    files.sort(key=lambda x: -x[0])
    pt, size = files[0][2], {5: 400, 7: 200, 9: 100, 11: 50, 13: 25}.get(part["d"], 12)

    def jobs():
        for lo in range(0, part.get("most", 10 ** 9), size):
            for i, (_G, _n, _pt, z) in enumerate(files):
                if lo >= min(len(z["obs"]), part.get("most", 10 ** 9)):
                    continue
                if time.time() - t0 > part["limit_s"]:
                    return
                yield i, (json.dumps(pt, sort_keys=True), pt, names, z["dets"][lo:lo + size], int(z["detectors"]))
    got, sec = [[] for _ in files], {}
    for i, (a, s) in _pool(_near, jobs(), workers):
        got[i].append(a)
        for n, v in s.items():
            sec[n] = sec.get(n, 0) + v
    rec, keep = dict(part, files=[], seconds=time.time() - t0), {}
    for (G, f, _pt, z), g in zip(files, got):
        w = {n: np.concatenate([x[n] for x in g]) if g else np.zeros(0, dtype=np.uint8) for n in (g[0] if g else {})}
        m = len(next(iter(w.values()))) if w else 0
        y = {}
        for n, v in w.items():
            v = v ^ z["obs"][:m]
            keep["%s|%s" % (f, n)] = v
            L = z["L"][:m].astype(float)
            y[n] = float((z["V"][:m] * np.tanh(np.abs(L) / 2) * ((v == 1) != (L < 0))).sum())
        rec["files"].append({"file": f, "G": G, "runs": m, "of": len(z["obs"]), "loss": y})
    m = sum(x["runs"] for x in rec["files"])
    rec["one run"] = {n: v / max(m, 1) for n, v in sec.items()}
    np.savez_compressed(out, part=json.dumps(part), **keep)
    log("near %s %s d=%d p=%g: %d runs, seconds for one %s, %.0f s" % (part["code"], part["basis"], part["d"], part["p"], m, {n: round(v, 4) for n, v in rec["one run"].items()}, rec["seconds"]))
    return rec


def far(part, names, workers, seed, out, log):
    t0, pt = time.time(), part["point"]
    key = json.dumps(pt, sort_keys=True)

    def jobs():
        k = 0
        while time.time() - t0 < part["limit_s"]:
            yield k, (key, pt, names, part["share"], seed + k, part.get("odds", 0.0))
            k += 1
    T, X, sec, by = {"pairs": 0, "drawn": 0}, [], {}, 0
    for _k, q in _pool(_far, jobs(), workers):
        T["pairs"], T["drawn"], T["scale"] = T["pairs"] + q["pairs"], T["drawn"] + q["drawn"], q["scale"]
        if "D" not in q:
            continue
        by = by + q["by J"]
        X.append(q)
        for n, v in q["seconds"].items():
            sec[n] = sec.get(n, 0) + v
    keep = {k: np.concatenate([x[k] for x in X]).astype(np.float32) for k in ("D", "J", "L", "E", "V")}
    keep.update({k: np.concatenate([x[k] for x in X]) for k in ("obs", "J wrong")})
    keep.update({"wrong|" + n: np.concatenate([x["wrong"][n] for x in X]) for n in X[0]["wrong"]})
    m = len(keep["obs"])
    np.savez_compressed(out, part=json.dumps(part), **T, by_J=by, **keep)
    rec = dict(part, **T, decoded=m, by_J=[int(x) for x in by], seconds=time.time() - t0, **{"one run": {n: v / max(m, 1) for n, v in sec.items()}, "not the sign of J": {
        n: int((keep["wrong|" + n] != keep["J wrong"]).sum()) for n in X[0]["wrong"]}, "one of them": float(T["scale"] / max(T["pairs"], 1)), "loss": {
        n: float((keep["V"] * np.nan_to_num(np.tanh(np.abs(keep["L"]) / 2)) * ((keep["wrong|" + n] == 1) != (keep["L"] < 0)) * np.isfinite(keep["L"])).sum()) for n in X[0]["wrong"]}})
    log("far %s %s d=%d p=%g: %d critical runs, %d decoded, not the sign of J %r, seconds for one %s, %.0f s" % (
        pt["code"], pt["basis"], pt["d"], pt["p"], T["drawn"], m, rec["not the sign of J"], {n: round(v, 4) for n, v in rec["one run"].items()}, rec["seconds"]))
    return rec


def run(job, task, out_dir, log=print, where="data"):
    names, res = tuple(task.get("names", SETTINGS)), {"parts": []}
    if any(n != "correlated" for n in names):
        res["program"], res["settings"] = PROGRAM, install(log)
    path = os.path.join(out_dir, "%s_search.json" % task["tag"])
    for i, part in enumerate(task["parts"]):
        out = os.path.join(out_dir, "%s_%s_%d.npz" % (task["tag"], part["what"], i))
        if part["what"] == "near":
            res["parts"].append(near(part, names, where, task.get("workers", 4), out, log))
        else:
            res["parts"].append(far(part, names, task.get("workers", 4), task["seed"] + 1000000 * i, out, log))
        json.dump(dict(res, complete=i + 1 == len(task["parts"])), open(path, "w", encoding="utf-8"), indent=1)
    return {"tag": task["tag"], "parts": len(res["parts"])}


def test(folder, out_dir, d=5, seconds=40):
    """correlated matching is judged in the same way; its errors over those of the best possible decoder are known from the counts (limit_read.py)"""
    here = {"code": "ours", "basis": "X", "p": 0.001, "d": d}
    pt = {"code": "ours", "d": d, "T": d, "basis": "X", "p": 0.001, "unit": 0.5, "G": 9.0, "pairs": 20000, "tilts": [0.32, 0.36, 0.4, 0.44]}
    run({}, {"tag": "try", "names": ["correlated"], "workers": 3, "seed": 5, "parts": [dict(here, what="near", limit_s=seconds, most=4000),
                                                                                    {"what": "far", "point": pt, "share": [[6.0, 1.0], [8.0, 1.0], [1e9, 1.0]], "limit_s": seconds}]}, out_dir, where=folder)


if __name__ == "__main__":
    test(sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:]))
