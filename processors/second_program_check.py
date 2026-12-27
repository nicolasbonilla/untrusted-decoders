#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
second_program_check.py -- the short program of repo/neighborcheck, written from the statements of the paper, against the numbers of the record, shot by shot:
matching with weights that depend on the shot, difference of the two lightest explanations, whether both answers have a proof, and every guarded decoder (proof and margin 3).
Where the two programs disagree about a proof, the shot is looked at again: have two lightest explanations with the same answer exactly the same weight, one with a proof and one without?
Data: public record 10.5281/zenodo.13273331 (packed copies of single experiments, read as data).

usage: python -X utf8 -B second_program_check.py OUT.json FOLDER_WITH_dev_FILES EXPERIMENT[,EXPERIMENT...] [SHOTS] [WORKERS]      EXPERIMENT like d7_q6_7_X_r013
"""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "repo"))
import stim                                                                    # noqa: E402

from neighborcheck import Guard, least_path, numbers, verify                   # noqa: E402

G = {}


def load(path):
    z = np.load(path)
    n = len(z["obs_flips_actual"])
    k = len(z["places"])
    ev = np.unpackbits(z["detection_events"].reshape(n, -1), axis=1, bitorder="little")[:, :k]
    return z, ev, z["dem_rl"].tobytes().decode("utf-8")


def start(path):
    z, ev, dem = load(path)
    G["ev"], G["guard"] = ev, Guard(stim.DetectorErrorModel(dem), margin=3.0, weights="shot")


def tie(i, answer, rng=np.random.default_rng(0)):
    """are there two lightest explanations with this answer, of the same weight, one with a proof and one without?"""
    import pymatching
    g = G["guard"]
    ev = g.graph.events(G["ev"][i])
    w, _m = g.weigh(G["ev"][i])
    D, seen, least = least_path(g.graph, w), {}, None
    for k in range(200):
        x = w if k == 0 else w * (1 + 1e-5 * rng.random(len(w)))
        R = g.lightest(ev, x, pymatching.Matching.from_check_matrix(g.graph.H, weights=x))[0][answer]
        cost = float(np.dot(R, w))
        least = cost if least is None else min(least, cost)
        seen[R.tobytes()] = (cost, numbers(g.graph, R, w, D) is not None)
    return len({good for cost, good in seen.values() if cost < least + 1e-9}) == 2


def work(r):
    g, out = G["guard"], []
    for i in range(*r):
        ev = g.graph.events(G["ev"][i])
        w, m = g.weigh(G["ev"][i])
        R, W = g.lightest(ev, w, m)
        best = int(W[1] < W[0])
        D = least_path(g.graph, w)
        phi = numbers(g.graph, R[1 - best], w, D)
        both = phi is not None and verify(g.graph, ev, R[1 - best], w, phi, D)
        phi = numbers(g.graph, R[best], w, D)
        out.append((best, W[1 - best] - W[best], both, phi is not None and verify(g.graph, ev, R[best], w, phi, D)))
    return out


def main(argv):
    out, folder, names = argv[0], argv[1], argv[2].split(",")
    shots, workers = int(argv[3]) if len(argv) > 3 else 0, int(argv[4]) if len(argv) > 4 else 8
    rec, tot = {"experiments": {}}, {}
    for name in names:
        t0 = time.time()
        path = os.path.join(folder, "dev_%s.npz" % name)
        z = np.load(path)
        n = min(shots or 10 ** 9, len(z["obs_flips_actual"]))
        with mp.Pool(workers, start, (path,)) as pool:
            rows = [x for part in pool.map(work, [(i, min(i + 250, n)) for i in range(0, n, 250)], chunksize=1) for x in part]
        start(path)
        best, gap, both, own = [np.array(x) for x in zip(*rows)]
        q, patch = name.split("_r"), None
        d, place = q[0].split("_", 1)
        ref = np.load(os.path.join(ROOT, "runs", "output", "law-device-w", "devw_%s_at_%s_%d.npz" % (d, place, int(q[1]))))
        ob = z["obs_flips_actual"][:n].astype(int)
        assert (ref["obs"][:n] == ob).all()
        same = {"answer of matching": int((ref["a0_conditional"][:n] != best).sum()), "both answers have a proof": int(((ref["both_conditional"][:n] == 1) != both).sum()),
                "difference of the weights (largest deviation)": float(np.abs(ref["gap_conditional"][:n] - gap).max()), "lightest explanation without a proof": int((~own).sum())}
        odd = np.flatnonzero((ref["both_conditional"][:n] == 1) != both)
        same["of these, two lightest explanations of equal weight, one with a proof and one without"] = int(sum(tie(int(i), int(1 - best[i])) for i in odd))
        table = {"matching": [int((best != ob).sum())] * 2}
        for k in ("pred_harmony_rl", "pred_harmony_si", "pred_corr_rl", "pred_corr_si"):
            a = z[k][:n].astype(int)
            table[k] = [int((a != ob).sum()), int((np.where((a == best) | (both & (gap <= 3.0)), a, best) != ob).sum())]
        liar = 1 - ob
        table["always wrong"] = [n, int((np.where((liar == best) | (both & (gap <= 3.0)), liar, best) != ob).sum())]
        for k, (x, y) in table.items():
            s = tot.setdefault(k, [0, 0])
            s[0] += x
            s[1] += y
        rec["experiments"][name] = {"shots": n, "deviations": same, "errors": table, "seconds": round(time.time() - t0, 1)}
        print(name, n, "shots; deviations from the record:", same, "; %.0f s" % (time.time() - t0), flush=True)
    for d in ("d3", "d5", "d7"):
        part = [x for k, x in rec["experiments"].items() if k.startswith(d)]
        if part:
            rec[d] = {"shots": sum(x["shots"] for x in part), "errors": {k: [sum(x["errors"][k][j] for x in part) for j in (0, 1)] for k in part[0]["errors"]},
                      "deviations": {k: (max if "largest" in k else sum)(x["deviations"][k] for x in part) for k in part[0]["deviations"]}}
            print(d, rec[d])
    rec["errors"] = tot
    print("errors as it is -> guarded:", tot)
    json.dump(rec, open(out, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
