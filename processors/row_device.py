"""One more row on a processor (distance 7, 10 to 250 cycles, data of 10.5281/zenodo.13273331).

The decoders are the three of the check of places (runs/places.py): the corrections that the smaller released network found for the run itself, the same
one cycle late, and those that it found for another run, each completed by matching.  Here they do not deliver these corrections, only their running answer: for every
layer, whether it flips there.  The check is one matching with the weights of the run, side 1 divided into its layers, an edge of weight 3 at each and edges of weight 1
between neighbours in time (theory/one_row.py).  The check of the final bit and that of the places on the same runs come from the stored outcomes.

usage: python row_device.py CODE_FOLDER RESULTS_OF_law-places-7 OUT.json [WORKERS] [CYCLES ...]
       LAW_DEVICE_DIR: folder with packed experiments; what is missing there is fetched from the public record into LAW_FETCH_DIR
"""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

MARGIN, STEP, PART = 3.0, 1.0, 100
NAMES = ("released", "late", "other")


def piece(x):
    """runs a..b of one experiment: errors of the three decoders alone, behind the bit, behind the row, behind the places; and of the reference"""
    code, res, spec, a, b = x
    sys.path.insert(0, code)
    import pymatching
    import scipy.sparse as sp

    import conditional as CD
    import device_proof as DP
    import places as PL
    name = spec.replace(":", "_")
    lists, seen = np.load(os.path.join(res, "pl7_lists_%s.npz" % name)), np.load(os.path.join(res, "pl7_%s.npz" % name))
    ex = DP.Experiment(spec, lambda *_: None)
    g, le, later = ex.g, lists["listable"], lists["later"]
    n = len(lists["left"])
    C, lt = CD.Conditional(g, ex.priors["rl"]), np.flatnonzero(later >= 0)
    side = np.flatnonzero(g.b == g.S1)
    layer = ex.place[np.asarray(g.dets)[g.a[side]], 2].astype(int)
    T = int(ex.place[:, 2].max()) + 1
    B = sp.csc_matrix((np.ones(len(side), dtype=np.uint8), (layer, side)), shape=(T, g.m))
    new = sp.hstack([sp.identity(T, dtype=np.uint8), sp.diags([np.ones(T - 1), np.ones(T - 1)], [0, -1], shape=(T, T - 1), dtype=np.uint8)])
    H = sp.bmat([[C.H[:g.n], None], [B, new]], format="csc").astype(np.uint8)
    used = np.zeros((1, H.shape[1]), dtype=np.uint8)
    used[0, g.m:g.m + T] = 1
    own = np.r_[np.full(T, MARGIN), np.full(T - 1, STEP)]
    pcs = {k: {q: seen["pc_%s_%s" % (k, q)] for q in ("shot", "gap", "ok")} for k in NAMES}
    out = {"runs": 0, "reference": 0, **{k: [0, 0, 0, 0] for k in NAMES}}
    lost = lists["bits"]
    for s in range(a, b, PART):
        idx = np.arange(s, min(s + PART, b))
        dets, obs = ex.dets[idx], ex.obs[idx].astype(np.uint8)
        ev, w = dets[:, g.dets].astype(np.uint8), C.weights(dets)
        ref, gap = seen["matching"][idx], seen["gap"][idx]
        L = np.unpackbits(lost[idx], axis=1)[:, :len(le)]
        O = np.unpackbits(lost[np.minimum((idx + 1) % n, n - 1)], axis=1)[:, :len(le)]
        late = np.zeros_like(L)
        late[:, later[lt]] = L[:, lt]
        says = {}
        for k, l in (("released", L), ("late", late), ("other", O)):
            P = np.zeros((len(idx), g.m), dtype=np.uint8)
            P[:, le] = l
            A = P ^ g.correction(ev ^ g.events(P))
            assert (g.answer(A) == seen["ans_" + k][idx]).all()
            says[k] = np.asarray((sp.csr_matrix(A[:, side]) @ sp.csr_matrix((np.ones(len(side), dtype=np.int64), (np.arange(len(side)), layer)), shape=(len(side), T))).todense()) % 2
        out["runs"] += len(idx)
        out["reference"] += int((ref != obs).sum())
        for i in range(len(idx)):
            m = pymatching.Matching.from_check_matrix(H, weights=np.r_[w[i], own], faults_matrix=used)
            for k in NAMES:
                ans = int(seen["ans_" + k][idx[i]])
                out[k][2] += (ans ^ int(m.decode(np.r_[ev[i], says[k][i]].astype(np.uint8))[0])) != obs[i]
        for k in NAMES:
            ans = seen["ans_" + k][idx]
            out[k][0] += int((ans != obs).sum())
            out[k][1] += int((np.where(gap <= MARGIN, ans, ref) != obs).sum())
            here = (pcs[k]["shot"] >= idx[0]) & (pcs[k]["shot"] <= idx[-1]) & (pcs[k]["gap"] <= MARGIN)
            out[k][3] += int(((ref ^ (np.bincount(pcs[k]["shot"][here] - idx[0], minlength=len(idx)) & 1)) != obs).sum())
    return spec, {k: (int(v) if not isinstance(v, list) else [int(q) for q in v]) for k, v in out.items()}


def main(a):
    code, res, dst = (os.path.abspath(x) for x in a[:3])
    workers, cycles = int(a[3]) if len(a) > 3 else 4, [int(x) for x in a[4:]] or [10, 13, 30, 50, 110, 250]
    old = json.load(open(dst, encoding="utf8")) if os.path.exists(dst) else {"margin": MARGIN, "step": STEP, "rows": {}}
    jobs = []
    for c in cycles:
        for b in "XZ":
            spec = "d7_at_q6_7:%s:%d" % (b, c)
            n = len(np.load(os.path.join(res, "pl7_%s.npz" % spec.replace(":", "_")))["obs"])
            step = max(PART, 30000 // c // PART * PART)
            old["rows"].pop(spec, None)
            jobs += [(code, res, spec, s, min(s + step, n)) for s in range(0, n, step)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for spec, o in pool.imap_unordered(piece, jobs):
            r = old["rows"].setdefault(spec, {"runs": 0, "reference": 0, **{k: [0] * 4 for k in NAMES}})
            for k, v in o.items():
                r[k] = [x + y for x, y in zip(r[k], v)] if isinstance(v, list) else r[k] + v
    old["order"] = "alone, bit, running answer, places"
    json.dump(old, open(dst, "w", encoding="utf8", newline="\n"), indent=1)
    for c in sorted({int(s.split(":")[2]) for s in old["rows"]}):
        R = [r for s, r in old["rows"].items() if s.endswith(":%d" % c)]
        P = sum(r["reference"] for r in R)
        print("%3d cycles, %6d runs, reference %5d: " % (c, sum(r["runs"] for r in R), P) + "; ".join(k + " " + " ".join("%.3f" % (sum(r[k][j] for r in R) / P) for j in range(4)) for k in NAMES))
    print("%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1:])
