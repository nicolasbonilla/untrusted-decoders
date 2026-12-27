#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
places.py -- place by place: where a decoder's correction and a lightest explanation of the same events differ, and which of the two is
taken there.  Plan, tests and guesses: log, 2026-12-24, entry 238.

WHY.  The answer of a long experiment is one bit.  A rule that looks at that bit alone (does some explanation with this answer have a
proof?  how far apart are the two lightest explanations?) says less and less with time: somewhere in a long experiment there is a near
tie, and it need not be where the decoder disagrees.  A decoder that brings its CORRECTION can be judged where it disagrees.

THE PIECES.  R = a lightest explanation (weights of the shot, conditional.py), A = the correction of the decoder.  R + A falls into
connected pieces K (the two sides do not connect).  Each R + K explains the events again and is heavier than R by
    gap(K) = w(A in K) - w(R in K) >= 0.
Only the pieces that run an odd number of times from side to side change the answer.

THE RULE, margin g.  Take these pieces in the order of growing gap; take K from the decoder if gap(K) <= g and the explanation with it
still has a proof (every path between the sides weighs at least D/2 outside it); everything else stays as in R.  The accepted pieces for a
margin g are the accepted ones with gap <= g of one single run, so one array per piece serves every margin.

DECODERS on the same shots:
  released    the network's list, what it leaves matched with the weights of the model: the pipeline as its makers run it;
  late        the same list one cycle late, what is left then matched: a slip of the clock;
  other       the list of another shot: a slip of the buffer;
  adv_T       matching with the weights of the shot in which a listed edge costs (1 - T) of its weight: advice on top;
  soft_T      ... in which the weight of an edge that the network can list is mixed with the network's own log-odds: (1 - T) w + T q.
For the last two only the answer and whether the own correction has a proof.
  mended_*    the first three once more, with the check alone and no second decoder: the path on which it fails is flipped until there is
              a proof (mend.py); for `late` and `other` on the first `mend_shots` shots.

Two passes: the network over all sources (one process, all cores), then the pieces (several processes).
Task, kind "places": sources, shots (number or {cycles: number}), batch, workers, tag, limit_s, stop_network_s, seed.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import pymatching
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import conditional as CD
import proofgraph as PG
import weighted_guard as WG

TRUST = (0.25, 0.5, 1.0)
SOFT_TOP, SOFT_FLOOR = 12.0, 0.02
TESTED = 6.0                                                               # pieces heavier than this are not tried (code 2)
MARGINS = (0.5, 1.0, 1.5, 2.0, 3.0, 6.0)
TOL = 1e-6


# ------------------------------------------------------------------------------------------------------------------- the pieces
def pieces(g, Z):
    """connected pieces of the edge sets Z (shots, edges).  Returns shot and edge of every chosen edge, the number of its piece, and per
    piece its shot and whether it changes the answer."""
    i, e = np.nonzero(Z)
    if not len(i):
        return i, e, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.uint8)
    two = g.b[e] < g.n
    u, v = i * g.n + g.a[e], (i * g.n + g.b[e])[two]
    nodes, inv = np.unique(np.concatenate([u, v]), return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    A = sp.coo_matrix((np.ones(int(two.sum()), dtype=np.int8), (inv[:len(u)][two], inv[len(u):])), shape=(len(nodes), len(nodes)))
    k, lab = connected_components(A, directed=False)
    c = lab[inv[:len(u)]]
    flip = (np.bincount(c, weights=(g.b[e] == g.S1).astype(np.float64), minlength=k).astype(np.int64) & 1).astype(np.uint8)
    shot = np.zeros(k, dtype=np.int64)
    shot[c] = i
    return i, e, c, shot, flip


def compare(g, R, A, w, D, outside, tested=TESTED):
    """R lightest, A of the decoder, w (shots, edges) or (edges,), D (shots,), outside(X, shots) = least weight outside X on a path.
    Returns the pieces that change the answer, sorted by shot and gap: shot, gap, ok (1 taken, 0 no proof, 2 heavier than `tested`),
    number of edges of each version, and the edges themselves."""
    i, e, c, shot, flip = pieces(g, R ^ A)
    k = len(shot)
    we = w[i, e] if w.ndim == 2 else w[e]
    mine = A[i, e] > 0                                                      # edge of the decoder's version
    gap = np.bincount(c, weights=np.where(mine, we, -we), minlength=k)
    if k and gap.min() < -1e-3 * max(1.0, float(np.abs(we).max())):
        raise SystemExit("a piece makes the lightest explanation lighter (%.6g): stop" % gap.min())
    na, nr = np.bincount(c, weights=mine, minlength=k).astype(np.int64), np.bincount(c, weights=~mine, minlength=k).astype(np.int64)
    ans = np.zeros(len(R), dtype=np.int64)
    np.add.at(ans, shot, flip)
    if ((ans & 1) != (g.answer(R) ^ g.answer(A))).any():
        raise SystemExit("the pieces do not add up to the difference of the answers: stop")
    keep = np.flatnonzero(flip)
    keep = keep[np.lexsort((gap[keep], shot[keep]))]
    new = np.full(k, -1, dtype=np.int64)
    new[keep] = np.arange(len(keep))
    s, y = shot[keep], gap[keep]
    ok = np.where(y <= tested, 0, 2).astype(np.uint8)
    # one after the other within a shot, all shots at the same time
    X = R.copy()
    first = np.concatenate([[0], np.flatnonzero(np.diff(s)) + 1]) if len(s) else np.zeros(0, np.int64)
    rank = np.arange(len(s)) - np.repeat(first, np.diff(np.concatenate([first, [len(s)]]))) if len(s) else s
    sel = new[c] >= 0
    o = np.argsort(new[c][sel], kind="stable")
    pe, pn = e[sel][o], new[c][sel][o]
    ptr = np.concatenate([[0], np.cumsum(np.bincount(pn, minlength=len(keep)))]).astype(np.int64)
    for r in range(int(rank.max()) + 1 if len(rank) else 0):
        now = np.flatnonzero((rank == r) & (ok != 2))
        if not len(now):
            continue
        T = X[s[now]].copy()
        for q, p in enumerate(now):
            T[q, pe[ptr[p]:ptr[p + 1]]] ^= 1
        good = 2 * outside(T, s[now]) >= D[s[now]] - TOL
        ok[now[good]] = 1
        X[s[now[good]]] = T[good]
    return {"shot": s, "gap": y, "ok": ok, "n_decoder": na[keep], "n_lightest": nr[keep], "edges": pe, "ptr": ptr}


def rule(a0, pc, g, need_proof=True):
    """answers of the rule with the margin g"""
    take = (pc["gap"] <= g) & ((pc["ok"] == 1) if need_proof else True)
    x = np.bincount(pc["shot"][take], minlength=len(a0)).astype(np.int64)
    return (a0 ^ (x & 1)).astype(np.uint8)


# ---------------------------------------------------------------------------------------------------- matching with the weights of a shot
class Shotwise(CD.Conditional):
    """conditional.Conditional with matchings whose weights are changed shot by shot"""

    def __init__(self, g, dem):
        super().__init__(g, dem)
        self.free = self.H[:g.n].tocsc()

    def lightest(self, ev, w):
        g = self.g
        out = np.zeros((len(ev), g.m), dtype=np.uint8)
        for i in range(len(ev)):
            out[i] = pymatching.Matching.from_check_matrix(self.free, weights=w[i]).decode(ev[i].astype(np.uint8))
        return out


def source(spec, shots, seed, log):
    import device_proof as DP
    if spec.split(":")[0] == "uniform":
        base, _x, part = spec.partition("#")
        return DP.Standard(base, shots, seed + int(part or 0), log)
    return DP.Experiment(spec, log)


def late_list(ex, lst):
    """number of the listable edge that is the same edge one cycle later, or -1"""
    g = ex.g
    if hasattr(ex, "place"):
        at = {tuple(int(v) for v in ex.place[k]): i for i, k in enumerate(g.dets)}
        xyz = [tuple(int(v) for v in ex.place[k]) for k in g.dets]
    else:
        import common as K
        lay = K.World(ex.d, ex.basis, 0.003, T=ex.T, with_matcher=False).layout
        xyz = [(int(lay["x"][k]), int(lay["y"][k]), int(lay["round"][k])) for k in g.dets]
        at = {v: i for i, v in enumerate(xyz)}
    later = [at.get((x, y, t + 1), -1) for x, y, t in xyz]
    key = {}
    for q, e in enumerate(lst.le):
        key[(int(g.a[e]), int(g.b[e]))] = q
        if g.b[e] < g.n:
            key[(int(g.b[e]), int(g.a[e]))] = q
    out = np.full(len(lst.le), -1, dtype=np.int64)
    for q, e in enumerate(lst.le):
        a, b = later[int(g.a[e])], (later[int(g.b[e])] if g.b[e] < g.n else int(g.b[e]))
        if a >= 0 and b >= 0:
            out[q] = key.get((a, b), -1)
    return out


def outputs_of(lst):
    """for every listable edge the outputs of the network that belong to it (one, or two next to a side), -1 where there is no more"""
    A = lst.b.fx.A_sub[:, lst.cols].tocsc()
    many = np.diff(A.indptr)
    if many.min() < 1:
        raise SystemExit("a listable edge without an output of the network: stop")
    out = np.full((len(lst.cols), int(many.max())), -1, dtype=np.int64)
    for k in range(len(lst.cols)):
        out[k, :many[k]] = A.indices[A.indptr[k]:A.indptr[k + 1]]
    return out


def log_odds(lg, vox):
    """log-odds that an odd number of the outputs of an edge is one, for independent outputs"""
    x = np.concatenate([np.clip(np.asarray(lg, dtype=np.float64), -30, 30), np.full((len(lg), 1), -30.0)], axis=1)[:, vox]
    if vox.shape[1] == 1:
        return x[:, :, 0]
    t = np.clip(np.prod(-np.tanh(x / 2), axis=2), -1 + 1e-13, 1 - 1e-13)
    return np.where((vox >= 0).sum(axis=1) == 1, x[:, :, 0], -2 * np.arctanh(t))


# --------------------------------------------------------------------------------------------------------------- first pass: the network
def name_of(spec):
    return spec.replace(":", "_").replace(".", "").replace("#", "_part")


def shots_for(task, cycles):
    n = task.get("shots", 50000)
    return int(n.get(str(cycles), n.get(cycles, 0))) if isinstance(n, dict) else int(n)


def network_pass(spec, task, net, out_dir, tmp, limit, log):
    """the lists of the network (kept as an output: any later rule can be tried without the network) and its log-odds (temporary)"""
    import certified as CT
    import device_proof as DP
    from common import E, M, P
    if time.time() - CT._t0() > limit:
        return None
    t0 = time.time()
    cycles = int(spec.split("#")[0].split(":")[3 if spec.startswith("uniform") else 2])
    n, batch = shots_for(task, cycles), int(task.get("batch", 250))
    ex = source(spec, n, int(task.get("seed", 0)), log)
    n = min(n, len(ex.obs))
    ex.onto_standard(log)
    lst = DP.ListOf(ex, log)
    fwd, _exact, finfo = CT._forward(task, net, ex.d, log)
    vox = outputs_of(lst)
    z = np.lib.format.open_memmap(os.path.join(tmp, name_of(spec) + "_z.npy"), mode="w+", dtype=np.float16, shape=(n, len(lst.cols)))
    bits, left, strange, done, sec = [], [], [], 0, 0.0
    for s in range(0, n, batch):
        if time.time() - CT._t0() > limit:
            log("%s: network cut by the clock after %d of %d shots" % (spec, s, n))
            break
        dets = ex.dets[s:s + batch][:n - s]
        t1 = time.time()
        x = E.encode(ex.standard(dets), ex.d, ex.layers, lst.sb)
        dec = fwd(x)[0]
        sec += time.time() - t1
        if s == 0 and int((P.threshold(M.forward(net, x[:2])) != dec[:2]).sum()):
            raise SystemExit("the pass of the run does not reproduce the numpy pass: stop")
        L, _R, lf, st, _all = lst.lists(dets, dec)
        zz = log_odds(fwd.last.reshape(len(dets), -1), vox)
        if ((zz >= 0) != (L > 0))[np.abs(zz) > 0.01].any():
            raise SystemExit("the log-odds do not belong to the listed edges: stop")
        z[s:s + len(dets)] = zz
        bits.append(np.packbits(L, axis=1))
        left.append(lf.sum(axis=1).astype(np.int16))
        strange.append(st)
        done += len(dets)
    z.flush()
    del z
    if not done:
        return None
    np.savez_compressed(os.path.join(out_dir, "%s_lists_%s.npz" % (task["tag"], name_of(spec))), bits=np.concatenate(bits), left=np.concatenate(left), strange=np.concatenate(strange),
                        listable=lst.le, later=late_list(ex, lst), shots=np.array([n]))
    log("%s: lists of %d shots, network %.0f s, all %.0f s; %.2f listed edges per shot" % (spec, done, sec, time.time() - t0, float(np.unpackbits(np.concatenate(bits), axis=1)[:, :len(lst.le)].sum() / done)))
    return {"source": spec, "shots": done, "listable": len(lst.le), "forward": finfo, "network_seconds": sec, "seconds": time.time() - t0, "strange": int(np.concatenate(strange).sum()),
            "sha256": hashlib.sha256(open(ex.path, "rb").read()).hexdigest() if hasattr(ex, "path") else None}


# ----------------------------------------------------------------------------------------------------------------- second pass: the pieces
def one(spec, task, out_dir, tmp, limit, log=print):
    import certified as CT
    import mend as MD
    if time.time() - CT._t0() > limit:
        return None
    t0 = time.time()
    f = np.load(os.path.join(out_dir, "%s_lists_%s.npz" % (task["tag"], name_of(spec))))
    n, le, later = len(f["left"]), f["listable"], f["later"]
    total = int(f["shots"][0])
    lists = np.unpackbits(f["bits"], axis=1)[:, :len(le)]
    z = np.load(os.path.join(tmp, name_of(spec) + "_z.npy"), mmap_mode="r")
    ex = source(spec, total, int(task.get("seed", 0)), log)
    g = ex.g
    C, W = Shotwise(g, ex.priors["rl"]), WG.Weighted(g)
    lt = np.flatnonzero(later >= 0)
    out, pcs, batch = [], {}, int(task.get("batch2", 200))
    size = {"released": 0, "late": 0, "other": 0, "plain": 0}
    for s in range(0, n, batch):
        if time.time() - CT._t0() > limit:
            log("%s: pieces cut by the clock after %d of %d shots" % (spec, s, n))
            break
        dets = ex.dets[s:s + batch][:n - s]
        B = len(dets)
        ev, idx = dets[:, g.dets], np.arange(B)
        L = lists[s:s + B]
        o = {"obs": ex.obs[s:s + B].astype(np.uint8)}
        # weights of the shot, lightest explanation, the other answer (the rule that sees one bit)
        w = C.weights(dets)
        X, cost = C.explain(ev, w)
        a0 = (cost[1] < cost[0]).astype(np.uint8)
        R = X[a0, idx]
        D = C.flood(np.zeros_like(R), w)

        def outside(T, rows):
            return C.flood(T, w[rows])
        if not (2 * outside(R, idx) >= D - TOL).all():
            raise SystemExit("a lightest explanation without a proof: stop")
        o.update(matching=a0, D=D.astype(np.float32), gap=np.abs(cost[1] - cost[0]).astype(np.float32), both=2 * outside(X[1 - a0, idx], idx) >= D - TOL)
        # the decoders that bring a correction
        for name in ("released", "late", "other"):
            if name == "released":
                l = L
            elif name == "late":
                l = np.zeros_like(L)
                l[:, later[lt]] = L[:, lt]
            else:
                l = lists[np.minimum((np.arange(s, s + B) + 1) % n, n - 1)]
            P = np.zeros((B, g.m), dtype=np.uint8)
            P[:, le] = l
            A = P ^ g.correction(ev ^ g.events(P))
            if not g.explains(A, ev).all():
                raise SystemExit("a correction does not explain the events: stop")
            o["ans_" + name] = g.answer(A)
            pc = compare(g, R, A, w, D, outside)
            q = {"shot": (pc["shot"] + s).astype(np.int32), "gap": pc["gap"].astype(np.float32), "ok": pc["ok"], "n_decoder": pc["n_decoder"].astype(np.int16), "n_lightest": pc["n_lightest"].astype(np.int16)}
            if name == "released":
                rep = np.repeat(pc["shot"], np.diff(pc["ptr"]))
                q["edge_count"], q["edge"], q["edge_mine"] = np.diff(pc["ptr"]).astype(np.int16), pc["edges"].astype(np.int32), A[rep, pc["edges"]]
                q["edge_w"] = w[rep, pc["edges"]].astype(np.float16)
                back = np.full(g.m, -1, dtype=np.int64)
                back[le] = np.arange(len(le))
                col = back[pc["edges"]]
                q["edge_z"] = np.where(col >= 0, z[s:s + B][rep, np.maximum(col, 0)], np.nan).astype(np.float16)
                # the same with the weights of the model alone, one kind of checks
                Rp = W.lightest(ev)
                o["plain"] = g.answer(Rp)
                pp = compare(g, Rp, A, W.w, np.full(B, W.D), lambda T, rows: W.outside(T))
                pcs.setdefault("plain", []).append({"shot": (pp["shot"] + s).astype(np.int32), "gap": pp["gap"].astype(np.float32), "ok": pp["ok"],
                                                    "n_decoder": pp["n_decoder"].astype(np.int16), "n_lightest": pp["n_lightest"].astype(np.int16)})
            pcs.setdefault(name, []).append(q)
            # the check alone, no second decoder: flip the path on which it fails until there is a proof (mend.py)
            if s < (n if name == "released" else int(task.get("mend_shots", 5000))):
                flips = MD.mend(g, A, w, D)
                if not g.explains(A, ev).all() or not (2 * outside(A, idx) >= D - TOL).all():
                    raise SystemExit("a mended correction without a proof: stop")
                o["flips_" + name], o["ans_mended_" + name] = flips.astype(np.int16), g.answer(A)
            else:
                o["flips_" + name], o["ans_mended_" + name] = np.full(B, -1, dtype=np.int16), np.full(B, 9, dtype=np.uint8)
        # the network as advice on top of the weights of the shot
        Lf = np.zeros((B, g.m), dtype=np.float64)
        Lf[:, le] = L
        q = w.copy()
        q[:, le] = np.clip(-z[s:s + B].astype(np.float64), SOFT_FLOOR, SOFT_TOP)
        for T in TRUST:
            for name, v in (("adv", w * (1 - T * Lf)), ("soft", (1 - T) * w + T * q)):
                Y = C.lightest(ev, np.maximum(v, 1e-3))
                if not g.explains(Y, ev).all():
                    raise SystemExit("a matching does not explain the events: stop")
                o["ans_%s_%g" % (name, T)] = g.answer(Y)
                o["proof_%s_%g" % (name, T)] = 2 * outside(Y, idx) >= D - TOL
        out.append(o)
    if not out:
        return None
    a = {k: np.concatenate([x[k] for x in out]) for k in out[0]}
    for name, ps in pcs.items():
        for k in ps[0]:
            a["pc_%s_%s" % (name, k)] = np.concatenate([x[k] for x in ps])
    np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (task["tag"], name_of(spec))), **a)
    rec = {"source": spec, "shots": len(a["obs"]), "d": ex.d, "T": ex.T, "basis": ex.basis, "seconds": time.time() - t0, "constants": [CD.SURE, CD.MISS, CD.FLOOR, CD.TOP], "table": table(a)}
    log("%s: pieces of %d shots, %.0f s; %s" % (spec, rec["shots"], rec["seconds"], json.dumps(rec["table"])))
    return rec


def table(a):
    ob = a["obs"]
    err = lambda v: int((v != ob).sum())
    out = {"matching": err(a["matching"]), "plain": err(a["plain"])}
    for name in ("released", "late", "other"):
        v = a["ans_" + name]
        pc = {k: a["pc_%s_%s" % (name, k)] for k in ("shot", "gap", "ok")}
        out[name] = {"alone": err(v), "pieces": int(len(pc["shot"])),
                     "one_bit": {"%g" % m: err(np.where(a["both"] & (a["gap"] <= m), v, a["matching"])) for m in MARGINS},
                     "place_by_place": {"%g" % m: err(rule(a["matching"], pc, m)) for m in MARGINS}}
        m = a["flips_" + name] >= 0
        out[name]["mended"] = {"shots": int(m.sum()), "alone": int((v != ob)[m].sum()), "matching": int((a["matching"] != ob)[m].sum()), "errors": int((a["ans_mended_" + name] != ob)[m].sum()),
                               "shots_flipped": int((a["flips_" + name][m] > 0).sum()), "flips": int(a["flips_" + name][m].sum()), "most": int(a["flips_" + name][m].max())}
    pc = {k: a["pc_plain_%s" % k] for k in ("shot", "gap", "ok")}
    out["released_one_kind"] = {"%g" % m: err(rule(a["plain"], pc, m)) for m in MARGINS}
    for k in [x[4:] for x in a if x.startswith(("ans_adv", "ans_soft"))]:
        out[k] = {"alone": err(a["ans_" + k]), "with_proof": err(np.where(a["proof_" + k], a["ans_" + k], a["matching"])), "no_proof": int((~a["proof_" + k]).sum())}
    return out


def _child(x):
    spec, task, out_dir, tmp, limit = x
    lines = []
    try:
        rec = one(spec, task, out_dir, tmp, limit, log=lambda t: lines.append(str(t)))
    except BaseException as exc:                                            # told to the parent, which stops the job
        return spec, None, lines, repr(exc)
    return spec, rec, lines, None


def run(job, task, out_dir, log=print):
    import multiprocessing as mp
    import certified as CT
    import common as K
    CT._t0()
    limit = min(float(job.get("limit_s", 3e4)), float(task.get("limit_s", 3e4)))
    stop = min(limit, float(task.get("stop_network_s", limit)))
    tmp = task.get("tmp", "/tmp/places_z")
    os.makedirs(tmp, exist_ok=True)
    model = task.get("model", job["model"])
    net = K.load_net(model)
    out = {"tag": task["tag"], "model": model, "net_sha256": getattr(net, "sha256", None), "network": [], "experiments": [], "not_done": []}

    def dump():
        with open(os.path.join(out_dir, "%s_places.json" % task["tag"]), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    todo = []
    for spec in task["sources"]:
        rec = network_pass(spec, task, net, out_dir, tmp, stop, log)
        (out["network"] if rec is not None else out["not_done"]).append(rec if rec is not None else spec)
        if rec is not None:
            todo.append(spec)
        dump()
    workers = int(task.get("workers", 4))
    if workers <= 1:
        res = ((spec, one(spec, task, out_dir, tmp, limit, log), [], None) for spec in todo)
    else:
        pool = mp.get_context(task.get("start", "fork")).Pool(workers, maxtasksperchild=1)
        res = pool.imap_unordered(_child, [(x, task, out_dir, tmp, limit) for x in todo], chunksize=1)
    for spec, rec, lines, bad in res:
        for t in lines:
            log(t)
        if bad:
            raise SystemExit("%s: %s" % (spec, bad))
        (out["experiments"] if rec is not None else out["not_done"]).append(rec if rec is not None else spec)
        dump()
    if workers > 1:
        pool.close()
        pool.join()
    return out


# -------------------------------------------------------------------------------------------------------------------------- tests
def selftest(d=5, T=5, p=0.02, shots=600, seed=3):
    """statements that must hold, on dense events, for a decoder that is bad on purpose (random weights), and against brute force"""
    import stim
    c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=T, after_clifford_depolarization=p, before_measure_flip_probability=p,
                               after_reset_flip_probability=p, before_round_data_depolarization=p)
    dem = str(c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True).flattened())
    g = PG.Graph.from_dem(dem)
    x, ob = c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    dets, rng = np.asarray(x, dtype=np.uint8), np.random.default_rng(seed)
    C, ev, idx = Shotwise(g, dem), dets[:, g.dets], np.arange(shots)
    w = C.weights(dets)
    X, cost = C.explain(ev, w)
    a0 = (cost[1] < cost[0]).astype(np.uint8)
    R = X[a0, idx]
    free = C.lightest(ev, w)
    if (np.abs((free * w).sum(axis=1) - cost.min(axis=0)) > 1e-3).any():
        raise SystemExit("the free matching is not the lighter of the two forced ones")
    D = C.flood(np.zeros_like(R), w)
    A = C.lightest(ev, w * rng.uniform(0.2, 3.0, size=w.shape))
    pc = compare(g, R, A, w, D, lambda T_, r: C.flood(T_, w[r]), tested=1e9)
    seen, taken, several = 0, 0, 0
    for i in range(shots):
        q = np.flatnonzero(pc["shot"] == i)
        Y, last = R[i].copy(), -1.0
        for k in q:
            es = pc["edges"][pc["ptr"][k]:pc["ptr"][k + 1]]
            if pc["gap"][k] < last - 1e-9:
                raise SystemExit("the pieces are not in order")
            last = pc["gap"][k]
            K = np.zeros(g.m, dtype=np.uint8)
            K[es] = 1
            if (R[i] ^ A[i])[es].min() < 1 or not g.explains((R[i] ^ K)[None], ev[i:i + 1])[0] or g.answer((R[i] ^ K)[None])[0] == a0[i]:
                raise SystemExit("a piece is not a change of the answer that explains the events")
            if abs(((R[i] ^ K) * w[i]).sum() - (R[i] * w[i]).sum() - pc["gap"][k]) > 1e-6:
                raise SystemExit("a gap is wrong")
            good = 2 * C.flood((Y ^ K)[None], w[i:i + 1])[0] >= D[i] - TOL
            if good != (pc["ok"][k] == 1):
                raise SystemExit("a proof is judged differently one by one")
            Y = Y ^ K if good else Y
            seen, taken = seen + 1, taken + int(good)
        several += int(len(q) > 1)
        if not (2 * C.flood(Y[None], w[i:i + 1])[0] >= D[i] - TOL):
            raise SystemExit("the result has no proof")
        if g.answer(Y[None])[0] != rule(a0[i:i + 1], {"shot": np.zeros(len(q), int), "gap": pc["gap"][q], "ok": pc["ok"][q]}, 1e9)[0]:
            raise SystemExit("the rule does not give the answer of the result")
    # everything accepted without asking = the decoder's own answer
    if (rule(a0, pc, 1e9, need_proof=False) != g.answer(A)).any():
        raise SystemExit("taking every piece is not the decoder's answer")
    return {"shots": shots, "pieces": seen, "taken": taken, "shots_with_several": several, "errors_lightest": int((a0 != ob[:, 0]).sum()), "errors_decoder": int((g.answer(A) != ob[:, 0]).sum())}


if __name__ == "__main__":
    for q in ((3, 3, 0.03), (5, 5, 0.02), (3, 30, 0.02), (5, 20, 0.015)):
        print(q, selftest(*q))
