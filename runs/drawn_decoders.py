#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
drawn_decoders.py -- decoders behind the check, tested on runs that are drawn from the list of the proof (exact_draw.py): their errors at rates that nobody can count.

A decoder can err behind the check with margin G only in runs with D <= G.  exact_draw.py draws such runs, independent and with their own probabilities, and knows the probability W(G) of all of
them together.  So the error of any decoder behind the check is W(G) times the share of these runs in which it is wrong and the check lets it be wrong: D < -G, or |D| <= G and its answer is wrong.

A drawn run lists the faults on one kind of detectors, as edges of the graph that decides the bit.  A decoder may look at both kinds.  An edge stands for several elementary faults of the
circuit that are independent of each other.  Given whether an odd number of them happened they are drawn from their exact law, and so are the faults that this kind does not see.  The events of all
detectors then have the law of the circuit, given D <= G.

Decoders: "correlated" (PyMatching with correlations, on the model of the circuit), "plain" (PyMatching on the same model), and released networks in front of plain matching, as their public
program does it (pipeline.py).

    python drawn_decoders.py test                                      the completed runs against the circuit's own sampler
Job task, kind "drawn": tag, points {"code": "ours", "d", "T", "basis", "p", "unit", "G", "most": runs, "limit_s"}, nets, workers, seed, torch, keep (runs to store), inner (true: also the second
check of inner.py; then <tag>_two_<number of the point>.npz holds D, J, T and the answers of every run), odds ([[|J| up to, share], ...]: this share of the runs, drawn at random, also gets the exact odds
L of full_odds.py; E is the last difference between two widths, V the weight 1 / share, 0 if L was not computed, 1 beyond the last |J|), widths (of the sweeps), open (runs to store with all their events
and L, only those with L and |J| <= 4: <tag>_open_<number>.npz; row: their place in the arrays of <tag>_two_<number>.npz, of which the first `covered` runs were looked at), enough (true: a point ends when it has them).
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import exact_draw as ED                                                              # noqa: E402
import inner as IN                                                                   # noqa: E402


class Whole(object):
    """all detectors of a run whose faults on the graph of the bit are known"""

    def __init__(self, model):
        g = model.graph
        self.m, self.circuit = model.m, model.circuit
        self.nd = self.circuit.num_detectors
        self.p, self.edge = np.array([p for p, _ in g.mechanisms]), np.asarray(g.of_mechanism, dtype=np.int64)
        dets, self.flip = [], np.zeros(len(self.p), dtype=np.int64)
        for i, (_p, pieces) in enumerate(g.mechanisms):
            s = set()
            for a, f in pieces:
                s ^= set(a)
                self.flip[i] ^= f
            dets.append(sorted(s))
        self.len = np.array([len(x) for x in dets])
        self.at = np.concatenate([[0], np.cumsum(self.len)])
        self.dets = np.array([z for x in dets for z in x], dtype=np.int64)
        lam = -np.log1p(-self.p)
        self.total, self.cum = float(lam.sum()), np.cumsum(lam)
        # the elementary faults of every edge, and for each of them the parity of what is left after it
        o = np.argsort(self.edge, kind="stable")
        o = o[self.edge[o] >= 0]
        self.order = o
        self.lo, self.hi = np.searchsorted(self.edge[o], np.arange(self.m)), np.searchsorted(self.edge[o], np.arange(self.m), side="right")
        self.rest = np.ones(len(o) + 1)
        x = 1 - 2 * self.p[o]
        for k in range(len(o) - 1, -1, -1):
            last = k == len(o) - 1 or self.edge[o[k + 1]] != self.edge[o[k]]
            self.rest[k] = x[k] * (1.0 if last else self.rest[k + 1])

    def complete(self, fr, fe, n, rng):
        """fr, fe: runs and edges with a fault.  Returns the elementary faults (run, number)"""
        k = rng.poisson(self.total * n)
        M = len(self.p)
        key = np.unique(rng.integers(n, size=k) * M + np.minimum(np.searchsorted(self.cum, rng.random(k) * self.total, side="right"), M - 1))
        r, i = key // M, key % M
        on = self.edge[i] >= 0
        a, c = np.unique(r[on] * self.m + self.edge[i[on]], return_counts=True)
        want = np.unique(fr * self.m + fe)
        bad = np.setxor1d(a[c % 2 == 1], want, assume_unique=True)                   # edges whose parity is not the one asked for: drawn again, given the parity
        keep = ~on
        keep[on] = ~np.isin(r[on] * self.m + self.edge[i[on]], bad)
        R, I = [r[keep]], [i[keep]]
        br, be, odd = bad // self.m, bad % self.m, np.isin(bad, want, assume_unique=True)
        j = self.lo[be]
        while len(br):
            p, last = self.p[self.order[j]], j + 1 == self.hi[be]
            t = np.where(last, 1.0, self.rest[np.minimum(j + 1, len(self.rest) - 1)])
            now = (1 + np.where(odd, -1, 1) * self.rest[j]) / 2                       # the chance that what is left has the parity asked for
            yes = rng.random(len(br)) * now < p * (1 + np.where(odd, 1, -1) * t) / 2
            R.append(br[yes]), I.append(self.order[j[yes]])
            odd = odd ^ yes
            go = ~last
            if (odd & last).any():
                raise SystemExit("the parity asked for was not reached: stop")
            br, be, odd, j = br[go], be[go], odd[go], j[go] + 1
        return np.concatenate(R), np.concatenate(I)

    def events(self, r, i, n):
        """events of all detectors and the flip of the bit"""
        a, k = ED.spread(self.len[i])
        d = self.dets[self.at[i][a] + k]
        S = np.bincount(r[a] * self.nd + d, minlength=n * self.nd).reshape(n, self.nd)
        return (S & 1).astype(np.uint8), (np.bincount(r, weights=self.flip[i], minlength=n).astype(np.int64) & 1).astype(np.uint8)


class Classical(object):
    def __init__(self, circuit):
        import pymatching
        dem = circuit.detector_error_model(decompose_errors=True)
        self.plain, self.corr = pymatching.Matching.from_detector_error_model(dem), pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)

    def __call__(self, dets):
        return {"plain": np.asarray(self.plain.decode_batch(dets), dtype=np.uint8)[:, 0],
                "correlated": np.asarray(self.corr.decode_batch(dets, enable_correlations=True), dtype=np.uint8)[:, 0]}


class Network(object):
    """a released network in front of matching.  The pass runs in single precision; on the first runs it is compared with the pass in double precision"""

    def __init__(self, name, circuit, d, T, basis, torch=True, log=print):
        import common as K
        self.K, self.d, self.T, self.basis, self.net = K, d, T, basis, K.load_net(name)
        self.matcher, self.log, self.first, self.name = K.P.build_matcher(circuit)[0], log, None, name
        self.fwd = None
        if torch:
            import torch as t
            import torch.nn.functional as F
            self.t, self.dev = t, t.device("cuda" if t.cuda.is_available() else "cpu")
            Ws = [t.tensor(l.W, dtype=t.float32, device=self.dev) for l in self.net.layers]
            bs = [t.tensor(l.b, dtype=t.float32, device=self.dev) for l in self.net.layers]

            def fwd(x):
                with t.no_grad():
                    a = t.tensor(np.asarray(x), dtype=t.float32, device=self.dev)
                    for li in range(len(Ws)):
                        z = F.conv3d(a, Ws[li], bs[li], padding=1)
                        a = F.gelu(z, approximate="tanh") if li < len(Ws) - 1 else z
                    return (a >= 0).to(t.uint8).cpu().numpy()
            self.fwd = fwd

    def answers(self, dets, double):
        P, E, M = self.K.P, self.K.E, self.K.M
        x = E.encode(dets, self.d, self.T, self.basis)
        dec = P.threshold(M.forward(self.net, x)) if double or self.fwd is None else self.fwd(x)
        pre, res = P.postprocess(dets, dec, self.d, self.T, self.basis)
        return pre ^ P.pm_decode(self.matcher, res)

    def __call__(self, dets):
        batch = max(1, int(3.0e5 / (self.T * self.d ** 2))) if self.fwd is not None else self.K.M.auto_batch(self.T, self.d, 128)
        if self.first is None and self.fwd is not None:
            k = min(len(dets), 24)
            a, b = self.answers(dets[:k], True), self.answers(dets[:k], False)
            self.first = [k, int((a != b).sum())]
            self.log("%s: double against single precision on %d runs, answers that differ: %d" % (self.name, k, self.first[1]))
        return np.concatenate([self.answers(dets[s:s + batch], False) for s in range(0, len(dets), batch)])


_K = {}


def _draw(a):
    """a worker: some runs of a point, completed, with the answers of the classical decoders"""
    key, pt, seed, pairs, G, inner, odds, widths, keep = a
    if key not in _K:
        _K.clear()
        model = ED.Exact(pt)
        full = None
        if odds:
            import full_odds as FO
            full = FO.Full(model, pt)
            full.programme = bool(pt.get("programme", False))                        # the best prices for the bound of the sweep (full_odds.py); without them a few odds of large codes are wrong
        _K[key] = [ED.Draw(model, G, seed, tuple(pt.get("tilts", ED.TILTS))), Whole(model), Classical(model.circuit), IN.Inner(model) if inner else None, full]
    A, W, C, I, F = _K[key]
    A.rng, A.pairs, A.runs, A.kept = np.random.default_rng(seed), 0, 0, 0
    fr, fe, D, S = A.some(pairs)
    n = len(D)
    if n == 0:
        return {"pairs": A.pairs, "runs": A.runs, "D": D, "scale": A.walks.scale, "tilt": A.walks.s, "states": A.walks.states}
    r, i = W.complete(fr, fe, n, A.rng)
    dets, obs = W.events(r, i, n)
    if (dets[:, A.M.graph.detectors] != S[:, :-1]).any():
        raise SystemExit("the completed run does not have the events of the drawn one: stop")
    ans = {k: v ^ obs for k, v in C(dets).items()}                                   # 1: wrong
    out = {"pairs": A.pairs, "runs": A.runs, "D": D, "dets": np.packbits(dets, axis=1), "obs": obs, "wrong": ans, "scale": A.walks.scale, "tilt": A.walks.s, "states": A.walks.states, "faults": len(r)}
    if I is not None:
        out["J"], out["T"] = I.joint(dets, S[:, -1].astype(np.int64), D)
        if F is not None:
            share, x = np.full(n, 2.0), np.abs(out["J"])
            for top, y in sorted(odds, reverse=True):
                share[x <= top] = y
            on = A.rng.random(n) < share                                              # beyond the last |J|: no L, weight 1
            q = np.flatnonzero(on & (share <= 1))
            out["L"], out["E"], out["V"] = np.full(n, np.nan), np.full(n, np.nan), np.where(on, 1 / np.minimum(share, 1), 0.0)
            if len(q):
                y, e, _w = F.limit(dets[q], **({"widths": tuple(widths)} if widths else {}))
                out["L"][q], out["E"][q] = np.where(obs[q] == 0, y, -y), e            # with the sign of the truth
        if keep:
            q = np.flatnonzero(np.isfinite(out["L"]) & (x <= 4)) if F is not None else np.flatnonzero(np.abs(out["J"]) <= 4)
            out["open"] = {"at": q, "dets": np.packbits(dets[q], axis=1), "obs": obs[q]}
        out.pop("dets") if not a[-1] == "all" else None
    return out


def run(job, task, out_dir, log=print):
    t0, res = time.time(), []
    path = os.path.join(out_dir, "%s_drawn.json" % task["tag"])
    for z, pt in enumerate(task["points"]):
        t1, G = time.time(), pt["G"]
        model = ED.Exact(pt)
        nd = model.circuit.num_detectors
        nets = {name: Network(name, model.circuit, pt["d"], pt["T"], pt["basis"], torch=task.get("torch", True), log=log) for name in pt.get("nets", task.get("nets", []))}
        del model
        T = {"pairs": 0, "runs": 0, "kept": 0}
        H, stored, both, seeds = {}, [], [], iter(range(task["seed"] + 100000 * z, 1 << 60))
        inner, odds, some = bool(pt.get("inner", task.get("inner", False))), pt.get("odds", task.get("odds", [])), pt.get("open", task.get("open", 0))
        widths, kept, more = pt.get("widths", task.get("widths", [])), [], ("L", "E", "V") if odds else ()
        with mp.get_context("spawn").Pool(task.get("workers", 4)) as pool:
            key = json.dumps(pt, sort_keys=True)

            def jobs():
                while T["kept"] < pt["most"] and time.time() - t1 < pt["limit_s"] and not (task.get("enough") and sum(len(x["obs"]) for x in kept) >= some):
                    yield key, pt, next(seeds), pt.get("pairs", 20000), G, inner, odds, widths, "all" if nets or task.get("keep", 0) else bool(some)
            todo, it = [], jobs()
            while True:
                while len(todo) < 2 * task.get("workers", 4):
                    a = next(it, None)
                    if a is None:
                        break
                    todo.append(pool.apply_async(_draw, (a,)))
                if not todo:
                    break
                q = todo.pop(0).get()
                T["pairs"] += q["pairs"]
                T["runs"] += q["runs"]
                T["scale"], T["tilt"], T["states"] = q["scale"], q["tilt"], q["states"]
                n = len(q["D"])
                if n == 0:
                    continue
                T["kept"] += n
                w = dict(q["wrong"])
                if nets:
                    dets = np.unpackbits(q["dets"], axis=1, count=nd)
                    for name, net in nets.items():
                        w[name] = net(np.ascontiguousarray(dets)) ^ q["obs"]
                b = np.round(q["D"] * 32).astype(np.int64)
                code = sum(w[name].astype(np.int64) << k for k, name in enumerate(sorted(w)))
                u, c = np.unique(np.stack([b, code]), axis=1, return_counts=True)
                for x, y, m in zip(u[0].tolist(), u[1].tolist(), c.tolist()):
                    H[x, y] = H.get((x, y), 0) + m
                names = sorted(w)
                if inner:
                    both.append([q[k].astype(np.float32) for k in ("D", "J", "T") + more] + [code.astype(np.uint8)])
                    if some and sum(len(x["obs"]) for x in kept) < some:
                        z1 = q["open"]["at"]
                        kept.append(dict({k: q[k][z1].astype(np.float32) for k in ("D", "J", "T") + more}, dets=q["open"]["dets"], obs=q["open"]["obs"], row=z1 + sum(len(x[0]) for x in both[:-1])))
                        covered = sum(len(x[0]) for x in both)
                if sum(len(s["D"]) for s in stored) < task.get("keep", 0):
                    stored.append({"D": q["D"], "dets": q["dets"], "obs": q["obs"], "wrong": np.stack([w[k] for k in names], axis=1)})
        if not T["kept"]:
            log("d=%d p=%g G=%g: no run was drawn in the time given" % (pt["d"], pt["p"], G))
            continue
        rec = dict(pt, **T, names=names, table=[[x, y, m] for (x, y), m in sorted(H.items())], precision={k: v.first for k, v in nets.items()}, seconds=time.time() - t1)
        res.append(rec)
        json.dump({"bin": 1 / 32, "points": res, "complete": z + 1 == len(task["points"]), "seconds": time.time() - t0}, open(path, "w", encoding="utf-8"))
        if both:
            np.savez_compressed(os.path.join(out_dir, "%s_two_%d.npz" % (task["tag"], z)), names=names, point=json.dumps(pt), scale=T["scale"], pairs=T["pairs"],
                                **{k: np.concatenate([b[i] for b in both]) for i, k in enumerate(("D", "J", "T") + more + ("code",))})
        if kept:
            np.savez_compressed(os.path.join(out_dir, "%s_open_%d.npz" % (task["tag"], z)), point=json.dumps(pt), scale=T["scale"], pairs=T["pairs"], detectors=nd, covered=covered,
                                **{k: np.concatenate([x[k] for x in kept]) for k in kept[0]})
        if stored:
            np.savez_compressed(os.path.join(out_dir, "%s_runs_%d.npz" % (task["tag"], z)), names=names, point=json.dumps(pt), W=T["scale"] * T["kept"] / T["pairs"], detectors=nd,
                                **{k: np.concatenate([s[k] for s in stored])[:task["keep"]] for k in ("D", "dets", "obs", "wrong")})
        s = summary(rec)
        log("drawn d=%d p=%g G=%g: %d runs of %d, W %.4g(%.1f%%), reference %.4g; behind the check at %g, times the reference: %s; %.0f s" % (
            pt["d"], pt["p"], G, T["kept"], T["pairs"], s["W"], 100 * s["W.se"], s["P"], s["g"], ", ".join("%s %.3f(%.0f)" % (k, v[0], 1000 * v[1]) for k, v in s["behind"].items()), rec["seconds"]))
    return {"files": [os.path.basename(path)] + sorted(f for f in os.listdir(out_dir) if f.startswith(task["tag"] + "_two_") or f.startswith(task["tag"] + "_open_"))}


def summary(r, g=3.0):
    """W(G) with its relative error, the reference and the decoders behind the check with margin g and without it (only the runs with D <= G)"""
    g = min(g, r["G"])
    t = np.array(r["table"])
    D, code, m = t[:, 0] / 32, t[:, 1], t[:, 2].astype(float)
    one = r["scale"] / r["pairs"]
    ref = np.where(D < 0, 1.0, np.where(D == 0, 0.5, 0.0))
    P = float((m * ref).sum())
    out = {"W": one * r["kept"], "W.se": 1 / math.sqrt(r["kept"]), "P": one * P, "g": g, "behind": {}, "alone": {}, "share": {}}
    here = np.abs(D) <= g
    for k, name in enumerate(r["names"]):
        w = (code >> k) & 1
        a = np.where(D < -g, 1.0, np.where(here, w, 0.0))
        for what, f in (("behind", a), ("alone", w.astype(float))):
            x = float((m * f).sum())
            dif = float((m * (f - x / P * ref) ** 2).sum())                          # paired: the same runs for both
            out[what][name] = (x / P, math.sqrt(dif) / P)
        out["share"][name] = float((m * w)[here].sum() / m[here].sum())
    out["share"]["reference"] = float((m * ref)[here].sum() / m[here].sum())
    return out


def test(runs=400000):
    """completed runs of the unconditional noise against the sampler of the circuit: rates of the detectors, of pairs, and the errors of two decoders"""
    ok, res = True, []
    for pt in ({"code": "ours", "d": 3, "T": 3, "basis": "X", "p": 0.004, "unit": 0.5}, {"code": "ours", "d": 5, "T": 5, "basis": "Z", "p": 0.004, "unit": 0.5}):
        rng, model = np.random.default_rng(3), ED.Exact(pt)
        W, C = Whole(model), Classical(model.circuit)
        a, b = {}, {}
        sampler = model.circuit.compile_detector_sampler(seed=4)
        for s in range(0, runs, 20000):
            fr, fe = np.nonzero(rng.random((20000, model.m)) < model.p[None, :])
            r, i = W.complete(fr, fe, 20000, rng)
            for out, (dets, obs) in ((a, W.events(r, i, 20000)), (b, sampler.sample(20000, separate_observables=True))):
                dets, obs = np.ascontiguousarray(np.asarray(dets, dtype=np.uint8)), np.asarray(obs, dtype=np.uint8).reshape(20000, -1)[:, 0]
                w = C(dets)
                x = {"rates": dets.sum(axis=0, dtype=float), "pairs": dets.T.astype(np.float32) @ dets.astype(np.float32), "plain": float((w["plain"] ^ obs).sum()), "correlated": float((w["correlated"] ^ obs).sum()),
                     "bit": (dets * obs[:, None]).sum(axis=0, dtype=float)}
                for k, v in x.items():
                    out[k] = out.get(k, 0) + v
        z = {}
        for k in a:
            u, v = np.ravel(a[k]), np.ravel(b[k])
            q = u + v > 50
            z[k] = float(np.sqrt(np.mean((u[q] - v[q]) ** 2 / (u[q] + v[q])))) if q.sum() > 1 else float(abs(u[0] - v[0]) / math.sqrt(u[0] + v[0]))
        good = z["rates"] < 1.25 and z["pairs"] < 1.1 and z["bit"] < 1.25 and z["plain"] < 4 and z["correlated"] < 4
        ok &= good
        print("d=%d basis %s: root mean square deviation in standard errors: rates %.2f, pairs %.2f, with the bit %.2f; errors plain %d and %d, correlated %d and %d (%.1f, %.1f)" % (
            pt["d"], pt["basis"], z["rates"], z["pairs"], z["bit"], a["plain"], b["plain"], a["correlated"], b["correlated"], z["plain"], z["correlated"]))
        res.append(dict(pt, runs=runs, deviation=z, errors={k: [a[k], b[k]] for k in ("plain", "correlated")}, good=bool(good)))
    print("OK" if ok else "FAILED")
    return res


def against_counting(pt, G, kept, open_runs, nets=(), seeds=(25, 19), batch=20000):
    """errors of decoders behind the check with margin G: on drawn runs and counted with the sampler of the circuit until `open_runs` runs with D <= G were seen"""
    M = ED.Exact(pt)
    W, C = Whole(M), Classical(M.circuit)
    N = {n: Network(n, M.circuit, pt["d"], pt["T"], pt["basis"], torch=False, log=lambda *_: None) for n in nets}
    A, k, bad = ED.Draw(M, G, seeds[0]), 0, {}

    def add(out, D, dets, obs):
        w = {a: v ^ obs for a, v in C(dets).items()}
        w.update({a: net(dets) ^ obs for a, net in N.items()})
        for a, v in w.items():
            out[a] = out.get(a, 0) + int(((D < -G) | (v == 1)).sum())
        out["reference"] = out.get("reference", 0) + float((D < 0).sum() + .5 * (D == 0).sum())
        out["worst"] = out.get("worst", 0) + len(D)
    while k < kept:
        fr, fe, D, _S = A.some(batch)
        if not len(D):
            continue
        r, i = W.complete(fr, fe, len(D), A.rng)
        add(bad, D, *W.events(r, i, len(D)))
        k += len(D)
    one, seen, shots, n, sampler = A.walks.scale / A.pairs, {}, 0, 0, M.circuit.compile_detector_sampler(seed=seeds[1])
    while n < open_runs:
        dets, obs = sampler.sample(50000, separate_observables=True)
        dets, obs = np.ascontiguousarray(np.asarray(dets, dtype=np.uint8)), np.asarray(obs, dtype=np.uint8)[:, 0]
        Z = np.zeros((50000, M.n + 1), dtype=np.uint8)
        Z[:, :-1] = dets[:, M.graph.detectors]
        Z[:, -1] = obs ^ ((M.graph.parity[None, :] * Z[:, :-1]).sum(axis=1) & 1)
        D = M.doubt(Z)[0]
        q = np.flatnonzero(D <= G)
        add(seen, D[q], np.ascontiguousarray(dets[q]), obs[q])
        n, shots = n + len(q), shots + 50000
    out = {}
    for a in sorted(bad):
        x, y = one * bad[a], seen[a] / shots
        out[a] = {"drawn": x, "counted": y, "errors": [bad[a], seen[a]], "deviation": (x - y) / math.hypot(x / math.sqrt(max(1, bad[a])), y / math.sqrt(max(1, seen[a])))}
    return dict(pt, G=G, runs=k, shots=shots, decoders=out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["test"]:
        test()
