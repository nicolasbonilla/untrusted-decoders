#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
device_learn.py -- the exact odds of the two answers for recorded runs of a processor, with a noise model that is learned from the events of the experiment itself.

No answer of a run is looked at before the end, and no run is decoded with a model that has seen its events: the runs are dealt into `folds` parts (2: even and odd numbers), and those of a part are decoded with what the
other parts tell.  For an experiment and one part:

  1. learn_noise.py fits the probabilities of all faults of the deposited list to the events of the other parts (faults that begin in the first two or in the last three layers have values of their own);
  2. the same fit takes in every pattern of events on four neighbouring checks and two layers (the checks around one data qubit), and keeps those that need more than `keep`: faults that no deposited model has;
  3. the noise of the machine moves while an experiment runs.  For every stretch of runs the values are fitted again, with weight 1 for the stretch, `everywhere` + (1 - `everywhere`) exp(-distance / `reach`) for the others;
  4. the values of the first and last layers, which every run shows only once, lean on a fit to the other experiments on the same qubits (file `prior`), as if that model had given `pseudo` runs.

Then: D and J of all runs with the deposited model (device_odds.py), J once more with the learned one (without the faults that matching does not know), and L with the learned one for the runs in which either J is at most
`inner`.  The runs are taken in `passes` rounds over all stretches, each a fair part, so that a run that ends early leaves a fair sample.

Not every pattern of step 2 is a fault.  A local fault upsets an even number of checks of one kind, except at a side of the code; a pattern with an odd number in the middle is a piece of something larger, and in the sum it
would be a side of its own, which makes chains across the code cheap.  At distance 5 these patterns made the odds worse than none at all (log, December 26, 2026).  decode: "even" takes only the patterns with an even number of
events of the kind that the bit is read from, "edge" also odd ones that contain a check at a side, "lines" none, "all" all (as in the first jobs).

With start "si" the deposited standard model takes the place of the deposited optimized one everywhere: nothing that anybody ever fitted to an answer is used, and if the fit forgets where it began, the result is the same.

readings: true, or {pack file: file of device_raw.py / make_readings.py}: what was read from every qubit takes part (readings.py): a wrong reading is more likely where 0 was read, by an amount that is learned for
every sensor from the same runs as the rates; in the last round also where a neighbour read 1 or 0 (neighbours, true).  The learned rates are then those of a check that is 0 as often as 1, and every run has its own prices for `this reading was wrong`.  rates "deposited": the deposited
probabilities instead of the learned ones, with the same relative change by the readings.  odd: only runs with odd numbers are decoded.

Job task, kind "device_learned": tag, start ("rl"), sources ["PATCH:BASIS:CYCLES"] or packs, stretches, everywhere, reach, keep, patterns (false: step 2 is left out), prior, pseudo, folds (2), halves [0, 1] (the parts to be decoded), decode ("all", "even", "edge" or "lines"), first, last (runs), inner, beyond,
widths, tol, sure, room, workers, limit_s, passes, model_only (true: stop after the fit).
Output <tag>_<pack>.npz as device_odds.py writes it, with J_learned (the joint doubt with the learned model), and <tag>_<pack>_noise.npz with the learned models.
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
import device_odds as DO                                                             # noqa: E402
import full_odds as FO                                                               # noqa: E402
import learn_noise as LN                                                             # noqa: E402
import noise_models as NM                                                            # noqa: E402
import readings as RD                                                                # noqa: E402


def tables(K, dets, rows, size=2500):
    """how often every pattern was seen in every window, for these runs"""
    for w in K.windows:
        w.N, w.seen = np.zeros(1 << w.n, dtype=np.uint32), 0
    for a in range(0, len(rows), size):
        K.data(dets[rows[a:a + size]])
    out = []
    for w in K.windows:
        k = np.flatnonzero(w.N)
        out.append((k.astype(np.int32), w.N[k].astype(np.float32), float(w.seen)))
    return out


def use(K, parts):
    """the windows of K hold the sum of these tables with their weights"""
    for i, w in enumerate(K.windows):
        w.N, w.seen = np.zeros(1 << w.n, dtype=np.float64), 0.0
        for T, weight in parts:
            if weight > 0:
                k, c, s = T[i]
                w.N[k] += weight * c
                w.seen += weight * s


def flips(P, K, new):
    """does a pattern of events flip the bit?  The answer of the joint doubt for the pattern alone, in the middle of the experiment"""
    last, at = K.S.last, {(int(s), int(t)): i for i, (s, t) in enumerate(zip(K.S.site, K.S.places[:, 2]))}
    X = np.zeros((len(new), len(K.S.places)), dtype=np.uint8)
    for i, sh in enumerate(new):
        for s, t in sh:
            X[i, at[(s, last // 2 + t)]] = 1
    D, J = P["odds"].doubts(X)
    return (J < 0).astype(int), np.abs(J), at


class Learned(object):
    """the noise of one experiment for one half of its runs"""

    def __init__(self, P, half, task, log=print):
        self.P, self.task, self.log, self.half = P, task, log, half
        places, text, dets = P["places"], P["text"], P["dets"]
        n, B = len(dets), int(task.get("stretches", 25))
        other = np.arange(n)[np.arange(n) % int(task.get("folds", 2)) != half]
        self.edges = np.linspace(0, n, B + 1).astype(int)
        t0 = time.time()
        K = self.K = LN.Learner(places, text, threads=int(task.get("threads", 4)))
        T = [tables(K, dets, other[(other >= a) & (other < b)]) for a, b in zip(self.edges[:-1], self.edges[1:])]
        prior = self.prior(K)
        x0 = K.theta0.copy()
        if prior is not None:
            x0 = np.where(np.isfinite(prior), prior, x0)
        use(K, [(t, 1.0) for t in T])
        total = sum(w.seen for w in K.windows)
        first = K.value(K.theta0, slope=False)[0] / total
        A = K.fit(x0, steps=int(task.get("steps", 70)), show=0, log=log)
        val = {"plain": K.value(A, slope=False)[0] / total - first}
        n0, self.new = len(K.classes), []
        if task.get("patterns", True):
            new = K.around()
            K.extend(new)
            X = K.fit(np.concatenate([A, np.full(len(new), 2e-6)]), steps=int(task.get("steps_more", 100)), show=0, log=log)
            ok = np.concatenate([np.ones(n0, dtype=bool), X[n0:] / 2 > float(task.get("keep", 3e-5))])
            self.new = [new[i] for i in np.flatnonzero(ok[n0:])]
            K = self.K = LN.Learner(places, text, threads=K.threads)
            K.extend(self.new)
            use(K, [(t, 1.0) for t in T])
            A = K.fit(X[ok], steps=int(task.get("steps_again", 40)), show=0, log=log)
            val["with %d patterns" % len(self.new)] = K.value(A, slope=False)[0] / total - first
        self.all = A
        self.ends(A, x0, other)
        self.s, self.cross = None, []
        if P.get("readings") is not None:
            self.values(other)
        lam, tau = float(task.get("everywhere", 0.02)), float(task.get("reach", 1.0))
        self.theta = []
        for q in range(B):
            f = [lam + (1 - lam) * (math.exp(-abs(p - q) / tau) if tau > 0 else float(p == q)) for p in range(B)]
            if B > 1:
                use(K, list(zip(T, f)))
                th = K.fit(A, steps=int(task.get("steps_stretch", 25)), show=0, log=lambda x: None)
            else:
                th = A
            if self.s is not None:                                                    # the rates of a check that is 0 as often as 1
                n_ = np.array([v[0] for v in self.signs]) * np.array(f)
                th = self.free(th, sum(a * v[1] for a, v in zip(n_, self.signs)) / n_.sum())
            self.theta.append(self.with_ends(th))
        self.flip, sure, self.at = flips(P, K, self.new) if self.new else (np.zeros(0, int), np.zeros(0), None)
        self.sure, self.gain = sure, val
        log("  half %d: %d + %d faults in the middle of a layer; ln P for a window above the deposited model: %s; joint doubt of the new patterns at least %.1f; %.0f s" % (
            half, sum(g[0] == "middle" for _s, g in K.classes[:n0]), len(self.new), ", ".join("%s %.5f" % kv for kv in val.items()), sure.min() if len(sure) else 0, time.time() - t0))

    def values(self, other):
        """the readings: by how much a sensor errs more often if the value is 1 (readings.py), and the rates learned so far without the part that comes from the values in these runs"""
        P, K, S = self.P, self.K, self.K.S
        R, M, block, xy = P["readings"]
        self.cross = RD.neighbours(R, P["dets"][other], M[other], block[other], xy) if self.task.get("neighbours", True) else []
        self.s, self.s_info = RD.learn(R, P["dets"][other], M[other], block[other], by=float(self.task.get("by", 3e-3)), cross=self.cross)
        self.time = {}                                                                # class -> the readings that it stands for
        for k in np.flatnonzero(~R.final):
            q = S.places[list(R.of[k])]
            t0 = int(q[:, 2].min())
            sh = tuple(sorted((int(S.site[i]), int(S.places[i, 2]) - t0) for i in R.of[k]))
            tag = ("first", t0) if t0 < K.head else ("last", t0 - S.last) if t0 > S.last - K.tail - 1 else ("middle",)
            if (sh, tag) in K.at:
                self.time.setdefault(K.at[(sh, tag)], []).append(int(k))
        rows = [other[(other >= a) & (other < b)] for a, b in zip(self.edges[:-1], self.edges[1:])]
        self.signs = [(len(r), RD.signs(M[r])) for r in rows]
        mean = sum(n * v for n, v in self.signs) / len(other)
        self.all, self.last_first = self.free(self.all, mean), self.free(self.last_first, mean)

    def free(self, x, sign):
        x = x.copy()
        for j, ks in self.time.items():
            p = (1 - math.exp(-x[j])) / 2
            x[j] = -math.log(1 - 2 * max(p - float(np.mean(self.s[ks] * sign[ks])), 0.1 * p))
        return x

    def prior(self, K):
        f = self.task.get("prior")
        if not f:
            return None
        z = json.loads(bytes(np.load(DO_find(f), allow_pickle=False)[self.P["name"]]).decode("utf-8"))
        x = np.full(len(K.classes), np.nan)
        for sh, tag, v in z:
            i = K.at.get((tuple(tuple(int(b) for b in a) for a in sh), tuple(tag)))
            if i is not None:
                x[i] = v
        return x

    def ends(self, A, x0, other):
        """the faults of the first and last layers, everything else fixed"""
        P, K = self.P, self.K
        Q = LN.Learner(P["places"], P["text"], what=("first", "last"), shapes=(), ends=((3, 3, 2),), threads=K.threads)
        Q.extend(self.new)
        assert Q.classes == K.classes
        T = tables(Q, P["dets"], other)
        use(Q, [(T, 1.0)])
        x = np.where([g[0] == "middle" for _s, g in Q.classes], A, np.concatenate([x0, np.zeros(len(A) - len(x0))]))
        pseudo = float(self.task.get("pseudo", 0)) if self.task.get("prior") else 0.0
        if pseudo > 0:
            for i, w in enumerate(Q.windows):
                w.N += pseudo * Q.expect(x, i)
                w.seen += pseudo
        self.last_first = Q.fit(x, steps=int(self.task.get("steps_ends", 60)), show=0, log=self.log, seen=np.array([g[0] != "middle" for _s, g in Q.classes]))
        self.same = {}                                                                # an end fault moves with the fault of the middle that has the same shape
        for i, (sh, g) in enumerate(K.classes):
            if g[0] != "middle" and (sh, ("middle",)) in K.at:
                self.same[i] = K.at[(sh, ("middle",))]

    def with_ends(self, th):
        x = np.where([g[0] == "middle" for _s, g in self.K.classes], th, self.last_first)
        for i, j in self.same.items():
            if self.all[j] > 2e-5:
                x[i] = self.last_first[i] * min(max(th[j] / self.all[j], 0.2), 5.0)
        return x

    def model(self, q):
        """probabilities of the lines of the deposited text, and the faults that it does not have"""
        th, K = self.theta[q], self.K
        p = (1 - np.exp(-np.maximum(th, 1e-8))) / 2
        lines, extra, last = p[np.array(K.lines)], [], K.S.last
        for sh, f, J in zip(self.new, self.flip, self.sure):
            x, other = p[K.at[(sh, ("middle",))]], 1 / (1 + math.exp(min(J, 50.0)))   # what upsets an odd number of checks far from the boundary is no single fault that the circuit knows: both answers get their share
            if x > 2e-6:
                for t0 in range(K.head, last - K.tail):
                    events = [self.at[(s, t0 + t)] for s, t in sh]
                    extra.append((float(x * (1 - other)), events, int(f)))
                    if other > 0.003:
                        extra.append((float(x * other), events, 1 - int(f)))
        return lines, extra


def whole(P, extra, what):
    """the patterns that can be whole faults"""
    if what in ("all", "lines"):
        return list(extra) if what == "all" else []
    M = P["model"]
    bit = np.asarray(M.graph.detectors)
    kind, side = set(int(i) for i in bit), set(int(bit[min(a, b)]) for a, b in zip(M.u, M.v) if max(a, b) >= M.n)
    odd = lambda s: sum(int(i) in kind for i in s) % 2                                # noqa: E731
    return [x for x in extra if not odd(x[1]) or (what == "edge" and any(int(i) in side for i in x[1]))]


def deposited(P, lines, s, cross):
    """the deposited probabilities, and s and c for them: the same share of the probability as with the learned ones"""
    F = NM.faults(P["text"])
    old = np.array([x[0] for x in F])
    if s is None:
        return old, None, cross
    R, of, by = P["readings"][0], {}, np.zeros(len(s))
    for i, (_p, d, l) in enumerate(F):
        of.setdefault((tuple(d), l), []).append(i)
    for k in range(R.num):
        i = of.get((R.of[k], int(R.flips[k])))
        if i:
            by[k] = old[i].sum() / max(lines[i].sum(), 1e-9)
    cross = np.array(cross, dtype=float).reshape(-1, 4)
    if len(cross):
        cross[:, 2] *= by[cross[:, 0].astype(int)]
    return old, s * by, cross


def DO_find(name):
    if os.path.exists(name):
        return name
    if os.path.exists(os.path.join(HERE, name)):
        return os.path.join(HERE, name)
    import device_proof as DP
    return DP.find(name)


def _joint(a):
    """the joint doubt of these runs with a learned model"""
    path, file, rows = a
    z = np.load(path, allow_pickle=False)
    n = int(json.loads(bytes(z["metadata"]).decode("utf-8"))["shots"])
    O = DO.Odds.__new__(DO.Odds)
    m = np.load(file, allow_pickle=False)
    O.M = DO.Device(NM.write(bytes(z["dem_" + str(m["start"])]).decode("utf-8"), m["lines"]), z["places"])
    O.gap, O.joint = DO.QG.Gap(O.M), DO.IN.Inner(O.M)
    return rows, O.doubts(np.unpackbits(z["detection_events"].reshape(n, -1)[rows], axis=1, bitorder="little")[:, :len(z["places"])])[1]


def _work(a):
    path, file, rows, widths, tol, most, end, sure = a[:8]
    raw_file = a[8] if len(a) > 8 else None
    global _HERE, _READ
    if time.time() > end:
        return rows, None
    if "_HERE" not in globals() or _HERE[0] != file:
        if "_HERE" not in globals() or _HERE[1] != path:
            z = np.load(path, allow_pickle=False)
            n = int(json.loads(bytes(z["metadata"]).decode("utf-8"))["shots"])
            base = (path, {k: bytes(z["dem_" + k]).decode("utf-8") for k in ("rl", "si")}, z["places"], z["detection_events"].reshape(n, -1))
        else:
            base = _HERE[1:5]
        m = np.load(file, allow_pickle=False)
        extra = [(float(p), s[s >= 0], int(f)) for p, s, f in zip(m["extra_p"], m["extra_events"], m["extra_flip"])]
        M = DO.Device(NM.write(base[1][str(m["start"])], m["lines"]), base[2], extra)
        F = FO.Full(M, {"code": "device"}, by_round=True)
        F.programme = True
        _HERE = (file,) + base + (F, (m["read_s"], m["read_cross"]) if "read_s" in m.files else None)
        if raw_file:
            if "_READ" not in globals() or _READ[0] != raw_file:
                w = np.load(raw_file, allow_pickle=False)
                R = RD.Record(bytes(w["circuit"]).decode("utf-8"))
                _READ = (raw_file, R, np.asarray(w["measurements"]).reshape(len(base[3]), -1), RD.faults(R, F))
    F, places, raw = _HERE[5], _HERE[3], _HERE[4]
    dets, own = np.unpackbits(raw[rows], axis=1, bitorder="little")[:, :len(places)], None
    if raw_file:
        own = RD.weights(F, _READ[3], _HERE[6][0], np.unpackbits(_READ[2][rows], axis=1, bitorder="little")[:, :_READ[1].num], _HERE[6][1])
    L, err, last = F.limit(dets, widths=widths, tol=tol, most=most, near=None, sure=sure, own=own)
    return rows, (L, err, last)


def run(job, task, out_dir, log=print):
    t0 = time.time()
    end, res = t0 + float(task.get("limit_s", 1e9)), []
    work = os.path.join(out_dir, "models") if task.get("keep_models") else os.path.join(os.environ.get("TMPDIR", "/tmp"), "models_%s" % task["tag"])
    os.makedirs(work, exist_ok=True)
    for source in task.get("packs", []) + task.get("sources", []):
        path = source
        if not os.path.exists(path):
            import device_proof as DP
            path = DO_find(source) if source in task.get("packs", []) else DP.device_file(source, log)
        name = os.path.splitext(os.path.basename(path))[0]
        if time.time() > end:
            log("%s: no time left" % name)
            continue
        z = np.load(path, allow_pickle=False)
        start = task.get("start", "rl")
        P = DO.pack(path, start)
        P["places"], P["text"], P["name"] = z["places"], bytes(z["dem_" + start]).decode("utf-8"), name[4:]
        n = P["meta"]["shots"]
        P["odds"] = DO.Odds(P["model"])
        D, J = P["odds"].doubts(P["dets"])
        raw_file = None
        if task.get("readings"):
            raw_file = DO_find(os.path.join(os.path.dirname(path), os.path.basename(path).replace("dev_", "raw_", 1)) if task["readings"] is True else task["readings"][os.path.basename(path)])
            w = np.load(raw_file, allow_pickle=False)
            R = RD.Record(bytes(w["circuit"]).decode("utf-8"))
            P["readings"] = (R, RD.bits(w, n)[:, :R.num], RD.blocks(w, n), RD.places(bytes(w["circuit"]).decode("utf-8")))
        log("%s: %d runs, doubts after %.0f s" % (name, n, time.time() - t0))
        files, noise = {}, {}
        for h in task.get("halves", [0, 1]):
            N = Learned(P, h, task, log)
            for q in range(len(N.theta)):
                lines, extra = N.model(q)
                extra, s, cross = whole(P, extra, task.get("decode", "all")), N.s, np.array(N.cross, dtype=float).reshape(-1, 4)
                if task.get("rates") == "deposited":                                  # the deposited probabilities; a wrong reading is more or less likely by the same factor as in the learned model
                    lines, s, cross = deposited(P, lines, s, cross)
                    extra = []
                events = np.full((len(extra), 8), -1, dtype=np.int64)
                for i, (_p, ev, _f) in enumerate(extra):
                    events[i, :len(ev)] = ev
                files[h, q] = os.path.join(work, "%s_h%d_q%02d.npz" % (name, h, q))
                np.savez(files[h, q], start=start, lines=lines, extra_p=np.array([x[0] for x in extra]), extra_events=events, extra_flip=np.array([x[2] for x in extra], dtype=np.int64),
                         **({"read_s": s, "read_cross": cross} if s is not None else {}))
            noise["theta_h%d" % h] = np.array(N.theta, dtype=np.float32)
            noise["classes_h%d" % h] = np.frombuffer(json.dumps([[list(map(list, sh)), list(g)] for sh, g in N.K.classes]).encode("utf-8"), dtype=np.uint8)
            noise["all_h%d" % h], noise["ends_h%d" % h] = np.array(N.all, dtype=np.float32), np.array(N.last_first, dtype=np.float32)
            noise["gain_h%d" % h] = np.frombuffer(json.dumps(N.gain).encode("utf-8"), dtype=np.uint8)
            noise["flip_h%d" % h], noise["edges"], noise["sites"] = np.asarray(N.flip), N.edges, np.array(N.K.S.sites)
            if N.s is not None:
                noise["read_s_h%d" % h], noise["read_cross_h%d" % h] = N.s, np.array(N.cross, dtype=float).reshape(-1, 4)
        np.savez_compressed(os.path.join(out_dir, "%s_%s_noise.npz" % (task["tag"], name)), **noise)
        log("%s: the noise is learned, %.0f s" % (name, time.time() - t0))
        if task.get("model_only"):
            continue
        half, edges = np.arange(n) % int(task.get("folds", 2)), N.edges
        stretch = np.searchsorted(edges, np.arange(n), side="right") - 1
        rng = np.random.default_rng(int(task.get("seed", 1)))
        mine = np.isin(half, task.get("halves", [0, 1])) & (np.arange(n) >= int(task.get("first", 0))) & (np.arange(n) < int(task.get("last", n)))
        if task.get("odd"):                                                           # the runs for which others published their errors
            mine &= np.arange(n) % 2 == 1
        J2 = np.full(n, np.nan)
        with mp.get_context("spawn").Pool(int(task.get("workers", 4))) as pool:
            for k, x in pool.imap_unordered(_joint, [(path, files[h, q], np.flatnonzero(mine & (half == h) & (stretch == q))) for h, q in files]):
                J2[k] = x
        log("%s: joint doubts with the learned noise, %.0f s; errors of their sign %d, with the deposited noise %d" % (
            name, time.time() - t0, ((J2[mine] < 0) != (P["truth"][mine] == 1)).sum(), ((J[mine] < 0) != (P["truth"][mine] == 1)).sum()))
        on = mine & ((np.minimum(np.abs(J), np.abs(J2)) <= task.get("inner", 6.0)) | (rng.random(n) < task.get("beyond", 0.0)))
        share = float(task.get("share", 1.0))                                         # a part of the runs, if there is no time for all
        on &= rng.random(n) < share
        size, todo = int(task.get("size", 8)), []
        K = {f: rng.permutation(np.flatnonzero(on & (half == f[0]) & (stretch == f[1]))) for f in files}
        passes = int(task.get("passes", 4))
        for p in range(passes):
            for f in files:
                k = K[f][p::passes]
                todo += [(path, files[f], k[i:i + size], tuple(task.get("widths", (9.0, 11.0, 13.0))), task.get("tol", 0.2), 1 << int(task.get("room", 19)), end, task.get("sure", 1.0), raw_file) for i in range(0, len(k), size)]
        L, err, last = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n)
        done, shown = 0, time.time()

        def save():
            np.savez_compressed(os.path.join(out_dir, "%s_%s.npz" % (task["tag"], name)), run=np.arange(n)[mine], truth=P["truth"][mine], D=D[mine].astype(np.float32), J=J[mine].astype(np.float32),
                                J_learned=J2[mine].astype(np.float32), L=L[mine].astype(np.float32), err=err[mine].astype(np.float32), width=last[mine].astype(np.float32), chosen=on[mine], meta=np.array(json.dumps(P["meta"])),
                                **{"pred_" + k: v[mine] for k, v in P["answers"].items()})
        with mp.get_context("spawn").Pool(int(task.get("workers", 4))) as pool:
            for r, x in pool.imap_unordered(_work, todo):
                if x is None:
                    continue
                L[r], err[r], last[r] = x
                done += len(r)
                if time.time() - shown > 600:
                    shown = time.time()
                    save()
                    log("  %s: %d of %d runs, %.0f s" % (name, done, on.sum(), time.time() - t0))
        save()
        X = np.where(np.isnan(L), J2, L)[mine]
        truth = P["truth"][mine]
        wrong = lambda y: int(((y < 0) != (truth == 1)).sum())                        # noqa: E731
        got = ~np.isnan(L[mine])
        res.append({"pack": name, "runs": int(mine.sum()), "chosen": int(on.sum()), "with the odds": int(got.sum()), "seconds": time.time() - t0, "matching": wrong(D[mine]), "joint": wrong(J[mine]), "joint, learned": wrong(J2[mine]), "odds": wrong(X),
                    "deposited": {k: int((v[mine] != truth).sum()) for k, v in P["answers"].items()}})
        log("%s: %d runs, %d of %d with the odds, %.0f s; errors: matching %d, sign of J %d, sign of the odds (J beyond) %d; deposited: %s" % (
            name, mine.sum(), got.sum(), on.sum(), time.time() - t0, wrong(D[mine]), wrong(J[mine]), wrong(X), ", ".join("%s %d" % (k, int((v[mine] != truth).sum())) for k, v in P["answers"].items())))
        for q in files.values():
            if not task.get("keep_models"):
                os.remove(q)
    return {"tag": task["tag"], "packs": res}


if __name__ == "__main__":
    task = json.loads(sys.argv[1])
    os.makedirs(sys.argv[2], exist_ok=True)
    print(json.dumps(run({}, task, sys.argv[2]), indent=1))
