#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
share.py -- how often the best possible decoder errs, measured on the runs that matching gets wrong.

For the events s of a run let P0(s), P1(s) be the probabilities of s together with either value of the bit.  The best decoder errs with the probability  sum over s of min(P0, P1), and matching, whose answer is
a(s), with the sum of P_{1-a}(s).  So

    P(best) / P(matching) = mean of min(1, e^L) over the runs that matching gets wrong,          L = ln P_a(s) - ln P_{1-a}(s): the odds for the answer of matching, from all explanations (full_odds.py).

No margin cuts anything off, no run that matching gets right is needed, and a run whose odds are clear in either way hardly adds scatter.  Three ways to such runs, and one to a test:

"count"    the sampler of the circuit; matching decodes everything and only its errors get their odds.
"draw"     the exact draws of exact_draw.py with the margin 0: runs with D <= 0, D the doubt with the sign of the truth.  These are the errors of matching, drawn from their exact law at any error rate, and the ties
           (D = 0), of which matching gets one half wrong: they count 1/2 for matching and 1 / (1 + e^|L|) for the best decoder.
"ladder"   the sets of faults of ladder.py, for errors that are too rare to be counted.  Rung t holds a set with the probability of the noise times exp(-t D), D the signed doubt: above 0 if matching is right.
           With D0 = D for the answer 0 and -D for the answer 1, a list of events s is seen there with a probability proportional to  g(s) = P0 e^(-t D0) + P1 e^(t D0),  so that for every decoder
               P(errors) = Z_t x mean of (P of the answer it does not give) / g ,
           and Z_t is the same for all of them.  Both halves of the ladder's runs count, those that matching gets right and those that it gets wrong.  A set of the ladder says which edges of the graph of the bit have
           a fault; the elementary faults of the circuit behind them, and all those that this graph does not see, are drawn from their exact law given these edges (drawn_decoders.Whole).

"judge"    a test of L itself: ordinary runs that are chosen by their record alone, |D| <= "outer" and |J| <= "inner", whoever is right.  If L is right, the bit is 0 in the share 1 / (1 + e^-L) of them.

The sweep of L has a width; it is made wider until two widths agree, but a run whose odds are plain at the first width (|L| above `sure`) stops there, except for a share `again` of them, which show what the others lose.
L is dear (seconds in large codes) and mostly plain: in most errors of matching the other kind of events settles the answer.  So every run first gets J, the difference of the joint weights of the two answers (inner.py,
a few ms), and L only with a chance q that is 1 where it is open what L will say (times `eager`) and falls to `floor` where it is not.  With f the summand of an average, taken with J, the sum of  f(J) + [f(L) - f(J)] / q  over the
runs with L has the right mean whatever q is, and a second term of the same kind carries it from the first width to the last.

The numbers for one round of a long memory: 1 - 2 E(n) = A (1 - 2 e)^n for n rounds, so two lengths give e without the ends.  In a ladder one length is enough: every run has the mean round of its critical path (the
edges in which the lightest explanations of the two answers differ, "when"), and the errors of the middle are told from those of the ends (processors/share_read.py).

    python share.py try '{"code": "si1000", "d": 5, "T": 16, "basis": "Z", "p": 0.0015, "from": "count", "block": 20000}'
"fair": {"width", "tube", "slope", "reach", "goal", "times", "steps", "long": {...}, "check": share, "first": width}: L from fair_sweep.py, whose cut has no systematic error, instead of the sweeps with growing width;
"check": share of the runs that also get the calculation "long"; "first": the old sweep at this width comes first, and the new ones only where it lost an answer and in a share "again" of the others.

Job task, kind "share": tag, workers, seed, points {"code", "d", "T", "basis", "p", "unit", "from", "limit_s", "sure", "more", "near", "widths", "tol", "correlated", "floor", "eager", "again"} and for "count" "block" (runs of one piece),
"most" (errors of matching), for "draw" "pairs" (draws of one piece) and "tilts", for "ladder" "tilts", "ladders", "burn", "every" (steps between two looks), "low" (least tilt that is used), "part" (share of the time for the odds).  Output: <tag>_share.json and, for
every point, <tag>_share_<number>.npz with D0, J, L at the first and the last width (nan: not asked), 1 / q, the weight of the second step, the tilt, the unit (piece or ladder), the mean round of the critical path and the answers of every run.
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
import drawn_decoders as DD                                                          # noqa: E402
import exact_draw as ED                                                              # noqa: E402
import fair_sweep as FS                                                              # noqa: E402
import full_odds as FO                                                               # noqa: E402
import inner as IN                                                                   # noqa: E402
import ladder as LA                                                                  # noqa: E402

MODEL = ("code", "d", "m", "T", "basis", "p", "unit", "ends")
KEPT = ("D", "J", "first", "L", "weight", "weight2", "tilt", "unit", "when", "matching", "bit", "with")
MORE = ("sweeps", "check", "events")                                                  # with "fair": ln of the sums of the two answers from every sweep, the same from a longer calculation for some runs, and the events
_K = {}


class Tools(object):
    def __init__(self, pt):
        self.M = M = LA.Model(pt) if pt["from"] == "ladder" else ED.Exact(pt)
        n = pt["T"] if pt["code"] == "ours" else pt["T"] - 1
        self.odds = FO.Full(M, pt, by_round=pt.get("by_round", n > 1.4 * pt["d"]))
        self.odds.programme = True                                                   # prices from a linear programme: without it a sweep of a large code can lose the right states
        self.kw = dict(sure=pt.get("sure", 3.0), more=pt.get("more", 10.0), near=tuple(pt.get("near", (2.1, 2.1))), widths=tuple(pt.get("widths", (7.0, 9.0, 11.0, 13.0))), tol=pt.get("tol", 0.3), most=1 << 19)
        self.both = DD.Classical(M.circuit)                                          # matching without and with correlations, on the model of the circuit
        self.whole = DD.Whole(M) if pt["from"] != "count" else None
        self.draws = ED.Draw(M, 0.0, 0, tuple(pt.get("tilts", (0.32, 0.36, 0.40, 0.44)))) if pt["from"] == "draw" else None
        self.joint = IN.Inner(M)
        self.floor, self.eager, self.again = pt.get("floor", 0.02), pt.get("eager", 1.5), pt.get("again", 0.1)
        self.fair, self.times = pt.get("fair"), 0                                    # the sums without a cut that loses anything (fair_sweep.py): settings of its sweeps, "long": those of the calculation that checks it
        self.kept = {}
        at = np.append(self.odds.at_[M.graph.detectors, 2], [np.nan, np.nan])         # rounds of the detectors of the graph; the two sides have none
        self.round = np.nanmean(np.stack([at[M.u], at[M.v]]), axis=0)                 # of its edges

    def critical(self, dets):
        """for the events of runs: the doubt with the sign of the bit 0, and the mean round of the edges in which the lightest explanations of the two answers differ"""
        A, B, _O, flip = self.odds.start(dets)
        r, e = np.nonzero(A != B)
        when = np.bincount(r, weights=self.round[e], minlength=len(dets)) / np.maximum(1, np.bincount(r, minlength=len(dets)))
        D = np.where(flip == 0, 1, -1) * (B.astype(float) @ self.M.w - A.astype(float) @ self.M.w)
        return np.where(np.abs(D) < 1e-9, 0.0, D), when

    def look(self, dets, D, tilt, rng):
        """for the bit 0: J, L at the first width of the sweep and at the last one (nan: not asked), 1 / q, and the weight of the step from the first width to the last (0: not made).  D: the doubt with the sign of the bit 0"""
        g, n = self.M.graph, len(dets)
        self.kept = {}                                                               # not those of the piece before
        if n == 0:
            return tuple(np.zeros(0) for _ in range(5))
        side = ((dets[:, g.detectors] @ g.parity) & 1).astype(np.int64)              # the parity of the faults at side 1 if the bit is 0
        J = self.joint.joint(dets, side, D)[0]
        m, t = np.where(D >= 0, J, -J), tilt * np.abs(D)                              # for the answer of matching
        # q goes with the scatter of the summand: L is m - 2.5 +- 3 in the errors of matching (law-lib-2), so it is largest for m between -0.5 and 3.5 and falls by a factor e for every 2.5 beyond; e^-t: the weight in a ladder
        far = np.where(D == 0, np.abs(J), np.abs(m - 1.5))                            # at a tie the summand is 1 / (1 + e^|L|)
        q = np.clip(self.eager * np.exp(-0.4 * np.maximum(0, far - 2)) * 2 / (np.exp(t) + np.exp(-t)), self.floor, 1.0)
        on = np.flatnonzero(rng.random(n) < q)
        L, L1, w, w2 = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n), np.zeros(n)
        if self.fair:
            kw, long_ = {k: v for k, v in self.fair.items() if k not in ("long", "first", "check")}, self.fair["long"]
            near = {"near": self.kw["near"], "more": self.kw["more"]}
            one, two, a = np.full((n, kw["times"], 2), np.nan), np.full((n, long_["times"], 2), np.nan), on
            if len(on):
                w[on] = 1 / q[on]
                if "first" in self.fair:                                             # the old sweep at one width first; where it lost an answer the new ones follow, of the others only a share `again`
                    L[on] = L1[on] = self.odds.limit(np.ascontiguousarray(dets[on]), again=np.zeros(len(on), dtype=bool), sure=0.0, widths=(self.fair["first"],), near=near["near"], more=near["more"], most=1 << 19)[0]
                    p = np.where(np.isfinite(L1[on]), self.again, 1.0)
                    s = rng.random(len(on)) < p
                    a, w2[on] = on[s], s / p
                if len(a):
                    one[a] = FS.fair(self.odds, np.ascontiguousarray(dets[a]), seed=int(rng.integers(1 << 40)), **near, **kw)[0]
                    z = FS.ln_mean(one[a], axis=1)
                    L[a] = z[:, 0] - z[:, 1]
                    if "first" not in self.fair:
                        L1[a] = L[a]
                    b = a[rng.random(len(a)) < self.fair.get("check", 0.1)]
                    if len(b):
                        two[b] = FS.fair(self.odds, np.ascontiguousarray(dets[b]), seed=int(rng.integers(1 << 40)), **dict(near, **long_))[0]      # "long" can also ask for a larger part of the circuit
            self.kept = {"sweeps": one, "check": two, "events": np.packbits(dets, axis=1, bitorder="little")}
            return J, L1, L, w, w2
        if len(on):
            again = rng.random(len(on)) < self.again
            L[on] = self.odds.limit(np.ascontiguousarray(dets[on]), again=again, **self.kw)[0]
            L1[on] = self.odds.first
            w[on] = 1 / q[on]
            w2[on] = np.where(np.abs(L1[on]) > self.kw["sure"], again / self.again, 1.0)
        return J, L1, L, w, w2


def tools(pt):
    key = json.dumps({k: v for k, v in pt.items() if k in MODEL + ("from", "sure", "more", "near", "widths", "tol", "floor", "eager", "again", "by_round", "fair")}, sort_keys=True)
    if key not in _K:
        _K.clear()
        _K[key] = Tools(pt)
    return _K[key]


def _count(a):
    pt, seed = a
    A, t = tools(pt), time.time()
    bits, obs = A.M.circuit.compile_detector_sampler(seed=seed).sample(pt["block"], separate_observables=True, bit_packed=True)     # eight events in a byte: long memories of large codes
    obs = np.asarray(obs, dtype=np.uint8)[:, 0] & 1
    a = np.asarray(A.both.plain.decode_batch(bits, bit_packed_shots=True), dtype=np.uint8)[:, 0]
    k = np.flatnonzero(a != obs)
    every = bool(pt.get("correlated"))
    c = np.asarray(A.both.corr.decode_batch(bits if every else bits[k], enable_correlations=True, bit_packed_shots=True), dtype=np.uint8)[:, 0] if len(k) or every else np.zeros(0, dtype=np.uint8)
    dets = np.ascontiguousarray(np.unpackbits(bits[k], axis=1, count=A.M.circuit.num_detectors, bitorder="little"))
    t1 = time.time()
    D, when = A.critical(dets) if len(k) else (np.zeros(0), np.zeros(0))
    D = np.where(np.abs(D) < 1e-9, 0.0, np.abs(D)) * np.where(a[k] == 0, 1, -1)       # the answer is that of the program; only at ties could the sign differ
    J, L1, L, w, w2 = A.look(dets, D, 0.0, np.random.default_rng(seed + (1 << 40)))
    return {"runs": pt["block"], "wrong": len(k), "correlated": int((c != obs).sum()) if every else None, "D": D, "J": J, "first": L1, "L": L, "weight": w, "weight2": w2, "tilt": np.zeros(len(k)), "unit": np.zeros(len(k), dtype=np.int64),
            "when": when, "matching": a[k], "bit": obs[k], "with": c[k] if every else c, "seconds": [t1 - t, time.time() - t1], **A.kept}


def _judged(a):
    """ordinary runs that are in doubt, chosen by their record and not by who is right"""
    pt, seed = a
    A, t = tools(pt), time.time()
    bits, obs = A.M.circuit.compile_detector_sampler(seed=seed).sample(pt["block"], separate_observables=True)
    dets, obs = np.ascontiguousarray(bits.astype(np.uint8)), np.asarray(obs, dtype=np.uint8)[:, 0]
    D, when = A.critical(dets)
    failed = lambda x, o: 1.0 * (((x > 0) & (o == 1)) | ((x < 0) & (o == 0))) + 0.5 * (np.abs(x) < 1e-9)          # a gap for the bit 0 against the true bit; a tie counts half
    far = failed(D, obs)
    k = np.flatnonzero(np.abs(D) <= pt["outer"])
    tally = [float(far.sum()), float(far.sum() - far[k].sum())]                      # errors of matching in all runs, and where its gap is above "outer"
    dets, D, when, obs, g = np.ascontiguousarray(dets[k]), D[k], when[k], obs[k], A.M.graph
    J = A.joint.joint(dets, ((dets[:, g.detectors] @ g.parity) & 1).astype(np.int64), D)[0] if len(k) else np.zeros(0)
    mid = failed(J, obs) * (np.abs(J) > pt["inner"])
    tally += [float(mid.sum()), float(len(k))]                                       # errors of the sign of J where |J| is above "inner", and the runs that got J
    k = np.flatnonzero(np.abs(J) <= pt["inner"])
    dets, D, when, obs, J, t1 = np.ascontiguousarray(dets[k]), D[k], when[k], obs[k], J[k], time.time()
    c = np.asarray(A.both(dets)["correlated"], dtype=np.uint8) if len(k) else np.zeros(0, dtype=np.uint8)
    floor, A.floor = A.floor, 1.0                                                    # every one of them gets L
    J, L1, L, w, w2 = A.look(dets, D, 0.0, np.random.default_rng(seed + (1 << 40)))
    A.floor = floor
    return {"runs": pt["block"], "tally": tally, "D": D, "J": J, "first": L1, "L": L, "weight": w, "weight2": w2, "tilt": np.zeros(len(k)), "unit": np.zeros(len(k), dtype=np.int64), "when": when,
            "matching": np.where(D == 0, 2, np.where(D > 0, 0, 1)), "bit": obs, "with": c, "seconds": [t1 - t, time.time() - t1], **A.kept}


def _drawn(a):
    """errors of matching, and ties, from their exact law"""
    pt, seed = a
    A, t = tools(pt), time.time()
    X = A.draws
    X.rng, X.pairs, X.runs, X.kept = np.random.default_rng(seed), 0, 0, 0
    fr, fe, D, S = X.some(pt["pairs"])
    n = len(D)
    out = {"pairs": X.pairs, "scale": X.walks.scale, "unit": np.zeros(n, dtype=np.int64), "tilt": np.zeros(n)}
    if n == 0:
        return {**out, **{k: np.zeros(0) for k in KEPT if k not in out}, "seconds": [time.time() - t, 0.0]}
    r, i = A.whole.complete(fr, fe, n, X.rng)
    dets, obs = A.whole.events(r, i, n)
    dets = np.ascontiguousarray(dets)
    if (dets[:, A.M.graph.detectors] != S[:, :-1]).any():
        raise SystemExit("the completed run does not have the events of the drawn one: stop")
    c = A.both(dets)["correlated"]
    t1 = time.time()
    D0, when = A.critical(dets)
    D = np.where(obs == 0, D, -D)                                                    # with the sign of the bit 0
    if np.abs(D0 - D).max() > 1e-6:
        raise SystemExit("two ways to the doubt do not agree: stop")
    J, L1, L, w, w2 = A.look(dets, D, 0.0, X.rng)
    a = np.where(D == 0, 2, np.where(D > 0, 0, 1))                                   # 2: a tie, matching has no answer
    return {**out, "D": D, "J": J, "first": L1, "L": L, "weight": w, "weight2": w2, "when": when, "matching": a, "bit": obs, "with": c, "seconds": [t1 - t, time.time() - t1]}


def _climb(a):
    pt, seed, limit = a
    t0, A, rng = time.time(), tools(pt), np.random.default_rng(seed)
    B = LA.Ladder(A.M, pt["tilts"], pt["ladders"], pt["ladders"], rng)                # every ladder is a group of its own
    B.go(0, pt["burn"])
    B.heat = 1.0
    out, clock, s = {k: [] for k in KEPT}, [0.0, 0.0], 0
    use, turn, n = [k for k in range(B.K) if B.t[k] >= pt["low"] - 1e-9], 0, A.M.n
    while time.time() - t0 < limit:
        t = time.time()
        for _ in range(pt["every"]):                                                 # the same order of steps as in Ladder.go
            if s % B.hold == 0:
                B.turn()
            B.step()
            if s % B.fresh == 0:
                B.renew(B.lab[:, 0].copy())
                B.count(0, 1)
            if s % B.swap == 0:
                B.exchange((s // B.swap) % 2)
            if s % B.look == 0:
                B.count(1, B.K)
            s += 1
        clock[0] += time.time() - t
        if clock[1] > pt["part"] / (1 - pt["part"]) * clock[0]:
            continue
        t = time.time()
        rung = use[turn % len(use)]                                                  # one rung after the other, all ladders of it
        turn += 1
        rows = B.lab[:, rung]
        fr, fe = np.nonzero(B.F[rows])
        r, i = A.whole.complete(fr, fe, len(rows), rng)
        dets, obs = A.whole.events(r, i, len(rows))
        dets = np.ascontiguousarray(dets)
        if (dets[:, A.M.graph.detectors] != B.S[rows][:, :n]).any():
            raise SystemExit("the completed run does not have the events of the ladder: stop")
        w = A.both(dets)
        D = np.where(obs == 0, B.D[rows], -B.D[rows])                                 # B.D is above 0 if the bit of the run has the lighter explanation
        J, L1, L, v, v2 = A.look(dets, D, float(B.t[rung]), rng)
        e = B.X[rows]
        when = np.where(e >= 0, A.round[np.maximum(e, 0)], 0.0).sum(axis=1) / np.maximum(1, B.k[rows])
        for k, x in zip(KEPT, (D, J, L1, L, v, v2, np.full(len(rows), B.t[rung]), np.arange(len(rows)), when, w["plain"], obs, w["correlated"])):
            out[k].append(np.asarray(x))
        for k, x in A.kept.items():
            out.setdefault(k, []).append(x)
        clock[1] += time.time() - t
    H, total = LA.coarse(B.H), LA.coarse(B.sum)
    u = np.flatnonzero(H.sum(axis=(0, 1, 2)) > 0)
    return {**{k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}, "steps": s, "seconds": clock + [time.time() - t0], "bins": u.tolist(), "sum": total[u].tolist(), "H": [h[:, :, u].tolist() for h in H],
            "accepted": (B.taken / np.maximum(1, B.tried)).tolist(), "exchanged": (B.swaps[1] / np.maximum(1, B.swaps[0])).round(3).tolist()}


def terms(D, L, tilt, answers):
    """for every run and decoder the probability of the answer it does not give, over g; columns: matching (half for a tie), the best decoder, then the answers given.  D and L: for the bit 0"""
    a, b = -np.logaddexp(0, -L), -np.logaddexp(0, L)                                  # ln of the shares of the bits 0 and 1
    g = np.logaddexp(a - tilt * D, b + tilt * D)
    p0, p1 = np.exp(a - g), np.exp(b - g)
    tie = np.abs(D) < 1e-9
    out = [np.where(tie, .5 * (p0 + p1), np.where(D > 0, p1, p0)), np.minimum(p0, p1)]
    return np.stack(out + [np.where(x == 0, p1, p0) for x in answers], axis=1)


def with_odds(z, f):
    """f(J) + [f(first) - f(J)] / q + [f(L) - f(first)] / q x (weight of the second step) for the runs with L, f(J) for the others; f: function of the odds and of the numbers of the runs (rows of the result)"""
    J, L, w = (np.asarray(z[k], dtype=float) for k in ("J", "L", "weight"))
    L1, w2 = (np.asarray(z[k], dtype=float) for k in ("first", "weight2")) if "first" in z else (L, np.zeros(len(L)))
    x = np.array(f(J, np.arange(len(J))), dtype=float)
    for a, b, v in ((J, L1, w), (L1, L, w * w2)):
        k = np.flatnonzero((v > 0) & ~np.isnan(a) & ~np.isnan(b))
        x[k] += (f(b[k], k) - f(a[k], k)) * (v[k] if x.ndim == 1 else v[k][:, None])
    return x


def of_errors(z):
    """counted runs: min(1, e^L) for the answer of matching"""
    s = np.where(np.asarray(z["matching"]) == 0, 1.0, -1.0)
    return with_odds(z, lambda x, k: np.minimum(1, np.exp(np.minimum(0, s[k] * x))))


def of_drawn(z):
    """drawn errors and ties: the terms of matching (1, at a tie 1/2) and of the best decoder"""
    a = np.asarray(z["matching"]).astype(int)
    s, tie = np.where(a == 0, 1.0, -1.0), a == 2
    best = with_odds(z, lambda x, k: np.where(tie[k], np.exp(-np.logaddexp(0, np.abs(x))), np.minimum(1, np.exp(np.minimum(0, s[k] * x)))))
    return np.stack([np.where(tie, .5, 1.0), best], axis=1)


def judged(z):
    """L against what happened, for runs that were chosen by their record alone (tilt t: a set of the ladder has the odds L - 2 t D, not L).  Number of runs, how often the bit was that which L prefers and how often it should be; the
    same for the answer of matching where L leaves it open; and the shift of L toward the answer of matching that would fit best, with its error"""
    L, D, t, b = (np.asarray(z[k], dtype=float) for k in ("L", "D", "tilt", "bit"))
    k = np.flatnonzero((np.asarray(z["weight"]) > 0) & ~np.isnan(L))
    x, s = (L - 2 * t * D)[k], np.where(D[k] > 0, 1.0, np.where(D[k] < 0, -1.0, 0.0))
    x, zero = np.clip(x, -700, 700), b[k] == 0
    p = 1 / (1 + np.exp(-x))                                                         # that the bit is 0
    out = {"judged": len(k), "prefers": int((zero == (x > 0)).sum()), "expected": float(np.maximum(p, 1 - p).sum()), "error": float(np.sqrt((p * (1 - p)).sum()))}
    shift = 0.0
    for _ in range(50):                                                              # Newton steps for the likelihood
        q = 1 / (1 + np.exp(-np.clip(x + shift * s, -700, 700)))
        a, h = (s * (zero - q)).sum(), (s * s * q * (1 - q)).sum()
        if h <= 0:
            break
        shift += float(np.clip(a / h, -1, 1))
    out["shift"], out["shift.se"] = shift, float(1 / math.sqrt(h)) if h > 0 else float("nan")
    return out


def of_ladder(z):
    """runs of a ladder: the terms of matching, of the best decoder and of matching with correlations"""
    D, t, c = np.asarray(z["D"], dtype=float), np.asarray(z["tilt"], dtype=float), np.asarray(z["with"])
    return with_odds(z, lambda x, k: terms(D[k], x, t[k], (c[k],)))


def ratio(x, unit):
    """sums of the columns over the sum of the first one, with errors from leaving out one unit at a time"""
    u, i = np.unique(unit, return_inverse=True)
    S = np.stack([np.bincount(i, weights=x[:, k], minlength=len(u)) for k in range(x.shape[1])], axis=1)
    R = S.sum(axis=0) / S.sum(axis=0)[0]
    J = (S.sum(axis=0) - S) / (S.sum(axis=0) - S)[:, :1]
    return R, np.sqrt((len(u) - 1) / len(u) * ((J - J.mean(axis=0)) ** 2).sum(axis=0)) if len(u) > 1 else np.full(len(R), np.nan)


def run(job, task, out_dir, log=print):
    t0, res = time.time(), []
    path = os.path.join(out_dir, "%s_share.json" % task["tag"])
    workers = task.get("workers", 4)
    for z, pt in enumerate(task["points"]):
        t1, seeds, rec, parts = time.time(), iter(range(task["seed"] + 10 ** 6 * z, 1 << 60)), dict(pt), []
        with mp.get_context("spawn").Pool(workers) as pool:
            if pt["from"] != "ladder":
                todo, got = [], 0
                while True:
                    while len(todo) < 2 * workers and time.time() - t1 < pt["limit_s"] and got < pt.get("most", 1 << 60):
                        todo.append(pool.apply_async({"count": _count, "draw": _drawn, "judge": _judged}[pt["from"]], ((pt, next(seeds)),)))
                    if not todo:
                        break
                    done = [i for i, x in enumerate(todo) if x.ready()]              # whichever is ready, so that nobody waits for a long piece; every piece that was begun is finished and used
                    if not done:
                        time.sleep(0.1)
                        continue
                    q = todo.pop(done[0]).get()
                    parts.append(q)
                    got += len(q["J"])
            else:
                parts = pool.map(_climb, [(pt, next(seeds), pt["limit_s"]) for _ in range(workers)], chunksize=1)
        A = {k: np.concatenate([q[k] for q in parts]) for k in KEPT}
        extra = {k: np.concatenate([q[k] for q in parts if k in q and len(q[k])]) for k in MORE if any(k in q and len(q[k]) for q in parts)}
        A["unit"] = A["unit"].astype(np.int64) + 1000 * np.concatenate([np.full(len(q["J"]), i, dtype=np.int64) for i, q in enumerate(parts)])
        rec["seconds"] = [sum(q["seconds"][k] for q in parts) for k in (0, 1)]
        rec["looked at"], rec["odds"], rec["missing"] = len(A["J"]), int((A["weight"] > 0).sum()), int(((A["weight"] > 0) & np.isnan(A["L"])).sum())
        if pt["from"] == "count":
            rec.update(runs=sum(q["runs"] for q in parts), wrong=sum(q["wrong"] for q in parts), correlated_wrong=sum(q["correlated"] for q in parts) if pt.get("correlated") else None)
            x = of_errors(A)
            rec["share"], rec["share.se"] = float(x.mean()), float(x.std() / math.sqrt(max(1, len(x) - 1)))
        elif pt["from"] == "judge":
            rec.update(runs=sum(q["runs"] for q in parts), **judged(A))
            # the plain count of a decoder: matching where |D| > outer, else the sign of J where |J| > inner, else the sign of L (of J if L is missing)
            x = np.where(np.isnan(A["L"]), A["J"], A["L"])
            rec["tally"] = [sum(q["tally"][k] for q in parts) for k in range(4)]
            rec["inside"] = float((((x > 0) & (A["bit"] == 1)) | ((x < 0) & (A["bit"] == 0))).sum() + 0.5 * (np.abs(x) < 1e-9).sum())
            rec["decoder wrong"], rec["matching wrong"] = rec["inside"] + rec["tally"][1] + rec["tally"][2], rec["tally"][0]
        elif pt["from"] == "draw":
            x, pairs = of_drawn(A), sum(q["pairs"] for q in parts)
            each = np.array([[len(q["J"]), of_drawn(q)[:, 0].sum()] if len(q["J"]) else [0.0, 0.0] for q in parts]) / pt["pairs"] * parts[0]["scale"]
            rec["share"], rec["share.se"] = (float(v[1]) for v in ratio(x, np.arange(len(x)) * 200 // len(x)))      # 200 parts of the drawn runs, which do not depend on each other
            rec.update(pairs=pairs, scale=parts[0]["scale"], drawn=len(x), ties=int((A["matching"] == 2).sum()), P=float(each[:, 1].mean()), W=float(each[:, 0].mean()), correlated_wrong=int((A["with"] != A["bit"])[A["matching"] != 2].sum()))
            rec["P.se"], rec["W.se"] = (float(v) for v in each[:, ::-1].std(axis=0) / math.sqrt(max(1, len(parts) - 1)))
        else:
            R, se = ratio(of_ladder(A), A["unit"])
            rec["share"], rec["share.se"], rec["correlated"], rec["correlated.se"] = R[1], se[1], R[2], se[2]
            rec["judged"] = judged(A)
            rec["parts"] = [{k: q[k] for k in ("steps", "seconds", "bins", "sum", "H", "accepted", "exchanged")} for q in parts]
            s = LA.summary(LA.together(rec["parts"]), pt["tilts"], pt["code"] == "ours", LA.means(rec["parts"]))
            rec["lnP"], rec["lnP.se"] = s["lnP"], s["se"]["lnP"]
        np.savez_compressed(os.path.join(out_dir, "%s_share_%d.npz" % (task["tag"], z)), point=json.dumps(pt), **{k: v.astype(np.uint8) if k in ("matching", "bit", "with") else v if k == "unit" else v.astype(np.float32) for k, v in A.items()},
                            **{k: v if k == "events" else v.astype(np.float64) for k, v in extra.items()})
        res.append(rec)
        json.dump({"points": res, "complete": z + 1 == len(task["points"]), "seconds": time.time() - t0}, open(path, "w", encoding="utf-8"))
        log(line(rec))
    return {"files": [os.path.basename(path)] + sorted(f for f in os.listdir(out_dir) if f.startswith(task["tag"] + "_share_"))}


def line(r):
    n = r["T"] if r["code"] == "ours" else r["T"] - 1
    if r["from"] == "judge":
        return "judge %s d=%d, %d rounds, p=%g: %d of %d runs in doubt; the bit that L prefers %d times, expected %.1f(%.1f); best shift of L toward matching %.3f(%.3f); seconds for runs %.0f, for odds %.0f, missing %d" % (
            r["code"], r["d"], n, r["p"], r["judged"], r["runs"], r["prefers"], r["expected"], r["error"], r["shift"], r["shift.se"], *r["seconds"], r["missing"])
    each = lambda e: (1 - (1 - 2 * e) ** (1 / n)) / 2                                 # noqa: E731
    if r["from"] == "count":
        E, dP = r["wrong"] / r["runs"], 1 / math.sqrt(max(1, r["wrong"]))
        P = "matching wrong in %d of %d%s" % (r["wrong"], r["runs"], ", with correlations %d" % r["correlated_wrong"] if r["correlated_wrong"] is not None else "")
    elif r["from"] == "draw":
        E, dP = r["P"], r["P.se"] / r["P"]
        P = "matching %.4g +- %.1f %%, %d errors and ties drawn, %d of them ties" % (E, 100 * dP, r["drawn"], r["ties"])
    else:
        E, dP = math.exp(r["lnP"]), r["lnP.se"]
        P = "matching %.4g +- %.1f %%, with correlations over it %.3f(%.3f), steps %s" % (E, 100 * dP, r["correlated"], r["correlated.se"], [q["steps"] for q in r["parts"]])
    return "share %s d=%d, %d rounds, p=%g: %s; the best over matching %.4f(%.4f): matching over the best %.3f; for one round matching %.4g(%.1f %%), best %.4g; seconds for runs %.0f, for odds %.0f; looked at %d, odds %d, missing %d" % (
        r["code"], r["d"], n, r["p"], P, r["share"], r["share.se"], 1 / r["share"], each(E), 100 * dP, each(E * r["share"]), *r["seconds"], r["looked at"], r["odds"], r["missing"])


if __name__ == "__main__":
    import tempfile
    a = json.loads(sys.argv[2])
    a.setdefault("limit_s", 60)
    print(run({}, {"tag": "try", "workers": int(sys.argv[3]) if len(sys.argv) > 3 else 1, "seed": 5, "points": [a]}, tempfile.mkdtemp() if len(sys.argv) < 5 else sys.argv[4]))
