#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
share_read.py -- the best possible decoder on the experiment on which the most accurate decoders are compared (SI1000 at 0.15 %, 120 cycles, distances 3 to 23), and how far these are from it.
Reads the results of share.py and the published values (si1000_published.json).

Counted points (120 cycles): P(best) / P(matching) = mean of min(1, e^L) over the runs that matching gets wrong.  Errors for one cycle: 1 - 2 E = (1 - 2 e)^120.
Points from the ladder (n cycles, less than 120): every run has the mean cycle of its critical path, so that the errors of the middle (rate r for one cycle) are told from those of the ends (what is left, c):
E(120) = 120 r + c.

The odds.  In this circuit the sweeps of full_odds.py lose every explanation of one of the answers in many runs (law-si-*: 7 % of the runs with odds at distance 5, half at 11, seven of ten at 15).  Results from
fair_sweep.py ("fair", law-sf-*) have no such loss: their sums scatter, but are right on the mean.  The share of the best decoder is then taken twice from them, with errors to either side.  Let A be the sum for the
answer of matching and T that for the truth, a and b two halves of the sweeps.  Errors of matching that are counted:
  low    the mean of min(1, y), y the mean of A (2 / t - Tb / t^2) with t = max(Ta, A), where b is one sweep and a are all others, one after the other.  1/T lies above its tangent at t, which does not depend on Tb, so
         y is at most A/T on the mean, and min(1, y) is concave in y; then min(1, A/T) is concave in A: on the mean never above the value;
  high   the answer is chosen with one half of the sweeps and its error taken from the other half: 1 if it is that of matching, else A/T with the mean of 1/T at least 1/(mean of T): on the mean never below the value.
The value is the simple quotient of all sweeps, the mean of min(1, A/T): its bias is of second order in the scatter, and it lies between the two on the mean of made-up runs.  In a ladder the terms are quotients with both sums below
the line; the function `around` gives them once below and once above on the mean, for the best decoder and for matching, and "low" is the lower one over the upper one, "high" the upper one over the lower one.  All this holds for
the sums within the two limits of the sweep (`skip` and the region); runs with a longer calculation ("check") show what else may be missing.
The runs of the plain count (count_read.py) were chosen by their record alone; the failures of matching among them are one more counted set (the function `asked`).
A test of the odds that does not know who is right ("judge"): runs chosen by their record alone.  The bit that L prefers must be right as often as L says, the shift of L toward the answer of matching that fits
the outcomes best must be zero, and the factor on L that fits best must be one.  The sets of a ladder with tilt t give the same test with the odds L - 2 t D.
The older counts still serve: their errors of matching with the joint gap (and with the first sweep up to distance 9) are the same quantities on other runs, and fix the mean of what both have (a control variate).

The published values are errors for one cycle of the same experiment.  Matching is the ruler: a published decoder over the best one = (published decoder / published matching) / (best / matching), both on their own runs, so that
nothing depends on the absolute scale; the column "scale" says how the errors of matching agree.

    python share_read.py OUT.json si1000_published.json RESULTS_share.json ...
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "runs"))
import ladder as LA                                                                  # noqa: E402
import fair_sweep as FS                                                              # noqa: E402
import share as SH                                                                   # noqa: E402
CYCLES = 120


def each(E, n=CYCLES):
    return (1 - (1 - 2 * E) ** (1 / n)) / 2


def left_out(f, n):
    """value and error of f(weights) from leaving out one of n units at a time"""
    full = np.asarray(f(np.ones(n)))
    J = np.array([f(1.0 - (np.arange(n) == i)) for i in range(n)])
    return full, np.sqrt((n - 1) / n * ((J - J.mean(axis=0)) ** 2).sum(axis=0))


def fitted(x, s, zero):
    """the shift a and, on its own, the factor m for which 1 / (1 + e^-(x + a s)) and 1 / (1 + e^-(m x)) describe the outcomes best (Newton steps), with errors from the curvature"""
    out = []
    for u, base, w in ((s, x, 0.0), (x, 0.0 * x, 1.0)):
        for _ in range(60):
            q = 1 / (1 + np.exp(-np.clip(base + w * u, -700, 700)))
            a, h = (u * (zero - q)).sum(), (u * u * q * (1 - q)).sum()
            if h <= 0:
                break
            w += float(np.clip(a / h, -1, 1))
        out += [w, float(h ** -0.5) if h > 0 else float("nan")]
    return out


def tested(parts):
    """the odds against what happened, for runs that were chosen by their record alone: [(record, arrays), ...]"""
    x, s, zero, unit, sure, rng = [], [], [], [], 0.0, np.random.default_rng(5)
    for i, (r, z) in enumerate(parts):
        L, D, t, b = (np.asarray(z[k], dtype=float) for k in ("L", "D", "tilt", "bit"))
        k = np.flatnonzero((np.asarray(z["weight"]) > 0) & ~np.isnan(L))
        w = np.asarray(z["sweeps"], dtype=float)[k] if "sweeps" in z else np.zeros((0, 6, 2))
        ok = ~np.isnan(w).any(axis=(1, 2))
        if ok.any():                                                                 # the scatter of the sums makes the odds a little too sure: how much larger the expected number gets, from six sweeps drawn anew out of the six
            w, a = w[ok], 2 * (t * D)[k][ok]
            q = FS.ln_mean(w, axis=1)
            for _ in range(200):
                y = FS.ln_mean(np.take_along_axis(w, rng.integers(w.shape[1], size=w.shape[:2])[:, :, None], axis=1), axis=1)
                with np.errstate(invalid="ignore"):
                    u, y = np.clip(q[:, 0] - q[:, 1] - a, -700, 700), np.clip(y[:, 0] - y[:, 1] - a, -700, 700)
                sure += float(np.nansum(1 / (1 + np.exp(-np.abs(y))) - 1 / (1 + np.exp(-np.sign(y) * u)))) / 200 * w.shape[1] / (w.shape[1] - 1)
        x.append(np.clip(L - 2 * t * D, -700, 700)[k]); s.append(np.sign(D[k])); zero.append(b[k] == 0)
        unit.append(np.asarray(z["unit"])[k] + 100000 * i if r["from"] == "ladder" else 1000000 * (i + 1) + np.arange(len(k)))
    x, s, zero, unit = (np.concatenate(q) for q in (x, s, zero, unit))
    p = 1 / (1 + np.exp(-np.abs(x)))
    out = {"runs": len(x), "right": int((zero == (x > 0)).sum()), "expected": float(p.sum()), "error": float(np.sqrt((p * (1 - p)).sum())), "open": int((np.abs(x) < 2).sum()), "too sure": sure}
    out["shift"], out["shift.se"], out["factor"], out["factor.se"] = fitted(x, s, zero)
    g = np.unique(unit)
    if len(g) < len(x):                                                              # the runs of one ladder follow from each other: errors from leaving out one ladder at a time
        J = np.array([fitted(*(q[unit != u] for q in (x, s, zero))) for u in g])
        out["shift.se"], out["factor.se"] = (float(np.sqrt((len(g) - 1) / len(g) * ((J[:, c] - J[:, c].mean()) ** 2).sum())) for c in (0, 2))
    return out


def halves(z):
    """for runs with fair sweeps: L from all sweeps and from either half of them (for the bit 0), nan for the others"""
    s = np.asarray(z["sweeps"], dtype=float)
    out = np.full((len(s), 3), np.nan)
    k = np.flatnonzero(~np.isnan(s).any(axis=(1, 2)))
    for c, q in enumerate((slice(None), slice(0, None, 2), slice(1, None, 2))):
        v = FS.ln_mean(s[k][:, q], axis=1)
        with np.errstate(invalid="ignore"):
            out[k, c] = v[:, 0] - v[:, 1]
    return out


def empty(z):
    """runs with fair sweeps in which one half of them has no sum at all for one of the answers: there the term of "high" has no bound"""
    H = halves(z)
    s = np.asarray(z["sweeps"], dtype=float)
    k = ~np.isnan(s).any(axis=(1, 2))
    return int((k & ~np.isfinite(H[:, 1:]).all(axis=1)).sum())


def aligned(r, z):
    """the runs law-sf-1 to -4 were made with a version of share.py in which a piece of a count without any error of matching repeated the rows of an earlier piece of the same worker in `sweeps`, `check` and `events`.  Such rows
    are equal to the last digit to those of the earlier piece; they are found and taken out.  At the end the odds L, which were stored on their own, must follow from the sweeps in every row"""
    n, own = len(z["J"]), {k: z[k] for k in ("sweeps", "check", "events") if k in z}
    if "sweeps" not in own:
        return z
    if len(own["sweeps"]) != n:
        part = np.asarray(z["unit"]) // 1000
        size, start, rows, p = np.bincount(part, minlength=r["runs"] // r["block"]), {}, [], 0
        same = lambda i, j, m: all(np.array_equal(x[i:i + m], x[j:j + m], equal_nan=x.dtype.kind == "f") for x in own.values())               # noqa: E731
        for i, m in enumerate(size):
            if m:
                start[i] = p
                rows.append(np.arange(p, p + m))
                p += m
                continue
            j = next((j for j in reversed(list(start)) if p + size[j] <= len(own["sweeps"]) and same(p, start[j], size[j])), None)
            p += size[j] if j is not None else 0
        if p != len(own["sweeps"]):
            raise SystemExit("the rows of the sweeps cannot be brought in line: stop")
        z = dict(z, **{k: x[np.concatenate(rows)] for k, x in own.items()}, repeated=len(own["sweeps"]) - n)
    m = FS.ln_mean(np.asarray(z["sweeps"], dtype=float), axis=1)
    k = np.flatnonzero(~np.isnan(m).any(axis=1) & np.isfinite(m).all(axis=1))
    if len(k) and np.abs(m[k, 0] - m[k, 1] - np.asarray(z["L"], dtype=float)[k]).max() > 1e-3:
        raise SystemExit("the odds do not follow from the sweeps: stop")
    return z


def below(z, k, s):
    """counted errors of matching: a quantity that is on the mean at most min(1, A/T) (see above); s: 1 if matching answered 0, else -1"""
    S, r = np.asarray(z["sweeps"], dtype=float)[k], np.arange(len(k))
    a = np.where(s > 0, 0, 1)
    A, T, n = FS.ln_mean(S, axis=1)[r, a], S[r, :, 1 - a], S.shape[1]
    out = np.zeros(len(k))
    for i in range(n):                                                               # the place of the tangent comes from the other sweeps, one after the other
        t = np.maximum(FS.ln_mean(np.delete(T, i, axis=1), axis=1), A)
        with np.errstate(invalid="ignore", over="ignore"):
            v = np.exp(A - t) * (2 - np.exp(T[:, i] - t))
        out += np.where(np.isfinite(t) & np.isfinite(v), v, 0.0) / n                  # no sum at all for the answer of matching: 0
    return np.minimum(1, out)


def around(z, k, D, tilt):
    """runs k of a ladder: the terms of matching and of the best decoder (their wrong mass over g = A0 e^(-tD) + A1 e^(tD)), once below and once above the true ones on the mean; shape (runs, 2) each.
    Below: the masses from five sweeps times the tangent of 1/g at the g of the same five, taken at the g of the sixth, one after the other.  Above: the wrong mass from one half of the sweeps over the g of the
    other half, which also chooses the answer of the best decoder"""
    S = np.asarray(z["sweeps"], dtype=float)[k]
    a, x = np.exp(S - S.max(axis=(1, 2), keepdims=True)), tilt * D                    # a common factor drops out
    g = lambda m: m[:, 0] * np.exp(-x) + m[:, 1] * np.exp(x)                          # noqa: E731
    wrong = lambda m: np.where(np.abs(D) < 1e-9, m.sum(axis=1) / 2, np.where(D > 0, m[:, 1], m[:, 0]))                                      # noqa: E731
    n, low, high = a.shape[1], np.zeros((len(k), 2)), np.zeros((len(k), 2))
    for i in range(n):
        m = np.delete(a, i, axis=1).mean(axis=1)
        c = g(m)
        w = 2 / c - g(a[:, i]) / c ** 2
        low += np.stack([wrong(m) * w, m.min(axis=1) * w], axis=1) / n
    h = [a[:, q].mean(axis=1) for q in (slice(0, None, 2), slice(1, None, 2))]
    for m, o in (h, h[::-1]):
        high += np.stack([wrong(o) / g(m), np.where(m[:, 0] > m[:, 1], o[:, 1], o[:, 0]) / g(m)], axis=1) / 2
    return low, high


def two_ways(z, f, best, lower=None):
    """the summands of an average with the odds of the fair sweeps: f(L, k) with L from all sweeps; the same with column `best` from an answer chosen by one half of the sweeps and judged by the other (best(answer, L, k));
    with lower(k) in its place (None without it).  Also what the old sweep alone (or, without it, the joint gap) gives: the control"""
    J, w, w2, L1 = (np.asarray(z[k], dtype=float) for k in ("J", "weight", "weight2", "first"))
    H, n = halves(z), len(J)
    x = np.array(f(J, np.arange(n)), dtype=float)
    x = x[:, None] if x.ndim == 1 else x
    two_steps = bool((w2 > 0).any())
    control = x.copy()
    g = lambda L, k: (lambda y: y[:, None] if y.ndim == 1 else y)(np.array(f(L, k), dtype=float))                   # noqa: E731
    k, v = np.flatnonzero(w > 0), w
    if two_steps:                                                                    # the first sweep of the old kind, then the fair ones for a part of these runs
        control[k] += (g(L1[k], k) - g(J[k], k)) * w[k][:, None]
        k = np.flatnonzero((w > 0) & (w2 > 0))
        v = w * w2
    value, low = control.copy(), None
    base = g(L1[k] if two_steps else J[k], k)
    now = g(H[k, 0], k)
    value[k] += (now - base) * v[k][:, None]
    if lower is not None:
        low = control.copy()
        low[k] += (lower(k)[:, None] - base) * v[k][:, None]
    high = control.copy()
    now = now.copy()
    now[:, BEST if now.shape[1] > 1 else 0] = (best(H[k, 1] > 0, H[k, 2], k) + best(H[k, 2] > 0, H[k, 1], k)) / 2
    high[k] += (now - base) * v[k][:, None]
    return value, low, high, control, int(len(k))


BEST = 1                                                                             # the column of the best decoder in the terms of a ladder


def whole(z):
    """runs that were chosen for their odds and got none, because a sweep needed more states than it was allowed.  There are none up to distance 11 and about one in thirty at distance 15.  Such runs are hard, so it is not enough
    to leave them out.  They are counted like the others with a similar joint gap: the weights of those are raised.  Also returned: by how much the mean of min(1, e^-L) would change if this term were 0, or 1, in all of them"""
    w, L = np.asarray(z["weight"], dtype=float).copy(), np.asarray(z["L"], dtype=float)
    lost = (w > 0) & np.isnan(L)
    if not lost.any():
        return z, None
    s = np.where(np.asarray(z["matching"]) == 0, 1.0, -1.0)
    c, x = np.digitize(s * np.asarray(z["J"], dtype=float), (-4, -2, 0, 2, 4, 6)), np.minimum(1, np.exp(np.minimum(0, s * L)))
    v, none, full = w.copy(), 0.0, 0.0
    for q in sorted(set(c[lost])):
        a = (c == q) & (w > 0)
        b, m = a & ~lost, a & lost
        if not b.any():
            raise SystemExit("no run with odds and a similar joint gap: stop")
        mean = float((w[b] * x[b]).sum() / w[b].sum())
        v[b] *= w[a].sum() / w[b].sum()
        none, full = none - w[m].sum() * mean / len(w), full + w[m].sum() * (1 - mean) / len(w)
    v[lost] = 0.0
    return dict(z, weight=v), {"runs": int(lost.sum()), "of": int((w > 0).sum()), "none": none, "all": full}


def counted(r, z, old=None):
    """a counted point: errors of matching and of matching with correlations, and the share of the best decoder.  old: an older count of the same point, (r, z), for the control"""
    z, gone = whole(z) if r.get("fair") else (z, None)
    with_L, n, more = np.asarray(z["weight"]) > 0, r["T"] - 1 if r["code"] != "ours" else r["T"], {}
    runs, wrong, corr = r["runs"], r["wrong"], (r.get("correlated_wrong"), r.get("correlated_runs", r["runs"]))
    if r.get("fair"):
        s = np.where(np.asarray(z["matching"]) == 0, 1.0, -1.0)
        f = lambda x, k: np.minimum(1, np.exp(np.minimum(0, s[k] * x)))               # noqa: E731
        # the answer 0 (True) is that of matching where s = 1: then the best decoder errs too (1), else with the probability of the answer of matching over that of the truth
        b = lambda zero, L, k: np.where(zero == (s[k] > 0), 1.0, np.exp(np.minimum(60, s[k] * L)))                   # noqa: E731
        value, low, high, control, m = two_ways(z, f, b, lambda k: below(z, k, s[k]))
        c, two = control[:, 0], bool((np.asarray(z["weight2"]) > 0).any())
        val = []
        for x in (low[:, 0], high[:, 0], value[:, 0]):
            v, e = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
            if old is not None:
                y = SH.of_errors(dict(old[1], weight2=np.zeros(len(old[1]["J"])))) if two else np.minimum(1, np.exp(np.minimum(0, np.where(np.asarray(old[1]["matching"]) == 0, 1.0, -1.0) * np.asarray(old[1]["J"], dtype=float))))
                C = np.cov(x, c)
                beta = C[0, 1] / C[1, 1] * len(y) / (len(y) + len(x))
                v += beta * (y.mean() - c.mean())
                e = math.sqrt(C[0, 0] / len(x) - 2 * beta * C[0, 1] / len(x) + beta ** 2 * (C[1, 1] / len(x) + y.var() / len(y)))
            val.append((float(v), float(e)))
        share, dshare = val[2]
        more = {"low": list(val[0]), "high": list(val[1]), "fair": m, "empty": empty(z), "control": bool(old is not None), "check": checked(z, f, None if two else 1.0)}
        if gone:
            more["without odds"] = dict(gone, none=gone["none"] / share, all=gone["all"] / share)      # in parts of the share
        if old is not None:                                                           # the errors of matching from all runs
            q, L0 = np.asarray(old[1]["weight"]) > 0, np.asarray(old[1]["first"], dtype=float)
            W = np.asarray(old[1]["weight"], dtype=float)[q]
            more["old"] = {"runs": old[0]["runs"], "wrong": old[0]["wrong"], "odds": int(q.sum()), "lost": int(np.isinf(L0[q]).sum()), "lost of all": float((W * np.isinf(L0[q])).sum() / W.sum())}
            runs, wrong = runs + old[0]["runs"], wrong + old[0]["wrong"]
            if old[0].get("correlated_wrong") is not None:
                corr = ((corr[0] or 0) + old[0]["correlated_wrong"], old[0].get("correlated_runs", old[0]["runs"]) + (corr[1] if corr[0] is not None else 0))
    else:
        x = SH.of_errors(z)                                                          # the joint gap for every run, corrected with the exact odds of those that were drawn for it
        share, dshare = float(x.mean()), float(x.std() / math.sqrt(max(1, len(x) - 1)))
    L1 = np.asarray(z["first"], dtype=float)
    out = one_cycle({"runs": runs, "wrong": wrong, "looked at": len(with_L), "odds": int(with_L.sum()), "lost by the old sweep": int(np.isinf(L1[with_L]).sum()), "missing": int((with_L & np.isnan(z["L"])).sum()), "share": share, "share.se": dshare, "cycles": n, **more})
    if "low" in out:                                                                 # the two estimates to either side, over the value, for one cycle
        g = lambda s: each(wrong / runs * s, n) / each(wrong / runs, n)               # noqa: E731
        out["sides"] = [g(out[k][0]) / out["ratio"] for k in ("low", "high")]
    if corr[0] is not None:
        Ec = corr[0] / corr[1]
        out["correlated"] = each(Ec, n)
        out["correlated.se"] = out["correlated"] * math.sqrt((1 - Ec) / corr[0]) * (2 * Ec / (1 - 2 * Ec) / -math.log(1 - 2 * Ec) if Ec > 1e-4 else 1.0)
        out["best over correlated"] = [out["best"] / out["correlated"], out["best"] / out["correlated"] * math.hypot(out["ratio.se"] / out["ratio"], out["correlated.se"] / out["correlated"], out["matching.se"] / out["matching"])]
    return out


def one_cycle(out):
    """errors of matching and of the best decoder for one cycle, from the errors of matching in all runs and the share of the best decoder"""
    n, wrong, E = out["cycles"], out["wrong"], out["wrong"] / out["runs"]
    out["matching"] = each(E, n)
    out["matching.se"] = out["matching"] * math.sqrt((1 - E) / wrong) * (2 * E / (1 - 2 * E) / -math.log(1 - 2 * E) if E > 1e-4 else 1.0)
    out["best"] = each(E * out["share"], n)
    # the ratio of the errors for one cycle; its error from the share alone, that of E is nearly the same in both
    h = 1e-3
    g = lambda s: each(E * s, n) / each(E, n)                                         # noqa: E731
    out["ratio"], out["ratio.se"] = g(out["share"]), abs(g(out["share"] * (1 + h)) - g(out["share"])) / h * out["share.se"] / out["share"]
    return out


def asked(parts):
    """runs that were chosen by their record alone (share.py, mode "judge" with "tally"): the failures of matching among them give the share of the best decoder once more, on runs of their own.  Where both gaps are small every
    failure has its odds.  Beyond, the decoder that is counted there answers without the sums, and its errors (tally[1] + tally[2]) stand for those of the best one.  A tie of matching counts half.  The estimate "low" is left out:
    in so many runs with six sweeps each its tangent has terms without a bound, and a single run can rule it.  parts: (point, arrays) of all files; "above" is the estimate "high" """
    x, wrong, beyond, runs, n = [], 0.0, 0.0, 0, 0
    for r, z in parts:
        L, m = np.asarray(z["L"], dtype=float), np.asarray(z["matching"]).astype(int)
        z, truth = dict(z, weight=np.where(np.isnan(L), 0.0, np.asarray(z["weight"], dtype=float))), np.where(np.asarray(z["bit"]) == 0, 1.0, -1.0)      # without odds the joint gap stands
        k = np.flatnonzero((m != 2) & (np.where(m == 0, 1.0, -1.0) * truth < 0))
        q = {a: np.asarray(z[a])[k] for a in ("J", "first", "weight", "weight2", "matching", "sweeps")}
        s = np.where(q["matching"] == 0, 1.0, -1.0)
        f = lambda y, i: np.minimum(1, np.exp(np.minimum(0, s[i] * y)))               # noqa: B023,E731
        b = lambda zero, y, i: np.where(zero == (s[i] > 0), 1.0, np.exp(np.minimum(60, s[i] * y)))                   # noqa: B023,E731
        value, _low, high, _control, c = two_ways(q, f, b)
        tie = np.exp(-np.logaddexp(0, np.abs(L[(m == 2) & ~np.isnan(L)])))
        x += [np.stack([value[:, 0], high[:, 0]], axis=1), np.stack([tie, tie], axis=1)]
        wrong, beyond, runs, n = wrong + r["tally"][0], beyond + r["tally"][1] + r["tally"][2], runs + r["runs"], n + c
    x = np.concatenate(x)
    share = (x.sum(axis=0) + beyond) / wrong
    se = np.sqrt((((x ** 2).sum(axis=0) + beyond) / wrong - share ** 2) / wrong)
    r = parts[0][0]
    return one_cycle({"runs": runs, "wrong": wrong, "looked at": int(sum(len(z["J"]) for _r, z in parts)), "odds": n, "missing": 0, "share": float(share[0]), "share.se": float(se[0]), "cycles": r["T"] - 1 if r["code"] != "ours" else r["T"],
                      "above": [float(share[1]), float(se[1])], "beyond": beyond, "files": len(parts)})


def checked(z, f, _w):
    """what the longer calculation changes: the mean of f(long) - f(short) over the runs that have both, its error, the same with the weights of these runs, the scatter of L, and their number"""
    c = np.asarray(z["check"], dtype=float)
    k = np.flatnonzero(~np.isnan(c).any(axis=(1, 2)))
    if len(k) < 3:
        return None
    with np.errstate(invalid="ignore"):
        a, b = halves(z)[k, 0], (lambda v: v[:, 0] - v[:, 1])(FS.ln_mean(c[k], axis=1))
    d = np.asarray(f(b, k), dtype=float) - np.asarray(f(a, k), dtype=float)
    d = d[:, BEST] if d.ndim > 1 else d
    w, w2 = np.asarray(z["weight"], dtype=float)[k], np.asarray(z["weight2"], dtype=float)
    w = w * w2[k] if (w2 > 0).any() else w                                           # one over the chance that this run got the new sums
    e, m = np.abs(b - a)[np.isfinite(b - a)], float((w * d).mean() / w.mean())
    return [float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))), m, float(np.median(e)), float(np.quantile(e, .9)), len(k), float(np.sqrt((w ** 2 * (d - m) ** 2).mean()) / w.mean() / math.sqrt(len(k)))]


def drawn(r, z):
    """a point with errors of matching from their exact law: probabilities of a whole run"""
    x, with_L = SH.of_drawn(z), np.asarray(z["weight"]) > 0
    R, se = SH.ratio(x, np.arange(len(x)) * 200 // len(x))
    n = r["T"] - 1 if r["code"] != "ours" else r["T"]
    a = np.asarray(z["matching"]).astype(int)
    c = (np.asarray(z["with"]) != np.asarray(z["bit"]))
    return {"cycles": n, "looked at": len(x), "odds": int(with_L.sum()), "missing": int((with_L & np.isnan(z["L"])).sum()), "ties": int((a == 2).sum()), "ratio": float(R[1]), "ratio.se": float(se[1]), "matching": r["P"],
            "matching.se": r["P.se"], "best": r["P"] * float(R[1]), "correlated wrong as well": float(c[a != 2].mean()), "lost": int(np.isinf(np.asarray(z["first"], dtype=float)[with_L]).sum())}


def climbed(r, z, middle=(0.3, 0.7)):
    """a point of the ladder: errors for 120 cycles from the rate in the middle and what the ends add"""
    n = r["T"] - 1 if r["code"] != "ours" else r["T"]
    with_L, more = np.asarray(z["weight"]) > 0, {}
    if r.get("fair"):
        D, tilt, c = np.asarray(z["D"], dtype=float), np.asarray(z["tilt"], dtype=float), np.asarray(z["with"])
        f = lambda x, k: SH.terms(D[k], x, tilt[k], (c[k],))                          # noqa: E731
        b = lambda zero, L, k: SH.terms(D[k], L, tilt[k], (np.where(zero, 0, 1),))[:, 2]                             # noqa: E731   the probability of the answer that it does not give
        x, _low, _high, _control, m = two_ways(z, f, b)
        k, below_, above = np.flatnonzero(with_L), x.copy(), x.copy()                 # the quotient of best and matching once with the lower number for the best and the upper one for matching, once the other way
        low, high = around(z, k, D[k], tilt[k])
        now, v = f(halves(z)[k, 0], k), np.asarray(z["weight"], dtype=float)[k]
        if (np.asarray(z["weight2"], dtype=float) > 0).any():
            raise SystemExit("a ladder with two steps: not foreseen")
        for y, m0, b0 in ((below_, high, low), (above, low, high)):
            y[k, 0] += (m0[:, 0] - now[:, 0]) * v
            y[k, 1] += (b0[:, 1] - now[:, 1]) * v
        more = {"fair": m, "check": checked(z, f, 1.0)}
    else:
        x = SH.of_ladder(z)
    u, i = np.unique(z["unit"], return_inverse=True)
    t, first = np.asarray(z["when"], dtype=float), 0.0                               # the layers of events are numbered 0 to n

    def rates(x, window):
        lo, hi = round(first + window[0] * n), round(first + window[1] * n)           # whole rounds: the mean round of a path is a fraction, and [lo, hi) then holds as many values of each kind as it is wide
        q = (t >= lo) & (t < hi)
        S = np.stack([np.bincount(i, weights=x[:, k], minlength=len(u)) for k in range(3)] + [np.bincount(i, weights=x[:, k] * q, minlength=len(u)) for k in range(3)], axis=1)

        def g(w):
            s = w @ S
            whole, mid = s[:3], s[3:] / (hi - lo)                                     # errors of the whole run and for one cycle of the middle, in units of Z
            long_ = whole + mid * (CYCLES - n)
            return np.concatenate([whole[1:] / whole[0], long_[1:] / long_[0], mid[1:] / mid[0], (whole - n * mid) / mid, [mid[0] / whole[0]]])
        return left_out(g, len(u))
    v, se = rates(x, middle)
    if more:                                                                         # the same with the decoder that takes its answer from one half of the sweeps; and with a narrower middle
        (lo_, dlo), (a, da) = rates(below_, middle), rates(above, middle)
        b, db = rates(x, (0.4, 0.6))
        more.update(low=[float(lo_[2]), float(dlo[2])], high=[float(a[2]), float(da[2])], sides=[float(lo_[2] / v[2]), float(a[2] / v[2])], narrow=[float(b[2]), float(db[2])], empty=empty(z))
        if more["check"]:                                                            # the terms of a ladder: over those of matching
            more["check"] = [y / x[:, 0].mean() if j in (0, 1, 2, 6) else y for j, y in enumerate(more["check"])]
    P = LA.summary(LA.together(r["parts"]), r["tilts"], r["code"] == "ours", LA.means(r["parts"]))
    keys = ("share", "correlated over matching", "ratio", "correlated ratio", "middle", "correlated middle", "ends of matching", "ends of the best", "ends of correlated", "middle over all")
    out = {"cycles": n, "looked at": len(x), "odds": int(with_L.sum()), "missing": int((with_L & np.isnan(z["L"])).sum()), "units": len(u), "P": math.exp(P["lnP"]), "P.se": math.exp(P["lnP"]) * P["se"]["lnP"]}
    out.update({k: float(a) for k, a in zip(keys, v)}, **{k + ".se": float(a) for k, a in zip(keys, se)}, **more)
    E = out["P"] * out["middle over all"] * CYCLES + out["P"] * (1 - n * out["middle over all"])
    out["matching"], out["matching.se"] = each(E), each(E) * math.hypot(P["se"]["lnP"], out["middle over all.se"] / out["middle over all"])
    out["best"] = out["matching"] * out["ratio"]
    w = np.bincount(np.clip(((t - first) / n * 20).astype(int), 0, 19), weights=x[:, 0], minlength=20), np.bincount(np.clip(((t - first) / n * 20).astype(int), 0, 19), weights=x[:, 1], minlength=20)
    out["profile"] = [(a / x[:, 0].sum()).round(4).tolist() for a in w]
    return out


ARRAYS = ("D", "J", "first", "L", "weight", "weight2", "tilt", "unit", "when", "matching", "bit", "with")


def joined(parts):
    """several counts of one point as one"""
    r = dict(parts[0][0], runs=sum(q["runs"] for q, _z in parts), wrong=sum(q["wrong"] for q, _z in parts))
    c = [q for q, _z in parts if q.get("correlated_wrong") is not None]
    r["correlated_wrong"], r["correlated_runs"] = (sum(q["correlated_wrong"] for q in c), sum(q["runs"] for q in c)) if c else (None, r["runs"])
    keys = ARRAYS + (("sweeps", "check") if r.get("fair") else ())
    return r, {k: np.concatenate([z[k] for _q, z in parts]) for k in keys}


def main(out, published, files):
    pub = json.load(open(published, encoding="utf-8"))
    points, counts_, tests, asked_ = {}, {}, {}, {}
    for f in files:
        for i, r in enumerate(json.load(open(f, encoding="utf-8"))["points"]):
            with np.load(f[:-len("_share.json")] + "_share_%d.npz" % i) as y:
                z = {k: y[k] for k in y.files if k in ARRAYS + ("sweeps", "check", "events")}
            if r["from"] == "judge" and "tally" in r:                                 # the plain count: its failures of matching are a set of their own (its test of the odds is in count_read.py)
                asked_.setdefault((r["code"], r["p"], r["d"]), []).append((r, z, os.path.basename(f)))
                continue
            if r["from"] == "judge" or r["from"] == "ladder" and r.get("fair"):
                tests.setdefault((r["code"], r["p"], r["d"], r["from"]), []).append((r, z))
            if r["from"] == "judge":
                continue
            if r["from"] == "count" and r.get("fair"):
                z = aligned(r, z)
            if r["from"] == "count" and r["code"] == "si1000":                        # counts of one point go together, those with fair sweeps and those without
                counts_.setdefault((r["code"], r["p"], r["d"], r["T"], r.get("ends", True)), {}).setdefault("fair" if r.get("fair") else "old", []).append((r, z, os.path.basename(f)))
                continue
            q = {"count": counted, "draw": drawn, "ladder": climbed}[r["from"]](r, z)
            points.setdefault((r["code"], r["p"], r["d"]), []).append(dict(q, file=os.path.basename(f), way=r["from"], ends=r.get("ends", True), safe=bool(r.get("fair")) or r["code"] != "si1000"))
    for (code, p, d, _T, ends), g in sorted(counts_.items()):
        old = joined([x[:2] for x in g["old"]]) if "old" in g else None
        q = counted(*joined([x[:2] for x in g["fair"]]), old=old) if "fair" in g else counted(*old)
        if len(g.get("fair", [])) > 1:                                               # every set of runs on its own as well
            q["parts"] = [[x[2]] + [counted(*x[:2])[k] for k in ("ratio", "ratio.se")] for x in g["fair"]]
        names = [x[2] for k in ("fair", "old") for x in g.get(k, [])]
        points.setdefault((code, p, d), []).append(dict(q, file=" ".join(names), way="count", ends=ends, safe="fair" in g or d == 3))      # at distance 3 the old sweep lost an answer in 4 of 80,463 runs
    for key, g in sorted(asked_.items()):
        points.setdefault(key, []).append(dict(asked([x[:2] for x in g]), file=" ".join(x[2] for x in g), way="judge", ends=True, safe=True))
    rows = []
    for (code, p, d), qs in sorted(points.items()):
        seen = [q for q in qs if q["ends"] and (q["cycles"] == CYCLES or q["way"] in ("ladder", "draw"))]
        use = [q for q in seen if q["safe"]]
        row = {"code": code, "p": p, "d": d, "points": qs}
        if use:                                                                      # several measurements of the same: weighted with their errors
            w = np.array([1 / q["ratio.se"] ** 2 for q in use])
            row["best over matching"] = [float((w * [q["ratio"] for q in use]).sum() / w.sum()), float(1 / math.sqrt(w.sum()))]
            m = np.array([1 / q["matching.se"] ** 2 for q in seen])                  # the errors of matching do not depend on the sums: all measurements
            row["matching"] = [float((m * [q["matching"] for q in seen]).sum() / m.sum()), float(1 / math.sqrt(m.sum()))]
        if use and code == "si1000" and p == pub["p"]:
            D = pub["decoders"]
            v = {k: D[k][str(d)] for k in D if str(d) in D[k]}
            se = lambda q: math.log(q["high"] / q["low"]) / 2 / 1.96                  # noqa: E731   of the logarithm
            R, dR = row["best over matching"]
            if "PyMatching" in v:
                b = v["PyMatching"]
                row["scale"] = [row["matching"][0] / b["value"], row["matching"][0] / b["value"] * math.hypot(row["matching"][1] / row["matching"][0], se(b))]
                row["limit"] = [b["value"] * R, b["value"] * R * math.hypot(dR / R, se(b))]
                for k in v:
                    x = v[k]["value"] / row["limit"][0]
                    row[k + " over the best"] = [x, x * math.hypot(se(v[k]), dR / R, se(b) if k != "PyMatching" else 0.0)]
                corr = [q for q in seen if "correlated" in q and q["way"] == "count"]
                if corr and "PyMatching with correlations" in v:
                    w, b = np.array([1 / q["correlated.se"] ** 2 for q in corr]), v["PyMatching with correlations"]
                    C, dC = float((w * [q["correlated"] for q in corr]).sum() / w.sum()), float(1 / math.sqrt(w.sum()))
                    row["correlated scale"] = [C / b["value"], C / b["value"] * math.hypot(dC / C, se(b))]
                two = [q["best over correlated"] for q in use if "best over correlated" in q]
                if two and "PyMatching with correlations" in v:                      # correlated matching as a second ruler
                    b, w = v["PyMatching with correlations"], np.array([1 / q[1] ** 2 for q in two])
                    C, dC = float((w * [q[0] for q in two]).sum() / w.sum()), float(1 / math.sqrt(w.sum()))
                    for k in v:
                        if k not in ("PyMatching", "PyMatching with correlations"):
                            x = v[k]["value"] / b["value"] / C
                            row[k + " over the best, by correlated matching"] = [x, x * math.hypot(se(v[k]), dC / C, se(b))]
            elif "AlphaQubit 2" in v:                                                 # no value for matching at this distance: our own
                row["limit"] = [row["matching"][0] * R, row["matching"][0] * R * math.hypot(dR / R, row["matching"][1] / row["matching"][0])]
                for k in v:
                    x = v[k]["value"] / row["limit"][0]
                    row[k + " over the best"] = [x, x * math.hypot(se(v[k]), row["limit"][1] / row["limit"][0])]
        rows.append(row)
    # guesses SM5 and SM6: the law of the counts over what was found, and counting against the ladder
    others, F = {}, {r["d"]: r for r in rows if r["code"] == "si1000" and "best over matching" in r}
    counts = os.path.join(HERE, "si1000_counts.json")
    if os.path.exists(counts):
        law = {r["d"]: r["loss"] for r in json.load(open(counts, encoding="utf-8"))["rows"]}
        exact = {d: any(q["way"] == "count" and q["cycles"] == CYCLES and q["safe"] for q in F[d]["points"]) for d in F}
        others["law"] = law
        others["law of the counts"] = [law[d] * F[d]["best over matching"][0] for d in sorted(F) if d in law and 5 <= d <= 15 and exact[d]]
    pairs = {}
    for d, r in F.items():
        a, b = ([q for q in r["points"] if q["way"] == w and q["ends"] and q["safe"] and (w == "ladder" or q["cycles"] == CYCLES)] for w in ("count", "ladder"))
        if a and b:
            (x, dx), (y, dy) = ((lambda w, v: (float((w * v).sum() / w.sum()), float(w.sum() ** -.5)))(np.array([1 / q["ratio.se"] ** 2 for q in g]), np.array([q["ratio"] for q in g])) for g in (a, b))
            pairs[d] = (x - y) / math.hypot(dx, dy)
    if pairs:
        others["counting"], others["counting at"] = [pairs[d] for d in sorted(pairs)], sorted(pairs)
    T = [dict(code=c, p=p, d=d, way=w, sampled=sum(int(r.get("runs", 0)) for r, _z in q), **tested(q)) for (c, p, d, w), q in sorted(tests.items())]
    json.dump({"published": pub["source"], "rows": rows, "others": others, "tests": T}, open(out, "w", encoding="utf-8"), indent=1)
    print("others:", others)
    for t in T:
        print("odds against outcomes, %s d=%d (%s): %d runs, %d right, expected %.1f(%.1f), %d with |L| < 2; best shift toward matching %.3f(%.3f), best factor %.3f(%.3f)" % (
            t["code"], t["d"], t["way"], t["runs"], t["right"], t["expected"], t["error"], t["open"], t["shift"], t["shift.se"], t["factor"], t["factor.se"]))
    for r in rows:
        print("%s p=%g d=%d: %s" % (r["code"], r["p"], r["d"], "; ".join("%s %s" % (k, " ".join("%.4g" % y for y in v)) for k, v in r.items() if isinstance(v, list) and k != "points")))
        for q in r["points"]:
            if "high" in q:
                print("       fair sweeps: low %s, high %.4f(%.4f), over the value %s; a half without a sum in %d of %d; longer calculation: %s; narrower middle %s; old sweeps %s" % (
                    "%.4f(%.4f)" % tuple(q["low"]) if "low" in q else "--", *q["high"], q["sides"], q["empty"], q["fair"], q["check"] and " ".join("%.4g" % y for y in q["check"]), q.get("narrow"), q.get("old")))
            print("     %s%s, %d cycles%s: ratio %.4f(%.4f), %d odds, matching %.4g(%.2g)%s" % (q["way"], "" if q["safe"] else " (old sweeps, for matching only)", q["cycles"], "" if q["ends"] else " without ends", q["ratio"], q["ratio.se"], q["odds"], q["matching"], q["matching.se"], (
                "; middle %.4f(%.4f), ends of matching and of the best, in cycles, %.2f(%.2f) %.2f(%.2f)" % (q["middle"], q["middle.se"], q["ends of matching"], q["ends of matching.se"], q["ends of the best"], q["ends of the best.se"])) if q["way"] == "ladder" else ""))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
