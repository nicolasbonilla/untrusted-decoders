#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tilted.py -- the price of an untrusted decoder with the EXACT odds of the two answers where errors are far too rare to be sampled.

Let Z_a(y) be the probability of the events y together with the answer a, and D = ln Z_0/Z_1.  Every number of interest is a sum over y of sqrt(Z_0 Z_1) times a
function of D: P has exp(-|D|/2), and so on.  So the events are drawn one detector after the other, each time with a probability proportional to sqrt(Z_0 Z_1) of the
two possible continuations (Z of the events so far, summed over everything that follows), and the factors that this leaves are carried as weights; now and then the
population is resampled by its weights.  Near a tie nothing is rare any more.  Z itself is computed exactly, mechanism by mechanism, over all states of the detectors
that are open.  On the same events the least weights of the two answers are computed as well (min instead of sum), for a check with weights instead of odds.

Codes: "surface" (d x m rotated surface code, one kind of flips, perfect checks), "strip" (memory of the d x m rotated surface code with T layers of detectors under the
noise of the standard circuit, detectors of one kind; edges as independent mechanisms).  d: distance against the flips in question, m: the other side.

    python tilted.py test
    python tilted.py CODE d m T p N BATCHES SEED OUT.jsonl
"""
import json
import math
import os
import sys
import time

import numpy as np

G = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]


# --------------------------------------------------------------------------------------------------------------------------------- codes

def surface(d, m, rate):
    """rotated surface code with d columns and m rows of qubits, one kind of flips, perfect checks: mechanisms (p, detectors, answer), in the order of the columns"""
    checks = {}
    for i in range(m + 1):                                                                  # rows of plaquettes
        for j in range(1, d):                                                               # columns of plaquettes between columns j-1 and j of qubits
            if (i + j) % 2 == 0:
                checks[(j, i)] = len(checks)
    out = []
    for c in range(d):
        for r in range(m):
            det = [checks[q] for q in ((c, r), (c, r + 1), (c + 1, r), (c + 1, r + 1)) if q in checks]
            assert 1 <= len(det) <= 2
            out.append((rate(c, r), det, int(c == 0)))
    return out


def circuit(d, m, T, p):
    """the standard circuit for a d x m patch, memory in X, T layers of X detectors (T - 1 rounds and the readout); logical X crosses the m rows, so that d columns protect it.
    Same gates and noise as stim's surface_code:rotated_memory_x, which it reproduces for m = d."""
    import stim
    data = [(2 * i + 1, 2 * j + 1) for i in range(d) for j in range(m)]                      # x along the d columns
    X, Z = [], []
    for i in range(d + 1):
        for j in range(m + 1):
            x, y = 2 * i, 2 * j
            on_x, on_y = i in (0, d), j in (0, m)
            par = (i + j) % 2 == 1                                                          # the colour of the plaquettes
            if on_x and par or on_y and not par:                                            # left and right only Z checks, above and below only X checks
                continue
            (X if par else Z).append((x, y))
    idx = {}
    for q in sorted(data + X + Z):
        idx[q] = len(idx)
    order_x = ((1, 1), (-1, 1), (1, -1), (-1, -1))
    order_z = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    D, A = [idx[q] for q in data], [idx[q] for q in X + Z]
    c = stim.Circuit()
    for q, k in idx.items():
        c.append("QUBIT_COORDS", [k], q)
    AX = [idx[q] for q in X]
    n = len(X) + len(Z)

    def rounds(first):
        b = stim.Circuit()
        b.append("DEPOLARIZE1", D, p)
        b.append("H", AX)
        b.append("DEPOLARIZE1", AX, p)
        for k in range(4):
            t = []
            for (x, y) in X:
                q = (x + order_x[k][0], y + order_x[k][1])
                if q in idx:
                    t += [idx[(x, y)], idx[q]]
            for (x, y) in Z:
                q = (x + order_z[k][0], y + order_z[k][1])
                if q in idx:
                    t += [idx[q], idx[(x, y)]]
            b.append("CX", t)
            b.append("DEPOLARIZE2", t, p)
        b.append("H", AX)
        b.append("DEPOLARIZE1", AX, p)
        b.append("X_ERROR", A, p)
        b.append("MR", A)
        b.append("X_ERROR", A, p)
        for k, q in enumerate(X):
            b.append("DETECTOR", [stim.target_rec(k - n)] + ([] if first else [stim.target_rec(k - 2 * n)]), (q[0], q[1], 0))
        return b
    c.append("RX", D)
    c.append("Z_ERROR", D, p)
    c.append("R", A)
    c.append("X_ERROR", A, p)
    for t in range(T - 1):
        c += rounds(t == 0)
    c.append("Z_ERROR", D, p)
    c.append("MX", D)
    nd = len(D)
    pos = {q: k for k, q in enumerate(data)}
    for k, q in enumerate(X):
        near = [pos[(q[0] + a, q[1] + b)] for a in (-1, 1) for b in (-1, 1) if (q[0] + a, q[1] + b) in pos]
        c.append("DETECTOR", [stim.target_rec(a - nd) for a in near] + [stim.target_rec(k - n - nd)], (q[0], q[1], 1))
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(pos[(1, 2 * j + 1)] - nd) for j in range(m)], 0)
    return c, X


def merged(dem):
    """mechanisms of a detector error model, those with the same effect put together; detectors are numbered layer by layer"""
    acc = {}
    for ins in dem.flattened():
        if ins.type != "error":
            continue
        det = tuple(sorted(t.val for t in ins.targets_copy() if t.is_relative_detector_id()))
        ob = sum(1 for t in ins.targets_copy() if t.is_logical_observable_id()) % 2
        if not det:
            assert not ob, "a flip of the answer without an event"
            continue
        q, a = acc.get((det, ob), 0.0), ins.args_copy()[0]
        acc[(det, ob)] = q * (1 - a) + a * (1 - q)
    return acc


def strip(d, m, T, p):
    """the decoding graph of the circuit as a list of mechanisms, in the order of the columns"""
    c, X = circuit(d, m, T, p)
    acc = merged(c.detector_error_model())
    col = {t * len(X) + k: (q[0], q[1], t) for t in range(T) for k, q in enumerate(X)}
    mech = [(q, list(det), ob) for (det, ob), q in acc.items()]
    # an edge to the first side of a detector in the first column and an edge to the second side of one in the last column are told apart by the flip of the answer
    mech.sort(key=lambda e: (min(col[k][0] for k in e[1]), 1 - e[2], max(col[k][0] for k in e[1]), sorted(col[k] for k in e[1])))
    assert all(len(e[1]) <= 2 for e in mech)
    return mech


# ----------------------------------------------------------------------------------------------------------------------- the exact odds

def plan(mech):
    """what to do in which order: open a detector, apply a mechanism, close a detector"""
    last = {}
    for k, (_, det, _) in enumerate(mech):
        for v in det:
            last[v] = k
    act, steps, width = [], [], 0
    for k, (q, det, ob) in enumerate(mech):
        for v in det:
            if v not in act:
                act.append(v)
                steps.append(("open",))
        width = max(width, len(act))
        steps.append(("mech", q, sum(1 << act.index(v) for v in det), ob))
        for v in sorted(det, key=lambda v: -act.index(v)):
            if last[v] == k:
                steps.append(("close", act.index(v)))
                act.remove(v)
    assert not act
    return steps, width


def population(steps, N, rng, weights=None, events=None):
    """N runs near a tie: ln of the norm, weights, D and the difference of the least weights.  weights: function of p; events: given events instead of drawn ones (tests)"""
    x = np.zeros((N, 2, 1))
    x[:, 0] = 1.0
    y = np.full((N, 2, 1), np.inf)
    y[:, 0] = 0.0
    lw, norm, seen, prev = np.zeros(N), 0.0, 0, np.zeros(N)
    log_scale = np.zeros(N)
    for s in steps:
        if s[0] == "open":
            x = np.concatenate((x, np.zeros_like(x)), axis=2)
            y = np.concatenate((y, np.full_like(y, np.inf)), axis=2)
        elif s[0] == "mech":
            q, mask, ob = s[1:]
            idx = np.arange(x.shape[2]) ^ mask
            a, b = (x[:, ::-1] if ob else x)[:, :, idx], (y[:, ::-1] if ob else y)[:, :, idx]
            x = (1 - q) * x + q * a
            y = np.minimum(y, b + (weights(q) if weights else math.log((1 - q) / q)))
        else:
            k = s[1]
            u = x.reshape(N, 2, -1, 2, 1 << k)
            z = u.sum(axis=(2, 4))                                                           # N x answer x event
            if events is None:
                r = np.sqrt(z[:, 0] * z[:, 1])
                f = r.sum(axis=1)
                c = (rng.random(N) * f >= r[:, 0]).astype(np.int64)
                lw += np.log(f) - prev                                                       # prev: ln sqrt(Z_0 Z_1) after the last event
            else:
                c = np.broadcast_to(events[:, seen], (N,)).astype(np.int64)
                seen += 1
            i = np.arange(N)
            x = np.moveaxis(u, 3, 1)[i, c].reshape(N, 2, -1)
            y = np.moveaxis(y.reshape(N, 2, -1, 2, 1 << k), 3, 1)[i, c].reshape(N, 2, -1)
            t = x.sum(axis=(1, 2))
            x /= t[:, None, None]
            log_scale += np.log(t)
            if events is None:
                prev = np.log(r[i, c] / t)
                w = np.exp(lw - lw.max())
                if w.sum() ** 2 < 0.5 * N * (w ** 2).sum():                                  # resample
                    norm += lw.max() + math.log(w.mean())
                    j = np.searchsorted(np.cumsum(w) / w.sum(), (np.arange(N) + rng.random()) / N)
                    j = np.minimum(j, N - 1)
                    x, y, prev, lw = x[j], y[j], prev[j], np.zeros(N)
    z = x[:, :, 0]
    return norm, lw, np.log(z[:, 0] / z[:, 1]), y[:, 1, 0] - y[:, 0, 0], log_scale + np.log(z.sum(axis=1))


def sums(norm, lw, D, M):
    """P, W, B from one population: with the exact odds and with the least weights; everything over exp(norm)"""
    w = np.exp(lw)
    n = len(w)
    a = np.abs(D)
    out = {"Z": float(w.sum() / n), "P": float((w * np.exp(-a / 2)).sum() / n), "W": [], "B": [], "h": []}
    for g in G:
        o = a <= g
        out["W"].append(float((w * np.where(o, 2 * np.cosh(a / 2), np.exp(-a / 2))).sum() / n))
        out["B"].append(float((w * np.where(o, 0.0, np.exp(-a / 2))).sum() / n))
    out["var"] = float((w * D ** 2).sum() / w.sum())
    out["h"] = [float((w * (np.floor(a) == k)).sum() / n) for k in range(12)]
    # the reference is the lighter explanation; right answer 0 has the weight exp(D/2), right answer 1 exp(-D/2); ties count one half
    r0, r1 = w * np.exp(D / 2), w * np.exp(-D / 2)

    def low(g, strict):
        """probability that the difference (wrong less right) is at most g (or below g)"""
        e = 1e-9
        if strict:
            return float((r0 * (M < g - e)).sum() + (r1 * (-M < g - e)).sum()) / n
        return float((r0 * (M <= g + e)).sum() + (r1 * (-M <= g + e)).sum()) / n
    out["mP"] = (low(0.0, True) + low(0.0, False)) / 2
    out["mW"], out["mB"] = [low(g, False) for g in G], [low(-g, True) for g in G]
    return norm, out


def run(mech, N, batches, seed, weights=None):
    steps, width = plan(mech)
    res = []
    for b in range(batches):
        rng = np.random.default_rng([20261224, 31, seed, b])
        norm, lw, D, M, _ = population(steps, N, rng, weights)
        res.append(sums(norm, lw, D, M))
    top = max(r[0] for r in res)
    f = np.array([math.exp(r[0] - top) for r in res])
    keys = ["Z", "P", "mP"]
    A = {k: np.array([r[1][k] for r in res]) * f for k in keys}
    for k in ("W", "B", "mW", "mB", "h"):
        A[k] = np.array([r[1][k] for r in res]) * f[:, None]
    A["var"] = np.array([r[1]["var"] * r[1]["Z"] for r in res]) * f

    def ratio(a, b):
        """ratio of two means over the batches, with its standard error (one batch left out at a time)"""
        a, b = np.asarray(a), np.asarray(b)
        with np.errstate(all="ignore"):
            return _ratio(a, b)

    def _ratio(a, b):
        q = a.mean(0) / b.mean(0)
        if len(a) == 1:
            return q, q * float("nan")
        j = [(a.sum(0) - a[i]) / (b.sum(0) - b[i]) for i in range(len(a))]
        return q, np.sqrt((len(a) - 1) * np.mean((np.array(j) - np.mean(j, axis=0)) ** 2, axis=0))
    out = {"N": N, "batches": batches, "width": width, "lnP": float(top + math.log(A["P"].mean())), "lnP.se": float(A["P"].std(ddof=1) / A["P"].mean() / math.sqrt(batches)) if batches > 1 else None}
    root = np.exp(np.array(G) / 2)
    for name, k, m in (("W", "W", "P"), ("B", "B", "P"), ("mW", "mW", "mP"), ("mB", "mB", "mP")):
        q, e = ratio(A[k], A[m][:, None])
        out[name + "/P"], out[name + "/P.se"] = q.tolist(), e.tolist()
    q, e = ratio(A["mP"], A["P"])
    out["mP/P"], out["mP/P.se"] = float(q), float(e)
    q, e = ratio(A["var"], A["Z"])
    out["var"], out["var.se"] = float(q), float(e)
    q, e = ratio(A["h"], A["h"][:, :1])
    out["h/h0"], out["h/h0.se"] = q.tolist(), e.tolist()
    out["W/P/sqrt"], out["B/P*sqrt"] = (np.array(out["W/P"]) / root).tolist(), (np.array(out["B/P"]) * root).tolist()
    return out


# ------------------------------------------------------------------------------------------------------------------------------- tests

def exact(mech):
    """all fault sets of a small code: P, W, B with the exact odds and with the least weights"""
    n, det = len(mech), sorted({v for e in mech for v in e[1]})
    pos = {v: k for k, v in enumerate(det)}
    pr, sy, an, we = np.ones(1), np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(1)
    for q, d, ob in mech:
        m = sum(1 << pos[v] for v in d)
        pr, sy, an, we = np.concatenate((pr * (1 - q), pr * q)), np.concatenate((sy, sy ^ m)), np.concatenate((an, an ^ ob)), np.concatenate((we, we + math.log((1 - q) / q)))
    Z, L = np.zeros((1 << len(det), 2)), np.full((1 << len(det), 2), np.inf)
    np.add.at(Z, (sy, an), pr)
    np.minimum.at(L, (sy, an), we)
    e = Z.min(1)
    a, M = np.abs(np.log(Z[:, 0] / Z[:, 1])), L[:, 1] - L[:, 0]
    out = {"P": e.sum(), "W": [np.where(a <= g, Z.sum(1), e).sum() for g in G], "B": [np.where(a <= g, 0, e).sum() for g in G]}
    lo = lambda g, s: sum((Z[:, k] * ((v < g - 1e-9) if s else (v <= g + 1e-9))).sum() for k, v in ((0, M), (1, -M)))          # noqa: E731
    out["mP"] = (lo(0, True) + lo(0, False)) / 2
    out["mW"], out["mB"] = [lo(g, False) for g in G], [lo(-g, True) for g in G]
    return out


def test():
    import stim
    for d in (3, 5):
        for T in (2, 3):
            c, X = circuit(d, d, T, 0.003)
            ref = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=T - 1, after_clifford_depolarization=0.003, before_round_data_depolarization=0.003,
                                         before_measure_flip_probability=0.003, after_reset_flip_probability=0.003)
            # the same circuit up to the names of the qubits: compare the lists of probabilities of the X part
            xy = {tuple(q) for q in X}
            co = ref.get_detector_coordinates()
            keep = {k for k, v in co.items() if tuple(int(a) for a in v[:2]) in xy or T == 2 and tuple(int(a) for a in v[:2]) in xy}
            acc = {}
            for ins in ref.detector_error_model().flattened():
                if ins.type == "error":
                    de = tuple(sorted((tuple(co[t.val]) for t in ins.targets_copy() if t.is_relative_detector_id() and t.val in keep), key=lambda v: (v[2], v[0], v[1])))
                    ob = sum(1 for t in ins.targets_copy() if t.is_logical_observable_id()) % 2
                    if de or ob:
                        q, a = acc.get((de, ob), 0.0), ins.args_copy()[0]
                        acc[(de, ob)] = q * (1 - a) + a * (1 - q)
            mine = merged(c.detector_error_model())
            a, b = sorted(round(v, 12) for v in acc.values()), sorted(round(v, 12) for v in mine.values())
            print("d = %d, T = %d: stim %d mechanisms, own circuit %d, same probabilities: %s" % (d, T, len(a), len(b), len(a) == len(b) and np.allclose(a, b, atol=1e-10)))
    rng = np.random.default_rng(5)
    for name, mech in (("surface 3 x 3, 5 %", surface(3, 3, lambda c, r: 0.05)), ("surface 5 x 3, unequal", surface(5, 3, lambda c, r: 0.02 * math.exp(rng.normal() / 2))),
                       ("strip 3 x 3, two layers, 1 %", strip(3, 3, 2, 0.01))):
        x, y = exact(mech), run(mech, 4000, 24, 1)
        P = math.exp(y["lnP"])
        z = [(P / x["P"] - 1) / y["lnP.se"], (P * y["mP/P"] / x["mP"] - 1) / math.hypot(y["lnP.se"], y["mP/P.se"])]
        for k, m in (("W", "P"), ("B", "P"), ("mW", "mP"), ("mB", "mP")):
            for i in range(len(G)):
                if x[k][i] > 0 and y[k + "/P.se"][i] > 1e-9:
                    z.append((y[k + "/P"][i] - x[k][i] / x[m]) / y[k + "/P.se"][i])
        print("%s: %d mechanisms, P %.5g exact, %.5g(%.1g) sampled; largest deviation of %d numbers in standard errors %.1f, mean square %.2f"
              % (name, len(mech), x["P"], P, P * y["lnP.se"], len(z), max(abs(v) for v in z), np.mean(np.square(z))))


def main(a):
    code, d, m, T, p, N, batches, seed, path = a[1], int(a[2]), int(a[3]), int(a[4]), float(a[5]), int(a[6]), int(a[7]), int(a[8]), a[9]
    t = time.time()
    mech = surface(d, m, lambda c, r: p) if code == "surface" else strip(d, m, T, p)
    r = dict({"code": code, "d": d, "m": m, "T": T, "p": p, "mechanisms": len(mech), "margins": G}, **run(mech, N, batches, seed))
    r["seconds"] = round(time.time() - t, 1)
    open(path, "a", encoding="utf-8").write(json.dumps(r) + "\n")
    print("%s d=%d m=%d T=%d p=%g: ln P %.2f(%.2g), width^2 %.1f, W/P/sqrt %s, B/P*sqrt %s, weights: W/P %s B/P %s  %.0f s" % (
        code, d, m, T, p, r["lnP"], r["lnP.se"] or 0, r["var"], " ".join("%.3f" % v for v in r["W/P/sqrt"][1::2]), " ".join("%.3f" % v for v in r["B/P*sqrt"][1::2]),
        " ".join("%.2f" % v for v in r["mW/P"][1::2]), " ".join("%.3f" % v for v in r["mB/P"][1::2]), r["seconds"]))


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else main(sys.argv)
