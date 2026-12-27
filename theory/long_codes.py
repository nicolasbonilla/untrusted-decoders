#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
long_codes.py -- worst and best decoder behind the check for codes that are long rows of equal cells, with errors far too rare to be sampled.

The check may judge by
  true       the odds of the two answers computed with the true rates,
  wrong:S:F  the odds computed with a wrong table: every kind of mechanism (same step, same place in the cell) has a rate that is wrong by its own random factor
             between 1/F and F (drawn with seed S),
  weights    the lightest explanation with each answer, weights ln((1-q)/q) of the true rates.
With D the logarithm of the odds that the check sees (right answer over wrong one), the numbers wanted are P = Pr(D < 0), W = Pr(D <= g), B = Pr(D < -g).

Events are drawn detector by detector with a probability in proportion to  Z_0 R^s + Z_1 R^(-s),  where Z_a is the true probability of the events so far with the answer a
(everything that follows summed over) and R the odds of answer 1 over 0 that the check sees so far.  s is chosen such that D has the mean zero.  The factors that this leaves
are carried as weights and the population is resampled when they spread.  Every number of any size is exact but for the spread of the sample.

    python long_codes.py test
    python long_codes.py CODE d m T p CHECK N BATCHES SEED OUT.jsonl          CODE: strip | surface
"""
import json
import math
import sys
import time

import numba as nb
import numpy as np

import tilted

G = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]


@nb.njit(cache=True, fastmath=False)
def mech_sum(x, size, q, mask, ob):
    for n in range(x.shape[0]):
        for i in range(size):
            j = i ^ mask
            if ob == 0:
                if i < j:
                    for a in range(2):
                        u, v = x[n, a, i], x[n, a, j]
                        x[n, a, i], x[n, a, j] = (1 - q) * u + q * v, (1 - q) * v + q * u
            else:
                u, v = x[n, 0, i], x[n, 1, j]
                x[n, 0, i], x[n, 1, j] = (1 - q) * u + q * v, (1 - q) * v + q * u


@nb.njit(cache=True)
def mech_min(y, size, w, mask, ob):
    for n in range(y.shape[0]):
        for i in range(size):
            j = i ^ mask
            if ob == 0:
                if i < j:
                    for a in range(2):
                        u, v = y[n, a, i], y[n, a, j]
                        y[n, a, i], y[n, a, j] = min(u, v + w), min(v, u + w)
            else:
                u, v = y[n, 0, i], y[n, 1, j]
                y[n, 0, i], y[n, 1, j] = min(u, v + w), min(v, u + w)


@nb.njit(cache=True)
def close_sum(x, size, k, z):
    """z[n, answer, event]: sums over the open detectors when detector k takes the value `event`"""
    b = 1 << k
    for n in range(x.shape[0]):
        for a in range(2):
            s0 = s1 = 0.0
            for i in range(size):
                if i & b:
                    s1 += x[n, a, i]
                else:
                    s0 += x[n, a, i]
            z[n, a, 0], z[n, a, 1] = s0, s1


@nb.njit(cache=True)
def close_min(y, size, k, z):
    b = 1 << k
    for n in range(y.shape[0]):
        for a in range(2):
            s0 = s1 = np.inf
            for i in range(size):
                if i & b:
                    s1 = min(s1, y[n, a, i])
                else:
                    s0 = min(s0, y[n, a, i])
            z[n, a, 0], z[n, a, 1] = s0, s1


@nb.njit(cache=True)
def compress(x, size, k, c, scale, add):
    """keep the states with event c[n] at detector k and drop that detector; divide by scale[n] (add = False) or subtract it"""
    low = (1 << k) - 1
    for n in range(x.shape[0]):
        for a in range(2):
            for i in range(size >> 1):
                j = (i & low) | ((i & ~low) << 1) | (c[n] << k)
                x[n, a, i] = x[n, a, j] - scale[n] if add else x[n, a, j] / scale[n]


def prepare(steps, wrong=None):
    """list of steps with the rate that the check assumes"""
    out, k = [], 0
    for s in steps:
        if s[0] == "mech":
            out.append(("mech", s[1], s[2], s[3], s[1] if wrong is None else wrong[k]))
            k += 1
        else:
            out.append(s)
    return out


def population(steps, width, N, rng, check, s, events=None):
    """one population; returns ln of the norm, ln weights, the final Z_a (common scale) and ln R seen by the check"""
    top = 1 << width
    x = np.zeros((N, 2, top))
    x[:, 0, 0] = 1.0
    y = None
    if check == "weights":
        y = np.full((N, 2, top), np.inf)
        y[:, 0, 0] = 0.0
    elif check == "wrong":
        y = np.zeros((N, 2, top))
        y[:, 0, 0] = 1.0
    size, lw, norm, prev, seen = 1, np.zeros(N), 0.0, np.zeros(N), 0
    z, t = np.zeros((N, 2, 2)), np.zeros((N, 2, 2))
    idx = np.arange(N)
    lnR = np.zeros(N)
    for st in steps:
        if st[0] == "open":
            x[:, :, size:2 * size] = 0.0
            if y is not None:
                y[:, :, size:2 * size] = np.inf if check == "weights" else 0.0
            size *= 2
        elif st[0] == "mech":
            _, q, mask, ob, qt = st
            mech_sum(x, size, q, mask, ob)
            if check == "weights":
                mech_min(y, size, math.log((1 - qt) / qt), mask, ob)
            elif check == "wrong":
                mech_sum(y, size, qt, mask, ob)
        else:
            k = st[1]
            close_sum(x, size, k, z)
            with np.errstate(all="ignore"):
                if check == "true":
                    R = np.log(z[:, 1] / z[:, 0])                                            # N x event
                elif check == "weights":
                    close_min(y, size, k, t)
                    R = t[:, 0] - t[:, 1]
                else:
                    close_sum(y, size, k, t)
                    R = np.log(t[:, 1] / t[:, 0])
                # before the first mechanism with a flip of the answer only one answer is possible: no tilt then
                r = np.where(np.isfinite(R), z[:, 0] * np.exp(s * np.where(np.isfinite(R), R, 0)) + z[:, 1] * np.exp(-s * np.where(np.isfinite(R), R, 0)), z.sum(axis=1))
            if events is None:
                f = r.sum(axis=1)
                c = (rng.random(N) * f >= r[:, 0]).astype(np.int64)
                lw += np.log(f) - prev
            else:
                c = np.full(N, int(events[seen]), np.int64)
                seen += 1
            sc = z[idx, 0, c] + z[idx, 1, c]
            compress(x, size, k, c, sc, False)
            if check == "weights":
                compress(y, size, k, c, np.minimum(t[idx, 0, c], t[idx, 1, c]), True)
            elif check == "wrong":
                compress(y, size, k, c, t[idx, 0, c] + t[idx, 1, c], False)
            size //= 2
            lnR = R[idx, c]
            prev = np.log(r[idx, c] / sc)
            if events is None:
                w = np.exp(lw - lw.max())
                if w.sum() ** 2 < 0.5 * N * (w ** 2).sum():
                    norm += lw.max() + math.log(w.mean())
                    j = np.minimum(np.searchsorted(np.cumsum(w) / w.sum(), (idx + rng.random()) / N), N - 1)
                    x[:, :, :size] = x[j, :, :size]
                    if y is not None:
                        y[:, :, :size] = y[j, :, :size]
                    prev, lnR, lw = prev[j], lnR[j], np.zeros(N)
    return norm, lw, x[:, :, 0].copy(), lnR


def sums(norm, lw, z, R, s):
    """probabilities over exp(norm): D is -R for the right answer 0 and +R for the right answer 1"""
    psi = z[:, 0] * np.exp(s * R) + z[:, 1] * np.exp(-s * R)
    w0, w1 = np.exp(lw) * z[:, 0] / psi / len(lw), np.exp(lw) * z[:, 1] / psi / len(lw)
    e = 1e-9

    def low(g, strict):
        if strict:
            return float((w0 * (-R < g - e)).sum() + (w1 * (R < g - e)).sum())
        return float((w0 * (-R <= g + e)).sum() + (w1 * (R <= g + e)).sum())
    out = {"P": (low(0.0, True) + low(0.0, False)) / 2, "W": [low(g, False) for g in G], "B": [low(-g, True) for g in G]}
    t0, t1 = np.exp(lw) * z[:, 0] * np.exp(s * R) / psi, np.exp(lw) * z[:, 1] * np.exp(-s * R) / psi                # the tilted law
    out["Z"], out["m1"], out["m2"] = float((t0 + t1).sum()), float((-t0 * R + t1 * R).sum()), float(((t0 + t1) * R ** 2).sum())
    return norm, out


def kinds(d, m, T, p):
    """mechanisms of the strip and, for each, its kind: the same for mechanisms that a shift by one cell (two columns of checks) carries into each other"""
    c, X = tilted.circuit(d, m, T, p)
    col = {t * len(X) + k: (q[0], q[1], t) for t in range(T) for k, q in enumerate(X)}
    mech = tilted.strip(d, m, T, p)
    out = []
    for q, det, ob in mech:
        v = sorted(col[k] for k in det)
        x0 = v[0][0]
        side = ob or (1 if len(v) == 1 else 0)
        out.append(("end" if side else "in", x0 % 4 if not side else (0 if ob else 1), tuple((a[0] - x0, a[1], a[2]) for a in v)))
    return mech, out


def find_s(steps, width, check, rng, s=0.5):
    """the tilt at which D has the mean zero (bisection with small populations; any value gives right results, a good one gives small errors)"""
    if check == "true":
        return 0.5
    lo, hi = 0.05, 1.2
    for _ in range(12):
        s = (lo + hi) / 2
        norm, lw, z, R = population(steps, width, 400, rng, check, s)
        o = sums(norm, lw, z, R, s)[1]
        if o["m1"] > 0:
            lo = s
        else:
            hi = s
    return round((lo + hi) / 2, 3)


def run(code, d, m, T, p, check, N, batches, seed):
    name = check.split(":")
    rng = np.random.default_rng([20261224, 37, seed, 10 ** 6])
    if code == "strip":
        mech, kind = kinds(d, m, T, p)
    else:
        mech, kind = tilted.surface(d, m, lambda c, r: p), None
    steps, width = tilted.plan(mech)
    wrong = None
    if name[0] == "wrong":
        F = float(name[2])
        r2, fac = np.random.default_rng([20261224, 41, int(name[1])]), {}
        for k in sorted(set(kind)):
            fac[k] = math.exp(r2.uniform(-1, 1) * math.log(F))
        wrong = [min(0.45, e[0] * fac[k]) for e, k in zip(mech, kind)]
    steps = prepare(steps, wrong)
    s = find_s(steps, width, name[0], rng)
    res = []
    for b in range(batches):
        r3 = np.random.default_rng([20261224, 37, seed, b])
        res.append(sums(*population(steps, width, N, r3, name[0], s), s))
    top = max(r[0] for r in res)
    f = np.array([math.exp(r[0] - top) for r in res])
    P = np.array([r[1]["P"] for r in res]) * f
    W, B = np.array([r[1]["W"] for r in res]) * f[:, None], np.array([r[1]["B"] for r in res]) * f[:, None]
    Z, m1, m2 = (np.array([r[1][k] for r in res]) * f for k in ("Z", "m1", "m2"))
    out = {"code": code, "d": d, "m": m, "T": T, "p": p, "check": check, "margins": G, "mechanisms": len(mech), "width": width, "tilt": s, "N": N, "batches": batches,
           "lnP": float(top + math.log(P.mean()))}

    def jack(fun):
        """value and standard error, one batch left out at a time"""
        with np.errstate(all="ignore"):
            v = np.asarray(fun(np.ones(len(res), bool)), float)
            j = np.array([fun(np.arange(len(res)) != k) for k in range(len(res))], float)
            e = np.sqrt((len(res) - 1) * np.mean((j - j.mean(0)) ** 2, axis=0))
        return v.tolist(), e.tolist()
    g = np.array(G)
    out["lnP.se"] = jack(lambda k: math.log(P[k].mean()))[1]
    out["W/P"], out["W/P.se"] = jack(lambda k: W[k].mean(0) / P[k].mean())
    out["B/P"], out["B/P.se"] = jack(lambda k: B[k].mean(0) / P[k].mean())
    out["mean"], out["mean.se"] = jack(lambda k: np.sqrt(W[k].mean(0) * B[k].mean(0)) / P[k].mean())                 # geometric mean of worst and best over the reference
    out["s"], out["s.se"] = jack(lambda k: np.log(W[k].mean(0) / B[k].mean(0)) / (2 * g))                             # the slope
    out["center"], out["center.se"] = jack(lambda k: m1[k].mean() / Z[k].mean())
    out["var"], out["var.se"] = jack(lambda k: m2[k].mean() / Z[k].mean() - (m1[k].mean() / Z[k].mean()) ** 2)
    return out


def exact(mech, assumed, check):
    """all fault sets of a small code"""
    det = sorted({v for e in mech for v in e[1]})
    pos = {v: k for k, v in enumerate(det)}
    pr, qr, sy, an, we = np.ones(1), np.ones(1), np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1)
    for (q, d, ob), qt in zip(mech, assumed):
        k = sum(1 << pos[v] for v in d)
        pr, qr = np.concatenate((pr * (1 - q), pr * q)), np.concatenate((qr * (1 - qt), qr * qt))
        sy, an, we = np.concatenate((sy, sy ^ k)), np.concatenate((an, an ^ ob)), np.concatenate((we, we + math.log((1 - qt) / qt)))
    n = 1 << len(det)
    Z, Q, L = np.zeros((n, 2)), np.zeros((n, 2)), np.full((n, 2), np.inf)
    np.add.at(Z, (sy, an), pr)
    np.add.at(Q, (sy, an), qr)
    np.minimum.at(L, (sy, an), we)
    R = L[:, 0] - L[:, 1] if check == "weights" else np.log(Q[:, 1] / Q[:, 0])
    lo = lambda g, st: sum((Z[:, a] * ((v < g - 1e-9) if st else (v <= g + 1e-9))).sum() for a, v in ((0, -R), (1, R)))        # noqa: E731
    return {"P": (lo(0, True) + lo(0, False)) / 2, "W": [lo(g, False) for g in G], "B": [lo(-g, True) for g in G]}


def test():
    for code, d, m, T, p, check in (("strip", 3, 3, 2, 0.01, "true"), ("strip", 3, 3, 2, 0.01, "wrong:1:4"), ("strip", 3, 3, 2, 0.01, "weights"), ("surface", 5, 3, 1, 0.05, "true"), ("surface", 5, 3, 1, 0.05, "weights")):
        name = check.split(":")
        if code == "strip":
            mech, kind = kinds(d, m, T, p)
        else:
            mech, kind = tilted.surface(d, m, lambda c, r: p), None
        assumed = [e[0] for e in mech]
        if name[0] == "wrong":
            F = float(name[2])
            r2, fac = np.random.default_rng([20261224, 41, int(name[1])]), {}
            for k in sorted(set(kind)):
                fac[k] = math.exp(r2.uniform(-1, 1) * math.log(F))
            assumed = [min(0.45, e[0] * fac[k]) for e, k in zip(mech, kind)]
        x, y = exact(mech, assumed, name[0]), run(code, d, m, T, p, check, 4000, 30, 3)
        P = math.exp(y["lnP"])
        z = [(P / x["P"] - 1) / y["lnP.se"]]
        for k in ("W", "B"):
            for i in range(len(G)):
                if x[k][i] > 0 and y[k + "/P.se"][i] > 1e-9:
                    z.append((y[k + "/P"][i] - x[k][i] / x["P"]) / y[k + "/P.se"][i])
        print("%-8s %d x %d x %d, %-9s %3d mechanisms, tilt %.3f: P %.6g exact, %.6g(%.1g) sampled; %d numbers, largest deviation %.1f standard errors, mean square %.2f"
              % (code, d, m, T, check, len(mech), y["tilt"], x["P"], P, P * y["lnP.se"], len(z), max(abs(v) for v in z), np.mean(np.square(z))))


def main(a):
    code, d, m, T, p, check, N, batches, seed, path = a[1], int(a[2]), int(a[3]), int(a[4]), float(a[5]), a[6], int(a[7]), int(a[8]), int(a[9]), a[10]
    t = time.time()
    r = run(code, d, m, T, p, check, N, batches, seed)
    r["seconds"] = round(time.time() - t, 1)
    open(path, "a", encoding="utf-8").write(json.dumps(r) + "\n")
    f = lambda k, n=3: " ".join("%.*f(%.0f)" % (n, r[k][i], 10 ** n * r[k + ".se"][i]) for i in (1, 3, 5, 7))                        # noqa: E731
    print("%s d=%d m=%d T=%d p=%g %s tilt %.3f: P %.3g(%.1f%%) center %.2f var %.1f | sqrt(WB)/P %s | s %s | %.0f s" % (
        code, d, m, T, p, check, r["tilt"], math.exp(r["lnP"]), 100 * r["lnP.se"], r["center"], r["var"], f("mean"), f("s"), r["seconds"]), flush=True)


if __name__ == "__main__":
    test() if sys.argv[1] == "test" else main(sys.argv)
