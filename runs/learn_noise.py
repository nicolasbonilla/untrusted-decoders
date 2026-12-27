#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
learn_noise.py -- the probabilities of all faults of a memory experiment from its events alone (no answer is looked at).

The likelihood of all events of a run is out of reach, but not that of a small window of checks and layers.  For a window with n events per place in time

    P(s) = 2^-n sum_k (-1)^(k.s) exp(-sum_e theta_e [k.e odd]),      theta_e = -ln(1 - 2 p_e),

and faults that look the same inside the window add their theta.  The sums over k are Walsh-Hadamard transforms, so one window costs milliseconds.  All that the fit needs of the data is how often every pattern was
seen in the window: the cost does not depend on the number of runs, and all runs of an experiment can be used.  The sum of the logarithms over many overlapping windows (composite likelihood, as in arXiv:2602.19722, which
contracts a network for every run) is maximized under theta >= 0.

The same transform gives the derivative for EVERY pattern of events, also for patterns that no fault of the model makes: the data say which faults are missing (missing()).

Faults are tied in time as in noise_models.py: `head` first layers and `tail` last layers have values of their own.

    python learn_noise.py test                              recovery of a known model from simulated events
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import noise_models as NM                                                            # noqa: E402

def say(x):
    print(x, flush=True)


FLOOR = 1e-4                                                                         # share of a flat background, for bursts that no model of single faults explains


@nb.njit(cache=True, fastmath=True, nogil=True)
def _wht(a, h, n):
    """steps h, 2 h, ... below n, two at a time"""
    while 4 * h <= n:
        for i in range(0, len(a), 4 * h):
            b, c, d, e = a[i:i + h], a[i + h:i + 2 * h], a[i + 2 * h:i + 3 * h], a[i + 3 * h:i + 4 * h]
            for j in range(h):
                p, q, r, s = b[j] + c[j], b[j] - c[j], d[j] + e[j], d[j] - e[j]
                b[j], c[j], d[j], e[j] = p + r, q + s, p - r, q - s
        h *= 4
    if h < n:
        for i in range(0, len(a), 2 * h):
            b, c = a[i:i + h], a[i + h:i + 2 * h]
            for j in range(h):
                p, q = b[j], c[j]
                b[j], c[j] = p + q, p - q


@nb.njit(cache=True, fastmath=True, nogil=True)
def wht(a):
    """Walsh-Hadamard transform in place, first inside pieces that fit the cache"""
    n = len(a)
    m = min(n, 4096)
    for i in range(0, n, m):
        _wht(a[i:i + m], 1, m)
    if n > m:
        _wht(a, m, n)


@nb.njit(cache=True, fastmath=True, nogil=True)
def _window(v, N, floor, slope):
    """logarithm of the likelihood of the counts N, and in v the derivative with respect to theta of every pattern"""
    n = len(v)
    tot = v.sum()
    wht(v)
    Q = np.empty(n)
    for k in range(n):
        Q[k] = math.exp(-(tot - v[k]) / 2)
    P = Q.copy()
    wht(P)
    L, R = 0.0, np.zeros(n)
    for s in range(n):
        if N[s] > 0:
            p = (1 - floor) * P[s] / n + floor / n
            L += N[s] * math.log(p)
            R[s] = N[s] * (1 - floor) / p
    if slope:
        wht(R)
        g = 0.0
        for k in range(n):
            R[k] *= -Q[k] / n
            g += R[k]
        wht(R)
        for k in range(n):
            v[k] = (g - R[k]) / 2
    return L


@nb.njit(cache=True)
def _codes(E, sites, out):
    """bits of the sites of a window, for every run and layer"""
    for i in range(E.shape[0]):
        for t in range(E.shape[1]):
            c = 0
            for j in range(len(sites)):
                c |= int(E[i, t, sites[j]]) << j
            out[i, t] = c


@nb.njit(cache=True)
def _count(C, m, L, a, b, N):
    for i in range(C.shape[0]):
        for t in range(a, b):
            c = 0
            for j in range(L):
                c |= int(C[i, t + j]) << (m * j)
            N[c] += 1


class Sites(object):
    """the checks of one layer, on a grid with unit steps between neighbours"""

    def __init__(self, places):
        P = np.asarray(places).astype(int)
        self.places, self.last = P, int(P[:, 2].max())
        u, v = (P[:, 0] + P[:, 1]) // 2, (P[:, 0] - P[:, 1]) // 2
        if ((P[:, 0] + P[:, 1]) % 2).any():                                           # checks at odd sums
            u, v = (P[:, 0] + P[:, 1] + 1) // 2, (P[:, 0] - P[:, 1] + 1) // 2
        self.sites = sorted(set(zip(P[:, 0].tolist(), P[:, 1].tolist())))
        self.at = {s: i for i, s in enumerate(self.sites)}
        self.site = np.array([self.at[(int(a), int(b))] for a, b, _t in P])
        g = {self.at[(int(a), int(b))]: (int(x), int(y)) for (a, b, _t), x, y in zip(P, u, v)}
        self.grid = np.array([g[i] for i in range(len(self.sites))])
        self.grid -= self.grid.min(0)

    def events(self, dets):
        """[runs, layers, sites]"""
        E = np.zeros((len(dets), self.last + 1, len(self.sites)), dtype=np.uint8)
        E[:, self.places[:, 2], self.site] = dets
        return E

    def blocks(self, a, b):
        """all windows of a x b places of the grid, without those inside another one"""
        G, out = self.grid, []
        for x in range(-a + 1, G[:, 0].max() + 1):
            for y in range(-b + 1, G[:, 1].max() + 1):
                k = np.flatnonzero((G[:, 0] >= x) & (G[:, 0] < x + a) & (G[:, 1] >= y) & (G[:, 1] < y + b))
                if len(k):
                    out.append(tuple(k.tolist()))
        out = sorted(set(out), key=lambda k: (-len(k), k))
        keep = []
        for k in out:
            if not any(set(k) <= set(q) for q in keep):
                keep.append(k)
        return keep


class Window(object):
    def __init__(self, sites, L, where):
        """where: ("middle",), ("first", layer of its first layer) or ("last", its last layer counted from the end: 0, -1, ...)"""
        self.sites, self.L, self.where, self.m = tuple(sites), L, where, len(sites)
        self.n = self.m * L
        self.N, self.seen = np.zeros(1 << self.n, dtype=np.uint32), 0
        self.bit = {s: j for j, s in enumerate(self.sites)}

    def add(self, C, last, head, tail):
        if self.where[0] == "middle":
            a, b = head + 1, last - tail - self.L + 1                                 # all faults that touch the window belong to the middle
        elif self.where[0] == "first":
            a = self.where[1]
            b = a + 1
        else:
            a = last + self.where[1] - self.L + 1
            b = a + 1
        if b > a:
            _count(C, self.m, self.L, a, b, self.N)
            self.seen += (b - a) * len(C)
        return max(0, b - a) * len(C)


class Learner(object):
    """classes: [(shape, tag)], shape = ((site, layer), ...) from its first layer on"""

    def __init__(self, places, text, head=2, tail=2, shapes=((3, 3, 2), (2, 3, 3), (3, 2, 3)), ends=((3, 3, 2),), what=("middle",), threads=4):
        self.S, self.head, self.tail, self.threads = Sites(places), head, tail, threads
        S, last = self.S, self.S.last
        self.classes, self.theta0 = [], []
        self.lines = []                                                               # class of every line of the text
        at, val = {}, []
        for p, d, l in NM.faults(text):
            t = S.places[list(d), 2]
            t0 = int(t.min())
            sh = tuple(sorted((int(S.site[i]), int(S.places[i, 2]) - t0) for i in d))
            tag = ("first", t0) if t0 < head else (("last", t0 - last) if t0 > last - tail - 1 else ("middle",))
            k = (sh, tag)
            if k not in at:
                at[k] = len(at)
                val.append([])
            val[at[k]].append(-math.log(max(1 - 2 * p, 1e-9)))
            self.lines.append(at[k])
        self.classes, self.theta0 = list(at), np.array([np.mean(v) for v in val])
        self.at, self.windows = at, []
        for w in what:
            if w == "middle":
                for a, b, L in shapes:
                    self.windows += [Window(k, L, ("middle",)) for k in S.blocks(a, b)]
            else:
                for a, b, L in ends:
                    for k in S.blocks(a, b):
                        for q in range(head + 1):
                            self.windows.append(Window(k, L, (w, q if w == "first" else -q)))
        self.maps()

    def maps(self):
        """for every window the patterns that the classes make in it, once for every shift in time"""
        cid = np.array([c for c, (sh, _g) in enumerate(self.classes) for _x in sh])
        site, lay = np.array([x for sh, _g in self.classes for x in sh], dtype=np.int64).reshape(-1, 2).T
        kind = np.array([{"middle": 0, "first": 1, "last": 2}[g[0]] for _s, g in self.classes])
        off = np.array([g[1] if len(g) > 1 else 0 for _s, g in self.classes])
        n, most, self.M = len(self.classes), int(lay.max()) if len(lay) else 0, []
        for w in self.windows:
            bit = np.full(len(self.S.sites), -1, dtype=np.int64)
            bit[list(w.sites)] = np.arange(w.m)
            b, masks, cls = bit[site], [], []
            for q in range(-most, w.L):                                               # layer of the first layer of the fault in the window
                if w.where[0] == "middle":
                    good = kind == 0
                elif w.where[0] == "first":
                    good = ((kind == 1) & (off - w.where[1] == q)) | ((kind == 0) & (q + w.where[1] >= self.head))
                else:
                    a = w.where[1] - w.L + 1                                          # the first layer of the window, counted from the end
                    good = ((kind == 2) & (off - a == q)) | ((kind == 0) & (q + a <= -self.tail - 1))
                k = np.flatnonzero((b >= 0) & (lay + q >= 0) & (lay + q < w.L) & good[cid])
                if len(k):
                    m = np.bincount(cid[k], weights=2.0 ** (b[k] + w.m * (lay[k] + q)), minlength=n).astype(np.int64)
                    c = np.flatnonzero(m)
                    masks.append(m[c])
                    cls.append(c)
            self.M.append((np.concatenate(masks) if masks else np.zeros(0, np.int64), np.concatenate(cls) if cls else np.zeros(0, np.int64)))

    def around(self, a=2, b=2, layers=2, least=1, most=8):
        """all patterns of events on a x b neighbouring checks and `layers` layers that no class of the middle makes: the marks of a fault that upsets the checks around one place"""
        have, new = {sh for sh, g in self.classes if g[0] == "middle"}, set()
        for k in self.S.blocks(a, b):
            cells = [(s, t) for t in range(layers) for s in k]
            for m in range(1, 1 << len(cells)):
                sh = [cells[i] for i in range(len(cells)) if m >> i & 1]
                if least <= len(sh) <= most:
                    t0 = min(t for _s, t in sh)
                    sh = tuple(sorted((s, t - t0) for s, t in sh))
                    if sh not in have:
                        new.add(sh)
        return sorted(new)

    def extend(self, shapes, theta=0.0):
        """more classes for the middle"""
        for sh in shapes:
            if (sh, ("middle",)) not in self.at:
                self.at[(sh, ("middle",))] = len(self.classes)
                self.classes.append((sh, ("middle",)))
        self.theta0 = np.concatenate([self.theta0, np.full(len(self.classes) - len(self.theta0), theta)])
        self.maps()

    def data(self, dets, places=None, size=None):
        """counts the patterns of these runs (any number of rounds, `places` of their events)"""
        S = Sites(places) if places is not None else self.S
        size = size or max(200, 60000 // (S.last + 1))
        assert S.sites == self.S.sites
        done = 0
        for a in range(0, len(dets), size):
            E = S.events(dets[a:a + size])
            C, last = {}, S.last
            for w in self.windows:
                if w.sites not in C:
                    C[w.sites] = np.zeros(E.shape[:2], dtype=np.int32)
                    _codes(E, np.array(w.sites), C[w.sites])
                done += w.add(C[w.sites], last, self.head, self.tail)
        return done

    def value(self, theta, slope=True, floor=FLOOR):
        def one(k):
            w, (mask, cls) = self.windows[k], self.M[k]
            if not w.seen:
                return 0.0, 0.0
            v = np.bincount(mask, weights=theta[cls], minlength=1 << w.n)
            L = _window(v, w.N, floor, slope)
            return L, np.bincount(cls, weights=v[mask], minlength=len(theta)) if slope else 0.0
        with ThreadPoolExecutor(self.threads) as X:
            R = list(X.map(one, range(len(self.windows))))
        return sum(x[0] for x in R), sum((x[1] for x in R), np.zeros(len(theta)))

    def expect(self, theta, i):
        """the probability of every pattern in window i"""
        (mask, cls), n = self.M[i], self.windows[i].n
        v = np.bincount(mask, weights=theta[cls], minlength=1 << n)
        t = v.sum()
        wht(v)
        v = np.exp(-(t - v) / 2)
        wht(v)
        return np.maximum(v, 0.0) / len(v)

    def fit(self, theta=None, steps=150, log=say, least=1e-8, seen=None, show=25):
        """theta >= 0 with the largest composite likelihood; classes that no window sees keep their value"""
        from scipy.optimize import minimize
        x0 = np.maximum(self.theta0 if theta is None else theta, least)
        used = np.zeros(len(x0), dtype=bool)
        for w, (_m, cls) in zip(self.windows, self.M):
            if w.seen:
                used[cls] = True
        k = np.flatnonzero(used if seen is None else used & seen)
        scale = np.sqrt(np.maximum(x0[k], 2e-4))
        total = sum(float(w.seen) for w in self.windows)
        first, t0, count = None, time.time(), [0]

        def f(u):
            th = x0.copy()
            th[k] = u * scale
            L, g = self.value(th)
            count[0] += 1
            if show and count[0] % show == 0:
                log("    value %d: %.7f, %.0f s" % (count[0], -L / total, time.time() - t0))
            return -L / total, -g[k] * scale / total
        first = f(x0[k] / scale)[0]
        r = minimize(f, x0[k] / scale, jac=True, method="L-BFGS-B", bounds=[(least / s, None) for s in scale], options={"maxiter": steps, "maxcor": 30, "ftol": 1e-13, "gtol": 1e-9})
        th = x0.copy()
        th[k] = r.x * scale
        log("  fit: %d classes, %d windows, %.3g patterns; -ln P for a window %.6f -> %.6f; %d steps, %d values, %.0f s; %s" % (
            len(k), len(self.windows), total, first, r.fun, r.nit, count[0], time.time() - t0, r.message if isinstance(r.message, str) else r.message.decode()))
        return th

    def missing(self, theta, most=60, weight=4, floor=FLOOR):
        """patterns that no class makes and that the data ask for: [(gain in ln P, theta, shape)], from the middle windows; a pattern seen in several windows is judged by all of them together"""
        have = {sh for sh, tag in self.classes if tag[0] == "middle"}
        score = {}
        for w, (mask, cls) in zip(self.windows, self.M):
            if w.where[0] != "middle" or not w.seen:
                continue
            v = np.bincount(mask, weights=theta[cls], minlength=1 << w.n)
            tot = v.sum()
            Q = v.copy()
            wht(Q)
            P = np.exp(-(tot - Q) / 2)
            wht(P)
            P = (1 - floor) * P / len(P) + floor / len(P)
            _window(v, w.N, floor, True)                                              # v: the derivative for every pattern
            pop = np.array([bin(i).count("1") for i in range(1 << 9)])
            size = pop[np.arange(1 << w.n) & 511] + pop[(np.arange(1 << w.n) >> 9) & 511] + (pop[np.arange(1 << w.n) >> 18] if w.n > 18 else 0)
            ok = (size >= 1) & (size <= weight) & (v > 0)
            for m in np.flatnonzero(ok)[np.argsort(-v[ok])[:400]]:
                bits = [(w.sites[j % w.m], j // w.m) for j in range(w.n) if m >> j & 1]
                t0 = min(t for _s, t in bits)
                sh = tuple(sorted((s, t - t0) for s, t in bits))
                if sh in have:
                    continue
                s = np.arange(1 << w.n)
                h = (P[s ^ m] / P - 1) / 2
                info = float((w.N * h * h).sum())
                a = score.setdefault(sh, [0.0, 0.0, 0])
                a[0], a[1], a[2] = a[0] + v[m], a[1] + info, a[2] + 1
        out = [(g * g / (2 * i), g / i, sh, c) for sh, (g, i, c) in score.items() if i > 0]
        return sorted(out, reverse=True)[:most]

    def text(self, template, theta):
        """the template (same rounds as the text given at the start) with the fitted values"""
        return NM.write(template, (1 - np.exp(-theta[np.array(self.lines)])) / 2)


def simulate(text, shots, seed):
    import stim
    s = stim.DetectorErrorModel(text).compile_sampler(seed=seed)
    d, _o, _e = s.sample(shots)
    return d.astype(np.uint8)


def test(pack, truth="rl", start="si", shots=20000):
    z = np.load(pack, allow_pickle=False)
    a, b = (bytes(z["dem_" + k]).decode("utf-8") for k in (truth, start))
    t0 = time.time()
    X, places = simulate(a, shots, 5), z["places"]
    print("simulated %d runs, %.1f s" % (shots, time.time() - t0), flush=True)
    K = Learner(places, b)
    print("%d classes, %d windows, %.1f s" % (len(K.classes), len(K.windows), time.time() - t0), flush=True)
    K.data(X)
    print("counted, %.1f s" % (time.time() - t0), flush=True)
    true = Learner(places, a, shapes=()).theta0
    mid = np.array([tag[0] == "middle" for _s, tag in K.classes])
    x = K.theta0.copy()
    x[~mid] = true[~mid]
    print("one value: %.2f s" % (lambda t: (K.value(x), time.time() - t)[1])(time.time()), flush=True)
    L0, _ = K.value(np.where(mid, true, x), slope=False)
    th = K.fit(x)
    L1, _ = K.value(th, slope=False)
    L2, _ = K.value(x, slope=False)
    print("ln P: start %.1f, truth %.1f, fit %.1f (above the truth: %.1f; classes / 2 = %.1f)" % (L2 - L0, 0, L1 - L0, L1 - L0, mid.sum() / 2))
    for lo, hi in ((0, 5e-4), (5e-4, 2e-3), (2e-3, 1e-2), (1e-2, 1)):
        k = mid & (true / 2 > lo) & (true / 2 <= hi)
        if k.any():
            print("  p in %.0e..%.0e: %d classes, error of the fit %.2e (of the start %.2e), mean ratio %.4f" % (lo, hi, k.sum(), np.sqrt(((th - true)[k] ** 2).mean()) / 2, np.sqrt(((x - true)[k] ** 2).mean()) / 2, (th[k].sum() / true[k].sum())))
    for r in K.missing(th, most=5):
        print("  missing: gain %.1f, theta %.2e, %s, windows %d" % r)


if __name__ == "__main__":
    if sys.argv[1:2] == ["test"]:
        test(sys.argv[2], *(sys.argv[3:5]), **({"shots": int(sys.argv[5])} if len(sys.argv) > 5 else {}))
