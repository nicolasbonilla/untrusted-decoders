#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
like_runs.py -- does the law hold among runs that are alike?  On one machine the noise seems to change from run to run (run_to_run.py), and there the law fails away from the tie.  If this is
the reason, the law has to come back when runs with about the same number of faults are compared with each other.  The weight of the lightest explanation counts the faults of a run.  The
runs of every experiment are sorted by it into n groups of the same size, and the curve of one more qubit is read inside each group, with the best margin for every p, and divided by
Eq. (probit) for the error rate of the reference in this group.  The weight is a function of what was recorded, so the mirror symmetry of the odds holds inside every group as well.
  - places of d cycles: with K = Pr(|D| > g) and S = E[sign D; |D| > g] of runs with n places, k = K^(1/n), s = S^(1/n), and B = (k - s) / 2, W = 1 - (k + s) / 2, P = (1 - s(0)) / 2;
  - groups in which the reference errs in more than 45 per cent of the runs, or in fewer than 50 runs, cannot be read; their share of all errors is given;
  - averages over groups have the errors as weights.
Controls: the machines on which the runs are alike, where little should change, and a simulation in which nothing but the strength of the noise varies from run to run (scatter 0.45).
Second question: is a check better that also looks at the weight?  Its margin depends on the group (ten groups); the margins are chosen on every second run such that the worst decoder errs as
often as with one margin, 3, and the result is read on the other runs.
(Devised after the data had been read.)

    python -X utf8 -B like_runs.py OUT.json [RUNS OF THE SIMULATION PER LENGTH]
"""
import collections
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "runs", "output")
PS, GROUPS, MARGINS = (.4, .3, .2, .1), (1, 4, 8, 16), np.arange(0, 6.01, .25)
SETS = (("2024", "law-margin-dev/mdev*_d%d_*.npz", r"mdev\d_(.*)_(\d+)\.npz"),
        ("test", "law-g72-*/g72*_d%d_*.npz", r"_(g72_.*)_(\d+)\.npz"),
        ("dynamic", "law-margin-rec/mdyn_dyn_*_d%d*.npz", r"mdyn_(.*)_(\d+)\.npz"),
        ("2022", "law-margin-rec/msyc_syc_d%d*.npz", r"msyc_(.*)_(\d+)_(?:even|odd)\.npz"),
        ("other maker", "law-margin-rec/mibm_ibm_memory_d%d*.npz", r"mibm_(.*)_(\d+)\.npz"))


def phi(t):
    return .5 * math.erfc(-t / math.sqrt(2))


def closed(P, p):
    lo, hi = 0.0, 40.0
    for _ in range(80):
        z = (lo + hi) / 2
        lo, hi = (z, hi) if phi(-z) > P else (lo, z)
    t = math.log((1 - p) / p) / (2 * lo)
    return ((1 - p) * phi(-lo - t) + p * phi(-lo + t)) / P / (2 * math.sqrt(p * (1 - p)))


def curve(e, gap, n):
    """(error of a place, the curve over the half circle, the closed form over the half circle) of one group of runs with n places each; None if it cannot be read"""
    N, w = len(e), e.sum()
    if w < 50 or w > .45 * N:
        return None
    s = 1.0 - 2.0 * e
    P, best = .5 * (1 - s.mean() ** (1 / n)), [1.0] * len(PS)
    for g in MARGINS[1:]:
        c = gap > g
        K, S = c.mean(), (s * c).mean()
        if K <= S or S <= 0 or (c & e).sum() < 5:
            break
        k, q = K ** (1 / n), S ** (1 / n)
        for i, p in enumerate(PS):
            best[i] = min(best[i], ((1 - p) * .5 * (k - q) + p * (1 - .5 * (k + q))) / P)
    return P, np.array([min(b, p / P) / (2 * math.sqrt(p * (1 - p))) for b, p in zip(best, PS)]), np.array([closed(P, p) for p in PS])


def read(name, d):
    pattern, rule = [(a, b) for n, a, b in SETS if n == name][0]
    data = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(RES, pattern % d))):
        m = re.search(rule, os.path.basename(f))
        z = np.load(f, allow_pickle=False) if m else None
        if z is not None and "cost_lightest_conditional" in z.files:
            data[(m.group(1), int(m.group(2)))].append((z["a0_conditional"] != z["obs"], z["gap_conditional"].astype(float), z["cost_lightest_conditional"].astype(float)))
    data = {k: [np.concatenate([x[i] for x in v]) for i in range(3)] for k, v in data.items()}
    return {k: v for k, v in data.items() if v[0].mean() <= .45 and k[1] >= d}


def simulated(scatter, runs, d=5, p=.006, strata=40):
    """surface code of distance 5, circuit noise whose strength is drawn anew for every run (log-normal, mean 1); the check has the weights of the mean strength"""
    from statistics import NormalDist
    import stim
    sys.path.insert(0, os.path.join(HERE, ".."))
    from untrusted import Check
    circuit = lambda q, T: stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=T, after_clifford_depolarization=q, before_measure_flip_probability=q,  # noqa: E731
                                                  after_reset_flip_probability=q, before_round_data_depolarization=q)
    v = math.sqrt(math.log(1 + scatter ** 2))
    f = [math.exp(v * NormalDist().inv_cdf((i + .5) / strata) - v * v / 2) for i in range(strata)] if scatter else [1.0]
    data = {}
    for T in (5, 10, 20):
        check, x = Check(circuit(p, T).detector_error_model(decompose_errors=True)), []
        for i, y in enumerate(f):
            shots, truth = circuit(p * y * len(f) / sum(f), T).compile_detector_sampler(seed=7000 * T + i).sample(runs // len(f), separate_observables=True)
            e = check.explanations(shots)
            D = check.doubt(e, truth[:, 0])
            x.append((D < 0, np.abs(D), e.min(axis=1)))
        data[("simulation", T)] = [np.concatenate([a[i] for a in x]).astype(t) for i, t in enumerate((bool, float, float))]
    return data


def groups(data, d):
    out = {}
    lengths = sorted({k[1] for k in data})
    for T0 in [None] + lengths:
        r = out["all" if T0 is None else str(T0)] = {"runs": int(sum(len(v[0]) for k, v in data.items() if T0 in (None, k[1])))}
        for n in GROUPS:
            a, f, w, lost, tot, Ps = np.zeros(len(PS)), np.zeros(len(PS)), 0.0, 0.0, 0.0, []
            for (key, T), (e, gap, cost) in data.items():
                if T0 not in (None, T):
                    continue
                order = np.argsort(cost + 1e-6 * np.random.default_rng(1).random(len(cost)), kind="stable")
                for part in np.array_split(order, n):
                    tot += e[part].sum()
                    q = curve(e[part], gap[part], T / d)
                    if q is None:
                        lost += e[part].sum()
                        continue
                    u = q[0] * len(part)
                    a, f, w = a + u * q[1], f + u * q[2], w + u
                    Ps.append(q[0])
            if w:
                r[str(n)] = {"measured": (a / w).tolist(), "closed": (f / w).tolist(), "ratio": (a / f).tolist(), "left out": lost / tot, "error of a place": [min(Ps), max(Ps)]}
    return out


def two_numbers(data, n=10):
    """the all-knowing decoder behind a check whose margin depends on the weight of the run, over the same behind one margin, 3; the worst decoder errs (nearly) as often"""
    G, out = np.arange(0, 12.01, .25), {}

    def table(e, gap):
        o = [gap <= g for g in G]
        return np.array([(q | e).sum() for q in o], float), np.array([(e & ~q).sum() for q in o], float)
    for T0 in sorted({k[1] for k in data}):
        P, s = 0.0, np.zeros(4)
        for (key, T), (e, gap, cost) in data.items():
            if T != T0:
                continue
            half, grp = np.arange(len(e)) % 2, np.searchsorted(np.quantile(cost, np.linspace(0, 1, n + 1)[1:-1]), cost)
            for h in (0, 1):
                q, r = [[table(e[(half == h) == fit][grp[(half == h) == fit] == j], gap[(half == h) == fit][grp[(half == h) == fit] == j]) for j in range(n)] for fit in (True, False)]
                i3, lo, hi = int(3 / .25), 0.0, 8.0
                for _ in range(40):
                    m = (lo + hi) / 2
                    c = [int(np.argmin(w + math.exp(m) * b)) for w, b in q]
                    lo, hi = (m, hi) if sum(x[0][i] for x, i in zip(q, c)) < sum(x[0][i3] for x in q) else (lo, m)
                c = [int(np.argmin(w + math.exp(lo) * b)) for w, b in q]
                P += e[half != h].sum()
                s += [sum(x[0][i3] for x in r), sum(x[1][i3] for x in r), sum(x[0][i] for x, i in zip(r, c)), sum(x[1][i] for x, i in zip(r, c))]
        out[str(T0)] = {"errors": int(P), "W/P": s[0] / P, "B/P": s[1] / P, "W/P by weight": s[2] / P, "B/P by weight": s[3] / P, "worst": s[2] / s[0], "all-knowing": s[3] / s[1]}
    return out


def main(a):
    runs, out = int(a[1]) if len(a) > 1 else 100000, {"p": PS, "groups": GROUPS, "machines": {}}
    todo = [(name, d, lambda name=name, d=d: read(name, d)) for name, d in (("2024", 5), ("2024", 7), ("test", 5), ("dynamic", 5), ("2022", 5), ("other maker", 3), ("other maker", 5))]
    todo += [("simulation, %g" % s, 5, lambda s=s: simulated(s, runs)) for s in (0, .45)]
    print("%-18s %2s %6s | %s" % ("", "d", "cycles", "curve of one more qubit over Eq. (probit) at p = 0.4, 0.3, 0.2, 0.1, for 1, 4, 8 and 16 groups; in brackets the share of the errors in groups that cannot be read"))
    for name, d, f in todo:
        data = f()
        r = out["machines"]["%s|%d" % (name, d)] = {"curve": groups(data, d), "two numbers": two_numbers(data)}
        for T, q in r["curve"].items():
            print("%-18s %2d %6s | %s" % (name, d, T, "   ".join("%s (%.0f %%)" % (" ".join("%.3f" % x for x in q[str(n)]["ratio"]), 100 * q[str(n)]["left out"]) for n in GROUPS if str(n) in q)))
        print("%21s margins by weight, worst and all-knowing decoder over those with one margin: %s" % ("", "; ".join("%s cycles %.3f %.3f" % (T, q["worst"], q["all-knowing"]) for T, q in r["two numbers"].items())), flush=True)
    json.dump(out, open(a[0], "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
