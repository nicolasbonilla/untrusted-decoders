#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
one_curve.py -- one curve for all machines?  Eq. (probit) says what one more qubit is worth from the error rate P of the reference alone.  Runs with about the same number of faults form
groups whose error rates differ by two orders of magnitude, so the same data test the formula over a wide range of P.
  - the runs of every experiment are sorted into n groups of the same size by a number that depends on the record alone: the weight of the lightest explanation, or, for the color code, where
    it was not stored, the number of detection events (colour_events.npz);
  - in every group: error rate P of a place of d cycles, and the least error with one more qubit of the error rate p, both for places (like_runs.py), over the half circle 2 sqrt(p (1-p)) P;
  - groups of one machine with nearly the same P (bins of a factor e^(1/2)) are averaged, with the errors as weights; standard errors from ten blocks of runs, sorted into groups each by itself;
  - the same for all runs of an experiment together (one group), and for simulated experiments (one_number.json, whole runs, d >= 9).
Nothing is fitted.  (Devised after the data had been read; the guess for the color code, CE1 and CE2, was written before its detection events were fetched.)

    python -X utf8 -B one_curve.py OUT.json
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
sys.path.insert(0, HERE)
import like_runs as LR                                                        # noqa: E402

PS, N, BIN = LR.PS, 8, .5


def colour():
    """the color code at d = 5; experiments whose reference errs in more than 45 per cent of the runs are left out, as everywhere"""
    ev, out = np.load(os.path.join(HERE, "colour_events.npz"), allow_pickle=False), {}
    for f in sorted(glob.glob(os.path.join(HERE, "..", "runs", "output", "law-colour", "col_*_d5.npz"))):
        z, ds = np.load(f, allow_pickle=False), re.search(r"col_(\d)_d5", f).group(1)
        for k in sorted(z.files):
            m = re.fullmatch(r"([XZ])_r(\d\d)_cal_gap", k)
            if m and int(m.group(2)) >= 5:
                b, c = m.groups()
                gap = z[k].astype(float)
                e = np.unpackbits(z["%s_r%s_obs" % (b, c)])[:len(gap)] != np.unpackbits(z["%s_r%s_cal_a0" % (b, c)])[:len(gap)]
                out.setdefault((b, int(c)), []).append((e, gap, ev["%s_%s_%s" % (ds, b, c)].astype(float)))
    out = {k: [np.concatenate([x[i] for x in v]) for i in range(3)] for k, v in out.items()}
    return {k: v for k, v in out.items() if v[0].mean() <= .45}


def points(data, d, n, block=None):
    """[(P, errors, curve, closed form, experiment)] of all groups that can be read"""
    out, lost, tot = [], 0.0, 0.0
    for (key, T), (e, gap, cost) in data.items():
        if block is not None:
            s = np.arange(len(e)) % 10 != block
            e, gap, cost = e[s], gap[s], cost[s]
        order = np.argsort(cost + 1e-6 * np.random.default_rng(1).random(len(cost)), kind="stable")
        for part in np.array_split(order, n):
            tot += e[part].sum()
            q = LR.curve(e[part], gap[part], T / d)
            if q is None:
                lost += e[part].sum()
            else:
                out.append((q[0], q[0] * len(part) * T / d, q[1], q[2]))
    return out, lost / max(tot, 1)


def total(v):
    w = sum(q[1] for q in v)
    a, b = sum(q[1] * q[2] for q in v) / w, sum(q[1] * q[3] for q in v) / w
    return np.concatenate([a, a / b])


def binned(v, edges=None):
    out = collections.OrderedDict()
    for q in sorted(v, key=lambda q: q[0]):
        out.setdefault(math.floor(math.log(q[0]) / BIN), []).append(q)
    return out


def main(dst):
    out = {"p": PS, "groups": N, "machines": {}}
    todo = [("2024 d7", 7, lambda: LR.read("2024", 7)), ("2024 d5", 5, lambda: LR.read("2024", 5)), ("dynamic d5", 5, lambda: LR.read("dynamic", 5)), ("test d5", 5, lambda: LR.read("test", 5)),
            ("color d5", 5, colour), ("2022 d5", 5, lambda: LR.read("2022", 5)), ("other maker d5", 5, lambda: LR.read("other maker", 5))]
    for name, d, f in todo:
        data = f()
        r = out["machines"][name] = {"d": d, "runs": int(sum(len(v[0]) for v in data.values())), "experiments": len(data)}
        J = [{n: points(data, d, n, b)[0] for n in (1, N)} for b in range(10)]
        for n in (1, N):
            v, lost = points(data, d, n)
            q, jk = total(v), np.array([total(x[n]) for x in J])
            se = np.sqrt(.9 * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
            k = len(PS)
            r["one group" if n == 1 else "groups"] = {"left out": lost, "over the half circle": q[:k].tolist(), "se": se[:k].tolist(), "over the closed form": q[k:].tolist(), "over the closed form, se": se[k:].tolist(),
                                                      "P": [min(x[0] for x in v), max(x[0] for x in v)], "n": len(v)}
            pts, B = [], [binned(x[n]) for x in J]
            for i, g in binned(v).items():
                w = sum(x[1] for x in g)
                y = total(g)
                jj = np.array([total(x[i]) for x in B if i in x])
                s = np.sqrt(.9 * ((jj - jj.mean(axis=0)) ** 2).sum(axis=0)) if len(jj) == 10 else np.full(2 * k, np.nan)
                pts.append({"P": math.exp(sum(x[1] * math.log(x[0]) for x in g) / w), "groups": len(g), "errors": w, "curve": y[:k].tolist(), "se": s[:k].tolist(), "closed": (y[:k] / y[k:]).tolist()})
            r["one group" if n == 1 else "groups"]["points"] = pts
            print("%-15s %d groups: P %.4f-%.4f, over the closed form %s (se %s), left out %.0f %%" % (name, n, *r["one group" if n == 1 else "groups"]["P"], " ".join("%.3f" % a for a in q[k:]), " ".join("%.3f" % a for a in se[k:]), 100 * lost), flush=True)
        for q in r["groups"]["points"]:
            print("        P %.4f (%3d groups, %7.0f errors)  over the half circle %s | closed %s" % (q["P"], q["groups"], q["errors"], " ".join("%.3f(%s)" % (a, ("%.3f" % s)[-3:]) for a, s in zip(q["curve"], q["se"])), " ".join("%.3f" % a for a in q["closed"])))
    json.dump(out, open(dst, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
