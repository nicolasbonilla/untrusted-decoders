#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
places_read.py -- reader of runs/places.py (jobs law-places-7 and law-places-5).  Written before any of them was opened;
tests, levels and guesses: log, 2026-12-24, entry 238.

  one bit          the decoder's answer is taken if both answers have a proof and the two lightest explanations of the WHOLE experiment
                   differ by at most g (the rule of entries 212, 213, 235);
  place by place   the decoder's correction is taken in every place where it is heavier by at most g and the result still has a proof.
  second opinion   g = 1 for the released network;      guard   g = 3 for decoders that are wrong (list one cycle late, list of another shot).

Everything is compared with matching with the weights of the shot ALONE on the same shots.  Exact two-sided sign tests, level 0.01 each:
  L1  d = 7, all cycles but 13, place by place (g = 1) against matching;        L2  the same at d = 5 (30, 50, 110 cycles)
  L3a, L3b            place by place against one bit (both g = 1), at least 30 cycles, d = 7 and d = 5
  A1, A2              advice on top of the weights of the shot, trust 1/4, against matching, d = 7 (all but 13) and d = 5
  R1, R2              the referee against the margin 1, both place by place, d = 7 (all but 13) and d = 5
THE REFEREE.  In the shots of 13 cycles with exactly ONE place where the answer changes, d = 5 and 7 together, a logistic regression of
'the decoder is right there' on a constant, the gap and S, the network's own log-odds of its version against the other one (sum of its
log-odds over the edges of its version minus the sum over the edges of the lightest one; an edge it cannot list counts with minus its
weight).  Then: take the network's version where the fitted odds are above one and the result still has a proof.  Nothing else is fitted.

usage: python -I -X utf8 -B places_read.py OUT.json FOLDER [FOLDER ...]
"""
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "runs", "output")
MARGINS = (0.5, 1.0, 1.5, 2.0, 3.0, 6.0)


def sign_test(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)) for i in range(k + 1)))


def rule(a0, pc, take):
    x = np.bincount(pc["shot"][take], minlength=len(a0)).astype(np.int64)
    return (a0 ^ (x & 1)).astype(np.uint8)


def per_cycle(e, n, T):
    x = 1 - 2 * e / n
    return 0.5 * (1 - x ** (1.0 / T)) if x > 0 else float("nan")


def load(f):
    z = np.load(f, allow_pickle=False)
    a = {k: z[k] for k in z.files}
    pcs = {}
    for k in list(a):
        if k.startswith("pc_"):
            name, what = k[3:].split("_", 1)
            pcs.setdefault(name, {})[what] = a.pop(k)
    return a, pcs


def score(pc):
    """S: the network's log-odds for its version against the other one"""
    n = len(pc["shot"])
    owner = np.repeat(np.arange(n), pc["edge_count"])
    z = np.where(np.isnan(pc["edge_z"]), -pc["edge_w"], pc["edge_z"]).astype(np.float64)
    return np.bincount(owner, weights=np.where(pc["edge_mine"] > 0, z, -z), minlength=n)


def fit(X, y, steps=60):
    b = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ b))
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(X.shape[1])
        d = np.linalg.solve(H, X.T @ (y - p))
        b += d
        if np.abs(d).max() < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se


def features(pc):
    return np.stack([np.ones(len(pc["shot"])), pc["gap"].astype(np.float64), score(pc) / 10.0], axis=1)


def controls(name, a, bad):
    """the same shots in the earlier runs: released answers, matching with the weights of the shot, gap, both proven"""
    seen = 0
    for pat, pairs in ((("law-device-a/deva_%s", "law-device-b/devb5_%s", "law-device-c/devc*_%s"), (("ans_released", "ans_released"), ("ans_plain", "plain"), ("obs", "obs"))),
                       (("law-device-w/devw_%s", "law-device-w/devwx_%s", "law-margin-dev/mdev[75]_%s"), (("a0_conditional", "matching"), ("both_conditional", "both"), ("obs", "obs"), ("gap_conditional", "gap")))):
        for p in pat:
            for f in glob.glob(os.path.join(RES, (p % name) + ".npz")):
                z = np.load(f, allow_pickle=False)
                n = min(len(z["obs"]), len(a["obs"]))
                for old, new in pairs:
                    dif = int((np.abs(z[old][:n].astype(np.float64) - a[new][:n].astype(np.float64)) > 1e-4).sum())
                    seen += n
                    if dif:
                        bad.append("%s: %s differs from %s in %d of %d shots" % (name, new, os.path.basename(f), dif, n))
    return seen


def main():
    out_file, folders = sys.argv[1], sys.argv[2:]
    files = sorted(f for d in folders for f in glob.glob(os.path.join(d, "pl[57]_d*.npz")))
    bad, compared, cells, train = [], 0, {}, []
    data = []
    for f in files:
        name = os.path.basename(f)[4:-4]
        d, T = int(name[1]), int(name.rsplit("_", 1)[1])
        a, pcs = load(f)
        compared += controls(name, a, bad)
        data.append((name, d, T, a, pcs))
        if T == 13:
            pc = pcs["released"]
            single = np.bincount(pc["shot"], minlength=len(a["obs"])) == 1
            s = single[pc["shot"]]
            y = ((a["matching"][pc["shot"]] ^ 1) == a["obs"][pc["shot"]])[s].astype(np.float64)
            train.append((features(pc)[s], y))
    ref = None
    if train:
        X, y = np.concatenate([t[0] for t in train]), np.concatenate([t[1] for t in train])
        b, se = fit(X, y)
        ref = {"places": len(y), "network_right": int(y.sum()), "constant_gap_score": b.tolist(), "standard_errors": se.tolist()}
        print("the referee, fitted on %d places of the 13-cycle shots (network right in %d): constant %.3f(%.3f), gap %.3f(%.3f), S/10 %.3f(%.3f)" % (len(y), y.sum(), b[0], se[0], b[1], se[1], b[2], se[2]))
    tests = {}

    def add(key, x, y, ob):
        """x against y: shots where only x, only y is wrong"""
        t = tests.setdefault(key, [0, 0, 0, 0, 0])
        ex, ey = x != ob, y != ob
        for i, v in enumerate((ex.sum(), ey.sum(), (ex & ~ey).sum(), (~ex & ey).sum(), len(ob))):
            t[i] += int(v)
    for name, d, T, a, pcs in data:
        ob, a0 = a["obs"], a["matching"]
        c = cells.setdefault((d, T), {"shots": 0})
        c["shots"] += len(ob)

        def put(k, v):
            c[k] = c.get(k, 0) + int((v != ob).sum())
        put("matching", a0)
        put("one_kind", a["plain"])
        for who in ("released", "late", "other"):
            pc, v = pcs[who], a["ans_" + who]
            put(who, v)
            for g in MARGINS:
                put("%s|one bit|%g" % (who, g), np.where(a["both"] & (a["gap"] <= g), v, a0))
                put("%s|place|%g" % (who, g), rule(a0, pc, (pc["ok"] == 1) & (pc["gap"] <= g)))
        c["open"] = c.get("open", 0) + int((a["both"] & (a["gap"] <= 1)).sum())
        c["differs"] = c.get("differs", 0) + int((a["ans_released"] != a0).sum())
        for g in MARGINS:
            pc = pcs["plain"]
            put("released, one kind|place|%g" % g, rule(a["plain"], pc, (pc["ok"] == 1) & (pc["gap"] <= g)))
        for k in [x[4:] for x in a if x.startswith(("ans_adv", "ans_soft"))]:
            put(k, a["ans_" + k])
            put(k + "|proof", np.where(a["proof_" + k], a["ans_" + k], a0))
        pc = pcs["released"]
        place = rule(a0, pc, (pc["ok"] == 1) & (pc["gap"] <= 1))
        one = np.where(a["both"] & (a["gap"] <= 1), a["ans_released"], a0)
        if ref:
            r = rule(a0, pc, (pc["ok"] == 1) & (features(pc) @ np.asarray(ref["constant_gap_score"]) > 0))
            put("referee", r)
        if T != 13:
            add("L%d" % (1 if d == 7 else 2), place, a0, ob)
            add("A%d" % (1 if d == 7 else 2), a["ans_adv_0.25"], a0, ob)
            if ref:
                add("R%d" % (1 if d == 7 else 2), r, place, ob)
                add("referee against matching, d=%d" % d, r, a0, ob)
            for k in ("adv_0.5", "adv_1", "soft_0.25", "soft_0.5", "soft_1"):
                add("%s against matching, d=%d" % (k, d), a["ans_" + k], a0, ob)
        if T >= 30:
            add("L3a" if d == 7 else "L3b", place, one, ob)
        add("place g=1 against matching, d=%d, %d cycles" % (d, T), place, a0, ob)
        add("one bit g=1 against matching, d=%d, %d cycles" % (d, T), one, a0, ob)
    print("controls: %d numbers compared with the earlier runs; %s" % (compared, "all the same" if not bad else bad))
    out = {"controls": {"compared": compared, "bad": bad}, "referee": ref, "cells": {}, "tests": {}}
    for (d, T), c in sorted(cells.items()):
        out["cells"]["d%d_c%d" % (d, T)] = c
        n, m = c["shots"], c["matching"]
        pm = per_cycle(m, n, T)
        print("\nd=%d, %d cycles, %d shots: matching %d (%.3f %% per cycle); one kind %d; network alone %d; differs in %.2f %%, open at g=1 in %.2f %%" % (d, T, n, m, 100 * pm, c["one_kind"], c["released"], 100 * c["differs"] / n, 100 * c["open"] / n))
        for who, g in (("released", 1), ("released", 3), ("late", 3), ("other", 3)):
            for how in ("one bit", "place"):
                e = c["%s|%s|%g" % (who, how, g)]
                print("   %-9s %-8s g=%g  %6d  %.3f of matching, per cycle %.3f%s" % (who, how, g, e, e / max(m, 1), per_cycle(e, n, T) / pm, "" if who == "released" else "   (alone %d)" % c[who]))
        for k in ("referee", "adv_0.25", "adv_0.5", "adv_1", "soft_0.25", "soft_0.5", "soft_1"):
            if k in c:
                print("   %-9s %6d  %.3f of matching, per cycle %.3f%s" % (k, c[k], c[k] / max(m, 1), per_cycle(c[k], n, T) / pm, "   with proof %d" % c[k + "|proof"] if k + "|proof" in c else ""))
    print()
    for k, (ex, ey, b_, c_, n) in tests.items():
        out["tests"][k] = {"errors": ex, "against": ey, "only_first_wrong": b_, "only_second_wrong": c_, "shots": n, "p": sign_test(b_, c_)}
        print("%-46s %7d against %7d  ratio %.4f   worse %d better %d  p %.2g" % (k, ex, ey, ex / max(ey, 1), b_, c_, out["tests"][k]["p"]))
    with open(out_file, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
