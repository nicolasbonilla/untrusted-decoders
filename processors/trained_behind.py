#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trained_behind.py -- neural networks for the surface code that another group trained (arXiv:2610.03869), run with their public program and
weights, behind the check with one margin: an answer is kept if it is the one of the reference or if the weights of the two lightest
explanations, all events of the kind that decides the bit, differ by at most g.
(1) networks trained on data of two processors, on the held-out runs (run law-trained); on another patch; and networks trained for
    simulated circuits, used on the processor, where they do not belong.
(2) the networks trained for simulated circuits in their own setting (runs law-gen-a, law-gen-b).

For every group of runs: errors of the network, of the reference, of the network behind the check, of the worst and of the all-knowing decoder
behind it, and the share u of wrong answers among the open runs.  Two networks for one patch see the same runs: every interval treats the
answers to one run as one draw.  The same answers behind an older rule (proof between neighbors and margin 3) had been read before
(trained_read.py, gen_read.py).  Here only the check is another one.

Control: the numbers of errors that the authors of the networks publish for the same held-out runs (published_2610_03869.json, copied from their results files).

usage: python -I -X utf8 -B trained_behind.py OUT.json TRAINED_FOLDER GUARD_FOLDER [GUARD_FOLDER ...] --simulated FOLDER [FOLDER ...]
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

MARGINS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)


def load(folder, guards):
    """the answers per run: list of (key, place, index of the runs, truth, network, reference, gap)"""
    j = json.load(open(glob.glob(os.path.join(folder, "*_trained.json"))[0], encoding="utf-8"))
    arrays, rows, bad, missing = {}, [], [], []

    def ours(place, T):
        if (place, T) not in arrays:
            arrays[(place, T)] = None
            for f in guards:
                q = glob.glob(os.path.join(f, "*_ibm_%s_%d.npz" % (place, T))) if place.startswith("memory_") else [x for x in glob.glob(os.path.join(f, "*_%s_Z_%d.npz" % (place, T))) if "model_" not in x and "outcomes" not in x]
                for x in q:
                    z = np.load(x, allow_pickle=False)
                    if "a0_conditional" in z.files and (arrays[(place, T)] is None or len(z["obs"]) > len(arrays[(place, T)]["obs"])):
                        arrays[(place, T)] = {k: z[k] for k in ("obs", "a0_conditional", "gap_conditional")}
        return arrays[(place, T)]
    for r in j["runs"]:
        z = np.load(os.path.join(folder, "%s_%s__%s__%d__%s.npz" % (j["tag"], r["model"], r["place"], r["T"], r["which"])), allow_pickle=False)
        idx, ob, v = z["index"], z["obs"].astype(bool), z["pred"].astype(bool)
        own = r["model"] in ("google_" + r["place"].replace("_at", ""), "google_" + r["place"].replace("_at", "") + "_wide", "ibm_" + r["place"])
        kind = "elsewhere" if r["model"].startswith("memory_") else "si1000" if "si1000" in r["model"] else "own" if own else "moved"
        d = int(r["place"].split("_d")[1][0]) if r["place"].startswith("memory") else int(r["place"][1])
        rec = "other" if r["place"].startswith("memory") else "2024"
        c = ours(r["place"], r["T"])
        if c is None or (len(idx) and idx.max() >= len(c["obs"])):
            missing.append((r["place"], r["T"]))
        elif (c["obs"][idx].astype(bool) != ob).any():
            bad.append((r["place"], r["T"]))
        else:
            rows.append(((rec, kind, d, r["T"]), r["place"], idx, ob, v, c["a0_conditional"][idx].astype(bool), c["gap_conditional"][idx].astype(float), r["model"]))
    return rows, bad, sorted(set(missing))


def published(folder):
    """errors counted here against the published ones, for a network on the held-out runs of its own patch"""
    j = json.load(open(glob.glob(os.path.join(folder, "*_trained.json"))[0], encoding="utf-8"))
    pub = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "published_2610_03869.json"), encoding="utf-8"))["rows"]
    q = [(r["errors"], r["shots"]) + tuple(pub[r["model"]]["nn|%d" % r["T"]]) for r in j["runs"] if r["which"] == "test" and "nn|%d" % r["T"] in pub.get(r["model"], {})
         and r["model"] in ("google_" + r["place"].replace("_at", ""), "google_" + r["place"].replace("_at", "") + "_wide", "ibm_" + r["place"])]
    return {"counts": len(q), "the same": sum(a == c and b == d for a, b, c, d in q), "largest difference": max(abs(a - c) for a, _b, c, _d in q)}


def simulated(folders):
    parts, rows = {}, []
    for f in folders:
        for x in sorted(glob.glob(os.path.join(f, "*_gen_*.npz"))):
            m = re.match(r"gen[ab]_d(\d+)T(\d+)p(\d+)_gen_\1_\2_0\3_part(\d+)\.npz$", os.path.basename(x))
            if m:
                parts.setdefault((int(m[1]), int(m[2]), float("0." + m[3])), []).append(x)
    for (d, T, p), q in sorted(parts.items()):
        A = [np.load(x, allow_pickle=False) for x in q]
        z = {k: np.concatenate([a[k] for a in A]) for k in ("obs", "pub_network", "a0_conditional", "gap_conditional")}
        rows.append((("sim", "%g" % p, d, T), "sim", np.arange(len(z["obs"])), z["obs"].astype(bool), z["pub_network"].astype(bool), z["a0_conditional"].astype(bool), z["gap_conditional"].astype(float), "d%d" % d))
    return rows


def group(rows):
    """sums over rows; intervals from the differences per run, added over the networks that saw the same run"""
    t = {"runs": sum(len(r[3]) for r in rows), "networks": len({r[7] for r in rows}), "sets": len(rows), "network": 0, "reference": 0, "g": {}}
    shared = {}
    for key, place, idx, ob, v, a0, gap, _m in rows:
        t["network"] += int((v != ob).sum())
        t["reference"] += int((a0 != ob).sum())
        shared.setdefault((place, key[3]), []).append((idx, ob, v, a0, gap))
    t["distinct"] = sum(len(np.unique(np.concatenate([x[0] for x in q]))) for q in shared.values())

    def pm(f):
        s = 0.0
        for q in shared.values():
            n = max(int(x[0].max()) for x in q) + 1
            y = np.zeros(n)
            for x in q:
                y[x[0]] += f(*x)
            s += float((y ** 2).sum())
        return 1.96 * math.sqrt(s)
    t["network/reference"], t["network/reference.pm"] = t["network"] / t["reference"], pm(lambda i, ob, v, a0, gap: (v != ob) * 1.0 - (a0 != ob)) / t["reference"]
    for g in MARGINS:
        b = w = k = o = 0
        for key, place, idx, ob, v, a0, gap, _m in rows:
            op = gap <= g
            b += int((np.where(op, v, a0) != ob).sum())
            w += int((op | (a0 != ob)).sum())
            k += int((~op & (a0 != ob)).sum())
            o += int(op.sum())
        t["g"][str(g)] = {"behind": b, "open": o, "worst": w, "best": k, "u": (b - k) / max(1, w - k), "u.reference": (t["reference"] - k) / max(1, w - k),
                          "/network": b / t["network"], "/network.pm": pm(lambda i, ob, v, a0, gap: (np.where(gap <= g, v, a0) != ob) * 1.0 - (v != ob)) / t["network"],                 # noqa: B023
                          "/reference": b / t["reference"], "/reference.pm": pm(lambda i, ob, v, a0, gap: (np.where(gap <= g, v, a0) != ob) * 1.0 - (a0 != ob)) / t["reference"]}      # noqa: B023
    return t


def main(argv):
    k = argv.index("--simulated") if "--simulated" in argv else len(argv)
    js, folder, guards, sims = argv[0], argv[1], argv[2:k], argv[k + 1:]
    rows, bad, missing = load(folder, guards)
    rows += simulated(sims)
    out = {"controls_failed": bad, "missing": missing, "published": published(folder), "groups": {}}
    print("answers of a network to a set of runs %d; other runs in ours: %r; not found: %r; published counts: %r" % (len(rows), bad, missing, out["published"]))
    print("%-30s %8s %8s %4s %8s %9s %15s | %8s %15s %15s %5s %5s | %7s %5s" % ("group", "answers", "runs", "nets", "network", "reference", "/reference", "check, 3", "/network", "/reference", "u", "u ref", "worst", "best"))
    for key in sorted({(r[0][0], r[0][1]) for r in rows}):
        for d in sorted({r[0][2] for r in rows if r[0][:2] == key}):
            Ts = sorted({r[0][3] for r in rows if r[0][:3] == key + (d,)})
            for T in ([None] if len(Ts) > 1 else []) + Ts:
                t = group([r for r in rows if r[0][:3] == key + (d,) and (T is None or r[0][3] == T)])
                out["groups"]["%s|%s|%d|%s" % (key + (d, "all" if T is None else T))] = t
                y = t["g"]["3.0"]
                print("%-30s %8d %8d %4d %8d %9d %.3f +- %.3f | %8d %.3f +- %.3f %.3f +- %.3f %5.3f %5.3f | %7d %5d" % ("%s, %s, d=%d, %s" % (key + (d, "all" if T is None else T)), t["runs"], t["distinct"], t["networks"], t["network"], t["reference"],
                      t["network/reference"], t["network/reference.pm"], y["behind"], y["/network"], y["/network.pm"], y["/reference"], y["/reference.pm"], y["u"], y["u.reference"], y["worst"], y["best"]))
    json.dump(out, open(js, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
