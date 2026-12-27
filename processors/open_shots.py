#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
open_shots.py -- the check of the short paper, one condition only: a shot is OPEN if the weights of the lightest explanations of the two answers differ by at
most g; in an open shot every answer stands, in a closed one the lightest explanation's.  (The older reader margin_read.py asked for a proof as well.)
For every public record, distance and number of cycles: errors of the reference (lightest explanation, weights of the shot), of the worst and of the best
decoder conceivable behind the check, and of every published decoder alone and behind it.  Counts only; nothing is decoded here.

    python -I -X utf8 -B open_shots.py RESULTS OUTCOMES OUT.json
RESULTS: runs/output; OUTCOMES: published outcomes of arXiv:2609.04557 (the released networks read without the last layer of events)
"""
import collections
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import margin_read as MR                                                                                # noqa: E402

GS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0)
NAME = {"their_matching": "matching of the record"}


class Cell(object):
    def __init__(self):
        self.n = self.P = 0
        self.W, self.B, self.dec, self.lib = [0] * len(GS), [0] * len(GS), {}, collections.Counter()

    def add(self, z, more):
        ob, a0, gap = z["obs"], z["a0_conditional"], z["gap_conditional"]
        w0 = a0 != ob
        self.n += len(ob)
        self.P += int(w0.sum())
        for k in ("library_correlated", "library_plain", "a0_plain"):
            self.lib[k] += int((z[k] != ob).sum())
        opened = [gap <= g for g in GS]
        for i, o in enumerate(opened):
            self.W[i] += int((w0 | o).sum())
            self.B[i] += int((w0 & ~o).sum())
        ans = {k[4:]: z[k] for k in z.files if k.startswith("pub_")}
        ans.update(more)
        for k, v in ans.items():
            D = self.dec.setdefault(k, {"shots": 0, "alone": 0, "reference": 0, "repairs": [0] * len(GS), "spoils": [0] * len(GS)})
            e = v != ob
            D["shots"] += len(ob)
            D["alone"] += int(e.sum())
            D["reference"] += int(w0.sum())
            for i, o in enumerate(opened):
                u = np.where(o, e, w0)
                D["repairs"][i] += int((e & ~u).sum())
                D["spoils"][i] += int((~e & u).sum())

    def out(self):
        r = {"shots": self.n, "reference": self.P, "worst": dict(zip(map(str, GS), self.W)), "best": dict(zip(map(str, GS), self.B)), "matchings": dict(self.lib), "decoders": {}}
        for k, D in self.dec.items():
            q = {"shots": D["shots"], "alone": D["alone"], "reference": D["reference"], "check": {}}
            for i, g in enumerate(GS):
                a, b = D["repairs"][i], D["spoils"][i]
                u, e = D["alone"] - a + b, max(D["alone"], 1)
                q["check"][str(g)] = {"errors": u, "repairs": a, "spoils": b, "ratio": u / e, "half_width": 1.96 * math.sqrt(a + b) / e,
                                      "kept": (D["reference"] - u) / (D["reference"] - D["alone"]) if D["reference"] > D["alone"] else None}
            r["decoders"][k] = q
        return r


def main(argv):
    res, outc, js = argv
    fine, pooled, bad, files = collections.OrderedDict(), collections.OrderedDict(), [], 0
    more_folders = [os.path.join(res, x) for x in ("law-device-n", "law-device-c")]
    A = sorted(glob.glob(os.path.join(res, "law-device-w", "devw_*.npz")))
    seen = set()
    for f in A + sorted(glob.glob(os.path.join(res, "law-margin-dev", "mdev*.npz"))) + sorted(glob.glob(os.path.join(res, "law-margin-rec", "m*.npz"))):
        z = np.load(f, allow_pickle=False)
        rec, d, T, det = MR.key(f)
        if rec == "willow":
            assert (det, d, T, os.path.basename(f).split("_")[5]) not in seen, f
            seen.add((det, d, T, os.path.basename(f).split("_")[5]))
        more = {}
        if rec == "willow":
            n, ob = len(z["obs"]), z["obs"]
            more = MR.broken(f, outc, n, ob)
            more.update(MR.answers(f, more_folders, n, ob, bad))
            if "devw_" in f:                                                                            # 13 cycles: the released network is in law-device-a and -b
                for p in glob.glob(os.path.join(res, "law-device-[ab]", "dev*_%s.npz" % os.path.basename(f)[5:-4])):
                    if "model_rl" not in p:
                        y = np.load(p, allow_pickle=False)
                        if len(y["obs"]) != n or (y["obs"] != ob).any():
                            bad.append(p)
                        else:
                            more["released"] = y["ans_released"]
                            for k in y.files:
                                if k.startswith("ans_their_"):
                                    more.setdefault(k[10:], y[k])
        files += 1
        for tab, k in ((fine, (rec, d, T, det if rec == "dyn" else "")), (pooled, (rec, d, 0, ""))):
            tab.setdefault(k, Cell()).add(z, more)
    out = {"margins": list(GS), "files": files, "bad_joins": bad, "fine": {"|".join(map(str, k)): c.out() for k, c in fine.items()}, "pooled": {"%s|%d" % k[:2]: c.out() for k, c in pooled.items()}}
    json.dump(out, open(js, "w", encoding="utf-8"), indent=1)
    print("%d files; joins with other runs: %s" % (files, "same shots everywhere" if not bad else bad[:4]))
    for k, c in fine.items():
        if k[0] == "willow":
            r = c.out()
            print("\n%s d=%d %d cycles: %d shots, reference %d, worst at 3 %d, best %d" % (k[0], k[1], k[2], r["shots"], r["reference"], r["worst"]["3.0"], r["best"]["3.0"]))
            for a, q in r["decoders"].items():
                x = q["check"]["3.0"]
                print("     %-16s %7d shots  alone %6d  behind the check %6d  (%.4f +- %.4f)  kept %s" % (a, q["shots"], q["alone"], x["errors"], x["ratio"], x["half_width"], "-" if x["kept"] is None else "%.1f %%" % (100 * x["kept"])))
    print("\npooled, margin 3")
    for k, r in out["pooled"].items():
        print("%-18s %8d shots  reference %7d  worst/reference %.3f  best/reference %.3f " % (k, r["shots"], r["reference"], r["worst"]["3.0"] / r["reference"], r["best"]["3.0"] / r["reference"])
              + "; ".join("%s %.4f" % (a, q["check"]["3.0"]["ratio"]) for a, q in r["decoders"].items()))


if __name__ == "__main__":
    main(sys.argv[1:])
