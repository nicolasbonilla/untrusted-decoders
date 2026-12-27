#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
doubts.py -- all processor data of the paper in one small file: for every experiment the histogram of the doubt.

The doubt of a run is |D|, the difference of the weights of the lightest explanations of the two answers.  The histograms have the bins
    0: |D| = 0,     k >= 1: (k - 1) / 4 < |D| <= k / 4          (the last bin holds everything beyond 40),
so that a check with a margin g that is a multiple of 1/4 leaves open exactly the bins 0 to 4 g.  One line of the file is one experiment:
    record, d, cycles, experiment, shots
    right, wrong            runs in which the reference (lightest explanation, weights that depend on the run) is right, wrong
    plain                   the same two histograms for the weights of the noise model alone, [right, wrong]
    decoders                for every decoder with answers for these runs: [both, only]: runs in which it errs together with the reference, and alone
From these numbers follow the errors of the reference, of the worst and of the best decoder and of every decoder behind the check, for all margins, and every statement of the
paper about the law on processors.  law_from_doubts.py does this.

    python -X utf8 -B doubts.py RESULTS OUTCOMES OUT.jsonl.gz
RESULTS: outputs of the runs (conditional.py, device_proof.py, colour_run.py); OUTCOMES: published outcomes of arXiv:2609.04557
"""
import glob
import gzip
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colour_read as CR                                                                                # noqa: E402
import margin_read as MR                                                                                # noqa: E402

LAST = 161
RECORD = {"willow": "2024", "dyn": "2024 dynamic", "ibm": "other maker", "ibm stability": "other maker, stability", "syc": "2022"}
OLD = {"their_matching": "matching of the record"}


def hist(gap, mask):
    k = np.minimum(np.ceil(4 * gap[mask].astype(np.float64)).astype(np.int64), LAST)
    c = np.bincount(k, minlength=1)
    return c.tolist()


def line(record, d, cycles, name, ob, a0, gap, answers, plain=None, **more):
    w = a0 != ob
    r = {"record": record, "d": int(d), "cycles": int(cycles), "experiment": name, **more, "shots": int(len(ob)), "right": hist(gap, ~w), "wrong": hist(gap, w)}
    if plain is not None:
        v = plain[0] != ob
        r["plain"] = [hist(plain[1], ~v), hist(plain[1], v)]
    r["decoders"] = {OLD.get(k, k): [hist(gap, (a != ob) & w), hist(gap, (a != ob) & ~w)] for k, a in sorted(answers.items())}
    return r


def main(a):
    res, outc, out = a
    n = runs = 0
    bad, folders = [], [os.path.join(res, x) for x in ("law-device-n", "law-device-c")]
    with gzip.GzipFile(out, "wb", mtime=0) as g:
        def put(r):
            nonlocal n, runs
            assert sum(r["right"]) + sum(r["wrong"]) == r["shots"]
            n, runs = n + 1, runs + r["shots"]
            g.write((json.dumps(r, separators=(",", ":")) + "\n").encode())
        F = sorted(glob.glob(os.path.join(res, "law-device-w", "devw_*.npz"))) + sorted(glob.glob(os.path.join(res, "law-margin-dev", "mdev*.npz")))
        for f in F + sorted(glob.glob(os.path.join(res, "law-margin-rec", "m*.npz"))):
            z = np.load(f, allow_pickle=False)
            rec, d, T, det = MR.key(f)
            if rec not in RECORD:
                continue
            ob, ans = z["obs"], {k[4:]: z[k] for k in z.files if k.startswith("pub_")}
            if rec == "willow":
                ans.update(MR.broken(f, outc, len(ob), ob))
                ans.update(MR.answers(f, folders, len(ob), ob, bad))
                if "devw_" in f:
                    for p in glob.glob(os.path.join(res, "law-device-[ab]", "dev*_%s.npz" % os.path.basename(f)[5:-4])):
                        if "model_rl" not in p:
                            y = np.load(p, allow_pickle=False)
                            assert len(y["obs"]) == len(ob) and (y["obs"] == ob).all(), p
                            ans["released"] = y["ans_released"]
                            for k in y.files:
                                if k.startswith("ans_their_"):
                                    ans.setdefault(k[10:], y[k])
            put(line(RECORD[rec], d, T, os.path.basename(f)[:-4].split("_", 1)[1], ob, z["a0_conditional"], z["gap_conditional"], ans, (z["a0_plain"], z["gap_plain"])))
        for f in sorted(glob.glob(os.path.join(res, "law-g72-*", "g72*_g72_*.npz"))):
            m = re.search(r"_g72_(\d\d)_(d(\d)_at_q\d+_\d+_[XZ]_(\d+))\.npz", f)
            z = np.load(f, allow_pickle=False)
            put(line("2024 test", m.group(3), m.group(4), m.group(2), z["obs"], z["a0_conditional"], z["gap_conditional"], {k[4:]: z[k] for k in z.files if k.startswith("pub_")},
                     (z["a0_plain"], z["gap_plain"]), sample=int(m.group(1))))
        ex = CR.load([os.path.join(res, "law-colour")])
        for (ds, patch, basis, cyc), e in sorted(ex.items()):
            r = CR.rows(e, "cal")
            put(line("2024 color code", patch[1], cyc, "%s_%s_%d" % (patch, basis, cyc), r["obs"], r["a0"], r["gap"], r["ans"], sample=ds))
    print("%d experiments, %d runs, %.1f MB; answers left out because they belong to other runs: %s" % (n, runs, os.path.getsize(out) / 1e6, bad))


if __name__ == "__main__":
    main(sys.argv[1:])
