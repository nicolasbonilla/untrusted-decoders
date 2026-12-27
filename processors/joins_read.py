#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
joins_read.py -- the guard with weights that know both kinds of checks, put on answers made elsewhere for the same shots of the processor:
  A1  the released network read with all its layers (runs law-device-a, -b),
  A2  the published outcomes of arXiv:2609.04557 (the same networks read without the last layer): a decoder that is really broken,
  A3  a dial: an answer that is not the lightest one's is kept only if both have a proof and the difference of weights is at most g.
Plan and guesses: log, 2026-12-23 23:33 UTC (Z1 to Z3).  Data only; nothing is decoded here.

usage: python -I -X utf8 -B joins_read.py RESULTS_FOLDER PACKED_DEVICE_FOLDER OUTCOMES_FOLDER OUT.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

G0 = math.log(1000.0)
DIAL = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, G0, 8.0, 10.0, 12.0, 15.0, float("inf")]


def ratio(e0, r, s):
    """guarded / unguarded with a 95 % interval from the shots that change"""
    if not e0:
        return None
    se = math.sqrt(r + s) / e0
    x = (e0 - r + s) / e0
    return [x, x - 1.96 * se, x + 1.96 * se]


def main(argv):
    res, packed, outc, js = argv
    files = sorted(glob.glob(os.path.join(res, "law-device-w", "devw_d*.npz")))
    out, tot, bad = {"experiments": len(files), "controls": {}}, {}, []
    for f in files:
        name = os.path.basename(f)[5:-4]                                    # d7_at_q6_7_X_13
        d, _at, q0, q1, basis, cyc = name.split("_")
        w = np.load(f, allow_pickle=False)
        ob = w["obs"]
        n = len(ob)
        ans = {}
        dev = [x for x in glob.glob(os.path.join(res, "law-device-[ab]", "dev*_%s.npz" % name)) if "model_rl" not in x]
        if len(dev) != 1:
            bad.append("no run answers for " + name)
        else:
            z = np.load(dev[0], allow_pickle=False)
            if (z["obs"] != ob).any():
                bad.append("other shots in " + name)
            for k in ("released", "list", "plain"):
                ans[k] = z["ans_" + k]
        z = np.load(os.path.join(packed, "dev_%s_%s_%s_%s_r%03d.npz" % (d, q0, q1, basis, int(cyc))), allow_pickle=False)
        if ((z["obs_flips_actual"] & 1) != ob).any():
            bad.append("packed file with other shots: " + name)
        for k in z.files:
            if k.startswith("pred_"):
                ans["pub_" + k[5:]] = z[k] & 1
        for m in ("fast", "accurate"):
            p = os.path.join(outc, "ising_%s_%s_%s_%s_%s.outcomes.npz" % (m, d, basis, q0, q1))
            if os.path.exists(p):
                z = np.load(p, allow_pickle=False)
                k = [x for x in z.files if "|r%d|" % int(cyc) in x]
                wrong = np.unpackbits(z[k[0]])[:int(k[0].split("|n")[1])].astype(np.uint8)
                if len(wrong) != n:
                    bad.append("another number of shots in the outcomes of " + name)
                ans["broken_" + m] = ob ^ wrong
        a0, both, gap = w["a0_conditional"], w["both_conditional"], w["gap_conditional"]
        T = tot.setdefault(d, {"shots": 0, "both": 0, "lightest_errors": 0, "both_plain": 0, "dec": {}, "gap_hist": np.zeros(61)})
        T["shots"] += n
        T["both"] += int(both.sum())
        T["both_plain"] += int(w["both_plain"].sum())
        T["lightest_errors"] += int((a0 != ob).sum())
        T["gap_hist"] += np.histogram(np.minimum(gap, 60), bins=61, range=(0, 61))[0]
        for k, v in ans.items():
            D = T["dec"].setdefault(k, {"shots": 0, "errors": 0, "errors_both": 0, "dial": [[0, 0, 0] for _ in DIAL], "plain_rule": [0, 0, 0], "differs": 0, "differs_right": 0})
            e = v != ob
            D["shots"] += n
            D["errors"] += int(e.sum())
            D["errors_both"] += int((e & both).sum())
            D["differs"] += int((v != a0).sum())
            D["differs_right"] += int(((v != a0) & ~e).sum())
            for i, g in enumerate(DIAL):
                keep = (v == a0) | (both & (gap <= g))
                u = np.where(keep, v, a0) != ob
                D["dial"][i][0] += int((~keep).sum())
                D["dial"][i][1] += int((e & ~u).sum())
                D["dial"][i][2] += int((~e & u).sum())
            keep = (v == w["a0_plain"]) | w["both_plain"]
            u = np.where(keep, v, w["a0_plain"]) != ob
            D["plain_rule"][0] += int((~keep).sum())
            D["plain_rule"][1] += int((e & ~u).sum())
            D["plain_rule"][2] += int((~e & u).sum())
    print("CONTROLS: %d experiments; %s" % (len(files), "all shots are the same ones everywhere" if not bad else "FAILED: %r" % bad))
    out["controls"]["failed"] = bad
    for d in sorted(tot):
        T = tot[d]
        print("\n%s, 13 cycles, %d shots; both answers have a proof in %.2f %%; matching with the weights of the shot alone: %d errors" % (d, T["shots"], 100.0 * T["both"] / T["shots"], T["lightest_errors"]))
        rec = out.setdefault(d, {"shots": T["shots"], "both": T["both"], "both_plain": T["both_plain"], "lightest_errors": T["lightest_errors"], "gap_histogram": [int(x) for x in T["gap_hist"]], "decoders": {}})
        for k, D in T["dec"].items():
            row = {"shots": D["shots"], "errors": D["errors"], "errors_where_both_proven": D["errors_both"], "differs_from_lightest": D["differs"], "right_where_it_differs": D["differs_right"], "dial": {}}
            for i, g in enumerate(DIAL):
                x, r, s = D["dial"][i]
                row["dial"]["inf" if g == float("inf") else "%.3f" % g] = {"kept_share": 1 - x / D["shots"], "repairs": r, "spoils": s, "errors": D["errors"] - r + s, "ratio": ratio(D["errors"], r, s)}
            x, r, s = D["plain_rule"]
            row["plain_weights_rule"] = {"kept_share": 1 - x / D["shots"], "errors": D["errors"] - r + s, "ratio": ratio(D["errors"], r, s)}
            rec["decoders"][k] = row
            a, b = row["dial"]["inf"], row["dial"]["%.3f" % G0]
            print("  %-16s %7d shots, errors %6d; guard %6d = %.4f [%.4f, %.4f], kept %.3f %%; with the dial at 6.9: %6d = %.4f [%.4f, %.4f], kept %.3f %%; plain weights %.4f" % (
                k, D["shots"], D["errors"], a["errors"], a["ratio"][0], a["ratio"][1], a["ratio"][2], 100 * a["kept_share"], b["errors"], b["ratio"][0], b["ratio"][1], b["ratio"][2], 100 * b["kept_share"], row["plain_weights_rule"]["ratio"][0]))
        print("  the whole dial (errors after the guard):  g = " + " ".join("%6s" % ("inf" if g == float("inf") else "%.1f" % g) for g in DIAL))
        for k in rec["decoders"]:
            print("      %-16s %6d ->                 " % (k, rec["decoders"][k]["errors"]) + " ".join("%6d" % v["errors"] for v in rec["decoders"][k]["dial"].values()))
    print("\nGUESSES")

    def r(d, k, g="inf"):
        return out[d]["decoders"][k]["dial"][g]["ratio"][0]

    def say(t, ok, x):
        print("  %-90s %s   %s" % (t, "HOLDS" if ok else "FAILS", x))
        out.setdefault("scores", {})[t] = {"holds": bool(ok), "numbers": x}
    lo = {"d7": (.90, .97), "d5": (.93, .99), "d3": (.93, 1.0)}
    say("Z1 released network, guarded / unguarded", all(lo[d][0] <= r(d, "released") <= lo[d][1] for d in lo), "; ".join("%s %.4f" % (d, r(d, "released")) for d in lo))
    ke = {"d7": .996, "d5": .992, "d3": .98}
    say("Z1 kept share", all(out[d]["decoders"]["released"]["dial"]["inf"]["kept_share"] >= ke[d] for d in ke), "; ".join("%s %.5f" % (d, out[d]["decoders"]["released"]["dial"]["inf"]["kept_share"]) for d in ke))
    fa = {"d7": (1.6, 2.0), "d5": (1.7, 2.3), "d3": (2.0, 3.0)}
    say("Z2 broken network (Fast), errors divided by", all(fa[d][0] <= 1 / r(d, "broken_fast") <= fa[d][1] for d in fa), "; ".join("%s %.3f" % (d, 1 / r(d, "broken_fast")) for d in fa))
    fb, g = {"d7": (3.5, 7), "d5": (3, 6), "d3": (2.5, 5)}, "%.3f" % G0
    say("Z3 broken network with the dial, errors divided by", all(fb[d][0] <= 1 / r(d, "broken_fast", g) <= fb[d][1] for d in fb), "; ".join("%s %.3f" % (d, 1 / r(d, "broken_fast", g)) for d in fb))
    x = {(d, k): out[d]["decoders"][k]["dial"][g]["errors"] / out[d]["decoders"][k]["dial"]["inf"]["errors"] - 1 for d in fb for k in out[d]["decoders"] if k.startswith("pub_") or k == "released"}
    say("Z3 published decoders and released network: dial against no dial within 1 %", all(abs(v) < .01 for v in x.values()), "; ".join("%s %s %+.4f" % (a, b, v) for (a, b), v in x.items()))
    y = {(d, k): out[d]["decoders"][k]["dial"][g]["ratio"][0] - 1 for d in ("d7", "d5") for k in out[d]["decoders"] if k.startswith("pub_")}
    print("  AGAINST THE DIAL (a published decoder loses more than 1 %% at d = 5 or 7): %s   worst %+.4f" % ("YES" if max(y.values()) > .01 else "no", max(y.values())))
    out["scores"]["against_dial"] = {"met": bool(max(y.values()) > .01), "worst": max(y.values())}
    json.dump(out, open(js, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
