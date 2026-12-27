#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
margin_read.py -- the guard with the weights of the shot, without and with the margin g = 3, on data that were not looked at when the rule
was fixed (log, 2026-12-23 23:39 UTC): three more public records of hardware, Willow at other cycles, uniform noise at larger distances.
Everything is recomputed from the arrays per shot; the scores are the guesses X1 to X5 (23:33 UTC), Y4 (23:33), T1 to T4 (23:39).

Rule: an answer that is not the lightest explanation's is kept only if it has a proof [and the difference of the two weights is at most g].
Rows are pooled by record and distance; the finer rows (rounds, circuit, place) are printed below them.

usage: python -I -X utf8 -B margin_read.py OUT.json FOLDER [FOLDER ...] [--broken OUTCOMES_FOLDER] [--answers FOLDER,FOLDER]
--answers (added on 2026-12-24 before law-margin-dev was opened): runs that hold the published answers for the same shots of Willow
(law-device-n: ans_their_*) and those of the released network (law-device-c: ans_released); the obs of both files are compared.
"""
import glob
import json
import math
import os
import sys

import numpy as np

GRID = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, float("inf")]
G = 3.0
THEIR_NETWORK = {"memory_d3_q36": 1.47, "memory_d3_q85": 1.26, "memory_d5_q85": 2.48}   # per cent per round, arXiv:2610.03869 (their held-out shots)
CORRELATED = {"syc": "correlated", "dyn": "corr_rl"}


def key(f):
    """(record, distance, rounds, detail) from the file name"""
    x = os.path.basename(f)[:-4].split("_", 1)[1]
    p = x.split("_")
    if p[0] == "ibm":
        if p[1] == "stability":
            return "ibm stability", 3, int(p[3]), "stability_d3"
        return "ibm", int(p[2][1]), int(p[4]), "_".join(p[1:4])
    if p[0] == "syc":
        return "syc", int(p[1][1]), int(p[5]), "_".join(p[1:4])
    if p[0] == "dyn":
        return "dyn", int(p[2][1]), int(p[-1]), p[1]
    if p[0] == "uniform":
        return "uniform 0.%s" % p[4][1:], int(p[1]), int(p[3]), "uniform"
    return "willow", int(p[0][1]), int(p[5]), "_".join(p[2:4])


class Row(object):
    def __init__(self):
        self.n = self.m = self.both = self.both_plain = 0
        self.lib = {"library_correlated": 0, "library_plain": 0, "lightest_plain": 0}
        self.ends = np.zeros((len(GRID), 2), dtype=np.int64)
        self.dec = {}

    def add(self, z, more):
        ob, a0, both, gap = z["obs"], z["a0_conditional"], z["both_conditional"], z["gap_conditional"]
        w0 = a0 != ob
        self.n += len(ob)
        self.m += int(w0.sum())
        self.both += int(both.sum())
        self.both_plain += int(z["both_plain"].sum())
        for k in self.lib:
            self.lib[k] += int((z["a0_plain" if k == "lightest_plain" else k] != ob).sum())
        for i, g in enumerate(GRID):
            free = both & (gap <= g)
            self.ends[i] += (int((w0 & ~free).sum()), int((w0 | free).sum()))
        ans = {k[4:]: z[k] for k in z.files if k.startswith("pub_")}
        ans.update(more)
        for k, v in ans.items():
            e = v != ob
            D = self.dec.setdefault(k, {"shots": 0, "errors": 0, "none": [0, 0, 0], "margin": [0, 0, 0]})
            D["shots"] += len(ob)
            D["errors"] += int(e.sum())
            for name, g in (("none", float("inf")), ("margin", G)):
                keep = (v == a0) | (both & (gap <= g))
                u = np.where(keep, v, a0) != ob
                D[name][0] += int((~keep).sum())
                D[name][1] += int((e & ~u).sum())
                D[name][2] += int((~e & u).sum())

    def out(self):
        r = {"shots": self.n, "matching_errors": self.m, "both_proven": self.both / self.n, "both_proven_plain": self.both_plain / self.n, "other_matchings": self.lib,
             "best_worst": {("inf" if g == float("inf") else "%g" % g): [int(x) for x in self.ends[i]] for i, g in enumerate(GRID)}, "decoders": {}}
        for k, D in self.dec.items():
            q = {"shots": D["shots"], "errors": D["errors"]}
            for name in ("none", "margin"):
                x, a, b = D[name]
                e = max(D["errors"], 1)
                q[name] = {"kept": 1 - x / D["shots"], "errors": D["errors"] - a + b, "repairs": a, "spoils": b, "ratio": (D["errors"] - a + b) / e, "half_width": 1.96 * math.sqrt(a + b) / e}
            r["decoders"][k] = q
        return r


def broken(f, folder, n, ob):
    """published outcomes (error or not, per shot) of the networks read without the last layer, for this experiment"""
    d, q0, q1, b, cyc = os.path.basename(f)[:-4].split("_", 1)[1].replace("_at", "").split("_")
    out = {}
    for m in ("fast", "accurate"):
        p = os.path.join(folder, "ising_%s_%s_%s_%s_%s.outcomes.npz" % (m, d, b, q0, q1))
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            for k in z.files:
                if "|r%d|" % int(cyc) in k and int(k.split("|n")[1]) >= n:
                    out["broken_" + m] = ob ^ np.unpackbits(z[k])[:n].astype(np.uint8)
    return out


def answers(f, folders, n, ob, bad):
    """published answers, and those of the released network, for the same shots of Willow from other runs"""
    name, out = os.path.basename(f)[:-4].split("_", 1)[1], {}
    for fo in folders:
        for p in sorted(glob.glob(os.path.join(fo, "*_%s.npz" % name))):
            if "model_rl" in p:
                continue
            z = np.load(p, allow_pickle=False)
            m = min(n, len(z["obs"]))
            if m < n or (z["obs"][:n] != ob).any():
                bad.append("%s: other shots" % os.path.basename(p))
                continue
            for k in z.files:
                if k.startswith("ans_their_") or k == "ans_released":
                    out[k[4:].replace("their_", "")] = z[k][:n]
    return out


def per_round(rows):
    """error per round (per cent) from ln(1 - 2 p) = ln A + T ln(1 - 2 e), weighted"""
    x, y, w = [], [], []
    for T, (n, e) in sorted(rows.items()):
        p = e / n
        if 0 < p < .45:
            x.append(T), y.append(math.log(1 - 2 * p)), w.append((1 - 2 * p) ** 2 * n / (4 * p * (1 - p)))
    if len(x) < 2:
        return None
    x, y, w = np.array(x, float), np.array(y), np.array(w)
    mx, my = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
    return 100 * (1 - math.exp((w * (x - mx) * (y - my)).sum() / (w * (x - mx) ** 2).sum())) / 2


def main(argv):
    js, folders, out_folder, more_folders, bad = argv[0], argv[1:], None, [], []
    if "--answers" in folders:
        i = folders.index("--answers")
        more_folders, folders = folders[i + 1].split(","), folders[:i] + folders[i + 2:]
    if "--broken" in folders:
        i = folders.index("--broken")
        out_folder, folders = folders[i + 1], folders[:i]
    pooled, fine, detail, stopped, notes, files = {}, {}, {}, [], [], 0
    for fo in folders:
        for f in sorted(glob.glob(os.path.join(fo, "*_conditional.json"))):
            j = json.load(open(f, encoding="utf-8"))
            stopped += j.get("stopped", []) + [[x, "not reached"] for x in j.get("not_done", [])]
            notes += [(r["source"], r["note"], r["mechanisms"], r["shots"]) for r in j["experiments"] if r.get("note")]
        for f in sorted(glob.glob(os.path.join(fo, "*.npz"))):
            z = np.load(f, allow_pickle=False)
            if "a0_conditional" not in z.files:
                continue
            files += 1
            rec, d, T, det = key(f)
            more = broken(f, out_folder, len(z["obs"]), z["obs"]) if out_folder and rec == "willow" else {}
            if more_folders and rec == "willow":
                more.update(answers(f, more_folders, len(z["obs"]), z["obs"], bad))
            for tab, k in ((pooled, (rec, d)), (fine, (rec, d, T)), (detail, (rec, d, det))):
                tab.setdefault(k, Row()).add(z, more)
    res = {"files": files, "stopped": stopped, "bad_joins": bad, "pooled": {}, "fine": {}, "detail": {}, "scores": {}}
    print("joins with other runs: %s" % ("same shots" if not bad else "LOOK %r" % bad[:6]))
    print("%d experiments; stopped or not reached: %d %r" % (files, len(stopped), stopped[:12]))

    def show(name, r):
        n = r["shots"]
        b = r["best_worst"]
        print("\n%s: %d shots; matching with the weights of the shot %d (%.3f %%), with the weights of the model %d, library correlated %d; both proven %.2f %% (plain weights %.2f %%)" % (
            name, n, r["matching_errors"], 100.0 * r["matching_errors"] / n, r["other_matchings"]["lightest_plain"], r["other_matchings"]["library_correlated"], 100 * r["both_proven"], 100 * r["both_proven_plain"]))
        print("   any answerer under the margin 3: between %.3f %% and %.3f %% (W / matching %.2f); without a margin %.3f %% and %.3f %%" % (
            100.0 * b["3"][0] / n, 100.0 * b["3"][1] / n, b["3"][1] / max(r["matching_errors"], 1), 100.0 * b["inf"][0] / n, 100.0 * b["inf"][1] / n))
        for k, q in r["decoders"].items():
            print("   %-16s errors %7d; a proof: %7d = %.4f +- %.4f, kept %.3f %%; proof and margin 3: %7d = %.4f +- %.4f, kept %.3f %%" % (
                k, q["errors"], q["none"]["errors"], q["none"]["ratio"], q["none"]["half_width"], 100 * q["none"]["kept"], q["margin"]["errors"], q["margin"]["ratio"], q["margin"]["half_width"], 100 * q["margin"]["kept"]))
    for name, tab in (("pooled", pooled), ("fine", fine), ("detail", detail)):
        for k in sorted(tab):
            r = tab[k].out()
            res[name]["|".join(str(x) for x in k)] = r
            if name == "pooled":
                show("%s d = %d" % k, r)
    print("\nBY ROUNDS: shots, matching errors %, both proven %, W(3) / matching, worst published decoder under the margin")
    for k in sorted(fine):
        r = res["fine"]["|".join(str(x) for x in k)]
        q = [v["margin"]["ratio"] for a, v in r["decoders"].items() if not a.startswith(("broken", "released"))]
        br = {a: v["margin"]["errors"] / max(r["matching_errors"], 1) for a, v in r["decoders"].items() if a.startswith("broken")}
        print("   %-16s d=%2d T=%3d %8d  %7.3f  %6.2f  %6.2f  %s %s" % (k[0], k[1], k[2], r["shots"], 100.0 * r["matching_errors"] / r["shots"], 100 * r["both_proven"], r["best_worst"]["3"][1] / max(r["matching_errors"], 1),
                                                                 "%.4f" % max(q) if q else "-", " ".join("%s: %.2f times matching" % x for x in br.items())))
    print("\nGUESSES")

    def say(t, ok, x):
        print("  %-100s %s   %s" % (t, "-" if ok is None else "HOLDS" if ok else "FAILS", x))
        res["scores"][t] = {"holds": None if ok is None else bool(ok), "numbers": x}
    P = {k: res["pooled"]["|".join(str(x) for x in k)] for k in pooled}
    three = [k for k in P if k[0] in ("syc", "dyn")]
    if three or any(k[0] == "ibm" for k in P):
        out1 = [s for s in stopped if s[1] != "not reached"]
        left = [n["split"]["left_out"] / n["split"]["mechanisms"] for _s, n, _m, _k in notes if "split" in n]
        say("X1 every mechanism at most one edge in R1 and R2; at least 99.5 % in R3 after the split", not out1 and (not left or max(left) <= .005), "stopped %d; largest share left out in R3 %s" % (len(out1), max(left) if left else None))
        x = {k: P[k]["matching_errors"] / P[k]["decoders"][CORRELATED[k[0]]]["errors"] for k in three}
        say("X2 matching with the weights of the shot / published correlated matching within 3 %", all(abs(v - 1) <= .03 for v in x.values()) if x else None, "; ".join("%s d%d %.4f" % (k + (v,)) for k, v in x.items()))
        x = {(k, a): q["none"] for k in three for a, q in P[k]["decoders"].items()}
        say("X3 guard without margin / unguarded between 0.96 and 1.01, every published decoder of R1, R2", all(.96 <= v["ratio"] <= 1.01 for v in x.values()) if x else None, "; ".join("%s d%d %s %.4f" % (k + (a, v["ratio"])) for (k, a), v in x.items()))
        say("X3 kept at least 98 % (d = 3), 99.3 % (d = 5)", all(v["kept"] >= (.98 if k[1] == 3 else .993) for (k, a), v in x.items()) if x else None, "; ".join("%s d%d %s %.4f" % (k + (a, v["kept"])) for (k, a), v in x.items()))
        eps = {}
        for q in THEIR_NETWORK:
            rows = {"matching with the weights of the shot": {}, "their matching": {}}
            for fo in folders:
                for f in glob.glob(os.path.join(fo, "*_ibm_%s_*.npz" % q)):
                    z = np.load(f, allow_pickle=False)
                    T = key(f)[2]
                    rows["matching with the weights of the shot"][T] = (len(z["obs"]), int((z["a0_conditional"] != z["obs"]).sum()))
                    rows["their matching"][T] = (len(z["obs"]), int((z["pub_their_matching"] != z["obs"]).sum()))
            eps[q] = {k: per_round(v) for k, v in rows.items()}
        ok = [1 - v["matching with the weights of the shot"] / v["their matching"] for q, v in eps.items() if "_d3" in q and v["their matching"]]
        ahead = [v["matching with the weights of the shot"] > THEIR_NETWORK[q] for q, v in eps.items() if v["their matching"]]
        say("X4 R3, d = 3: 10 to 30 % fewer errors per round than the authors' matching; their network stays ahead", all(.1 <= x <= .3 for x in ok) and all(ahead) if ok else None, json.dumps(eps) + " their network " + json.dumps(THEIR_NETWORK))
        res["per_round_ibm"] = eps
        F = {k: res["fine"]["|".join(str(x) for x in k)] for k in fine}
        a = F.get(("syc", 5, 25))
        b = [F[k]["both_proven"] for k in F if k[0] == "ibm" and k[1] == 5 and k[2] >= 10]
        say("X5 both proven: R1 d = 5, 25 rounds 75 to 95 %; R3 d = 5 from 10 rounds at least 90 %", (.75 <= a["both_proven"] <= .95 and min(b) >= .9) if a and b else None, "%s; %s" % (a and round(a["both_proven"], 4), [round(x, 4) for x in b]))
    hw = [k for k in P if k[0] in ("syc", "dyn", "willow")]
    x = {(k, a): q["margin"]["ratio"] for k in hw for a, q in P[k]["decoders"].items() if not a.startswith(("broken", "released"))}
    if x:
        say("T1 proof and margin 3 / unguarded at most 1.01, every published decoder, by record and distance", max(x.values()) <= 1.01, "worst %.4f %r; " % (max(x.values()), max(x, key=x.get)) + "; ".join("%s d%d %s %.4f" % (k + (a, v)) for (k, a), v in x.items()))
        y = {k: v for k, v in x.items() if k[0][1] >= 5}
        say("AGAINST T1: a published decoder at d = 5 or 7 above 1.02 (HOLDS here means: the case against is met)", max(y.values()) > 1.02 if y else None, "worst %s" % (max(y.values()) if y else None))
    y = {k: r["best_worst"]["3"][1] / r["matching_errors"] for k, r in ((k, res["fine"]["|".join(str(x) for x in k)]) for k in fine) if r["matching_errors"] >= 25 and r["matching_errors"] < .1 * r["shots"]}
    if y:
        say("T2 W(3) / errors of matching between 2.3 and 4.0 where matching errs in fewer than 10 % (at least 25 errors)", all(2.3 <= v <= 4 for v in y.values()), "from %.3f %r to %.3f %r, %d rows" % (min(y.values()), min(y, key=y.get), max(y.values()), max(y, key=y.get), len(y)))
    br = {(k, a): (q["errors"] / max(r["matching_errors"], 1), q["margin"]["errors"] / max(r["matching_errors"], 1)) for k, r in ((k, res["fine"]["|".join(str(x) for x in k)]) for k in fine) for a, q in r["decoders"].items() if a.startswith("broken")}
    if br:
        say("T3 broken networks with proof and margin 3: at most 2 times matching at the other cycles", all(v[1] <= 2 for v in br.values()), "; ".join("d%d T%d %s %.2f -> %.3f" % (k[1], k[2], a, v[0], v[1]) for (k, a), v in sorted(br.items())))
    u = {k[1]: (P[k]["best_worst"]["3"][1], P[k]["shots"]) for k in P if k[0] == "uniform 0.003"}
    if len(u) > 1:
        ds = sorted(u)
        rate = {d: max(u[d][0], .5) / u[d][1] for d in ds}
        fall = {"%d-%d" % (a, b): rate[a] / rate[b] for a, b in zip(ds, ds[1:])}
        say("T4 uniform 0.3 %: W(3) falls at least 4 times at every step of distance", all(v >= 4 for v in fall.values()), "counts %r; falls %r" % (u, fall))
    v = {d: P[("uniform 0.006", d)]["both_proven"] for d in (13, 17) if ("uniform 0.006", d) in P}
    if v:
        say("Y4 uniform 0.6 %: both proven at least 85 % at d = 13, 95 % at d = 17", all(v[d] >= {13: .85, 17: .95}[d] for d in v), repr(v))
    json.dump(res, open(js, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
