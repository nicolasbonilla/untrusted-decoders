#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reopen_device_read.py -- the runs law-redev-a, -b, -acc (reopen_device.py): the network does the work on the real processor and the
strong matching is called only in windows around a doubt.  Reading, tests and guesses: log entry 259 (2026-12-24, 10:02 UTC), written before
the runs were sent; this program was written before any of their results was opened.

usage: python -I -X utf8 -B reopen_device_read.py OUT.json FOLDER [FOLDER ...]
"""
import glob
import json
import math
import os
import sys

import numpy as np

BLOCK = {"redev7": 1000, "redev7c": 500, "redev5": 1000, "redev3": 2000, "redeva7": 1000, "redeva5": 1000, "redeva3": 2000, "redeva7c": 1000}
SEEN = {("fast", "d7_at_q6_7:X:10"), ("fast", "d3_at_q6_7:X:13")}                       # their block 1 was partly seen in a small trial: left out of the tests
MAIN = [("fast", 5, 13), ("fast", 7, 10), ("fast", 7, 13), ("fast", 7, 30), ("fast", 7, 50)]
ACC = [("accurate", 5, 13), ("accurate", 7, 13), ("accurate", 7, 30)]
WHOLE = [(L, g) for L in ("commit", "box0") for g in (4, 6, 8, 10, 15, 20)]
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "runs", "output")


def sign(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    if n > 2000:
        return math.erfc(max(0.0, abs(b - c) - 1) / math.sqrt(2.0 * n))
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def ratio(b, c, a):
    if not a:
        return None
    x, h = (a + b - c) / a, 1.96 * math.sqrt(b + c) / a
    return [x, x - h, x + h]


class Group(object):
    def __init__(self):
        self.parts, self.recs = [], []

    def add(self, rec, z, block, seen):
        n = len(z["obs"])
        names, levels = z["names"].tolist(), z["levels"].tolist()
        bits = np.unpackbits(z["ans"], axis=0, count=len(names))
        blk = np.arange(n) // block
        self.names, self.levels, self.final_names, self.D = names, levels, z["final"].tolist(), float(z["D"])
        self.parts.append({"bad": (bits != z["obs"][None]), "events": z["events"].astype(np.int64), "left": z["left"].astype(np.int64), "own": z["left_own"].astype(np.int64), "margin": z["margin"], "room": z["room"],
                           "proof": z["proof"], "final": z["proof_final"], "cal": blk % 3 == 0, "test": (blk % 3 != 0) & ~((blk == 1) & seen)})
        self.recs.append(rec)

    def finish(self):
        for k in self.parts[0]:
            setattr(self, k, np.concatenate([p[k] for p in self.parts], axis=-1))
        self.n = len(self.cal)
        self.strong, self.ev = self.bad[2], int(self.events.sum())
        self.boxes = [x for x in self.levels if not x.startswith(("win", "room", "safe"))]
        self.windows = [x for x in self.levels if x.startswith(("win", "room", "safe"))]

    def wrong(self, rule):
        """errors of a rule, shot by shot; rule = name of a level, or (level, g)"""
        if isinstance(rule, str):
            return self.bad[3 + self.levels.index(rule)]
        L, g = rule
        i = self.levels.index(L)
        return np.where(self.margin[i] >= g, self.bad[3 + i], self.strong)

    def work(self, rule):
        if isinstance(rule, str):
            return float(self.left[self.levels.index(rule)].sum()) / self.ev
        L, g = rule
        i = self.levels.index(L)
        return float(self.left[i].sum() + self.events[self.margin[i] < g].sum()) / self.ev

    def pairs(self, rule, which):
        w, s = self.wrong(rule)[which], self.strong[which]
        return int((w & ~s).sum()), int((~w & s).sum()), int(s.sum())


def text(rule):
    return rule if isinstance(rule, str) else "%s, margin >= %g" % rule


def pooled(G, keys, rule, part):
    e = [G[k].pairs(rule, getattr(G[k], part)) for k in keys if k in G]
    return tuple(sum(x[i] for x in e) for i in range(3))


def main(argv):
    js, folders = argv[0], argv[1:]
    G, bad = {}, []
    for f in folders:
        for q in sorted(glob.glob(os.path.join(f, "*_reopen_device.json"))):
            x = json.load(open(q, encoding="utf-8"))
            if x["not_done"]:
                bad.append("%s: not done %r" % (x["tag"], x["not_done"]))
            for r in x["experiments"]:
                z = np.load(os.path.join(f, r["name"] + ".npz"), allow_pickle=False)
                g = G.setdefault((x["model"], r["d"], r["T"]), Group())
                g.add(r, {k: z[k] for k in z.files}, BLOCK[x["tag"]], (x["model"], r["source"]) in SEEN)
                if g.parts[-1]["bad"].sum(axis=1).tolist() != [r["errors"][k] for k in r["names"]]:
                    bad.append("%s: errors in the file and in the record differ" % r["name"])
                if r["cut"]:
                    bad.append("%s: cut by the clock after %d shots" % (r["name"], r["shots"]))
                if r["corrections_that_are_no_edge_of_the_device"]:
                    bad.append("%s: %d corrections are no edge of the device" % (r["name"], r["corrections_that_are_no_edge_of_the_device"]))
                old = {"fast": {13: "law-device-[ab]/dev*", 10: "law-device-c/devc10", 30: "law-device-c/devc30", 50: "law-device-c/devc50"}, "accurate": {13: "law-device-acc/devacc?"}}[x["model"]].get(r["T"])
                if old:                                                                         # control: the stored run of the same network on the same shots
                    c = glob.glob(os.path.join(RES, old + "_" + r["source"].replace(":", "_") + ".npz"))
                    if len(c) != 1:
                        bad.append("%s: %d stored files to compare with" % (r["name"], len(c)))
                    else:
                        y = np.load(c[0], allow_pickle=False)
                        n = min(len(z["obs"]), len(y["obs"]))
                        ans = np.unpackbits(z["ans"], axis=0, count=len(r["names"]))[:, :n]
                        if (y["obs"][:n] != z["obs"][:n]).any():
                            bad.append("%s: other shots than in the stored run" % r["name"])
                        g.differ = getattr(g, "differ", 0) + int((ans[1] != y["ans_released"][:n]).sum())
                        g.compared = getattr(g, "compared", 0) + n
    for g in G.values():
        g.finish()
    out = {"controls": bad, "groups": {}, "scores": {}}
    print("CONTROLS: %s" % ("passed" if not bad else "LOOK %d: %r" % (len(bad), bad[:4])))
    for k in sorted(G):
        g = G[k]
        everyone = np.ones(g.n, dtype=bool)
        row = {"shots": g.n, "D": g.D, "events_per_shot": g.ev / g.n, "errors": {a: int(b.sum()) for a, b in zip(g.names, g.bad)}, "work": {L: g.work(L) for L in g.levels},
               "proof": {L: float((g.proof[i] == 1).mean()) for i, L in enumerate(g.levels[:3])}, "proof_final": {L: float((g.final[i] == 1).mean()) for i, L in enumerate(g.final_names)},
               "released_differs_from_the_stored_run": [getattr(g, "differ", None), getattr(g, "compared", None)], "rules": {}}
        out["groups"]["%s_d%d_c%d" % k] = row
        print("\n%s, d = %d, %d cycles: %d shots, %.1f events per shot; released %d, plain %d, strong %d; released answers that differ from the stored run: %s of %s" % (
            k + (g.n, row["events_per_shot"], row["errors"]["released"], row["errors"]["plain"], row["errors"]["strong"], getattr(g, "differ", "-"), getattr(g, "compared", "-"))))
        for rule in list(g.levels) + WHOLE:
            b, c, a = g.pairs(rule, everyone)
            r = ratio(b, c, a)
            row["rules"][text(rule)] = {"errors": a + b - c, "ratio": r, "worse": b, "better": c, "work": g.work(rule), "p": sign(b, c)}
            print("   %-22s %6d errors = %.3f [%.3f, %.3f] x strong (%d worse, %d better), work %.4f" % (text(rule), a + b - c, *r, b, c, g.work(rule)))
    main_g = [k for k in MAIN if k in G]
    rules = G[main_g[0]].windows + ["box%d" % r for r in range(5)] + WHOLE
    tab = []
    for rule in rules:
        b, c, a = pooled(G, main_g, rule, "cal")
        tab.append({"rule": text(rule), "key": rule, "calibration": (a + b - c) / max(1, a), "mean_work": float(np.mean([G[k].work(rule) for k in main_g])), "work": [G[k].work(rule) for k in main_g]})
    ok = [t for t in tab if t["calibration"] <= 1.02]
    print("\nCALIBRATION (blocks 0, 3, 6, ...), errors / strong matching, mean work over %d main groups" % len(main_g))
    for t in sorted(tab, key=lambda t: t["mean_work"]):
        print("   %-22s %.4f   work %.4f%s" % (t["rule"], t["calibration"], t["mean_work"], "   passes" if t in ok else ""))
    chosen = min(ok, key=lambda t: t["mean_work"]) if ok else None
    out["calibration"], out["chosen"] = [{a: b for a, b in t.items() if a != "key"} for t in tab], chosen["rule"] if chosen else None

    def say(t, good, x):
        print("  %-120s %s   %s" % (t, "-" if good is None else "HOLDS" if good else "FAILS", x))
        out["scores"][t] = {"holds": None if good is None else bool(good), "numbers": str(x)}

    def test(keys, rule):
        b, c, a = pooled(G, keys, rule, "test")
        r = ratio(b, c, a)
        per = {}
        for k in keys:
            if k in G:
                y = G[k].pairs(rule, G[k].test)
                per["%s_d%d_c%d" % k] = {"rule": y[2] + y[0] - y[1], "strong": y[2], "worse": y[0], "better": y[1], "ratio": ratio(*y), "work": G[k].work(rule), "released": int(G[k].bad[1][G[k].test].sum()), "shots": int(G[k].test.sum())}
        return {"rule": text(rule), "errors": a + b - c, "strong": a, "worse": b, "better": c, "ratio": r, "p": sign(b, c), "groups": per}
    print("\nCHOSEN: %s\nTESTS on the other blocks" % (chosen["rule"] if chosen else "none"))
    T = out["tests"] = {"safe10_4": test(MAIN, "safe10_4"), "chosen": test(MAIN, chosen["key"]) if chosen else None, "accurate": test(ACC, "safe10_4") if any(k in G for k in ACC) else None}
    for n, t in T.items():
        if t:
            print("   %-9s %-20s %d errors, strong %d: %.4f [%.4f, %.4f] (%d worse, %d better, p = %.2g)" % (n, t["rule"], t["errors"], t["strong"], *t["ratio"], t["worse"], t["better"], t["p"]))
            for k, y in t["groups"].items():
                print("        %-20s %6d against %6d = %.3f [%.3f, %.3f]; released %6d; work %.4f" % (k, y["rule"], y["strong"], *y["ratio"], y["released"], y["work"]))
    print("\nTESTS AND GUESSES")
    a = T["safe10_4"]
    w = {k: G[k].work("safe10_4") for k in main_g}
    say("DT1 safe10_4, Fast, five groups: errors / strong matching, upper end of the 95 % interval below 1.05", a["ratio"][2] < 1.05, [round(x, 4) for x in a["ratio"]])
    say("DT2 the same for the chosen rule", None if not chosen else T["chosen"]["ratio"][2] < 1.05, None if not chosen else [round(x, 4) for x in T["chosen"]["ratio"]])
    ref = w.get(("fast", 7, 13))
    say("DT3 safe10_4: work at most 0.25 in each group; at 30 and 50 cycles at most 1.15 times that at 13", max(w.values()) <= .25 and all(w[k] <= 1.15 * ref for k in w if k[2] in (30, 50)), {"d%d_c%d" % k[1:]: round(x, 4) for k, x in w.items()})
    if T["accurate"]:
        wa = {k: G[k].work("safe10_4") for k in ACC if k in G}
        say("DT4 Accurate, safe10_4: upper end below 1.05, and less work than Fast in the same group", T["accurate"]["ratio"][2] < 1.05 and all(x < G[("fast",) + k[1:]].work("safe10_4") for k, x in wa.items() if ("fast",) + k[1:] in G),
            [[round(x, 4) for x in T["accurate"]["ratio"]], {"d%d_c%d" % k[1:]: round(x, 4) for k, x in wa.items()}])
        say("DG1b Accurate: ratio 0.96 to 1.01", .96 <= T["accurate"]["ratio"][0] <= 1.01, round(T["accurate"]["ratio"][0], 4))
        say("DG2b Accurate: work of safe10_4 0.07 to 0.16", all(.07 <= x <= .16 for x in wa.values()), {"d%d_c%d" % k[1:]: round(x, 4) for k, x in wa.items()})
    say("DG1 Fast: ratio 0.97 to 1.02", .97 <= a["ratio"][0] <= 1.02, round(a["ratio"][0], 4))
    say("DG2 Fast: work of safe10_4 0.10 to 0.20 in all groups", all(.10 <= x <= .20 for x in w.values()), {"d%d_c%d" % k[1:]: round(x, 4) for k, x in w.items()})
    say("DG3 the chosen rule is a window rule with mean work at most 0.15", bool(chosen) and isinstance(chosen["key"], str) and chosen["key"].startswith(("win", "room", "safe")) and chosen["mean_work"] <= .15, None if not chosen else [chosen["rule"], round(chosen["mean_work"], 4)])
    c = {k: G[k].bad[3].sum() / max(1, G[k].strong.sum()) for k in main_g}
    say("DG4 commit / strong: 1.4 to 2.2 at d = 7 at every length, 1.1 to 1.4 at d = 5", all((1.4 <= x <= 2.2) if k[1] == 7 else (1.1 <= x <= 1.4) for k, x in c.items()), {"d%d_c%d" % k[1:]: round(float(x), 3) for k, x in c.items()})
    z = [t for t in ok if str(t["rule"]).startswith("box") and isinstance(t["key"], str)]
    least = min(z, key=lambda t: int(t["key"][3:])) if z else None
    share = min((G[k].work(least["key"]) for k in main_g if k[1] == 7), default=0) if least else 0
    say("DG5 without a threshold the least zone that passes is box3 or box4, with a share of at least 0.40 at d = 7", bool(least) and least["key"] in ("box3", "box4") and share >= .40, None if not least else [least["key"], round(share, 3)])
    pf = {k: float((G[k].final[G[k].final_names.index("safe10_4")] == 1).mean()) for k in main_g}
    say("DG6 proof of the final correction of safe10_4: at least 0.97 at d = 7, 13 cycles, and 0.90 at 50", pf.get(("fast", 7, 13), 0) >= .97 and pf.get(("fast", 7, 50), 0) >= .90, {"d%d_c%d" % k[1:]: round(x, 4) for k, x in pf.items()})
    by = {t["rule"]: t for t in tab}
    rooms = [t for t in ok if t["rule"].startswith("room")]
    say("DG7 every room rule that passes needs more work than win10_4", all(t["mean_work"] > by["win10_4"]["mean_work"] for t in rooms), [[t["rule"], round(t["mean_work"], 4)] for t in rooms] + [round(by["win10_4"]["mean_work"], 4)])
    e = [sum(int(G[k].wrong(r).sum()) for k in main_g) for r in ("safe10_4", "win10_4")]
    say("DG8 safe10_4 and win10_4 differ by less than 1 % in errors; safe costs 0.5 to 2 points more of the events", abs(e[0] / e[1] - 1) < .01 and .005 <= by["safe10_4"]["mean_work"] - by["win10_4"]["mean_work"] <= .02,
        e + [round(by["safe10_4"]["mean_work"] - by["win10_4"]["mean_work"], 4)])
    k3 = ("fast", 3, 13)
    if k3 in G:
        b, c_, s_ = G[k3].pairs("safe10_4", G[k3].test)
        say("DG9 d = 3: safe10_4 / strong 0.99 to 1.01 with work 0.08 to 0.16", .99 <= ratio(b, c_, s_)[0] <= 1.01 and .08 <= G[k3].work("safe10_4") <= .16, [round(ratio(b, c_, s_)[0], 4), round(G[k3].work("safe10_4"), 4)])
    print("CASE AGAINST (DT1 fails): %s" % ("not met" if a["ratio"][2] < 1.05 else "MET"))
    json.dump(out, open(js, "w", encoding="utf-8"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
