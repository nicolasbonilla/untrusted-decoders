#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reopen_read.py -- the run law-reopen-a (reopen.py): how much of the decoding can the released network do without costing accuracy?
Plan, tests and guesses: log entry 254 (2026-12-24), written before the run was sent; this program was written before its results
were opened.  Everything is recomputed from the arrays per shot.

Blocks 0, 3, 6, ... of every file: CALIBRATION (they choose the rule); the others: TEST.
A rule = (L, g): keep the answer of L when the margin of the small problem is at least g, else the strong matching decodes the whole
shot; g = None: always keep it.  Work = events handed to the strong matching / all events (a shot that is decoded again counts twice:
what was left, and then everything).

usage: python -I -X utf8 -B reopen_read.py OUT.json FOLDER [FOLDER ...]
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

MAIN = [(9, 0.003), (9, 0.005), (13, 0.004), (13, 0.005), (17, 0.005), (17, 0.006), (21, 0.005), (21, 0.006)]
G = [2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40]
PLAIN = ["commit", "box0", "box1", "box2", "box3", "box4", "path0", "path1", "path2"]


def ratio(b, c, a):
    """errors of a rule / errors of the strong matching (a of them); b shots only the rule gets wrong, c only the strong matching"""
    if not a:
        return None
    x, h = (a + b - c) / a, 1.96 * math.sqrt(b + c) / a
    return [x, x - h, x + h]


def sign(b, c):
    """exact two-sided sign test"""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    if n > 2000:
        z = (abs(b - c) - 1) / math.sqrt(n)
        return math.erfc(z / math.sqrt(2))
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


class Setting(object):
    """all files of one (d, p)"""

    def __init__(self):
        self.files = []

    def add(self, rec, z):
        self.files.append((rec, z))

    def finish(self):
        r0 = self.files[0][0]
        self.names = r0["names"]
        if any(r["names"] != self.names for r, _z in self.files):
            raise SystemExit("files of one setting with different rules: stop")
        self.levels = self.names[3:]
        self.T, self.shots = r0["T"], sum(r["shots"] for r, _z in self.files)
        self.rows = np.concatenate([z["rows"] for _r, z in self.files])
        self.margins = np.concatenate([z["margins"] for _r, z in self.files])
        self.test = self.rows[:, 0] % 3 != 0
        self.shots_test = sum(r["block"] * sum(1 for b in range(r["blocks"]) if b % 3) for r, _z in self.files)
        self.bit = {k: ((self.rows[:, 2] >> i) & 1).astype(bool) for i, k in enumerate(self.names)}
        self.m_hist = sum(z["margin_hist"] for _r, z in self.files)
        self.by_layer = sum(z["by_layer"] for _r, z in self.files)
        self.events = sum(r["events"] for r, _z in self.files)
        self.given = np.sum([r["events_to_strong"] for r, _z in self.files], axis=0)
        self.seconds = np.sum([r["strong_seconds"] for r, _z in self.files], axis=0)
        self.timed = sum(r["timed_shots"] for r, _z in self.files)
        self.proofs = np.concatenate([np.concatenate([np.full((len(z["proofs"]), 1), i), z["proofs"]], axis=1) for i, (_r, z) in enumerate(self.files)])
        self.errors = {k: int(v.sum()) for k, v in self.bit.items()}

    def wrong(self, L, g):
        if L == "strong":
            return self.bit["strong"]
        if g is None:
            return self.bit[L]
        k = ["commit", "box0", "box1"].index(L)
        return np.where(self.margins[:, k] >= g, self.bit[L], self.bit["strong"])

    def work(self, L, g):
        i = self.levels.index(L)
        first = float(self.given[i]) / self.events
        if g is None:
            return first
        k = ["commit", "box0", "box1"].index(L)
        return first + float(self.m_hist[k][1][:g + 100].sum()) / self.events

    def again(self, L, g):
        k = ["commit", "box0", "box1"].index(L)
        return float(self.m_hist[k][0][:g + 100].sum()) / self.m_hist[k][0].sum()

    def pairs(self, L, g, which):
        w, s = self.wrong(L, g)[which], self.bit["strong"][which]
        return int((w & ~s).sum()), int((~w & s).sum()), int(s.sum())


def main(argv):
    js, folders = argv[0], argv[1:]
    S, bad, sample = {}, [], [0, 0, 0]
    for f in folders:
        for q in sorted(glob.glob(os.path.join(f, "*_reopen.json"))):
            x = json.load(open(q, encoding="utf-8"))
            fw = x["forward"]
            sample = [sample[0] + fw["sample"], sample[1] + fw["sample_shots_with_another_decision"], sample[2] + fw["sample_decisions_that_differ"]]
            for r in x["cases"]:
                if not r["blocks"]:
                    continue
                z = np.load(os.path.join(f, r["name"] + ".npz"), allow_pickle=False)
                z = {k: z[k] for k in z.files}
                if z["wrong_by_block"].sum(axis=0).tolist() != r["errors"]:
                    bad.append("%s: errors by block and errors differ" % r["name"])
                for i, k in enumerate(r["names"]):
                    if int(((z["rows"][:, 2] >> i) & 1).sum()) != r["errors"][i]:
                        bad.append("%s: rows and errors differ for %s" % (r["name"], k))
                if r["copied_answers_that_differ"]:
                    bad.append("%s: %d answers copied from one rule to the next differ" % (r["name"], r["copied_answers_that_differ"]))
                if r["cut"]:
                    bad.append("%s: cut by the clock after %d shots" % (r["name"], r["shots"]))
                S.setdefault((r["d"], r["p"]), Setting()).add(r, z)
    for s in S.values():
        s.finish()
    out = {"controls": bad, "single_against_double": {"shots": sample[0], "shots_with_another_decision": sample[1], "decisions": sample[2]}, "settings": {}, "scores": {}}
    print("CONTROLS: %s; single against double precision: %d of %d shots with another decision" % ("passed" if not bad else "LOOK %r" % bad, sample[1], sample[0]))
    main_s = [k for k in MAIN if k in S]
    for k in sorted(S):
        s = S[k]
        a = s.errors["strong"]
        mid = s.by_layer.reshape(len(s.levels) + 1, 2, s.T + 1)[:, :, s.T // 2 - 1:s.T // 2 + 2].sum(axis=(1, 2))
        row = {"shots": s.shots, "errors": s.errors, "share": dict(zip(s.levels, (s.given / s.events).tolist())), "share_in_the_middle": dict(zip(s.levels, (mid[:-1] / mid[-1]).tolist())),
               "events_per_shot": s.events / s.shots, "time": dict(zip(s.levels, (s.seconds[:-1] / s.seconds[-1]).tolist())), "strong_us_per_shot": 1e6 * s.seconds[-1] / max(1, s.timed)}
        first = (s.proofs[:, 1] == 0) & (s.proofs[:, 2] < 128)
        row["proof_first_shots"] = {L: float(s.proofs[first & (s.proofs[:, 3] == i)][:, 4].mean()) for i, L in enumerate(s.levels) if (first & (s.proofs[:, 3] == i)).any()}
        out["settings"]["d%d_p%g" % k] = row
        print("\nd = %d, p = %g: %d shots, %.1f events per shot; strong matching %d errors, %.0f us per shot" % (k[0], k[1], s.shots, row["events_per_shot"], a, row["strong_us_per_shot"]))
        print("   released %d, plain %d" % (s.errors["released"], s.errors["plain"]))
        for L in s.levels:
            b, c, n = s.pairs(L, None, np.ones(len(s.rows), dtype=bool))
            r = ratio(b, c, n)
            print("   %-7s %6d errors%s   events %.4f, middle of the time %.4f, time %.2f%s" % (L, s.errors[L], "" if not r else " = %.3f [%.3f, %.3f] x strong (%d worse, %d better)" % (*r, b, c), row["share"][L], row["share_in_the_middle"][L], row["time"][L],
                                                                                        "" if L not in row["proof_first_shots"] else ", proof %.3f" % row["proof_first_shots"][L]))
    # ------------------------------------------------------------------------------------------------------------------ the choice, on the calibration blocks
    rules = [(L, None) for L in PLAIN if all(L in S[k].levels for k in main_s)] + [(L, g) for L in ("commit", "box0", "box1") for g in G]
    tab = []
    for L, g in rules:
        e = [S[k].pairs(L, g, ~S[k].test) for k in main_s]
        b, c, a = (sum(x[i] for x in e) for i in range(3))
        tab.append({"L": L, "g": g, "calibration": (a + b - c) / max(1, a), "work": [S[k].work(L, g) for k in main_s], "mean_work": float(np.mean([S[k].work(L, g) for k in main_s]))})
    ok = [t for t in tab if t["calibration"] <= 1.02]
    out["calibration"] = tab
    print("\nCALIBRATION (blocks 0, 3, 6, ...), errors / strong matching, mean work over the %d main settings" % len(main_s))
    for t in sorted(tab, key=lambda t: t["mean_work"]):
        print("   %-7s g = %-5s %.4f   work %.3f%s" % (t["L"], t["g"], t["calibration"], t["mean_work"], "   passes" if t in ok else ""))
    say = lambda t, good, x: (print("  %-118s %s   %s" % (t, "-" if good is None else "HOLDS" if good else "FAILS", x)), out["scores"].__setitem__(t, {"holds": None if good is None else bool(good), "numbers": str(x)}))       # noqa: E731
    if not ok:
        print("no rule passes: the case against is met")
        say("AGAINST no rule passes the calibration (HOLDS = the case against is met)", True, "")
        json.dump(out, open(js, "w", encoding="utf-8"), indent=1)
        return 0
    best = min(ok, key=lambda t: t["mean_work"])
    L, g = best["L"], best["g"]
    out["chosen"] = {"L": L, "g": g, "calibration": best["calibration"]}
    print("\nCHOSEN: %s, g = %s\n\nTESTS on the other blocks" % (L, g))
    P, per = [0, 0, 0], {}
    for k in main_s:
        s = S[k]
        b, c, a = s.pairs(L, g, s.test)
        P = [P[0] + b, P[1] + c, P[2] + a]
        w = int(s.wrong(L, g)[s.test].sum())
        rel, com = int(s.bit["released"][s.test].sum()), int(s.bit["commit"][s.test].sum())
        per["d%d_p%g" % k] = {"shots": s.shots_test, "rule": w, "strong": a, "released": rel, "commit": com, "plain": int(s.bit["plain"][s.test].sum()), "ratio": ratio(b, c, a), "worse": b, "better": c, "work": s.work(L, g),
                              "again": s.again(L, g) if g is not None else 0.0}
        print("   d = %2d, p = %g: %d shots; rule %d errors, strong %d: %s (%d worse, %d better); released %d; work %.4f, decoded again %.4f" % (k + (s.shots_test, w, a, "%.3f [%.3f, %.3f]" % tuple(ratio(b, c, a)) if a else "-", b, c, rel, s.work(L, g), per["d%d_p%g" % k]["again"])))
    r = ratio(P[0], P[1], P[2])
    out["test"] = {"pooled": {"worse": P[0], "better": P[1], "strong": P[2], "ratio": r, "p": sign(P[0], P[1])}, "settings": per}
    print("   pooled: %d errors, strong %d: %.4f [%.4f, %.4f], sign test p = %.2g" % (P[2] + P[0] - P[1], P[2], *r, sign(P[0], P[1])))
    print("\nTESTS AND GUESSES")
    say("RT1 (and RG2) pooled errors of the chosen rule / strong matching: upper end of the 95 % interval below 1.05", r[2] < 1.05, [round(x, 4) for x in r])
    say("RT2 (and RG3) at most 1.10 in every setting", all(v["ratio"][0] <= 1.10 for v in per.values() if v["ratio"]), {k: round(v["ratio"][0], 3) for k, v in per.items() if v["ratio"]})
    say("RT3 (and RG4) fewer errors than the released pipeline in every setting", all(v["rule"] < v["released"] for v in per.values()), {k: [v["rule"], v["released"]] for k, v in per.items()})
    lo = {k: v["work"] for k, v in per.items() if float(k.split("_p")[1]) <= 0.005}
    say("RG1 the chosen rule has a threshold and hands over 4 to 20 % of the events in every setting with noise up to 0.5 %", g is not None and all(.04 <= x <= .20 for x in lo.values()), {k: round(x, 3) for k, x in lo.items()})
    zones = [t for t in ok if t["g"] is None and t["L"].startswith("box")]
    least = min(zones, key=lambda t: int(t["L"][3:])) if zones else None
    five = [i for i, k in enumerate(main_s) if k[1] == 0.005]
    say("RG5 without a threshold the least zone that passes is box3, box4 or none, with a share of at least 0.30 at 0.5 %", least is None or (least["L"] in ("box3", "box4") and min([least["work"][i] for i in five], default=1.0) >= .30), "none" if least is None else [least["L"], [round(least["work"][i], 3) for i in five]])
    m = {q: {L_: {d: out["settings"]["d%d_p%g" % (d, q)]["share_in_the_middle"][L_] for d in (13, 17, 21) if (d, q) in S} for L_ in ("commit", "box1")} for q in (0.001, 0.002, 0.003)}
    out["middle"] = {str(q): {a: {str(d): x for d, x in c.items()} for a, c in v.items()} for q, v in m.items()}
    same = all(max(v.values()) / min(v.values()) - 1 <= .10 for c in m.values() for v in c.values() if len(v) > 1)
    say("RG6 the share in the middle rounds is the same at d = 13, 17, 21 within 10 %, commit and box1, at 0.1, 0.2, 0.3 %", same, {q: {a: [round(x, 4) for x in c.values()] for a, c in v.items()} for q, v in m.items()})
    c7 = {"d%d_p%g" % k: S[k].errors["commit"] / max(1, S[k].errors["strong"]) for k in main_s}
    say("RG7 commit / strong matching: 1.8 to 3.5 at d = 9, 0.3 %; 1.3 to 4 in the other main settings", all((1.8 <= x <= 3.5) if k == "d9_p0.003" else (1.3 <= x <= 4) for k, x in c7.items()), {k: round(x, 2) for k, x in c7.items()})
    t8 = {"d%d_p%g" % k: out["settings"]["d%d_p%g" % k]["time"]["commit"] for k in main_s}
    say("RG8 time of the strong matching on what 'commit' leaves: at most 0.40 of its time on all events, every main setting", all(x <= .40 for x in t8.values()), {k: round(x, 3) for k, x in t8.items()})
    p9, E0, E1 = {}, 0, 0
    for k in main_s:
        s = S[k]
        i = s.levels.index("box1")
        p9["d%d_p%g" % k] = out["settings"]["d%d_p%g" % k]["proof_first_shots"].get("box1")
        q = s.proofs[s.proofs[:, 3] == i]                                                     # every shot where some rule and the strong matching disagree
        lost = q[(q[:, 4] == 0) & (q[:, 7] != q[:, 8])]                                       # no proof: the strong matching answers instead
        E0 += s.errors["box1"]
        E1 += s.errors["box1"] - int(lost[:, 7].sum()) + int(lost[:, 8].sum())
    say("RG9 box1 has its proof in at least 95 % of the first shots at every main setting, and asking for it changes the pooled errors by less than 1 %", all(x is not None and x >= .95 for x in p9.values()) and abs(E1 / max(1, E0) - 1) < .01, [{k: round(x, 3) for k, x in p9.items()}, E0, E1])
    out["box1_with_proof"] = {"errors": E0, "errors_with_proof": E1}
    say("AGAINST no rule passes the calibration, or RT1 fails (HOLDS = the case against is met)", r[2] >= 1.05, "")
    # the whole curve, test blocks, for the figure and the table
    out["curves"] = {"d%d_p%g" % k: {L_: [{"g": q, "work": S[k].work(L_, q), "again": S[k].again(L_, q), "ratio": ratio(*S[k].pairs(L_, q, S[k].test))} for q in G] for L_ in ("commit", "box0", "box1")} for k in main_s}
    json.dump(out, open(js, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
