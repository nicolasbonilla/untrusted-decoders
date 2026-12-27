#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reopen_win_read.py -- the jobs law-win-* (reopen_win.py): windows around a doubt in simulated noise, distances 9 to 21, with measured
times.  Plan, tests and guesses W1 to W14: log entry 262 (2026-12-24), written before the jobs were sent; this program was written
before any of their results was opened.  Everything is recomputed from the arrays per shot; the summaries of the runs are only
compared with them.

Pairs and intervals as in reopen_read.py: errors of a rule / errors of the strong matching = (a + b - c) / a, +- 1.96 sqrt(b + c) / a,
with a the errors of the strong matching, b the shots only the rule gets wrong, c the shots only the strong matching gets wrong.
Blocks 0, 3, 6, ... of every file calibrate (W10), the others test.

usage: python -I -X utf8 -B reopen_win_read.py OUT.json FOLDER [FOLDER ...]
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

FIRST = ("law-win-9", "law-win-9b", "law-win-13")
CARDS = ("law-win-g1", "law-win-g2")
ACC = ("law-win-acc",)


def ratio(b, c, a):
    if not a:
        return None
    x, h = (a + b - c) / a, 1.96 * math.sqrt(b + c) / a
    return [x, x - h, x + h]


def sign(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    if n > 2000:
        return math.erfc(((abs(b - c) - 1) / math.sqrt(n)) / math.sqrt(2))
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


class Case(object):
    """one file: one (d, p, basis) of one card"""

    def __init__(self, job, model, rec, folder):
        self.job, self.model, self.rec = job, model, rec
        z = np.load(os.path.join(folder, rec["name"] + ".npz"))
        self.names = [str(x) for x in z["names"]]
        if self.names != rec["names"]:
            raise SystemExit("%s: the names of the arrays are not those of the summary: stop" % rec["name"])
        self.obs, self.events = z["obs"].astype(bool), z["events"].astype(np.int64)
        n = len(self.obs)
        if n != rec["shots"]:
            raise SystemExit("%s: %d shots in the arrays, %d in the summary: stop" % (rec["name"], n, rec["shots"]))
        bits = np.unpackbits(z["ans"], axis=0, count=len(self.names))[:, :n].astype(bool)
        self.wrong = {k: bits[i] != self.obs for i, k in enumerate(self.names)}
        if [int(self.wrong[k].sum()) for k in self.names] != rec["errors"]:
            raise SystemExit("%s: the errors recomputed are not those of the summary: stop" % rec["name"])
        self.left = {k: z["left"][i].astype(np.int64) for i, k in enumerate(self.names[3:])}
        self.block = rec["block"]
        self.calib = (np.arange(n) // self.block) % 3 == 0
        self.hnames = list(rec.get("heavy_names") or [])
        if self.hnames:
            hb = np.unpackbits(z["heavy_ans"], axis=0, count=len(self.hnames))[:, :n].astype(bool)
            self.hdone = z["heavy_done"].astype(bool)
            self.hwrong = {k: hb[i] != self.obs for i, k in enumerate(self.hnames)}
            if [int(self.hwrong[k][self.hdone].sum()) for k in self.hnames] != rec["heavy_errors"]:
                raise SystemExit("%s: the errors of the costly decoder are not those of the summary: stop" % rec["name"])
        self.key = (model, int(rec["d"]), float(rec["p"]))


def pairs(cases, rule, base="strong", which=None, heavy=False):
    b = c = a = 0
    for x in cases:
        sel = np.ones(len(x.obs), dtype=bool) if which is None else which(x)
        if heavy:
            sel = sel & x.hdone
            w, s = x.hwrong[rule][sel], x.hwrong[base][sel]
        else:
            w, s = x.wrong[rule][sel], x.wrong[base][sel]
        b, c, a = b + int((w & ~s).sum()), c + int((~w & s).sum()), a + int(s.sum())
    return b, c, a


def share(cases, rule, which=None):
    given = sum(int(x.left[rule][(np.ones(len(x.obs), bool) if which is None else which(x))].sum()) for x in cases)
    total = sum(int(x.events[(np.ones(len(x.obs), bool) if which is None else which(x))].sum()) for x in cases)
    return given / max(1, total)


def times(cases, key):
    n = sum(x.rec["timed_shots"] for x in cases)
    return sum(x.rec["microseconds_behind_the_network"].get(key, 0.0) * x.rec["timed_shots"] for x in cases) / max(1, n)


def proof(cases, key):
    q = [x.rec["proofs"].get(key, [0, 0, 0]) for x in cases]
    return sum(v[1] for v in q) / max(1, sum(v[0] for v in q)), sum(v[2] for v in q)


def main(argv):
    out_path, folders = argv[1], argv[2:]
    cases, out, verdicts = [], {"settings": {}, "tests": {}}, []

    def say(name, ok, value):
        verdicts.append((name, ok))
        out["tests"][name] = {"holds": ok, "value": value}
        print("%-6s %-6s %s" % (name, "HOLDS" if ok else ("FAILS" if ok is not None else "OPEN"), value))

    for folder in folders:
        job = os.path.basename(os.path.normpath(folder))
        for f in sorted(glob.glob(os.path.join(folder, "*_win.json"))):
            try:
                o = json.load(open(f, encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise SystemExit("%s cannot be read (%s): stop" % (f, e))
            for rec in o["cases"]:
                if not rec.get("blocks"):
                    continue
                c = rec["controls"]
                if c["margin_differs"] or c["all_rounds_back_differs"] or c["no_round_back_differs"] or not c["postprocess_blocks"]:
                    raise SystemExit("%s: a control failed %r: stop" % (rec["name"], c))
                cases.append(Case(job, o["model"], rec, folder))
    if not cases:
        raise SystemExit("no case found: stop")
    names = cases[0].names
    wins = [k for k in names if k.startswith(("win", "room", "safe"))]
    keys = sorted({x.key for x in cases})
    print("cases read: %d; settings %s" % (len(cases), keys))
    for key in keys:
        cs = [x for x in cases if x.key == key]
        s = {"files": len(cs), "shots": int(sum(len(x.obs) for x in cs)), "D": [round(x.rec["D"], 3) for x in cs], "rules": {}}
        for k in names[3:]:
            b, c, a = pairs(cs, k)
            s["rules"][k] = {"errors": int(sum(x.wrong[k].sum() for x in cs)), "ratio": ratio(b, c, a), "only_rule": b, "only_strong": c, "sign_p": sign(b, c),
                             "share": share(cs, k), "microseconds": times(cs, k)}
        s["strong_errors"] = int(sum(x.wrong["strong"].sum() for x in cs))
        s["released_errors"] = int(sum(x.wrong["released"].sum() for x in cs))
        s["microseconds_strong"], s["microseconds_released"] = times(cs, "strong"), times(cs, "released")
        s["proof"] = {k: proof(cs, k) for k in ("back", "win35_4", "safe35_4")}
        if cs[0].hnames:
            s["heavy"] = {"shots": int(sum(x.hdone.sum() for x in cs)), "errors": {k: int(sum(x.hwrong[k][x.hdone].sum() for x in cs)) for k in cs[0].hnames},
                          "strong_errors_same_blocks": int(sum(x.wrong["strong"][x.hdone].sum() for x in cs)),
                          "microseconds": {k: times(cs, k) for k in cs[0].hnames}}
            b, c, a = pairs(cs, "heavy win35_4", "heavy", heavy=True)
            s["heavy"]["win35_4_ratio"] = ratio(b, c, a)
            hb = hc = ha = 0
            for x in cs:
                w, st = x.hwrong["heavy"][x.hdone], x.wrong["strong"][x.hdone]
                hb, hc, ha = hb + int((w & ~st).sum()), hc + int((~w & st).sum()), ha + int(st.sum())
            s["heavy"]["heavy_over_strong"] = ratio(hb, hc, ha)
        out["settings"]["%s d%d p%g" % key] = s
        print("%s d=%d p=%g: %d shots; strong %d, released %d; safe35_4 %s share %.4f; win35_4 %s share %.4f; us strong %.0f win35_4 %.0f safe35_4 %.0f" % (
            key[0], key[1], key[2], s["shots"], s["strong_errors"], s["released_errors"], [round(v, 4) for v in s["rules"]["safe35_4"]["ratio"] or []],
            s["rules"]["safe35_4"]["share"], [round(v, 4) for v in s["rules"]["win35_4"]["ratio"] or []], s["rules"]["win35_4"]["share"],
            s["microseconds_strong"], s["rules"]["win35_4"]["microseconds"], s["rules"]["safe35_4"]["microseconds"]))

    def pool(jobs, rule, which=None):
        cs = [x for x in cases if x.job in jobs]
        if not cs:
            return None
        return ratio(*pairs(cs, rule, which=which))

    def S(model, d, p):
        return out["settings"].get("%s d%d p%g" % (model, d, p))

    first = [x for x in cases if x.job in FIRST]
    if first:
        r = pool(FIRST, "safe35_4")
        say("W1", r[2] < 1.05 if r else None, [round(v, 4) for v in r or []])
        r = pool(FIRST, "win35_4")
        say("W2", r[2] < 1.10 if r else None, [round(v, 4) for v in r or []])
        got = {k: S(*k) for k in [("fast", 9, 0.003), ("fast", 9, 0.004), ("fast", 9, 0.005), ("fast", 13, 0.005)] if S(*k)}
        r3 = {k: v["rules"]["safe35_4"]["ratio"] for k, v in got.items()}
        ev = [r for r in r3.values() if r is not None]
        say("W3", all(0.95 <= r[0] <= 1.08 for r in ev) if ev else None, {"d%d p%g" % k[1:]: (round(r[0], 4) if r else None) for k, r in r3.items()})
        rng = {("fast", 9, 0.003): (0.03, 0.08), ("fast", 9, 0.004): (0.04, 0.10), ("fast", 9, 0.005): (0.05, 0.12), ("fast", 13, 0.005): (0.04, 0.10)}
        sh = {k: got[k]["rules"]["safe35_4"]["share"] for k in got}
        ok = all(rng[k][0] <= sh[k] <= rng[k][1] for k in sh) and (("fast", 13, 0.005) not in sh or ("fast", 9, 0.005) not in sh or sh[("fast", 13, 0.005)] < sh[("fast", 9, 0.005)])
        say("W4", ok, {"d%d p%g" % k[1:]: round(v, 4) for k, v in sh.items()})
        pr = {k: got[k]["proof"] for k in got}
        ok = all(v["safe35_4"][0] >= (0.98 if k[2] <= 0.004 else 0.95) and v["back"][0] <= v["safe35_4"][0] for k, v in pr.items())
        say("W5", ok, {"d%d p%g" % k[1:]: {q: round(v[q][0], 4) for q in v} for k, v in pr.items()})
        t9 = [got[k] for k in got if k[1] == 9]
        t13 = [got[k] for k in got if k[1] == 13]
        r9 = [v["rules"]["win35_4"]["microseconds"] / max(1e-9, v["microseconds_strong"]) for v in t9]
        r13 = [v["rules"]["win35_4"]["microseconds"] / max(1e-9, v["microseconds_strong"]) for v in t13]
        s9 = [v["rules"]["safe35_4"]["microseconds"] / max(1e-9, v["microseconds_strong"]) for v in t9]
        say("W6", (all(0.5 <= x <= 1.5 for x in r9) and all(x < 1.0 for x in r13) and all(x > 1.0 for x in s9)) if (r9 and r13 and s9) else None,
            {"win35_4/strong d9": [round(x, 3) for x in r9], "d13": [round(x, 3) for x in r13], "safe35_4/strong d9": [round(x, 3) for x in s9]})
        hv = [(k, got[k]["heavy"]) for k in got if "heavy" in got[k]]
        q7 = {"d%d p%g" % k[1:]: v["microseconds"]["heavy win35_4"] / max(1e-9, v["microseconds"]["heavy"]) for k, v in hv}
        say("W7", bool(q7) and all(0.10 <= x <= 0.35 for x in q7.values()), {k: round(x, 3) for k, x in q7.items()})
        hb = hc = ha = sb = sc = sa = 0
        for x in first:
            if not x.hnames:
                continue
            w, h, st = x.hwrong["heavy win35_4"][x.hdone], x.hwrong["heavy"][x.hdone], x.wrong["strong"][x.hdone]
            hb, hc, ha = hb + int((w & ~h).sum()), hc + int((~w & h).sum()), ha + int(h.sum())
            sb, sc, sa = sb + int((h & ~st).sum()), sc + int((~h & st).sum()), sa + int(st.sum())
        r8a, r8b = ratio(hb, hc, ha), ratio(sb, sc, sa)
        say("W8", r8a is not None and r8b is not None and 0.95 <= r8a[0] <= 1.10 and 0.95 <= r8b[0] <= 1.02,
            {"costly win35_4 / costly": [round(v, 4) for v in r8a or []], "costly / strong": [round(v, 4) for v in r8b or []]})
        say("W9", True, "every control of every file passed (the program stops otherwise)")
        cal = lambda x: x.calib                                                           # noqa: E731
        tst = lambda x: ~x.calib                                                          # noqa: E731
        sets = sorted({x.key for x in first})
        best = None
        for k in wins:
            b, c, a = pairs(first, k, which=cal)
            if a and (a + b - c) <= 1.02 * a:
                m = float(np.mean([share([x for x in first if x.key == key], k, which=cal) for key in sets]))
                if best is None or m < best[1]:
                    best = (k, m)
        if best is None:
            say("W10", False, "no window rule passes the calibration")
        else:
            r = ratio(*pairs(first, best[0], which=tst))
            m_ = re.match(r"([a-z]+)(\d+)_(\d+)$", best[0])
            fam, G = m_.group(1), int(m_.group(2))
            say("W10", fam in ("win", "safe") and G <= 35 and r[2] < 1.05, {"chosen": best[0], "mean share (calibration)": round(best[1], 4), "test": [round(v, 4) for v in r]})
        out["chosen"] = best
    cards = [x for x in cases if x.job in CARDS]
    if cards:
        r = pool(CARDS, "safe35_4")
        say("W11", r[2] < 1.05 if r else None, [round(v, 4) for v in r or []])
        sh = {d: S("fast", d, 0.005)["rules"]["safe35_4"]["share"] for d in (9, 13, 17, 21) if S("fast", d, 0.005)}
        ds = sorted(sh)
        say("W12", len(ds) == 4 and all(sh[ds[i]] > sh[ds[i + 1]] for i in range(len(ds) - 1)), {d: round(v, 4) for d, v in sh.items()})
        q = {}
        for d in (17, 21):
            for p in (0.005, 0.006):
                v = S("fast", d, p)
                if v:
                    q["d%d p%g" % (d, p)] = v["rules"]["win35_4"]["microseconds"] / max(1e-9, v["microseconds_strong"])
        say("W13", bool(q) and all(x < 0.8 for x in q.values()), {k: round(x, 3) for k, x in q.items()})
    acc = [x for x in cases if x.job in ACC]
    if acc:
        r = pool(ACC, "safe35_4")
        both = [(d, p) for d, p in ((9, 0.003), (13, 0.005), (17, 0.005)) if S("accurate", d, p) and S("fast", d, p)]
        lower = all(S("accurate", d, p)["rules"]["safe35_4"]["share"] < S("fast", d, p)["rules"]["safe35_4"]["share"] for d, p in both)
        say("W14", (r[2] < 1.05 and bool(both) and lower) if r else None, {"pooled": [round(v, 4) for v in r or []],
                                                          "share accurate / fast": {"d%d p%g" % k: round(S("accurate", *k)["rules"]["safe35_4"]["share"] / S("fast", *k)["rules"]["safe35_4"]["share"], 3) for k in both}})
    against = [n for n, ok in verdicts if n in ("W1", "W11") and ok is False]
    out["case_against"] = bool(against)
    print("CASE AGAINST: %s" % ("MET (%s)" % ", ".join(against) if against else "not met"))
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv)
