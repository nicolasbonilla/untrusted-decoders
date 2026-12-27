#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
expectations.py -- what was written in the log before each run of this paper, against what came (Supplemental Material, "What we expected, and what came").
The limits are those of the work journal (the entry is named at every block); the measured values are read from the stored results, and the program,
not a person, says whether a value lies inside its limits.  Expectations about rules and quantities that the paper does not use are in the log.

    python -X utf8 -B expectations.py          writes tables/expect_*.tex and expectations.json
"""
import ast
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "results"))
import limits as GU  # noqa: E402
from limits import COUNT, num, row, says, yes  # noqa: E402,F401

OUT = os.path.join(HERE, "tables")


def j(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def lim(x, n):
    """a limit as it was written: no zeros at the end beyond the second figure"""
    s = "%.*f" % (n, x)
    while "." in s and len(s.split(".")[1]) > 2 and s.endswith("0"):
        s = s[:-1]
    return s


def least(x, lo, n=2):
    return says(r"$\ge%s$" % lim(lo, n), num(x, n), x >= lo)


def most(x, hi, n=2):
    return says(r"$\le%s$" % lim(hi, n), num(x, n), x <= hi)


def below(x, hi, n=2):
    return says(r"$<%s$" % lim(hi, n), num(x, n), x < hi)


def digits(X, lo, hi, n):
    """so many digits that a value outside of the limits is seen to be outside"""
    k = n
    while k < n + 4 and not all(lo <= x <= hi for x in X) and all(lo <= round(x, k) <= hi for x in X):
        k += 1
    return k


def rng(x, lo, hi, n=2, better=None):
    """a range for one value; better = 'low' or 'high': the side on which a miss is favorable"""
    return says("%s--%s" % (num(lo, n) if lo < 0 else lim(lo, n), lim(hi, n)), num(x, digits([x], lo, hi, n)), lo <= x <= hi, (better == "low" and x < lo) or (better == "high" and x > hi))


def span(X, lo, hi, n=2, good=None):
    """a range that all values have to meet; found: smallest and largest"""
    a, b = min(X), max(X)
    k = digits([a, b], lo, hi, n)
    return says("%s--%s" % (lim(lo, n), lim(hi, n)), "%.*f to %.*f" % (k, a, k, b), lo <= a and b <= hi, (good == "low" and b <= hi) or (good == "high" and a >= lo))


def law(v):
    R = []
    # log 266, read 267 and 268: the processor of 2022
    u = j("processors", "price_unseen.json")["groups"]
    q = lambda d, g, ok=lambda r: True: [r["price"][g] / r["law"][g] for r in u if r["d"] == d and ok(r)]                       # noqa: E731
    few = lambda r: r["P"] < 0.25                                                                                              # noqa: E731
    R.append([r"\emph{Processor of 2022, with a fitted slope $a$ and the law $e^{ag/2}$; before, only $d=3$ had been read for this law, all lengths together}", "", ""])
    R.append(row(r"price over law at $d=5$, where the reference errs in less than 25\,\%; $g=1$; 2; 3", [span(q(5, "1.0", few), .90, 1.10), span(q(5, "2.0", few), .90, 1.10), span(q(5, "3.0", few), .82, 1.10)]))
    s = [r["slope"] for r in u if r["d"] == 5 and r["cycles"] >= 5]
    w = [r["global_slope"] for r in u if r["d"] == 5]
    R.append(row(r"slope at places, 5 to 25 cycles: width of the band; fall of the slope of whole runs", [most(max(s) - min(s), .10), says(r"$>0.15$", "%.2f" % (w[0] - w[-1]), w[0] - w[-1] > .15)]))
    R.append(row(r"price over law at $d=3$; $g=1$; 2", [span(q(3, "1.0"), .85, 1.10), span(q(3, "2.0"), .85, 1.10)]))
    # log 276, read 277: the ensemble
    x = j("processors", "ensemble_law.json")["guesses"]
    R.append([r"\emph{Another judge: ensemble of matchings, processor of 2024}", "", ""])
    R.append(row(r"$y/\sqrt x$ pooled, $g=1$ to 4", [span(list(x["EL1"][1].values()), .92, 1.04)]))
    a = [z[0] for z in x["EL2"][1].values()]
    b = [z[0] - z[1] for z in x["EL2"][1].values()]
    R.append(row(r"slope at $g=3$ in every group; how much above that of matching", [span(a, .80, .90), least(min(b), .05)]))
    m = [z[1] for z in x["EL3"][1]]
    R.append(row(r"slope with 1, 3, 9, 17, 33, 65 members", [says("grows", ", ".join("%.2f" % z for z in m), all(p <= r + 1e-9 for p, r in zip(m, m[1:])))]))
    R.append(row(r"errors of the all-knowing decoder over those with single matching, at equal worst errors, every group", [says(r"$<1$", "%.2f to %.2f" % (min(x["EL4"][1].values()), max(x["EL4"][1].values())), x["EL4"][0])]))
    # log 283, read 284: the colour code
    C = j("processors", "colour_law.json")["cal"]
    y = {g: C["law"][g]["y/sqrt(x)"] for g in "1234"}
    s = C["scores"]
    R.append([r"\emph{Color code, $d=5$}", "", ""])
    R.append(row(r"$y/\sqrt x$ pooled, $g=1$; 2; 3; 4", [rng(y["1"], .95, 1.05), rng(y["2"], .94, 1.05), rng(y["3"], .90, 1.03), rng(y["4"], .84, 1.01)]))
    e = s["CL2"][1]
    op = [z[0] for z in e["slope from open runs"].values()]
    wh = [z[0] for k, z in e["whole runs"].items() if int(k) >= 5]
    R.append(row(r"slope at $g=3$, 5 to 29 cycles, largest over smallest; the same for whole runs", [most(max(op) / min(op), 1.15), least(max(wh) / min(wh), 1.3)]))
    R.append(row(r"slope at every length", [span(op, .60, .90)]))
    p = list(s["CL3"][1].values())
    R.append(row(r"worst decoder over reference, per place, $g=3$; largest over smallest", [span(p, 2.3, 3.7), most(max(p) / min(p), 1.15)]))
    z = s["CL4"][1]["predicted / measured"]
    R.append(row(r"5 to 13 cycles predict 29: worst; all-knowing decoder, relative error", [most(abs(z["worst"] - 1), .05), most(abs(z["best"] - 1), .15)]))
    D = C["decoders"]["d5"]
    big = {k: r for k, r in D.items() if k != "network_012"}
    R.append(row(r"published decoders behind the check over alone, largest; share of its advantage that the network keeps", [most(max(r["ratio"] for r in big.values()), 1.01, 3), rng(D["network"]["kept"], .80, 1.05, 2, "high")]))
    d = s["CL6"][1]["factor of the lightest explanation, of the worst decoder, mean over 5 to 29 cycles"]
    R.append(row(r"fall of the error per cycle from $d=3$ to 5: worst decoder; relative to the reference", [says(r"$>1.1$", "%.2f" % d[1], d[1] > 1.1), rng(d[1] / d[0], .90, 1.10)]))
    return "expect_law", "Expected and found: the square-root law on data that it had not seen", R


def test(v):
    R = []
    # log 279, read 295 with a program written before (processors/fourth_processor.py)
    x = j("processors", "fourth_processor.json")
    S = x["scores"]
    q = S["Q1"][1]
    R.append([r"\emph{Standard circuit on the smaller processor of 2024, 35 samples in time, $d=5$, 10 to 50 cycles; the data had not been opened}", "", ""])
    R.append(row(r"$y/\sqrt x$ pooled, $g=1$; 2; 3; 4", [rng(q["1"][0], .95, 1.04, 3), rng(q["2"][0], .95, 1.04, 3), rng(q["3"][0], .92, 1.01, 3), rng(q["4"][0], .88, .99, 3)]))
    a, w = [z[0] for z in S["Q2"][1]["slope from open runs"].values()], [z[0] for z in S["Q2"][1]["whole runs"].values()]
    R.append(row(r"slope at $g=3$, largest over smallest of the five lengths; fall of the slope of whole runs, as a factor", [most(max(a) / min(a), 1.10, 3), least(w[0] / w[-1], 1.15)]))
    R.append(row(r"slope at every length", [span(a, .64, .82, 3)]))
    R.append(row(r"worst decoder over reference, per place, $g=3$, every length", [span(list(S["Q3"][1].values()), 2.6, 3.6)]))
    z = S["Q4"][1]["predicted / measured, all samples"]
    R.append(row(r"10, 20, 30 cycles predict 50: worst; all-knowing decoder, relative error", [most(abs(z["worst"] - 1), .05, 3), most(abs(z["best"] - 1), .12, 3)]))
    R.append(row(r"nine published decoders behind the check over alone, largest", [most(max(z[0] for z in S["Q5"][1].values()), 1.01, 4)]))
    f, n = [z[1] for z in S["Q6"][1].values()], [z[2] for z in S["Q6"][1].values()]
    R.append(row(r"fall of the error per cycle of the worst decoder from $d=3$ to 5, at 10 and at 30 cycles; share of the samples in which it falls", [least(min(f), 1.2), least(min(a / b for a, b in n), .85)]))
    y = S["Q7 (exploratory)"][1]["rank correlation of a with the error per cycle"]
    R.append(row(r"(exploratory) rank correlation of the slope with the error per cycle over the samples", [says(r"$<0$", "$%.2f$" % y, y < 0)]))
    # log 298, read 299: two tables of weights
    t = j("processors", "fourth_processor_tables.json")
    Z = t["scores"]
    R.append([r"\emph{The same runs with the weights of the noise model, which do not depend on the run; $W/P$, $B/P$ per place}", "", ""])
    R.append(row(r"$\sqrt{WB}/P$ over that with the weights of the run, at $x=4$; 9", [rng(Z["Z1"][1][k], .97, 1.03, 3) for k in "49"]))
    p = t["plain"]["law"]
    R.append(row(r"$y/\sqrt x$ pooled, $g=1$; 2; 3; 4", [rng(p["1"][0], .95, 1.04, 3), rng(p["2"][0], .95, 1.04, 3), rng(p["3"][0], .92, 1.01, 3), rng(p["4"][0], .88, .99, 3)]))
    R.append(row(r"errors of the reference over those with the weights of the run", [rng(Z["Z3"][1], 1.05, 1.30)]))
    R.append(row(r"over the samples: spread of $\ln\sqrt{WB}/P$ over that of $\frac12\ln(W/B)$, $g=3$", [says(r"$<\frac13$", "%.2f" % (Z["Z4"][1][0] / Z["Z4"][1][1]), Z["Z4"][1][0] < Z["Z4"][1][1] / 3)]))
    return "expect_test", "Expected and found: the test on data that had played no part", R


def check(v):
    R = []
    # log 264, 266; read 281 and 285: the worst decoder sampled
    B = j("processors", "bound_read.json")["points"]
    R.append([r"\emph{The worst decoder sampled}", "", ""])
    over = [r["ratio"]["ways"][g] for r in B for g in r["ratio"]["ways"]]
    R.append(row(r"smallest quotient of bound and sampled rate over all points and margins", [says(r"$>1$", "%.2f" % min(over), min(over) > 1)]))
    x = {(r["d"], r["basis"]): r["ratio"]["edge"]["3.0"] for r in B if r["p"] == 0.001}
    R.append(row(r"an older form of the bound over the sampled rate, 0.1\,\%, $g=3$: $d=5$; 7; 9; 11", [rng(x[5, "X"], 2, 3.5, 1), rng(x[7, "X"], 5, 8, 1), rng(x[9, "X"], 10, 18, 1), rng(x[11, "X"], 18, 40, 1)]))
    R.append(row(r"worst decoder at $g=3$ over the reference (ties count half), every point", [span([r["price"]["3.0"] for r in B], 4.5, 7, 1)]))
    R.append(row(r"the same at 0.2\,\%, $d\ge9$, from the law", [span([r["price"]["3.0"] for r in B if r["p"] == 0.002 and r["d"] >= 9], 3.9, 5.5, 1)]))
    z = {b: next(r for r in B if r["p"] == 0.001 and r["d"] == 9 and r["basis"] == b) for b in "XZ"}
    a = [(r["worst"]["3.0"] / r["shots"], math.sqrt(r["worst"]["3.0"]) / r["shots"]) for r in z.values()]
    dev = abs(a[0][0] - a[1][0]) / math.hypot(a[0][1], a[1][1])
    R.append(row(r"difference between the bases at $d=9$, 0.1\,\%, in standard errors", [most(dev, 2, 1)]))
    # log 239 and 280, 282: place by place; the older limits, asked of the check of this paper
    P = j("processors", "places_margin.json")["cells"].values()
    q = lambda k: [r[k] / r["reference"] for r in P]                                                                             # noqa: E731
    R.append([r"\emph{A check of places, processor of 2024, $g=3$, errors over those of the reference, every length}", "", ""])
    R.append(row(r"corrections of the right run one cycle late, places, largest", [most(max(q("late|place|3")), 1.10, 3)]))
    R.append(row(r"corrections of another run: places, largest; bit, smallest", [most(max(q("other|place|3")), 1.25, 3), least(min(q("other|one bit|3")), 1.3)]))
    t = j("processors", "places_read.json")["tests"]
    c = [t[k]["errors"] / t[k]["against"] for k in ("L3a", "L3b")]
    R.append(row(r"released network as a \emph{second opinion}, $g=1$: places over bit, $d=7$ from 30 cycles; $d=5$", [says(r"$<1$", "%.3f" % y, y < 1) for y in c]))
    # log 245, read 276: the ensemble itself
    e = {d: (v["ens.%s.ensemble/matching" % d], v["ens.%s.ensemble" % d] / v["ens.%s.harmony" % d]) for d in ("d7_c13", "d5_c13")}
    R.append([r"\emph{The ensemble of 65 matchings, 13 cycles}", "", ""])
    R.append(row(r"errors over single matching: $d=7$; 5", [rng(e["d7_c13"][0], .86, .95, 3, "low"), rng(e["d5_c13"][0], .91, .97, 3, "low")]))
    R.append(row(r"errors over the published ensemble: $d=7$; 5", [rng(e["d7_c13"][1], .98, 1.08, 3), rng(e["d5_c13"][1], .98, 1.08, 3)]))
    # log of 2026-12-23 23:07, read 247: the missing layer
    f = lambda g, k: v["frame.%s.%s" % (g, k)]                                                                                   # noqa: E731
    R.append([r"\emph{The released network without the last layer of detectors, processor of 2024}", "", ""])
    R.append(row(r"same outcome as published in every experiment, smallest share: $d=3$; 5; 7", [least(100 * v["frame.%s.same_least" % g], 99.9) for g in ("d3.c13", "d5.c13")] + [least(100 * min(v["frame.d7.c%d.same_least" % c] for c in (10, 13, 30)), 99.9)]))
    R.append(row(r"errors with the layer over without, same uniform weights: $d=5$; 7", [most(f("d5.c13", "released_c1") / f("d5.c13", "published"), .6), most(f("d7.c13", "released_c1") / f("d7.c13", "published"), .2)]))
    R.append(row(r"the network with the layer over plain matching with the layer: $d=3$; 5; 7", [below(f(g, "released_c1/plain_c1"), 1) for g in ("d3.c13", "d5.c13", "d7.c13")]))
    return "expect_check", "Expected and found: the worst decoder, checks of places, the ensemble and the missing layer", R


def running(v):
    R = []
    # log 305 and 306, read 306 and 307: one more row in simulation, after a trial with other runs
    X = j("theory", "one_row.json")["rows"]
    Y = {(r["d"], r["rounds"]): r["errors"] for r in j("theory", "one_row_places.json")["rows"]}
    over = lambda r, k, i: r["errors"][k][i] / r["errors"]["reference"][0]                                                       # noqa: E731
    kept = lambda r, i: (1 - over(r, "correlated matching", i)) / (1 - over(r, "correlated matching", 0))                       # noqa: E731
    two = ("another run", "wrong table")
    R.append([r"\emph{The check of the running answer in simulation, 50 to 1000 rounds, $g=3$, $h=1$; written after a trial with other runs}", "", ""])
    R.append(row(r"errors of the worst decoder, running answer over final answer, every point", [span([over(r, "liar", 2) / over(r, "liar", 1) for r in X], .999, 1.001, 3)]))
    R.append(row(r"correlated matching: share of its advantage that it keeps at 50 rounds", [least(min(kept(r, 2) for r in X if r["rounds"] == 50), .90)]))
    R.append(row(r"two broken decoders: running over final answer, largest; over the reference, largest", [below(max(over(r, k, 2) / over(r, k, 1) for r in X for k in two), 1), most(max(over(r, k, 2) for r in X for k in two), 1.5, 3)]))
    R.append(row(r"the reference, reported one round late, over the reference", [span([over(r, "one round late", 2) for r in X], .97, 1.03, 3)]))
    R.append(row(r"time over ordinary matching, every decoder and point, largest; that of the final answer at 1000 rounds, smallest",
                 [most(max(z[1] for r in X for z in r["time"].values()), .9), says(r"$>2$", "%.1f" % min(z[0] for r in X if r["rounds"] == 1000 for z in r["time"].values()), min(z[0] for r in X if r["rounds"] == 1000 for z in r["time"].values()) > 2)]))
    q = [(Y[k][n][1], r["errors"][n][2]) for r in X for k in [(r["d"], r["rounds"])] if k in Y for n in two]
    R.append(row(r"places: both decoders over running answer, largest; the one with corrections of another run over the reference", [most(max(a / b for a, b in q), 1), most(max(Y[k]["another run"][1] / Y[k]["reference"][0] for k in Y), 1.10, 3)]))
    # log 307, read 308: the processor
    c = sorted({int(k.split(".")[2][1:]) for k in v if k.startswith("ans.d7.c")})
    R.append([r"\emph{The same on the larger processor of 2024, $d=7$, 10 to 250 cycles, errors over those of the reference}", "", ""])
    R.append(row(r"corrections of another run: running answer, every length; over final answer, largest", [span([v["ans.d7.c%d.other.run" % n] for n in c], 1.05, 1.35), below(max(v["ans.d7.c%d.other.run" % n] / v["ans.d7.c%d.other.bit" % n] for n in c), 1)]))
    R.append(row(r"corrections one cycle late, all lengths together", [most(v["ans.late.run"], 1.05, 3)]))
    R.append(row(r"corrections in time, all lengths together", [rng(v["ans.released.run"], .96, 1.05, 3)]))
    return "expect_running", "Expected and found: the running answer", R


def front(v):
    R = []
    # log 254, read 278: simulation
    x = j("processors", "reopen_read.json")
    T, S = x["test"], x["test"]["settings"]
    R.append([r"\emph{The network in front, simulated circuit noise, $d=9$ to 21}", "", ""])
    R.append(row(r"errors of the pair over matching, all settings together: upper end of the 95\,\% interval", [below(T["pooled"]["ratio"][2], 1.05, 3)]))
    R.append(row(r"the same in every setting, largest", [most(max(r["ratio"][0] for r in S.values()), 1.10)]))
    R.append(row(r"errors of the pair over the released pipeline, every setting", [says(r"$<1$", "%.2f to %.2f" % (min(r["rule"] / r["released"] for r in S.values()), max(r["rule"] / r["released"] for r in S.values())), all(r["rule"] < r["released"] for r in S.values()))]))
    w = [100 * r["work"] for k, r in S.items() if not k.endswith("0.006")]
    R.append(row(r"events that matching sees (\%), noise up to 0.5\,\%", [span(w, 4, 20, 1, "low")]))
    c = ast.literal_eval(next(z for k, z in x["scores"].items() if k.startswith("RG7"))["numbers"])                          # the numbers of the reader
    R.append(row(r"the network alone over matching: $d=9$ at 0.3\,\%; the other settings", [rng(c["d9_p0.003"], 1.8, 3.5, 1), span([y for k, y in c.items() if k != "d9_p0.003"], 1.3, 4, 1)]))
    # log 259, read 273: the processor
    D = j("processors", "reopen_device_read.json")
    s, ch = D["tests"]["safe10_4"], D["tests"]["chosen"]
    R.append([r"\emph{The network in front, processor of 2024; rule named before the data were read}", "", ""])
    R.append(row(r"errors of the pair over matching, five groups together: upper end of the 95\,\% interval; the same for the rule chosen on a third of the runs", [below(s["ratio"][2], 1.05, 3), below(ch["ratio"][2], 1.05, 3)]))
    R.append(row(r"the ratio itself", [rng(s["ratio"][0], .97, 1.02, 3, "low")]))
    w = {k: r["work"] for k, r in s["groups"].items()}
    R.append(row(r"share of the events that matching sees, every group", [span([100 * y for y in w.values()], 10, 20, 1)]))
    R.append(row(r"that share at 30 and 50 cycles over that at 13, largest", [most(max(w["fast_d7_c30"], w["fast_d7_c50"]) / w["fast_d7_c13"], 1.15)]))
    G = D["groups"]
    c = {k: r["errors"]["commit"] / r["errors"]["strong"] for k, r in G.items()}
    R.append(row(r"the network alone over matching: $d=7$, every length; $d=5$", [span([y for k, y in c.items() if "_d7_" in k], 1.4, 2.2), rng(c["fast_d5_c13"], 1.1, 1.4)]))
    # log 259, read 295: the larger network
    t = j("processors", "reopen_device_read_all.json")["tests"]["accurate"]
    R.append([r"\emph{The same with the larger network, the same rule}", "", ""])
    R.append(row(r"errors of the pair over matching, three groups together: upper end of the 95\,\% interval; the ratio itself", [below(t["ratio"][2], 1.05, 3), rng(t["ratio"][0], .96, 1.01, 3, "low")]))
    a = {k.split("_", 1)[1]: r["work"] for k, r in t["groups"].items()}
    R.append(row(r"share of the events that matching sees (\%), every group; smaller than with the smaller network", [span([100 * y for y in a.values()], 7, 16, 1), yes(all(y < w["fast_" + k] for k, y in a.items()), "%d of %d" % (sum(y < w["fast_" + k] for k, y in a.items()), len(a)))]))
    # log 262, read 271 and 358: windows around the doubts, simulated noise, times measured
    W = j("processors", "reopen_win_read.json")["tests"]
    q = lambda k: W[k]["value"]                                                                                                  # noqa: E731
    R.append([r"\emph{Windows around the doubts of the smaller network, simulated circuit noise, 0.3 to 0.6\,\%, times measured}", "", ""])
    R.append(row(r"errors of the pair over matching, $d=9$ and 13, upper end of the 95\,\% interval: rule with the room; without it", [below(q("W1")[2], 1.05, 3), below(q("W2")[2], 1.10, 3)]))
    R.append(row(r"the first of these in every setting", [span(q("W3").values(), .95, 1.08, 2, "low")]))
    s = {k: 100 * x for k, x in q("W4").items()}
    R.append(row(r"events that matching sees (\%): $d=9$, 0.3, 0.4, 0.5\,\%; $d=13$, 0.5\,\%, which is less", [rng(s["d9 p0.003"], 3, 8, 1, "low"), rng(s["d9 p0.004"], 4, 10, 1), rng(s["d9 p0.005"], 5, 12, 1), rng(s["d13 p0.005"], 4, 10, 1),
                                                                                                                             yes(s["d13 p0.005"] < s["d9 p0.005"], "yes")]))
    x = {k: 100 * y["safe35_4"] for k, y in q("W5").items()}
    R.append(row(r"runs in which the final correction has a proof (\%), smallest: up to 0.4\,\%; at 0.5\,\%", [least(min(y for k, y in x.items() if "p0.005" not in k), 98, 1), least(min(y for k, y in x.items() if "p0.005" in k), 95, 1)]))
    x = q("W6")
    R.append(row(r"time of the matching in the windows over one matching of all events: $d=9$; $d=13$; with the room, $d=9$", [span(x["win35_4/strong d9"], .5, 1.5), below(max(x["d13"]), 1), above(min(x["safe35_4/strong d9"]), 1)]))
    R.append(row(r"the same with a decoder that costs much more, an ensemble of 15 matchings", [span(q("W7").values(), .10, .35)]))
    x = q("W8")
    R.append(row(r"errors: ensemble in the windows over ensemble; ensemble over matching", [rng(x["costly win35_4 / costly"][0], .95, 1.10), rng(x["costly / strong"][0], .95, 1.02, 2, "low")]))
    R.append(row(r"rule chosen on a third of the runs, errors in the others, upper end of the 95\,\% interval", [below(q("W10")["test"][2], 1.05, 3)]))
    R.append(row(r"larger codes, $d=13$ to 21 together, rule with the room: the same", [below(q("W11")[2], 1.05, 3)]))
    x = q("W12")
    R.append(row(r"events that matching sees at 0.5\,\% fall from $d=9$ to 13, 17 and 21", [yes(x["9"] > x["13"] > x["17"] > x["21"], ", ".join("%.1f" % (100 * x[d]) for d in ("9", "13", "17", "21")))]))
    R.append(row(r"time of the matching in the windows over one matching of all events, $d=17$ and 21, largest", [below(max(q("W13").values()), .8)]))
    R.append(row(r"larger network, the same rule: upper end of the 95\,\% interval; its share of events below that of the smaller network", [run("$<1.05$"), run("yes")]))
    return "expect_front", "Expected and found: the released networks in front, matching only where they leave a doubt", R


def strips(v):
    R = []
    # log 291, read 292: long codes under circuit noise, written after a first trial of 26 short runs
    X = {(r["check"], r["m"], r["T"], r["p"], r["d"]): r for r in map(json.loads, open(os.path.join(ROOT, "theory", "long_codes.jsonl"), encoding="utf-8"))}

    def off(sel, margins):
        """largest distance of sqrt(WB)/P from one (%), and all tilts, over the runs that `sel` takes"""
        z = [r for k, r in X.items() if k[1] != k[4] and sel(*k)]
        return (max(100 * abs(r["mean"][r["margins"].index(g)] - 1) for r in z for g in margins), [r["s"][r["margins"].index(g)] for r in z for g in margins], z)
    R.append([r"\emph{Strips of 3 and 5 rows with up to 81 columns; $s=\ln(W/B)/(2\ln\Gamma)$; written after a first trial with few samples}", "", ""])
    o, s, _ = off(lambda c, m, T, p, d: c == "true" and p == 0.005 and d >= 21, (1.0, 2.0, 4.0))
    R.append(row(r"right table, 0.5\,\%, $d\ge21$, $\ln\Gamma\le4$: largest distance of $\sqrt{WB}/P$ from one (\%); of $s$ from $\frac12$", [most(o, 3, 1), most(max(abs(x - 0.5) for x in s), .02, 3)]))
    o, s, _ = off(lambda c, m, T, p, d: c == "true" and p == 0.001 and d >= 41, (1.0, 2.0, 4.0))
    R.append(row(r"right table, 0.1\,\%, $d\ge41$: the same", [most(o, 6, 1), most(max(abs(x - 0.5) for x in s), .03, 3)]))
    o, s, z = off(lambda c, m, T, p, d: c.startswith("wrong") and d >= 41, (0.5, 1.0, 1.5, 2.0, 3.0, 4.0))
    away = sum(all(abs(r["s"][r["margins"].index(4.0)] - 0.5) > 0.02 for r in z if r["check"] == c) for c in {r["check"] for r in z})
    R.append(row(r"wrong tables, $d\ge41$: largest distance of $\sqrt{WB}/P$ from one (\%); tables of three with $|s-\frac12|>0.02$", [most(o, 5, 1), says(r"$\ge2$", "%d" % away, away >= 2)]))
    o, s, _ = off(lambda c, m, T, p, d: c == "weights" and d >= 41, (0.5, 1.0, 1.5, 2.0, 3.0, 4.0))
    R.append(row(r"weights of lightest explanations, $d\ge41$: the same; $s$", [most(o, 5, 1), span(s, .40, .48)]))
    q = []
    for c, m, T, p in sorted({k[:4] for k in X if k[1] != k[4]}):
        w = [X.get((c, m, T, p, d)) for d in (21, 41, 81)]
        if None not in w:
            a, b = (w[1]["var"] - w[0]["var"]) / 20, (w[2]["var"] - w[1]["var"]) / 40
            q.append(100 * abs(a / b - 1))
    R.append(row(r"square of the width, growth per column from $d=21$ to 41 against 41 to 81, largest difference (\%)", [most(max(q), 6, 1)]))
    w = [abs(X["true", d, 2, 0.003, d]["mean"][X["true", d, 2, 0.003, d]["margins"].index(4.0)] - 1) for d in (5, 7, 9)]
    R.append(row(r"square patches, not covered by the theorem, $d=5$, 7, 9: distance of $\sqrt{WB}/P$ from one at $\ln\Gamma=4$ falls", [yes(w[0] > w[1] > w[2], "%.2f, %.2f, %.2f" % tuple(w))]))
    return "expect_strips", "Expected and found: long codes under circuit noise", R


def shape(v):
    R = []
    # log 270, 272 and 288, read 293 with a program written before (processors/odds_read.py)
    x = j("processors", "odds_read.json")
    P, S = x["points"], x["scores"]
    at = {(q["noise"], q["d"], q["p"]): q for q in P if q["basis"] == "X"}
    R.append([r"\emph{Simulated memory experiments, circuits A and B, 0.1 to 0.6\,\%, $d=5$ to 21, matching with the weights of the noise}", "", ""])
    R.append([r"\emph{$s(g)=\ln[(W-P)/(P-B)]/(g/2)$; $a$: slope of $\ln[f(x)/f(-x)]$ up to $|x|=4$}", "", ""])
    z = [q["s"][g - 1] / q["a"] for q in P if q["d"] >= 7 and q["enough"] for g in (2, 3, 4)]
    R.append(row(r"$s(g)/a$ at $g=2$, 3, 4 in every experiment with $d\ge7$", [span(z, .95, 1.03)]))
    w = [r[-1] for r in S["OD2"]["rows"] if isinstance(r[-1], float)]
    R.append(row(r"$-g^2/\ln(WB/P^2)$ at $g=4$, 0.5\,\%: grows from $d=5$ to 13 by the factor", [span(w, 1.5, 3.5)]))
    ok = [abs(r[2][-1][1] - 1) < abs(r[2][0][1] - 1) for r in S["OD3"]["rows"]]
    R.append(row(r"$W/(e^{ag/2}P)$ at $g=6$ comes closer to one from $d=5$ to 13, at 0.4 and 0.5\,\%", [yes(all(ok), "%d of %d" % (sum(ok), len(ok)))]))
    lo = [r[2] - r[4] for r in S["OD4"]["rows"] if r[1] <= .003]
    hi = [r[2] - r[4] for r in S["OD4"]["rows"] if r[1] == .006]
    R.append(row(r"$a$ at 0.1, 0.2, 0.3\,\% against 0.919, 0.910, 0.903, the exponents of the proof at these rates; $a$ at 0.6\,\%", [most(max(abs(z) for z in lo), .05, 3), says(r"$<0.89$", "%.2f to %.2f" % (.89 + min(hi), .89 + max(hi)), max(hi) < 0)]))
    R.append(row(r"$a$ in the two circuits, largest difference", [most(S["OD5"]["largest"], .05, 3)]))
    m = [q for q in P if q["d"] >= 7 and q["enough"] and q["p"] >= .003]
    pr = max(abs(a / b - 1) for q in m for a, b in zip(q["price"], q["price_form"]))
    be = max(abs(a / b - 1) for q in m for a, b in zip(q["lost"][:5], q["lost_form"][:5]))
    R.append(row(r"closed form with the slope of $g=3$, $d\ge7$, from 0.3\,\% on: largest deviation of $W$ up to $g=6$; of $B$ up to $g=5$ (\%)", [most(100 * pr, 5, 1), most(100 * be, 10, 1)]))
    a, b = at["own", 9, .002], at["own", 7, .001]
    wide = lambda q: math.inf if q["price"][3] * q["lost"][3] >= 1 else -16 / math.log(q["price"][3] * q["lost"][3])                    # noqa: E731
    big = wide(b)
    R.append(row(r"$-g^2/\ln(WB/P^2)$ at $g=4$, predicted from the list of faults: 0.2\,\%, $d=9$; 0.1\,\%, $d=7$", [rng(wide(a), 150, 400, 0), says("110--350", r"$WB>P^2$" if math.isinf(big) else "%.0f" % big, 110 <= big <= 350)]))
    R.append(row(r"$a$, from the same list: 0.1\,\%, $d=7$; 0.2\,\%, $d=9$", [rng(b["a"], .82, .90, 2), rng(a["a"], .78, .88, 2)]))
    return "expect_shape", "Expected and found: the law of $D$ in whole experiments", R


def there(*names):
    return all(os.path.exists(os.path.join(ROOT, "processors", n)) for n in names)


def draws(v):
    R = []
    # log 290; read with a program written before (processors/exact_read.py)
    if not there("exact_read.json"):
        return "expect_draws", "", R
    x = j("processors", "exact_read.json")
    P = {(r["code"], r["d"], r["p"], r["spread"] > 0): r for r in x["points"]}
    R.append([r"\emph{Exact odds: surface code $d=5$ to 17 and color code $d=5$ to 13, bit flips of 3 and 5\,\%, rates drawn up to 40 times}", "", ""])
    R.append([r"\emph{``Off'': largest deviation of $W$ or $B$ from the closed form, $1\le\ln\Gamma\le6$}", "", ""])
    z = [q[3] for q in x["guesses"]["EX1 the median over the draws falls with every step"]["steps"]]
    R.append(row(r"median over the draws falls with every step of the distance, both codes and rates", [yes(all(z), "%d of %d steps" % (sum(z), len(z)))]))
    q = P["surface", 13, .05, True]
    R.append(row(r"surface code, 5\,\%, $d=13$: $W$ and $B$ in the worst draw", [most(q["off.W.max"], .10), most(q["off.B.max"], .25)]))
    m = max(r["off.B.max"] for k, r in P.items() if k[1] == 5 and k[3])
    R.append(row(r"$d=5$: $B$ in the worst draw", [says("$>0.5$", "%.2f" % m, m > .5)]))
    z = [r["off.median"] > P[k[:3] + (True,)]["off.median"] for k, r in P.items() if k[1] == 5 and not k[3]]
    q = P["surface", 17, .05, False]
    R.append(row(r"equal rates: at $d=5$ more off than the median of the draws; $W$ at $d=17$, surface code, 5\,\%", [yes(all(z), "%d of %d" % (sum(z), len(z))), below(q["off.W.max"], .15)]))
    m = max(max(r["WB.max"]) for k, r in P.items() if k[1] == 5 and k[3])
    q = P["surface", 13, .05, True]
    n = max(y for y, g in zip(q["WB.max"], q["margins"]) if g >= 2)
    R.append(row(r"$WB/P^2$ in the draw where it is largest: $d=5$; surface code, 5\,\%, $d=13$, $\ln\Gamma\ge2$", [says("$>1$", "%.2f" % m, m > 1), below(n, 1.03, 3)]))
    return "expect_draws", "Expected and found: exact odds for many draws of the error rates", R


def seven(v):
    R = []
    # log 299 and 300; read with programs written before (processors/beliefs_read.py, half_circle_read.py --tables)
    if not there("beliefs_read.json", "half_circle_tables.json"):
        return "expect_seven", "", R
    x, c = j("processors", "beliefs_read.json"), j("processors", "half_circle_tables.json")
    at = {p: c["p"].index(p) for p in (.3, .2, .1)}
    wrong = {}
    for name, tag in (("smaller d5", 5), ("larger d7", 7)):
        S, C = x["sets"][name]["tables"], c["sets"][name]
        T = [t for t in S if t not in ("rl", "one")]
        lim1, lim4 = (.05, .12) if tag == 5 else (.07, .15)
        R.append([r"\emph{%s processor of 2024, $d=%d$, seven tables of fault probabilities; ``over'': relative to the table that was optimized on the machine}" % (("Smaller", 5) if tag == 5 else ("Larger", 7)), "", ""])
        R.append(row(r"$\sqrt{WB}/P$ at $x=4$ and 9, five other tables, over" if tag == 5 else r"$\sqrt{WB}/P$ at $x=4$ and 9, the other tables, over", [span([S[t][q]["over rl"][0] for t in T for q in ("x=4", "x=9")], 1 - lim1, 1 + lim1)]))
        R.append(row(r"$W/P$ and $B/P$ at $x=4$ and 9, over", [span([S[t][q]["over rl"][i] for t in T for q in ("x=4", "x=9") for i in (1, 2)], 1 - lim4, 1 + lim4)]))
        if tag == 5:
            R.append(row(r"$y/\sqrt x$ at $x=4$ and 9, six tables", [span([S[t][q]["y/sqrt(x)"] for t in T + ["rl"] for q in ("x=4", "x=9")], .90, 1.05)]))
            e = {t: r["errors over rl"] for t, r in S.items()}
            R.append(row(r"errors of the reference, over: table of another sample; from correlations; not informed", [rng(e["day"], 1.02, 1.25), rng(e["pij"], 1.05, 1.35), rng(e["un"], 1.05, 1.40)]))
            R.append(row(r"the same: odds wrong up to 4 times; up to 16 times; one weight for every edge", [rng(e["x4"], 1.08, 1.45), rng(e["x16"], 1.5, 3.0), rng(e["one"], 1.15, 1.9)]))
            R.append(row(r"one weight for every edge: $\sqrt{WB}/P$ at $g=1$ and 2", [span([S["one"]["g=%d" % g]["sqrt(WB)/P"] for g in (1, 2)], .85, 1.03)]))
        lims = ((.3, .02), (.2, .03), (.1, .05)) if tag == 5 else ((.3, .04), (.2, .06), (.1, .10))
        some = [t for t in T if t != "x16"]
        R.append(row(r"$P_+$ at $p=0.3$, 0.2, 0.1, over: the tables that are off by no more than 4 times", [span([C[t]["ratio"][at[p]] / C["rl"]["ratio"][at[p]] for t in some], 1 - l, 1 + l, 3) for p, l in lims]))
        R.append(row(r"the same for odds that are wrong up to 16 times", [rng(C["x16"]["ratio"][at[p]] / C["rl"]["ratio"][at[p]], 1 - 1.5 * l, 1 + 1.5 * l, 3) for p, l in lims]))
        wrong[tag] = sum(S[t]["x=9"]["sqrt(WB)/P"] for t in ("rl", "x4", "x16")) / 3
        if tag == 5:
            six = T + ["rl"]
            R.append(row(r"$P_+$ over the half circle at $p=0.3$, 0.2, 0.1, six tables", [span([C[t]["ratio"][at[p]] for t in six], lo, hi, 3) for p, lo, hi in ((.3, .96, 1.01), (.2, .92, 1.01), (.1, .84, 1.00))]))
            z = [.985 * C[t]["form"][at[p]] <= C[t]["ratio"][at[p]] <= 1.005 for t in six for p in at]
            R.append(row(r"the same between 0.985 of the closed form and 1.005", [yes(all(z), "%d of %d" % (sum(z), len(z)))]))
            R.append(row(r"one weight for every edge: $P_+$ at $p=0.1$, over", [least(C["one"]["ratio"][at[.1]] / C["rl"]["ratio"][at[.1]], 1, 3)]))
        else:
            R.append(row(r"$\sqrt{WB}/P$ at $x=9$, mean of three tables, larger than at $d=5$", [says("$>%.3f$" % wrong[5], "%.3f" % wrong[7], wrong[7] > wrong[5])]))
    return "expect_seven", "Expected and found: the same runs, checked with seven tables", R


def alike(v):
    R = []
    # log 317 and 319; read with processors/one_curve.py and one_sample.py
    if not there("one_curve.json", "one_sample.json"):
        return "expect_alike", "", R
    x, s = j("processors", "one_curve.json"), j("processors", "one_sample.json")
    at = {p: x["p"].index(p) for p in (.3, .2, .1)}
    a, b = x["machines"]["color d5"]["groups"]["over the closed form"], x["machines"]["color d5"]["one group"]["over the closed form"]
    R.append([r"\emph{Color code, $d=5$, runs sorted into eight groups by their number of detection events; $P_+$ over the closed form}", "", ""])
    R.append(row(r"at $p=0.3$, 0.2; 0.1", [span([a[at[.3]], a[at[.2]]], .97, 1.03, 3), rng(a[at[.1]], .95, 1.05, 3)]))
    R.append(row(r"all runs together, at $p=0.1$", [below(b[at[.1]], .96, 3)]))
    q = sorted(s["samples"], key=lambda r: r["n1"]["over"][at[.1]])
    R.append([r"\emph{Smaller processor of 2024, $d=5$: the one of 35 samples in time whose curve departs most}", "", ""])
    R.append(row(r"scatter of the noise between runs: the largest of the 35", [yes(q[0]["scatter"] == max(r["scatter"] for r in q), "%.0f\\,\\%%, others up to %.0f\\,\\%%" % (100 * q[0]["scatter"], 100 * max(r["scatter"] for r in q[1:])))]))
    R.append(row(r"$P_+$ over the closed form at $p=0.1$, eight groups of runs that are alike", [rng(q[0]["n8"]["over"][at[.1]], .97, 1.07, 3)]))
    return "expect_alike", "Expected and found: runs that are alike", R


LATER = {("ours", .001, 19), ("ours", .001, 23), ("ours", .0005, 15), ("ours", .0005, 17)}                                     # sent later, with limits of their own (log 326)


def before(Q):
    return [r for r in Q if (r["code"], r["p"], r["d"]) not in LATER]


def squares(v):
    R = []
    # log 294, 297 and 300, read 322; read with programs written before (processors/ladder_read.py, half_circle_ladder.py)
    if not there("ladder_read.json", "half_circle_ladder.json"):
        return "expect_squares", "", R
    x, c = j("processors", "ladder_read.json"), j("processors", "half_circle_ladder.json")
    P, C = before(x["points"]), before(c["points"])
    G = P[0]["margins"]
    at = {(r["code"], r["p"], r["d"]): r for r in P}
    ix = {p: c["p"].index(p) for p in (.3, .2, .1, .05)}
    big = [r for r in P if r["d"] >= 9]
    R.append([r"\emph{Square codes, circuits A and B, 0.05 to 0.3\,\%, $d=5$ to 21, sampled near the tie}", "", ""])
    R.append(row(r"$y/\sqrt x$, all points with $d\ge9$: $g=1$, 2, 3; $g=4$", [span([r["root"][G.index(g)] for r in big for g in (1., 2., 3.)], .90, 1.10), span([r["root"][G.index(4.)] for r in big], .88, 1.15)]))
    q = [r for r in P if r["d"] >= 13 and .001 <= r["p"] <= .003]
    R.append(row(r"$\sqrt{WB}/P$ from 0.1\,\% on, $d\ge13$: $g=1$, 2, 3; $g=4$", [span([r["mean"][G.index(g)] for r in q for g in (1., 2., 3.)], .92, 1.08), span([r["mean"][G.index(4.)] for r in q], .85, 1.15)]))
    away = {k: [abs(at[k, .001, d]["mean"][G.index(4.)] - 1) for d in (7, 17)] for k in ("ours", "stim")}
    z = [a[1] < a[0] for a in away.values()]
    R.append(row(r"its distance from one at $g=4$, 0.1\,\%, is smaller at $d=17$ than at $d=7$ (circuit A; B)", [yes(all(z), "%.3f, %.3f; %.3f, %.3f" % (*away["ours"][::-1], *away["stim"][::-1]))]))
    q = [r for r in big if r["p"] == .001]
    w = [(at[k, .001, 17]["var"] - at[k, .001, 9]["var"]) / 8 for k in ("ours", "stim")]
    R.append(row(r"0.1\,\%, $d\ge9$: $a$, from the list of faults 0.863; growth of the square of the width per unit of distance, from the list 30.3", [span([r["a"] for r in q], .84, .92), says("20--45", "%.1f to %.1f" % (min(w), max(w)), 20 <= min(w) and max(w) <= 45)]))
    q = [at["ours", p, d]["W"][G.index(3.)] / at["stim", p, d]["W"][G.index(3.)] for k, p, d in at if k == "ours" and ("stim", p, d) in at and d >= 7]
    R.append(row(r"$W/P$ at $g=3$, circuit A over circuit B, $d\ge7$", [span(q, .90, 1.10)]))
    R.append(row(r"$W/P$ at $g=3$, circuit A, 0.1\,\%, $d\ge9$", [span([r["W"][G.index(3.)] for r in big if r["code"] == "ours" and r["p"] == .001], 3.3, 4.5)]))
    over = lambda p, d: at["ours", p, d]["bound"].get("3", [None, None])[1]                                             # noqa: E731
    lim_ = lambda p, d, lo, hi, n: rng(over(p, d), lo, hi, n) if over(p, d) else GU.One("%s--%s" % (lim(lo, n), lim(hi, n)), "running", None)                                     # noqa: E731
    R.append(row(r"proven sum over the worst decoder at $g=3$: 0.1\,\%, $d=13$, 17, 21", [lim_(.001, 13, 3.9, 5.2, 1), lim_(.001, 17, 6.5, 12, 1), lim_(.001, 21, 10, 28, 1)]))
    R.append(row(r"the same: 0.15\,\%, $d=17$; 0.2\,\%, $d=17$", [lim_(.0015, 17, 14, 27, 1), lim_(.002, 17, 45, 100, 0)]))
    R.append(row(r"the same: 0.05\,\%, $d=9$, 11, 13", [lim_(.0005, 9, 1.6, 2.6, 1), lim_(.0005, 11, 1.8, 3.4, 1), lim_(.0005, 13, 2.1, 4.5, 1)]))
    q = [r for r in C if r["d"] >= 13 and r["p"] <= .0015]
    R.append(row(r"$P_+$ over the half circle, noise up to 0.15\,\%, $d\ge13$, at $p=0.3$, 0.2, 0.1, 0.05", [span([r["ratio"][ix[p]] for r in q], 1 - l, 1 + l) for p, l in ((.3, .04), (.2, .04), (.1, .05), (.05, .07))]))
    q = [r for r in C if r["d"] >= 11 and r["p"] >= .002]
    lo, hi = min(r["ratio"][ix[p]] / r["form"][ix[p]] for r in q for p in (.3, .2, .1)), max(r["ratio"][ix[p]] for r in q for p in (.3, .2, .1))
    R.append(row(r"0.2 and 0.3\,\%, $d\ge11$, at $p=0.3$, 0.2, 0.1: $P_+$ over the closed form; over the half circle", [least(lo, .98, 3), most(hi, 1.03, 3)]))
    b = {(r["code"], r["d"]): abs(r["ratio"][ix[.05]] - 1) for r in C if r["p"] == .001}
    z = [b[k, 17] < b[k, 7] for k in ("ours", "stim")]
    R.append(row(r"0.1\,\%, $p=0.05$: the distance from the half circle is smaller at $d=17$ than at $d=7$ (circuit A; B)", [yes(all(z), "%.3f, %.3f; %.3f, %.3f" % (b["ours", 17], b["ours", 7], b["stim", 17], b["stim", 7]))]))
    return "expect_squares", "Expected and found: square codes far below what can be counted", R


def more_squares(v):
    R = []
    if not there("ladder_window.json", "ladder_read.json", "half_circle_ladder.json"):
        return "expect_window", "", R
    x, c = j("processors", "ladder_read.json"), j("processors", "half_circle_ladder.json")
    A, G = {(r["code"], r["p"], r["d"]): r for r in x["points"]}, x["points"][0]["margins"]
    # log 324, read 325: the same data in a window that grows with the code (ladder_window.py, corrected once, see its head)
    w = {(r["code"], r["p"], r["d"]): r for r in before(j("processors", "ladder_window.json")["points"])}
    R.append([r"\emph{The same experiments in the window $|t|\le d$}", "", ""])
    q = [w["stim", p, a]["eps"][1] > w["stim", p, b]["eps"][1] for p in (.0005, .001, .002, .003) for a, b in ((5, 7), (7, 9), (9, 11), (11, 13))]
    R.append(row(r"circuit B: $\varepsilon$ falls with every step from $d=5$ to 13; $\varepsilon$ at $d=17$", [yes(all(q), "%d of %d steps" % (sum(q), len(q))), most(max(w["stim", p, 17]["eps"][1] for p in (.001, .002, .003)), .03, 3)]))
    q = []
    for k in sorted({(a, b) for a, b, _ in w}):
        S = [w[a, b, d]["slope"] for a, b, d in w if (a, b) == k and d >= 11]
        q += [max(z) / min(z) - 1 for z in zip(*S)] if len(S) > 1 else []
    R.append(row(r"slope of $\ln F$ at equal $t/d$, $d\ge11$: largest difference (\%)", [most(100 * max(q), 4, 1)]))
    q = [abs(r["fit"][3]) <= max(.02, 2 * r["fit.se"][3]) for (a, b, d), r in w.items() if d >= 13]
    R.append(row(r"jump of this slope at the tie at most 0.02 or two standard errors, $d\ge13$", [yes(all(q), "%d of %d experiments" % (sum(q), len(q)))]))
    R.append(row(r"$\ln[f(t)/f(-t)]/t$ at $t=d$ over that at $t=d/4$, $d\ge9$", [span([r["odds"][2] / r["odds"][0] for (a, b, d), r in w.items() if d >= 9], .95, 1.05)]))
    # log 326: where the worst decoder itself falls below 10^-12 per round
    run = lambda text: GU.One(text, "running", None)                                                                             # noqa: E731
    new = sorted(LATER, key=lambda k: (-k[1], k[2]))
    R.append([r"\emph{Circuit A, sent later: 0.1\,\%, $d=19$ and 23; 0.05\,\%, $d=15$ and 17}", "", ""])
    lim_P = {("ours", .001, 19): (1.2, 1.9, 10), ("ours", .001, 23): (1.5, 2.4, 12), ("ours", .0005, 15): (3.0, 5.0, 11), ("ours", .0005, 17): (1.7, 3.2, 12)}
    R.append(row(r"$P$ in units of $10^{-10}$, $10^{-12}$, $10^{-11}$ and $10^{-12}$", [rng(A[k]["P"] * 10.0 ** e, lo, hi, 1) if k in A else run("%.1f--%.1f" % (lo, hi)) for k, (lo, hi, e) in ((k, lim_P[k]) for k in new)]))
    R.append(row(r"$W/P$ at $g=3$", [span([A[k]["W"][G.index(3.)] for k in new], 3.7, 4.0) if all(k in A for k in new) else run("3.70--4.00")]))
    per = lambda k: A[k]["W.whole"][G.index(3.)] * A[k]["P"] / k[2]                                                              # noqa: E731
    z = [(("ours", .001, 23), True), (("ours", .0005, 17), True), (("ours", .0005, 15), False)]
    R.append(row(r"worst decoder at $g=3$ below $10^{-12}$ per round: 0.1\,\%, $d=23$; 0.05\,\%, $d=17$; 0.05\,\%, $d=15$",
                 [(yes((per(k) < 1e-12) == below, "yes" if per(k) < 1e-12 else "no", "yes" if below else "no") if k in A else run("yes" if below else "no")) for k, below in z]))
    q = {(r["code"], r["p"], r["d"]): r for r in c["points"]}
    R.append(row(r"$P_+$ over the half circle, $p$ from 0.05 to 0.4", [span([y for k in new for y in q[k]["ratio"]], .96, 1.04) if all(k in q for k in new) else run("0.96--1.04")]))
    # log 323: a table of fault probabilities that is wrong on purpose (ladder_spoiled.py)
    R.append([r"\emph{Circuit B, 0.1 and 0.2\,\%, $d=9$ to 17, tables that are wrong by up to 4, 16 and 64 times}", "", ""])
    f = there("ladder_spoiled.json") and j("processors", "ladder_spoiled.json")["points"]
    o = lambda ok: [y for r in f if ok(r) for y in r["over"][1:4]]                                                               # noqa: E731
    X = ("x=4", "x=9")
    R.append(row(r"$P_+$ over Eq.~(\ref{M-eq:probit}) at $p=0.3$, 0.2, 0.1: $d\ge11$; $d=9$", [span(o(lambda r: r["d"] >= 11), .96, 1.04), span(o(lambda r: r["d"] == 9), .94, 1.06)] if f else [run("0.96--1.04"), run("0.94--1.06")]))
    R.append(row(r"at odds $x=4$ and 9: $\sqrt{WB}/P$, $d\ge13$; $y/\sqrt x$, $d\ge11$", [span([r[k]["mean"] for r in f if r["d"] >= 13 for k in X], .93, 1.03), span([r[k]["root"] for r in f if r["d"] >= 11 for k in X], .92, 1.08)]
                 if f else [run("0.93--1.03"), run("0.92--1.08")]))
    u = f and {r["d"]: r["worse"] for r in f if r["spoil"] == [16, 1] and r["p"] == .002}
    R.append(row(r"16 times, 0.2\,\%: errors over those with the right table at $d=13$; the factor grows from $d=9$ to 13 to 17", [least(u[13], 8, 1), yes(u[9] < u[13] < u[17], "%.1f, %.1f, %.1f" % (u[9], u[13], u[17]))] if f else [run(r"$\ge8$"), run("yes")]))
    R.append(row(r"16 times: slope $a$", [span([r["a"] for r in f if r["spoil"][0] == 16], .70, .90)] if f else [run("0.70--0.90")]))
    return "expect_window", "Expected and found: square codes, a window that grows, larger distances and wrong tables", R


TRIAL = os.environ.get("LAW_LIMIT_DIR")                                            # another folder with results, only to try the tables


def late(name, *sub):
    """results that come last; None while they are missing"""
    p = os.path.join(TRIAL, name) if TRIAL else os.path.join(ROOT, *((sub or ("processors",)) + (name,)))
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def run(text):
    return GU.One(text, "running", None)


def above(x, lo, n=2):
    return says(r"$>%s$" % lim(lo, n), num(x, n), x > lo)


def drawn(v):
    """log 331 to 333: exact draws of critical runs, and decoders on them"""
    R, x = [], there("draw_read.json") and j("processors", "draw_read.json")
    if not x:
        return "expect_drawn", "", R
    of = lambda g, k: next(u for n, u in g.items() if n.split(" ")[0] == k)                                                      # noqa: E731
    P, g = x["points"], x["guesses"]
    G = P[0]["margins"]
    A = {r["d"]: r for r in P if r["code"] == "ours" and r["p"] == .001}
    a = of(g, "XD1")
    R.append([r"\emph{Exact draws (Theorem~\ref{M-thm:draws}); chains of runs had been used at %d of the points before}" % a["of"], "", ""])
    R.append(row(r"$\ln P$ of the two methods: largest difference in standard errors; $\chi^2$ per point", [below(max(abs(z) for _k, z in a["deviations"]), 3.5, 1), below(a["chi2 per point"], 1.6)]))
    R.append(row(r"$W/P$ at $g=3$ over that of the chains, $d\ge13$", [span([1 + u[1] for u in of(g, "XD2")["values"]], .975, 1.025, 3)]))
    far = lambda c: [r["mean"][G.index(q)] for r in P if r["code"] == c and r["d"] >= 13 for q in (1., 2., 3.)]                  # noqa: E731
    R.append(row(r"$\sqrt{WB}/P$ at $g=1$, 2, 3 for $d\ge13$: circuit A; circuit B", [span(far("ours"), .975, 1.005, 3), span(far("stim"), .965, 1.005, 3) if far("stim") else run("0.965--1.005")]))
    R.append(row(r"circuit A, 0.1\,\%: $P$ in units of $10^{-13}$ at $d=25$ and of $10^{-16}$ at $d=31$", [rng(A[25]["P"] * 1e13, 1.9, 2.5), rng(A[31]["P"] * 1e16, 2.4, 3.6)]))
    R.append(row(r"there: $W/P$ at $g=3$", [rng(A[d]["W"][G.index(3.)], 3.75, 3.95) for d in (25, 31)]))
    b = of(g, "XD5")["values"]
    R.append(row(r"the bound of Theorem~\ref{M-thm:explicit} over $W$ at $g=3$, $d=25$ and 31", [rng(b[str(d)], lo, hi, 0) if str(d) in b else run("%d--%d" % (lo, hi)) for d, lo, hi in ((25, 22, 30), (31, 50, 90))]))

    # decoders on the drawn runs (processors/drawn_read.py)
    y = late("drawn_read.json")
    R.append([r"\emph{Decoders on them, circuit A, 0.1\,\%, $g=3$; correlated matching at $d=9$, 13 known for lines 2--6, 10, 11}", "", ""])
    J = y["guesses"] if y else {}
    D = {r["d"]: r for r in y["points"] if r["code"] == "ours" and r["p"] == .001 and r["basis"] == "X"} if y else {}
    has = lambda n, ds: all(d in D and n in D[d]["decoders"] for d in ds)                                                        # noqa: E731
    at = lambda n, d, what="behind", g_=3.: D[d]["decoders"][n][what][D[d]["g"].index(g_)][0]                                    # noqa: E731
    B = lambda d, g_=3.: D[d]["B"][D[d]["g"].index(g_)][0]                                                                       # noqa: E731
    alone = lambda n, d: D[d]["decoders"][n]["alone to 8"][0]                                                                         # noqa: E731
    long_ = [9, 11, 13, 17, 21]
    if has("correlated", long_):
        u = [at("correlated", d) for d in long_]
        R.append(row(r"correlated matching over the reference, $d=9$ to 21; it falls with $d$", [span(u, .35, .75, 2, good="low"), yes(all(a > b for a, b in zip(u, u[1:])), "yes" if all(a > b for a, b in zip(u, u[1:])) else "no")]))
        R.append(row(r"its errors over those of the all-knowing decoder behind the check, $d=17$ and 21", [most(at("correlated", d) / B(d), 1.10) for d in (17, 21)]))
        R.append(row(r"its share of wrong answers in open runs, in \%, $d=17$ and 21", [below(100 * at("correlated", d, "open"), 2, 1) for d in (17, 21)]))
        z = of(J, "DT10")["values"]                                                   # margins of 12 and 16 come from another job
        R.append(row(r"without a check: share of its errors in runs with $D>12$, in \%, $d\ge9$", [below(max(100 * q[0] for q in z.values()), 5, 1) if z else run("$<5$")]))
        R.append(row(r"its errors without a check over those of the reference fall, per step of two, by", [span(list(of(J, "DT11")["factor per step of two"].values()), 1.5, 2.2) if z else run("1.50--2.20")]))
        R.append(row(r"behind the check, over $B$ plus its errors without a check, $d\ge9$, $g=1$ to 8", [most(max(of(J, "DT12")["values"].values()), 1.35) if z else run(r"$\le1.35$")]))
    else:
        R += [row(r"correlated matching over the reference, $d=9$ to 21; it falls with $d$", [run("0.35--0.75"), run("yes")]), row(r"its errors over those of the all-knowing decoder behind the check, $d=17$ and 21", [run(r"$\le1.10$")] * 2),
              row(r"its share of wrong answers in open runs, in \%, $d=17$ and 21", [run("$<2$")] * 2), row(r"without a check: share of its errors in runs with $D>12$, in \%, $d\ge9$", [run("$<5$")]),
              row(r"its errors without a check over those of the reference fall, per step of two, by", [run("1.50--2.20")]), row(r"behind the check, over $B$ plus its errors without a check, $d\ge9$, $g=1$ to 8", [run(r"$\le1.35$")])]
    if has("fast", [7] + long_) and has("accurate", [7] + long_):
        u = [at("fast", d) for d in long_]
        R.append(row(r"released network Fast over the reference, $d=9$ to 21; largest over smallest", [span(u, 1.0, 1.6, 2, good="low"), most(max(u) / min(u), 1.30)]))
        w = [alone("fast", d) for d in (9, 13, 17, 21)]
        R.append(row(r"Fast without a check, runs with $D\le8$, over the reference: $d=13$; grows from 9 to 13 to 17 to 21", [least(w[1], 1.5), yes(all(a < b for a, b in zip(w, w[1:])), ", ".join("%.1f" % q for q in w))]))
        z = of(J, "DT4")["factor"]
        R.append(row(r"share of wrong answers among the open runs, $d=9$ against 21: largest factor of a decoder", [most(max(z.values()), 1.5)]))
        a_, b_, c_ = ([at(n, d) for d in [7] + long_] for n in ("accurate", "fast", "correlated"))
        k, m = sum(p_ < q_ for p_, q_ in zip(a_, b_)), sum(min(p_, q_) >= r_ for p_, q_, r_ in zip(a_, b_, c_))
        R.append(row(r"$d=7$ to 21: Accurate makes fewer errors than Fast; neither makes fewer than correlated matching", [yes(k == len(a_), "%d of %d" % (k, len(a_)), "all"), yes(m == len(a_), "%d of %d" % (m, len(a_)), "all")]))
        z = of(J, "DT9")["factor"]
        R.append(row(r"without a check, $D\le8$: growth of the errors over the reference from $d=9$ to 21, Fast; Accurate", [above(z["fast"], 3, 1), above(z["accurate"], 3, 1)]))
    else:
        R += [row(r"released network Fast over the reference, $d=9$ to 21; largest over smallest", [run("1.00--1.60"), run(r"$\le1.30$")]), row(r"Fast without a check, runs with $D\le8$, over the reference: $d=13$; grows from 9 to 13 to 17 to 21", [run(r"$\ge1.50$"), run("yes")]),
              row(r"share of wrong answers among the open runs, $d=9$ against 21: largest factor of a decoder", [run(r"$\le1.50$")]), row(r"$d=7$ to 21: Accurate makes fewer errors than Fast; neither makes fewer than correlated matching", [run("all")] * 2),
              row(r"without a check, $D\le8$: growth of the errors over the reference from $d=9$ to 21, Fast; Accurate", [run("$>3$")] * 2)]
    # the networks far from the tie, at lower noise and behind two checks (log 355, jobs law-drawn-4 and -5)
    R.append([r"\emph{Networks, written down when the lines above were known; without a check: runs with $D\le20$}", "", ""])
    wide = [d for d in long_ if d in D and "fast" in D[d]["decoders"] and D[d]["decoders"]["fast"]["up to"] >= 20]
    whole = lambda n: [D[d]["decoders"][n]["alone"][0] for d in long_]                                                            # noqa: E731
    ok = len(wide) == len(long_)
    R.append(row(r"0.1\,\%, without a check, over the reference, $d=9$ to 21: Fast; Accurate", [span(whole("fast"), 1.1, 3.5, 2, good="low"), span(whole("accurate"), .6, 1.6, 2, good="low")] if ok else [run("1.10--3.50"), run("0.60--1.60")]))
    R.append(row(r"part of these errors of Fast in runs with $D>8$, $d=17$ and 21", [above(of(J, "DN3")["values"][str(d) if str(d) in of(J, "DN3")["values"] else d][0], .5) if ok else run("$>0.50$") for d in (17, 21)]))
    R.append(row(r"errors of Fast per unit of $D$ between 18 and 20 over their highest value, largest of the five distances", [below(max(a / b for a, b in of(J, "DN4")["values"].values()), .5) if ok else run("$<0.50$")]))
    z = of(J, "DN6") if J else {}
    if z.get("error rates at d = 25"):
        q = {n: {int(d): x[0] for d, x in w.items()} for n, w in z["values"].items()}
        fall = all(w[a] > w[b] for w in q.values() for a, b in ((9, 13), (13, 17), (17, 21), (21, 25)))
        R.append(row(r"0.05\,\%, behind the check, both networks, $d=9$ to 25; they fall with $d$; error rate at $d=25$ in units of $10^{-17}$",
                     [span([x for w in q.values() for x in w.values()], .2, .75, 2, good="low"), yes(fall, "yes" if fall else "no"), below(1e17 * max(z["error rates at d = 25"].values()), 1, 2)]))
    else:
        R.append(row(r"0.05\,\%, behind the check, both networks, $d=9$ to 25; they fall with $d$; error rate at $d=25$ in units of $10^{-17}$", [run("0.20--0.75"), run("yes"), run("$<1$")]))
    z = of(J, "DN7")["values"] if J else {}
    R.append(row(r"0.1\,\%, $d=25$, behind the check: Fast; Accurate", [rng(z["fast"][0], .25, .36), rng(z["accurate"][0], .22, .30)] if z and all(z.values()) else [run("0.25--0.36"), run("0.22--0.30")]))
    z = of(J, "DN8")["values"] if J else {}
    R.append(row(r"0.2\,\%, Fast behind the check over its value at 0.1\,\%, $d=9$ and 13", [most(x[0][0] / x[1][0], 1.3) if x[0] and x[1] else run(r"$\le1.30$") for x in z.values()] if z else [run(r"$\le1.30$")] * 2))
    y = late("two_nets.json")                                                         # two_read.py on law-drawn-4/de4_two_*.npz
    T = {r["d"]: r["value"] for r in y or []}
    R.append(row(r"0.1\,\%, behind both checks (margins 9 and 3), $d=9$, 11, 13, largest: Fast; Accurate; correlated matching", [most(max(T[d]["G9 g3 " + n] for d in (9, 11, 13)), x) for n, x in (("fast", .45), ("accurate", .35), ("correlated", .35))]
                 if T else [run(r"$\le0.45$"), run(r"$\le0.35$"), run(r"$\le0.35$")]))
    # all errors of Fast, counted on ordinary runs (log 360, jobs law-whole-1 and -2, processors/whole_read.py)
    y = late("whole_read.json")
    W = y["guesses"] if y else {}
    R.append([r"\emph{All errors of Fast without a check, counted on ordinary runs, over those of the reference; written down when the lines above were known}", "", ""])
    def cells(k, want, n):
        z = {(q["p"], q["d"]): q["found"] for q in W.get(k, [])}
        return [rng(z[a][0], lo, hi, n) if z.get(a) else run("%s--%s" % (lim(lo, n), lim(hi, n))) for a, lo, hi in want]
    R.append(row(r"0.1\,\%: $d=9$; 11; 13; 17", cells("WC1", [((.001, 9), 1.5, 2.3), ((.001, 11), 3.5, 7), ((.001, 13), 5, 12)], 1) + cells("WC2", [((.001, 17), 10, 55)], 0)))
    R.append(row(r"0.05\,\%: $d=9$; 13", cells("WC3", [((.0005, 9), 20, 100), ((.0005, 13), 80, 800)], 0)))
    R.append(row(r"0.2\,\%: $d=9$; 13", cells("WC4", [((.002, 9), 1.0, 1.5), ((.002, 13), 1.5, 6)], 1)))
    R.append(row(r"0.1\,\%: its error rate falls from $d=11$ to 13 by a factor of (matching: 8.0)", [below(W["WC5"]["of Fast by"][0], 6, 1) if "WC5" in W else run("$<6$")]))
    return "expect_drawn", "Expected and found: critical runs drawn from the list, and decoders tested on them", R


def best(v):
    """log 335 to 340: the joint gap, the exact odds, what they are worth, the law of the trace, zero noise, the decoder in three steps"""
    R = []
    L, W, T, Z = late("limit_read.json"), late("limit_worth.json"), late("two_read.json"), there("limit_zero.json") and j("processors", "limit_zero.json")
    if not Z:
        return "expect_best", "", R
    key = lambda r: (r["code"], r["basis"], r["p"], r["d"])                                                                      # noqa: E731
    L, W, T = ({key(r): r for r in X} if X else {} for X in (L, W, T))
    A = lambda p, d: ("ours", "X", p, d)                                                                                         # noqa: E731
    BZ = lambda p, d: ("stim", "Z", p, d)                                                                                        # noqa: E731
    sizes = lambda X, k, p, lo=0: sorted(d for (c, b, q, d) in X if (c, q) == (k, p) and d % 2 and d >= lo and b == ("X" if k == "ours" else "Z"))        # noqa: E731
    step = lambda f, D: [(f(b) / f(a)) ** (2 / (b - a)) for a, b in zip(D, D[1:])]                                               # noqa: E731
    noises = [(c, p) for c in ("ours", "stim") for p in (.0005, .001, .002)]
    ready = lambda X, *need: bool(X) and all(q in X for q in need)                                                               # noqa: E731
    odd = [5, 7, 9, 11, 13]

    R.append([r"\emph{The joint gap $J$ in circuit A; before, $d=5$ at 0.4\,\% and $d=9$ at 0.1\,\% had been looked at}", "", ""])
    if ready(T, *[A(p, d) for p in (.0005, .001, .002) for d in odd[1:4]]):
        val = lambda p, k, lo: [T[A(p, d)]["value"][k] for d in sizes(T, "ours", p, lo)]                                         # noqa: E731
        R.append(row(r"logarithm of the odds per unit of $J$ at $J=1$, 2, 3, $d\ge7$: 0.05 and 0.1\,\%; 0.2\,\%", [span([y for p in (.0005, .001) for g in (1, 2, 3) for y in val(p, "odds %d" % g, 7)], .95, 1.05), span([y for g in (1, 2, 3) for y in val(.002, "odds %d" % g, 7)], .90, 1.02)]))
        R.append(row(r"$\sqrt{WB}/P$ with $J$ at $g=1$ to 3, $d\ge9$, 0.05 to 0.2\,\%", [span([y for p in (.0005, .001, .002) for g in (1, 2, 3) for y in val(p, "root %d" % g, 9)], .96, 1.01, 3)]))
        D = sizes(T, "ours", .001, 7)
        R.append(row(r"0.1\,\%: errors of the sign of $J$ over those of matching fall, per step of two from $d=7$ on, by", [span([1 / q for q in step(lambda d: T[A(.001, d)]["value"]["J/P"], D)], 1.6, 2.4)]))
        R.append(row(r"the sign of $J$ makes fewer errors than correlated matching, in \%, $d\ge7$", [span([100 * (1 - a / b) for p in (.0005, .001, .002) for a, b in zip(val(p, "J/P", 7), val(p, "correlated/P", 7))], 10, 35, 0)]))
        worst = [T[A(.001, d)]["value"]["G%g g3 worst" % max(T[A(.001, d)]["margins"])] for d in sizes(T, "ours", .001, 9)]
        R.append(row(r"worst decoder behind two checks ($g=3$ for $J$) over matching, $d\ge9$, 0.1\,\%", [below(max(worst), 1)]))
        R.append(row(r"$W/P$ with $J$ at $g=3$, over $e^{3/2}$, $d\ge9$, 0.05 and 0.1\,\%", [span([y / math.exp(1.5) for p in (.0005, .001) for y in val(p, "W/J 3", 9)], .94, 1.06)]))
    else:
        R += [row(r"logarithm of the odds per unit of $J$ at $J=1$, 2, 3, $d\ge7$: 0.05 and 0.1\,\%; 0.2\,\%", [run("0.95--1.05"), run("0.90--1.02")]), row(r"$\sqrt{WB}/P$ with $J$ at $g=1$ to 3, $d\ge9$, 0.05 to 0.2\,\%", [run("0.96--1.01")]),
              row(r"0.1\,\%: errors of the sign of $J$ over those of matching fall, per step of two from $d=7$ on, by", [run("1.60--2.40")]), row(r"the sign of $J$ makes fewer errors than correlated matching, in \%, $d\ge7$", [run("10--35")]),
              row(r"worst decoder behind two checks ($g=3$ for $J$) over matching, $d\ge9$, 0.1\,\%", [run("$<1$")]), row(r"$W/P$ with $J$ at $g=3$, over $e^{3/2}$, $d\ge9$, 0.05 and 0.1\,\%", [run("0.94--1.06")])]

    R.append([r"\emph{The best possible decoder; known: circuit A, $d\le9$ at 0.1\,\%, $d=5$ at 0.2\,\% (to 7\,\%), and Ref.~\cite{agia2026cluster}}", "", ""])
    pub = [r for r in W.values() if "published" in r]
    full = ready(W, *[A(p, d) for p in (.0005, .001) for d in odd], *[A(.002, d) for d in odd[:4]], *[BZ(.001, d) for d in odd], *[BZ(.002, d) for d in odd[:4]])
    if full:
        R.append(row(r"0.2\,\%%, circuit B, $d=5$ to %d: distance from the published rates in standard errors, largest; $\chi^2$ per point" % max(r["d"] for r in pub), [below(max(abs(r["published.sigma"]) for r in pub), 3, 1), below(sum(r["published.sigma"] ** 2 for r in pub) / len(pub), 1.8)]))
        f = lambda k, p, q: step(lambda d: W[k, "X" if k == "ours" else "Z", p, d][q], sizes(W, k, p, 5))                         # noqa: E731
        R.append(row(r"matching over the best possible decoder grows, per step of two, by: circuit A, 0.1\,\%; both circuits, 0.2\,\%", [span(f("ours", .001, "matching"), 1.7, 2.2), span(f("ours", .002, "matching") + f("stim", .002, "matching"), 1.6, 2.0)]))
        have = [(c, p) for c, p in noises if sizes(W, c, p, 5)]
        whole = len(have) == len(noises)                                                                                         # what speaks of every noise waits for the last one, unless it fails before
        wait = lambda ok, made, text: made() if whole or not ok else run(text)                                                   # noqa: E731
        inside = lambda X, lo, hi: all(lo <= q <= hi for q in X)                                                                 # noqa: E731
        z = [min(f(c, p, "correlated")) for c, p in have]
        R.append(row(r"the loss of correlated matching grows with $d$ at every noise; at $d=13$, circuit A, 0.1\,\%", [wait(min(z) > 1, lambda: yes(min(z) > 1, "yes" if min(z) > 1 else "no"), "yes"), rng(W[A(.001, 13)]["correlated"], 2.4, 3.6)]))
        R.append(row(r"there: the loss of the sign of $J$; the lowest error rate in units of $10^{-9}$", [rng(W[A(.001, 13)]["joint"], 1.6, 2.6), rng(W[A(.001, 13)]["best"] * 1e9, 2.0, 3.3)]))
        R.append(row(r"the lowest error rate at $d=11$ there, in units of $10^{-8}$", [rng(W[A(.001, 11)]["best"] * 1e8, 3.3, 4.6)]))
        far = [r for k, r in L.items() if k[3] >= 7 and k[2] > 1e-5]
        bad = [(key(r), g) for r in far for g, w in ((1, .03), (2, .03), (3, .05)) if abs(r["value"]["L root %d" % g] - 1) > max(w, 3 * r["se"]["L root %d" % g])]
        R.append(row(r"$\sqrt{WB}/P$ with $L$, $d\ge7$: within 3\,\% of one at $g=1$, 2 and 5\,\% at $g=3$, or three standard errors", [wait(not bad, lambda: yes(not bad, "%d of %d" % (3 * len(far) - len(bad), 3 * len(far)), "all"), "all")]))
        most_ = max(r["value"]["L worst 1"] / r["value"]["correlated"] for r in far)
        R.append(row(r"worst decoder behind the check with $L$ at $g=1$ over correlated matching alone, $d\ge7$, every noise", [wait(most_ < 1, lambda: below(most_, 1), "$<1$")]))
        k, c = sum(r["truth.bins"] for r in W.values()), sum(r["truth.chi2"] for r in W.values())
        R.append(row(r"are they the odds? $\chi^2$ per bin of $|L|$, all points", [wait(c / k < 1.5, lambda: below(c / k, 1.5), "$<1.5$")]))
        R.append([r"\emph{Two numbers of a decoder: its worth in noise and its share of the possible gain}", "", ""])
        x = lambda c, p, d, q: W[c, "X" if c == "ours" else "Z", p, d][q]                                                        # noqa: E731
        R.append(row(r"best possible decoder, circuit A, 0.1\,\%: worth in noise at $d=11$; at $d=13$", [rng(x("ours", .001, 11, "noise.best"), .59, .63, 3), rng(x("ours", .001, 13, "noise.best"), .575, .625, 3)]))
        last = {p: max(d for d in sizes(W, "ours", p) if W["ours", "X", p, d].get("noise.best")) for p in (.0005, .001, .002)}
        z = [abs(x("ours", p, last[p], "noise.best") / x("ours", p, 9, "noise.best") - 1) for p in (.0005, .001, .002)]
        R.append(row(r"it changes from $d=9$ to the largest distance, at every noise, by, in \%", [below(100 * max(z), 8, 1)]))
        s = [x(c, p, d, "share.correlated") for c, p in have for d in sizes(W, c, p, 9)]
        t = [abs(x(c, p, 13, "share.correlated") - x(c, p, 11, "share.correlated")) for c, p in have if 13 in sizes(W, c, p)]
        R.append(row(r"share of correlated matching, $d\ge9$, both circuits, all noise; change from $d=11$ to 13", [wait(inside(s, .60, .72), lambda: span(s, .60, .72), "0.60--0.72"), wait(max(t) < .04, lambda: below(max(t), .04, 3), "$<0.04$")]))
        u = [x(c, p, d, "share.joint") for c, p in have for d in sizes(W, c, p, 7)]
        R.append(row(r"share of the sign of $J$, $d\ge7$", [wait(inside(u, .70, .82), lambda: span(u, .70, .82), "0.70--0.82")]))
        R.append([r"\emph{A share $\varphi$ of faults without a trace, Eq.~(\ref{eq:trace})}", "", ""])
        n = [(c, p) for c, p in have if max(sizes(W, c, p)) - min(sizes(W, c, p, 7)) >= 2]
        ok = [all(abs(x(c, p, a, "phi") - x(c, p, b, "phi")) <= max(.02, 3 * math.hypot(x(c, p, a, "phi.se"), x(c, p, b, "phi.se"))) for a in sizes(W, c, p, 7) for b in sizes(W, c, p, 7)) for c, p in n]
        R.append(row(r"constant from $d=7$ on within 0.02 or three standard errors, for every circuit and noise", [wait(all(ok), lambda: yes(all(ok), "%d of %d" % (sum(ok), len(ok)), "all"), "all")]))
        m = {(c, p): sum(x(c, p, d, "phi") for d in sizes(W, c, p, 7)) / len(sizes(W, c, p, 7)) for c, p in have}
        up = all(m[a] < m[b] for a in m for b in m if a[0] == b[0] and a[1] < b[1])
        early = ("stim", .0005) in have
        R.append(row(r"it rises with the noise; at 0.05\,\%, $d\ge7$: circuit A; circuit B", [wait(up, lambda: yes(up, "yes" if up else "no"), "yes"), span([x("ours", .0005, d, "phi") for d in sizes(W, "ours", .0005, 7)], .36, .43),
                                                                                                        span([x("stim", .0005, d, "phi") for d in sizes(W, "stim", .0005, 7)], .40, .46) if early else run("0.40--0.46")]))
        g = lambda p: step(lambda d: x("stim", p, d, "matching"), sizes(W, "stim", p, 5))                                         # noqa: E731
        R.append(row(r"circuit B: loss of matching grows, per step of two, by: 0.05\,\%; 0.1\,\%", [span(g(.0005), 1.85, 1.95) if early else run("1.85--1.95"), span(g(.001), 1.80, 1.92)]))
    else:
        o = lambda text, *w: row(text, [run(q) for q in w])                                                                      # noqa: E731
        R += [o(r"0.2\,\%, circuit B: distance from the published rates in standard errors, largest; $\chi^2$ per point", "$<3$", "$<1.8$"), o(r"matching over the best possible decoder grows, per step of two, by: circuit A, 0.1\,\%; both circuits, 0.2\,\%", "1.70--2.20", "1.60--2.00"),
              o(r"the loss of correlated matching grows with $d$ at every noise; at $d=13$, circuit A, 0.1\,\%", "yes", "2.40--3.60"), o(r"there: the loss of the sign of $J$; the lowest error rate in units of $10^{-9}$", "1.60--2.60", "2.00--3.30"),
              o(r"the lowest error rate at $d=11$ there, in units of $10^{-8}$", "3.30--4.60"), o(r"$\sqrt{WB}/P$ with $L$, $d\ge7$: within 3\,\% of one at $g=1$, 2 and 5\,\% at $g=3$, or three standard errors", "all"),
              o(r"worst decoder behind the check with $L$ at $g=1$ over correlated matching alone, $d\ge7$, every noise", "$<1$"), o(r"are they the odds? $\chi^2$ per bin of $|L|$, all points", "$<1.5$"),
              [r"\emph{Two numbers of a decoder: its worth in noise and its share of the possible gain}", "", ""], o(r"best possible decoder, circuit A, 0.1\,\%: worth in noise at $d=11$; at $d=13$", "0.59--0.63", "0.575--0.625"),
              o(r"it changes from $d=9$ to the largest distance, at every noise, by, in \%", "$<8$"), o(r"share of correlated matching, $d\ge9$, both circuits, all noise; change from $d=11$ to 13", "0.60--0.72", "$<0.04$"),
              o(r"share of the sign of $J$, $d\ge7$", "0.70--0.82"), [r"\emph{A share $\varphi$ of faults without a trace, Eq.~(\ref{eq:trace})}", "", ""], o(r"constant from $d=7$ on within 0.02 or three standard errors, for every circuit and noise", "all"),
              o(r"it rises with the noise; at 0.05\,\%, $d\ge7$: circuit A; circuit B", "yes", "0.36--0.43", "0.40--0.46"), o(r"circuit B: loss of matching grows, per step of two, by: 0.05\,\%; 0.1\,\%", "1.85--1.95", "1.80--1.92")]
    e = {r["d"]: r["value"]["P"] for r in j("processors", "limit_even.json") if r["p"] == .002}
    near = {5: 2.13, 7: 3.82}                                                                                                   # Ref. agia2026cluster, Table VIII
    R.append(row(r"even distances, circuit B, 0.2\,\%: loss of matching at $d=4$ and 6; larger than the published ones at $d=5$ and 7", [rng(e[4], 3, 4.6), rng(e[6], 5, 9.8)] + [yes(e[d] > near[d + 1], "yes" if e[d] > near[d + 1] else "no") for d in (4, 6)]))

    R.append([r"\emph{Near zero noise: matching over the best possible decoder, at odd distances in the limit $p\to0$ (Table~\ref{stab:doubtful}); before, circuit B, $Z$, $d=3$ to 7 had been looked at}", "", ""])
    limit = {({"A": "ours", "B": "stim"}[r["circuit"]], r["basis"], r["d"]): 1 / r["over matching, weights"]["best"][0] for r in j("theory", "doubtful_sets.json") if r["draws"]}         # the runs at p = 1e-6 had odds up to |J| = 6 only
    z = {**{key(r)[:2] + (r["d"],): r["value"]["P"] for r in Z}, **limit}
    exact = {("ours", "X", 3): 1018.85 / 789.98, ("stim", "X", 3): 870.80 / 627.76}
    R.append(row(r"circuit B, $Z$: $d=9$; $d=8$", [rng(z["stim", "Z", 9], 9.7, 10.7, 1), rng(z["stim", "Z", 8], 8.0, 8.9, 1)]))
    f = [(z["ours", "X", b] / {**z, **exact}["ours", "X", b - 2]) for b in (5, 7, 9)]
    R.append(row(r"circuit A, $X$, $d=3$ to 9: factor per step of two; largest deviation from their mean in \%", [span(f, 1.8, 2.3), most(100 * max(abs(q / (sum(f) / 3) - 1) for q in f), 6, 1)]))
    f = [(z["stim", "X", b] / {**z, **exact}["stim", "X", b - 2]) for b in (5, 7)]
    R.append(row(r"circuit B, $X$, $d=3$ to 7: factor per step of two", [span(f, 1.8, 2.3)]))
    far = late("limit_zero_far.json")                                                                                           # log 345, job law-zero
    far = {(r["code"], r["d"]): limit.get((r["code"], r["basis"], r["d"]), r["value"]["P"]) for r in far} if far else {}
    q = lambda c, d, lo, hi: rng(far[c, d], lo, hi, 1) if (c, d) in far else run("%s--%s" % (lim(lo, 1), lim(hi, 1)))            # noqa: E731
    R.append(row(r"from the shortest paths of the circuit, less $0.25/d$: circuit A, $d=11$; 13; circuit B, $d=11$; 13", [q("ours", 11, 27.5, 31), q("ours", 13, 62, 72), q("stim", 11, 21.5, 24.5), q("stim", 13, 46, 54)]))
    fac = lambda c, d, lo: least(far[c, d] / (far[c, d - 2] if (c, d - 2) in far else z[c, "X" if c == "ours" else "Z", d - 2]), lo) if (c, d) in far else run(r"$\ge%.2f$" % lo)              # noqa: E731
    R.append(row(r"the factor per step of two rises: $d=9$ to 11 and 11 to 13 in circuit A; the same in circuit B", [fac("ours", 11, 2.1), fac("ours", 13, 2.2), fac("stim", 11, 2.1), fac("stim", 13, 2.2)]))

    Q = late("reach_read.json")
    R.append([r"\emph{The decoder in three steps on ordinary runs, circuit B; before, its speed and its errors in short trials at $d=5$, 9 and 13}", "", ""])
    Q = {(r["p"], r["d"]): r for r in Q["points"]} if Q else {}
    if all((p, d) in Q for p in (.001, .002) for d in odd):
        near = {5: (968, 2.0e6), 7: (3474, 4.8e7), 9: (1041, 1.0e8), 11: (1672, 1.34e9)}
        dev = []
        for d, (n, m) in near.items():
            r = Q[.002, d]
            e, N = r["errors"][3], r["runs"]
            dev.append(abs(e / N - n / m) / math.sqrt((n / m) * (1 / N + 1 / m)))
        R.append(row(r"0.2\,\%, $d=5$ to 11: distance from the published rates in standard errors, largest", [below(max(dev), 3, 1)]))
        R.append(row(r"errors of correlated matching over its errors, 0.2\,\%, $d=5$, 7, 9", [rng(Q[.002, d]["errors"][1] / max(Q[.002, d]["errors"][3], 1), lo, hi) for d, lo, hi in ((5, 1.45, 1.65), (7, 1.70, 1.95), (9, 1.85, 2.25))]))
        tm = lambda p, d: sum(Q[p, d]["seconds"][k] for k in ("matching", "doubt", "asked again", "joint", "odds")) / Q[p, d]["seconds"]["correlated"]                  # noqa: E731
        R.append(row(r"mean time over that of correlated matching: 0.2\,\%, $d=9$, 11, 13; 0.1\,\%, $d=9$, 13", [most(tm(.002, 9), 1.3), most(tm(.002, 11), .9), most(tm(.002, 13), .7), most(tm(.001, 9), 1.4), most(tm(.001, 13), .8)]))
        many = [r for r in Q.values() if r["errors"][3] >= 100]
        ok = all(min(r["errors"][:3]) >= r["errors"][3] for r in many)
        R.append(row(r"no other decoder makes fewer errors in the same runs where it makes 100 or more", [yes(ok, "%d of %d" % (sum(min(r["errors"][:3]) >= r["errors"][3] for r in many), len(many)), "all")]))
    else:
        R += [row(r"0.2\,\%, $d=5$ to 11: distance from the published rates in standard errors, largest", [run("$<3$")]), row(r"errors of correlated matching over its errors, 0.2\,\%, $d=5$, 7, 9", [run("1.45--1.65"), run("1.70--1.95"), run("1.85--2.25")]),
              row(r"mean time over that of correlated matching: 0.2\,\%, $d=9$, 11, 13; 0.1\,\%, $d=9$, 13", [run(r"$\le%s$" % q) for q in ("1.3", "0.9", "0.7", "1.4", "0.8")]), row(r"no other decoder makes fewer errors in the same runs where it makes 100 or more", [run("all")])]
    # what any decoder can save, in qubits (log 346)
    q = {}
    if L:
        GU.V.savings(q)
    get = lambda c, p, n, D: [q[k] for d in D for k in ["save.%s.p%g.D%d.%s" % (c, p, d, n)] if k in q]                          # noqa: E731
    R.append([r"\emph{What any decoder can save, in \% of the qubits, circuit A; known: $D=7$, and at 0.1\,\% $D=9$ and 11}", "", ""])
    a, c, lo, hi = get("A", .1, "matching", (9, 11, 13, 15, 17)), get("A", .1, "correlated", (9, 11, 13)), get("A", .05, "matching", (9, 11, 13, 15)), get("A", .2, "matching", (9, 11, 13))
    pc = lambda X: [100 * x for x in X]                                                                                         # noqa: E731
    R.append(row(r"0.1\,\%: against matching at $D=9$ to 17; against correlated matching at $D=9$ to 13", [span(pc(a), 35, 39, 0) if len(a) >= 4 else run("35--39"), span(pc(c), 9, 15, 0) if len(c) == 3 else run("9--15")]))
    R.append(row(r"against matching from $D=9$ on: at 0.05\,\%; at 0.2\,\%", [span(pc(lo), 28, 34, 0) if len(lo) >= 3 else run("28--34"), span(pc(hi), 42, 48, 0) if len(hi) >= 2 else run("42--48")]))
    cut = next(i for i, r in enumerate(R) if r[0].startswith(r"\emph{Near zero noise"))
    REST[:] = R[cut:]
    return "expect_best", "Expected and found: the best possible decoder", R[:cut]


REST = []


def rest(v):
    """the second half of the list of best(), which would not fit on the page"""
    return "expect_zero", "Expected and found: the best possible decoder near zero noise, on ordinary runs, and in qubits", REST


def any_noise(v):
    """log 349 and 347: what matching loses at any noise, from counts (processors/trace_sites.py) and with one constant, and matching with correlations (noise_law.py), both with limit_worth.json"""
    y = late("noise_law.json")
    if y and "found" not in y:
        y = None
    F = {(r["code"], r["p"], r["d"]): r for r in y["found"]} if y else {}
    name = {"ours": "A", "stim": "B"}
    def worst(want, key="off"):
        q = [r for k, r in F.items() if want(k) and r.get(key) is not None]
        return 100 * max(abs(r[key]) for r in q) if q else None
    def cell(x, hi):
        return most(x, hi, 0 if x is None or abs(x - hi) > 1 else 1) if x is not None else run(r"$\le%d$" % hi)
    x = late("trace_sites.json")
    x = x if x and x["found"] else None
    H = {(r["code"], r["p"], r["d"]): r for r in x["found"]} if x else {}
    R = [[r"\emph{Matching: errors over those of the best possible decoder against Eq.~(\ref{eq:sites}), all from counts on the circuit; largest deviation in \%}", "", ""]]
    for c in ("ours", "stim"):
        near = [100 * abs(r["off"]) for k, r in H.items() if k[0] == c and k[2] <= 9]
        far = [100 * max(0.0, abs(r["off"]) - max(0.0, 2 * r["se"] / r["loss"] - .12)) for k, r in H.items() if k[0] == c and k[2] >= 11]                          # two standard errors count if they are larger than 12 %
        R.append(row(r"circuit %s, 0.05, 0.1 and 0.2\,\%%: $d=5$, 7, 9; $d\ge11$" % name[c], [cell(max(near) if near else None, 8), cell(max(far) if far else None, 12)]))
    R.append(row(r"root mean square of the deviations of all 33 points, in \%", [most(100 * x["rms, new"], 6, 1) if x else run(r"$\le6$")]))
    R.append(row(r"$d\ge13$: the same, against that of the shorter form below with one constant", [below(100 * x["rms, d >= 13"][0], 100 * x["rms, d >= 13"][1], 1) if x and "rms, d >= 13" in x else run("smaller")]))
    R.append(row(r"factors in front of the two counts, if they are fitted to the new points: touched; accidental", [rng(q, .7, 1.3) if x else run("0.7--1.3") for q in (x["factors, new"][:2] if x else (0, 0))]))
    R.append([r"\emph{A shorter form, $P_{\rm best}/P_{\rm M}=\varphi^t+\{[\varphi+(1-\varphi)q]^t-\varphi^t\}/q$, $q=1-e^{-mp}$, $m=89.3$ from the points known before}", "", ""])
    for c in ("ours", "stim"):
        for p in (.0005, .001, .002):
            R.append(row(r"circuit %s, %g\,\%%: $d=5$, 7, 9; $d\ge11$" % (name[c], 100 * p),
                         [cell(worst(lambda k: k[:2] == (c, p) and k[2] <= 9), 8), cell(worst(lambda k: k[:2] == (c, p) and k[2] >= 11), 20)]))
    m = [y["new fit " + c]["m"] if y and "new fit " + c in y else None for c in ("ours", "stim")]
    R.append(row(r"$m$ from the new points alone: circuit A; circuit B", [rng(x, 75, 105, 0) if x else run("75--105") for x in m]))
    R.append(row(r"the larger one of the two over the smaller one", [below(max(m) / min(m), 1.25) if all(m) else run("$<1.25$")]))
    R.append([r"\emph{Correlated matching in circuit B against $c^t$ with $c=1.167$ from the published counts at 0.2\,\%; largest deviation in \%}", "", ""])
    R.append(row(r"0.05 and 0.1\,\%: $d=5$, 7, 9; $d\ge11$", [cell(worst(lambda k: k[0] == "stim" and k[1] < .0015 and k[2] <= 9, "off correlated"), 6), cell(worst(lambda k: k[0] == "stim" and k[1] < .0015 and k[2] >= 11, "off correlated"), 12)]))
    c = [x[0] for x in y["c of each noise"].values()] if y and len(y.get("c of each noise", ())) == 3 else None
    R.append(row(r"$c$ from each of the three noise rates alone: largest less smallest", [most(max(c) - min(c), .015, 3) if c else run(r"$\le0.015$")]))
    return "expect_noise", "Expected and found: what matching loses at any noise", R


def recorded(v):
    """log 342: the exact odds of recorded runs of a processor (processors/device_odds_read.py)"""
    R, y = [], late("device_odds.json")
    G = y["groups"] if y else {}
    A, B, C = (G.get(k) for k in ("d=5 10 cycles rl odd", "d=5 10 cycles si odd", "d=7 13 cycles rl all"))
    whole = lambda g: g["odds, whole"][0]                                                                                       # noqa: E731
    R.append([r"\emph{The published test: $d=5$, 10 cycles, the 200\,000 runs with odd numbers}", "", ""])
    R.append(row(r"errors of the most likely answer: noise model learned with the runs; standard model", [rng(whole(A), 5782, 5812, 0) if A else run("5782--5812"), rng(whole(B), 6104, 6154, 0) if B else run("6104--6154")]))
    R.append([r"\emph{Beyond it: $d=7$, 13 cycles, all 100\,000 runs; eight runs had been looked at}", "", ""])
    R.append(row(r"errors of the most likely answer (matching with correlations, deposited: 2274)", [rng(whole(C), 1650, 1820, 0, "low") if C else run("1650--1820")]))
    if C:
        dep = sorted(C["deposited"].items(), key=lambda q: q[1])
        n = [k for k, (a, c) in C["pairs (only this wrong, only the other)"].items() if k != "joint" and a - c > 3 * math.sqrt(a + c)]
        R.append(row(r"no deposited decoder makes fewer errors in the same runs beyond three standard errors", [yes(not n, "%d of %d" % (len(dep) - len(n), len(dep)), "all")]))
    else:
        R.append(row(r"no deposited decoder makes fewer errors in the same runs beyond three standard errors", [run("all")]))
    s = [g["slope 1-4"][0] if g else None for g in (A, C)]
    R.append(row(r"logarithm of the measured odds per unit of $L$, $|L|$ from 1 to 4: $d=5$; $d=7$", [rng(x, .75, .97) if x is not None else run("0.75--0.97") for x in s]))
    R.append(row(r"$y/\sqrt x$ with $L$, $d=7$: $g=1$; 2; 3", [rng(C["law"][g]["y/sqrt x"][0], lo, hi, 3) if C else run("%.2f--%.2f" % (lo, hi)) for g, lo, hi in (("1", .96, 1.02), ("2", .96, 1.02), ("3", .92, 1.01))]))
    if C:
        cm = min(n for k, n in C["deposited"].items() if k.startswith("corr"))
        R.append(row(r"errors of the worst decoder behind the check with $L$ at $g=1$ over those of matching with correlations alone, $d=7$", [below(C["law"]["1"]["worst"] / cm, 1)]))
    else:
        R.append(row(r"errors of the worst decoder behind the check with $L$ at $g=1$ over those of matching with correlations alone, $d=7$", [run("$<1$")]))
    Z = (late("device_odds_second.json") or {"groups": {}})["groups"].get("d=7 13 cycles rl all")
    R.append([r"\emph{The same runs again, with wider sums; written when the first result was known}", "", ""])
    R.append(row(r"errors of the most likely answer", [rng(whole(Z), 1590, 1650, 0) if Z else run("1590--1650")]))
    Q, two = G.get("d=7 30 cycles rl all"), next((r for r in late("two_recorded.json") or [] if r["d"] == 7 and r["cycles"] == 30), None)                 # log 387
    R.append([r"\emph{Longer runs: $d=7$, 30 cycles, all 100\,000 runs; none had been looked at}", "", ""])
    R.append(row(r"errors of the most likely answer over those of Libra; over those of the ensemble of matchings", [rng(whole(Q) / Q["deposited"][n], lo, hi, 2) if Q else run("%.2f--%.2f" % (lo, hi)) for n, lo, hi in (("libra_rl", .90, .96), ("harmony_rl", .82, .89))]))
    R.append(row(r"any decoder behind the margins 9 and 1, and 9 and 3: errors of the worst one over those of matching", [rng(two["behind"][k]["worst"] / two["matching"], lo, hi, 2) if two else run("%.2f--%.2f" % (lo, hi)) for k, lo, hi in (("G9 g1", .86, .98), ("G9 g3", 1.75, 2.05))]))
    return "expect_recorded", "Expected and found: the exact odds of recorded runs", R


def taught(v):
    """log 337: networks that learn from critical runs (processors/limit_read.py on the files of law-teach-*)"""
    R, y = [], late("teach_read.json")
    N = {(r["p"], r["d"]): r["value"] for r in y if r["code"] == "ours"} if y else {}
    at = lambda name, d, p=.001: N[p, d]["net_" + name] if (p, d) in N and "net_" + name in N[p, d] else None                    # noqa: E731
    size = {}
    for d in (5, 7, 9):
        t = late("teach_%d.json" % d)
        size[d] = {a["name"]: a["runs"] for a in t["arms"]} if t else {}
    R.append([r"\emph{Circuit A, tests at 0.1\,\%; errors over those of the best possible decoder; no network had been trained}", "", ""])
    R.append(row(r"taught with the exact odds, all lessons: $d=5$; 7; 9", [most(at("odds", d), hi) if at("odds", d) else run(r"$\le%.2f$" % hi) for d, hi in ((5, 1.06), (7, 1.12), (9, 1.25))]))
    R.append(row(r"taught with right or wrong instead: excess over that of the odds, $d=7$; 9", [least((at("truth", d) - 1) / max(at("odds", d) - 1, 1e-3), 1.5) if at("odds", d) and at("truth", d) else run(r"$\ge1.50$") for d in (7, 9)]))
    R.append(row(r"taught with ordinary runs at 0.4\,\%: more errors than with 30\,000 critical runs and their odds, $d=7$; 9",
                 [yes(at("ordinary", d) > at("odds30000", d), "%.2f, %.2f" % (at("ordinary", d), at("odds30000", d))) if at("ordinary", d) and at("odds30000", d) else run("yes") for d in (7, 9)]))
    def power(d):
        q = [(n, at(a, d) - 1) for a, n in size[d].items() if a.startswith("odds") and at(a, d)]
        if len(q) < 4 or min(x for _n, x in q) <= 0:
            return None
        X, Y = [math.log(n) for n, _x in q], [math.log(x) for _n, x in q]
        mx, my = sum(X) / len(X), sum(Y) / len(Y)
        return -sum((a - mx) * (b - my) for a, b in zip(X, Y)) / sum((a - mx) ** 2 for a in X)
    R.append(row(r"the excess falls as a power of the number of lessons, 3000 to all: exponent, $d=5$; 7; 9", [rng(power(d), .25, .70) if power(d) is not None else run("0.25--0.70") for d in (5, 7, 9)]))
    pts = [(p, d) for p in (.0005, .001, .002) for d in (5, 7, 9)]
    if all(at("odds", d, p) for p, d in pts):
        k = sum(at("odds", d, p) < N[p, d]["J"] for p, d in pts)
        R.append(row(r"fewer errors than the sign of $J$ at 0.05, 0.1 and 0.2\,\%, $d=5$, 7, 9; fewer than matching with correlations at $d=9$, in \%", [yes(k == len(pts), "%d of %d" % (k, len(pts)), "all"), least(100 * (1 - at("odds", 9) / N[.001, 9]["correlated"]), 25, 0)]))
    else:
        R.append(row(r"fewer errors than the sign of $J$ at 0.05, 0.1 and 0.2\,\%, $d=5$, 7, 9; fewer than matching with correlations at $d=9$, in \%", [run("all"), run(r"$\ge25$")]))
    return "expect_taught", "Expected and found: networks taught with critical runs", R


def ties_later(v):
    """log 358: the law of the ties at the points that were computed after it had been found"""
    R = []
    y = late("tie_law_late.json") or []
    y = [r for r in y if r["d"] >= 5 and r["p"] >= .0004]
    off = lambda q: q["tie"]["loss"] / q["loss"] - 1                                                                             # noqa: E731
    done = any(r["code"] == "stim" and r["p"] == .0005 and r["d"] == 13 for r in y)
    R.append([r"\emph{Ties tell the loss, Eq.~(\ref{eq:ties}): the points that came after it was found}", "", ""])
    q = [100 * off(r["joint"]) for r in y]
    R.append(row(r"joint gap, loss from ties against loss counted: largest deviation in \%; root mean square", [most(max(map(abs, q)), 7, 1), most(math.sqrt(sum(x * x for x in q) / len(q)), 3.5, 1)] if done else [run(r"$\le7$"), run(r"$\le3.5$")]))
    near = [100 * max(0.0, abs(off(r["matching"])) - max(0.0, 2 * r["matching"]["tie"]["se"] / r["matching"]["loss"] - .12)) for r in y if r["d"] <= 9]
    far = [100 * off(r["matching"]) for r in y if r["d"] >= 11]
    R.append(row(r"matching, the same in \%: $d\le9$, largest; $d\ge11$", [most(max(near), 12, 1), span(far, -25, 0, 1)] if done else [run(r"$\le12$"), run("$-25$--0")]))
    s = {r["d"]: r["joint"]["tie"]["s2"] for r in y if r["code"] == "stim" and r["p"] == .0005}
    R.append(row(r"variance of the noise of the joint gap at the tie, circuit B, 0.05\,\%: $d=5$ to 13", [rng(s[d], lo, hi, 1) if d in s else run("%.1f--%.1f" % (lo, hi)) for d, lo, hi in ((5, 1.8, 2.2), (7, 2.6, 3.1), (9, 3.4, 4.0), (11, 4.1, 4.8), (13, 5.0, 5.8))]))
    return "expect_ties", "Expected and found: ties, at points that came after the law was found", R


def loss_lines(v):
    """log 372 and 373: the loss against the best possible decoder grows as a pure exponential of the distance; written down after the first 25 points and before those named here"""
    R, W, L = [], {(r["code"], r["p"], r["d"]): r for r in late("limit_worth.json") or []}, late("loss_law.json") or {}
    R.append([r"\emph{What decoders lose against the best possible one is a pure exponential of the distance, $\exp[\kappa(d-d_0)]$: guesses for points that came later}", "", ""])
    def at(c, p, want):                                                                                                           # noqa: E306
        r = W.get((c, p, 15))
        return [rng(r[k], lo, hi, n) if r else run("%s--%s" % (lim(lo, n), lim(hi, n))) for k, lo, hi, n in want]
    R.append(row(r"circuit A, 0.1\,\%, $d=15$: matching; sign of $J$; correlated matching; part of the way to the best that the sign of $J$ covers", at("ours", .001, (("matching", 86, 96, 0), ("joint", 2.80, 3.12, 2), ("correlated", 3.25, 3.72, 2), ("share.joint", .745, .772, 3)))))
    R.append(row(r"circuit B, 0.2\,\%, $d=15$: the same", at("stim", .002, (("matching", 39.5, 45, 1), ("joint", 2.60, 2.93, 2), ("correlated", 3.23, 3.72, 2), ("share.joint", .715, .744, 3)))))
    n = L.get("new row")
    n = n if n and len(n["d"]) == 6 else None
    R.append(row(r"circuit B, 0.05\,\%, $d=5$ to 15, matching: $\chi^2$ of the line, 4 degrees of freedom; $d_0$; $\kappa$; part of the way for the sign of $J$ from $d=11$ on",
                 [below(n["matching"]["chi2"], 9.5, 1), rng(n["matching"]["d0"], 2.25, 2.65, 2), rng(n["matching"]["kappa"], .335, .365, 3), rng(n["share of J"]["mean"], .775, .805, 3)] if n else [run("$<9.5$"), run("2.25--2.65"), run("0.335--0.365"), run("0.775--0.805")]))
    # log 401: the law of the sites with three numbers from the circuit, no run decoded, written down before these eight losses were known
    C = {("stim", .0005, 5): 2.41, ("stim", .0005, 7): 4.86, ("stim", .0005, 9): 10.12, ("stim", .0005, 11): 21.2, ("stim", .0005, 13): 42.0, ("stim", .0005, 15): 86.0, ("ours", .001, 15): 92.0, ("stim", .002, 15): 41.6}
    q = [(W[k]["matching"] / y - 1, W[k]["matching.se"] / y) for k, y in C.items() if k in W]
    worst = 100 * max([abs(a) if abs(a) > 2 * e else min(abs(a), .10) for a, e in q] or [0])
    R.append(row(r"three numbers from the circuit, no run decoded: eight losses that were not known (circuit B at 0.05\,\%, $d=5$ to 15; circuit A at 0.1\,\% and B at 0.2\,\%, $d=15$): largest deviation in per cent, if above two standard errors; root mean square",
                 [most(worst, 10, 0) if len(q) == len(C) or worst > 10 else run(r"$\le10$"), most(100 * math.sqrt(sum(math.log(1 + a) ** 2 for a, _ in q) / len(q)), 6, 1) if q else run(r"$\le6$")]))
    T = {r["d"]: r for r in late("two_read.json") or [] if r["code"] == "ours" and r["p"] == .001}
    said = {r["d"]: r for r in L.get("J over matching", []) if r["code"] == "ours" and r["p"] == .001}
    cell = [most(abs(math.log(T[d]["value"]["J/P"] / said[d]["said"])) / math.hypot(said[d]["se of ln"], T[d]["se"]["J/P"] / T[d]["value"]["J/P"]), 2, 1) if d in T and d in said else run(r"$\le2.0$") for d in (15, 17, 21, 25)]
    R.append(row(r"sign of $J$ over matching, circuit A, 0.1\,\%, $d=15$, 17, 21, 25: deviation from the two lines in standard errors", cell))
    s = L.get("si1000", {})
    R.append(row(r"SI1000, 0.15\,\%: $d_0$ of matching from $d=5$ on; the line through $d=5$, 7, 9 against $d=11$ and 15, in standard errors",
                 [rng(s["all counted"]["d0"], 2.2, 2.7, 2) if "all counted" in s else run("2.20--2.70")]
                 + [most(abs(s["said"][d]["sigma"]), 2, 1) if d in s.get("said", {}) else run(r"$\le2.0$") for d in ("11", "15")]))
    return "expect_loss", "Expected and found: the loss as an exponential of the distance", R


COUNTED = {5: (968, 130, 93), 7: (3482, 533, 332), 9: (1048, 185, 143), 11: (416, 99, 61), 13: (222, 73, 26)}      # arXiv:2612.06400, Table IX, 0.2 %: errors of its near-exact decoder; runs in which only it is right; only Tesseract


def published_ones(v):
    """log 352: the test of the most accurate published decoders; log 369: a public search decoder on critical runs"""
    R = []
    y = late("share_si1000.json")
    X = {r["d"]: r for r in y["rows"] if r["code"] == "si1000" and r["p"] == .0015 and "best over matching" in r} if y else {}
    for r in (late("share_d15.json") or {}).get("rows", []):                          # d = 15: five sets that do not meet the conditions of Sec. S5; the statements are judged by them, nothing else is claimed
        if r["d"] == 15 and "best over matching" in r:
            X.setdefault(15, r)
    R.append([r"\emph{The test of the most accurate published decoders (SI1000, 0.15\,\%, 120 cycles); errors over those of the best possible decoder}", "", ""])
    def over(d, key, lo, hi, n=2, better=None):
        return rng(X[d][key + " over the best"][0], lo, hi, n, better) if d in X and key + " over the best" in X[d] else run("%s--%s" % (lim(lo, n), lim(hi, n)))
    AQ, LI, PM = "AlphaQubit 2", "Libra", "PyMatching"
    for k in (AQ, LI):
        R.append(row(k + r", $d=3$, 5, 7", [over(d, k, .97, 1.06) for d in (3, 5, 7)]))
    R.append(row(r"$d=11$: matching; AlphaQubit 2; Libra", [over(11, PM, 10.5, 14, 1), over(11, AQ, 1.0, 1.3), over(11, LI, 1.0, 1.3)]))
    R.append(row(r"$d=15$: matching; AlphaQubit 2; Libra", [over(15, PM, 23, 40, 0), over(15, AQ, 1.1, 1.8), over(15, LI, 1.0, 1.6)]))
    R.append(row(r"matching, $d=19$; 23; AlphaQubit 2, $d=23$", [over(19, PM, 55, 110, 0), over(23, PM, 130, 300, 0), over(23, AQ, 1.1, 2.5)]))
    z = (y or {}).get("others", {})                                                   # filled by share_read.py when the jobs law-si-* and law-reach-si are in
    R.append(row(r"the law of the counts over the counted limit, $d=5$ to 15", [span(z["law of the counts"], .65, .85) if z.get("law of the counts") else run("0.65--0.85")]))
    R.append(row(r"counting on ordinary runs against the critical runs, $d=11$ and 15: difference in standard errors", [most(abs(x), 2, 1) for x in z["counting"]] if z.get("counting") else [run(r"$\le2$")] * 2))
    # log 375: the sums by chance that replace the cut sweep in this circuit (jobs law-sf-*)
    at = lambda d, way: next((q for q in X[d]["points"] if q["way"] == way and "high" in q), None) if d in X else None             # noqa: E731
    C = {d: at(d, "count") for d in (5, 7, 9, 11, 15)}
    def share(d, lo, hi, n):                                                                                                      # noqa: E306
        q = C.get(d)
        x = q["share"] if q else X[d]["best over matching"][0] if d in X and d > 15 else None
        return run("%s--%s" % (lim(lo, n), lim(hi, n))) if x is None else rng(x, lo, hi, n)
    R.append(row(r"errors of the best possible decoder over those of matching, sums by chance, $d=5$, 7, 9, 11", [share(5, .396, .412, 3), share(7, .230, .243, 3), share(9, .134, .148, 3), share(11, .079, .093, 3)]))
    R.append(row(r"the same, $d=15$, 19, 23", [share(15, .026, .037, 3), share(19, .0080, .0140, 4), share(23, .0024, .0056, 4)]))
    def high(q, m):                                                                                                               # noqa: E306
        x = q["high"][0] / q["share"] - 1
        return says(r"$<%s$" % lim(m, 2), num(x, 2 if x < 10 else 0) + (" (one run)" if q["high"][1] > .8 * q["high"][0] else ""), x < m)
    R.append(row(r"the estimate that errs to the high side less the value, over the value, $d=5$, 7; 9, 11, 15", [high(C[d], m) if C[d] else run("$<%.2f$" % m) for d, m in ((5, .06), (7, .06), (9, .2), (11, .2), (15, .2))]))
    R.append(row(r"what the longer calculation changes, over the value, $d=5$, 7, 9, 11", [below(abs(C[d]["check"][2]) / C[d]["share"], .05, 3) if C[d] and C[d]["check"] else run("$<0.05$") for d in (5, 7, 9, 11)]))
    R.append(row(r"errors of matching from the ladders over the published ones, $d=19$, 23", [rng(X[d]["scale"][0], .9, 1.1, 2) if d in X and "scale" in X[d] else run("0.90--1.10") for d in (19, 23)]))
    J = {r["d"]: r for r in (y or {}).get("tests", []) if r["way"] == "judge"}
    R.append(row(r"runs chosen by their record alone, $d=7$; 11: how often the bit is right that the odds prefer, against its expectation, in standard errors", [most(abs(J[d]["right"] - J[d]["expected"]) / J[d]["error"], 2, 1) if d in J else run(r"$\le2$") for d in (7, 11)]))
    R.append(row(r"in the same runs, the shift of $L$ toward matching that fits the outcomes best, in standard errors", [most(abs(J[d]["shift"]) / J[d]["shift.se"], 2, 1) if d in J else run(r"$\le2$") for d in (7, 11)]))
    P = (C[11] or {}).get("parts") or []
    R.append(row(r"$d=11$ with two versions of the sweep, difference in standard errors", [most(abs(P[0][1] - P[1][1]) / math.hypot(P[0][2], P[1][2]), 2, 1) if len(P) == 2 else run(r"$\le2$")]))
    q = dict((late("loss_law.json") or {}).get("si1000", {}).get("said by four", {}))
    line = (late("loss_law.json") or {}).get("si1000", {}).get("first four")
    if 15 in X and line and "15" not in q:
        (a, b), C2, (x, e) = line["b"], line["C"], X[15]["PyMatching over the best"]
        q["15"] = {"sigma": (math.log(x) - 15 * a - b) / math.sqrt((e / x) ** 2 + 225 * C2[0][0] + 30 * C2[0][1] + C2[1][1])}
    R.append(row(r"an exponential through $d=5$, 7, 9 and 11 against $d=15$, 19 and 23, in standard errors", [most(abs(q[d]["sigma"]), 2, 1) if d in q else run(r"$\le2.0$") for d in ("15", "19", "23")]))
    # log 391: what the exponential through the four shorter distances says of the published decoders farther out
    R.append(row(r"from this exponential, $d=15$: Libra; AlphaQubit 2; $d=19$ and 23, within two standard errors: Libra; AlphaQubit 2", [over(15, LI, 1.2, 1.7), over(15, AQ, 1.35, 1.9), run("$>1.25$"), run("$>1.50$")]))
    # log 392: a plain count of the errors of a decoder that uses the odds and answers every run (jobs law-sf-21 to -23, processors/count_read.py)
    c = next((r for r in (late("count_first.json") or {}).get("rows", []) if r["d"] == 11), None)                                # the first three files alone, for which these lines were written
    R.append(row(r"a decoder that uses the odds in the doubtful runs and answers every run, $d=11$, its counted errors for one round: over those of AlphaQubit 2; of Libra; of the best possible decoder",
                 [rng(c["over " + k][0], lo, hi, 2) if c else run("%s--%s" % (lim(lo, 2), lim(hi, 2))) for k, lo, hi in ((AQ, .8, .95), (LI, .8, .95), ("the best", 1.0, 1.12))]))
    R.append(row(r"in the same runs: how often $L$ prefers the right answer against its expectation, in standard errors; the shift of $L$ toward matching that fits best; errors of matching over the published ones",
                 [most(abs(c["prefers"] - c["expected"]) / c["expected.se"], 2, 1), below(c["shift"][0], .12, 2), rng(c["scale"][0], .97, 1.03, 2)] if c else [run(r"$\le2.0$"), run("$<0.12$"), run("0.97--1.03")]))
    # log 397: two checks with the margins 13 and 1, 2, 3 in the same runs
    b = (c or {}).get("two checks", {}).get("G13")
    for k, name, lo, hi in (("worst", "worst decoder", .85, 1.10), ("all-knowing", "all-knowing decoder", .85, 1.20)):
        R.append(row(r"in the same runs, two checks with $G=13$ and $g=1$, 2, 3: errors of the %s over what the law of the two prices says" % name,
                     [rng(b["g%d %s over the law" % (g, k)][0], lo, hi, 2) if b else run("%s--%s" % (lim(lo, 2), lim(hi, 2))) for g in (1, 2, 3)]))
    R.append(row(r"in the same runs, the worst decoder behind the margins 13 and 3 over matching", [rng(b["g3 worst over matching"][0], .60, .85, 2) if b else run("0.60--0.85")]))
    # log 410: the same count with more runs, all files together
    c = next((r for r in (late("count_si1000.json") or {}).get("rows", []) if r["d"] == 11 and r["runs"] > 2400000), None)
    b, new = (c or {}).get("two checks", {}).get("G13"), [r["sigma"] for r in (late("count_control.json") or {}).get("rows", []) if r["from"] == "judge" and r["file"] not in ("law-sf-21", "law-sf-22", "law-sf-23", "law-sf-11")]
    R.append(row(r"more runs of this kind, all together: errors of the decoder with the odds over those of AlphaQubit 2; of Libra; both below one by so many standard errors", [rng(c["over " + k][0], .83, .93, 2) if c else run("0.83--0.93") for k in (AQ, LI)]
                 + [least(min((1 - c["over " + k][0]) / c["over " + k][1] for k in (AQ, LI)), 3, 1) if c else run(r"$\ge3$")]))
    R.append(row(r"there: matching against its published rate, every new file, largest deviation in standard errors; all together", [most(max(abs(x) for x in new), 2.5, 1) if c and new else run(r"$\le2.5$"), rng(c["scale"][0], .98, 1.02, 2) if c else run("0.98--1.02")]))
    R.append(row(r"there: how often $L$ prefers the right answer, in standard errors; the worst decoder behind the margins 13 and 3 over matching", [most(abs(c["prefers"] - c["expected"]) / c["expected.se"], 2.5, 1) if c else run(r"$\le2.5$"), rng(b["g3 worst over matching"][0], .74, .82, 2) if b else run("0.74--0.82")]))
    # a public program that searches for the most likely faults, judged on the drawn runs (log 369, jobs law-tess-*, processors/search_read.py)
    y = late("search_read.json")
    Q = {(r["code"], r["p"], r["d"]): r["over the best"] for r in y["rows"]} if y else {}
    LONG, SHORT = "tesseract-long-beam", "tesseract-short-beam"
    R.append([r"\emph{Tesseract, a search for the most likely faults, on critical runs: errors over those of the best possible decoder; long beam unless the line says otherwise}", "", ""])
    def tess(c, p, want):                                                                                                        # noqa: E306
        return [rng(Q[c, p, d][LONG][0], lo, hi, 3) if (c, p, d) in Q else run("%s--%s" % (lim(lo, 2), lim(hi, 2))) for d, lo, hi in want]
    R.append(row(r"circuit B, 0.2\,\%, $d=5$ to 13", tess("stim", .002, ((5, 1.02, 1.06), (7, 1.04, 1.09), (9, 1.04, 1.11), (11, 1.05, 1.14), (13, 1.06, 1.25)))))
    R.append(row(r"circuit A, 0.1\,\%, $d=5$ to 13", tess("ours", .001, ((5, 1.02, 1.07), (7, 1.03, 1.11), (9, 1.03, 1.11), (11, 1.05, 1.20), (13, 1.05, 1.20)))))
    if Q and all(k in Q for k in ([("stim", .002, d) for d in (5, 7, 9, 11, 13)] + [("ours", .001, d) for d in (5, 7, 9, 11, 13)])):
        lines = {}
        for c, p, d in Q:
            lines.setdefault((c, p), []).append(d)
        up = [Q[c, p, b][LONG][0] > Q[c, p, a][LONG][0] for (c, p), D in lines.items() for a, b in zip(sorted(D), sorted(D)[1:])]
        R.append(row(r"it grows with the distance in every row, from one distance to the next; largest value of all", [yes(all(up), "%d of %d" % (sum(up), len(up))), below(max(q[LONG][0] for q in Q.values()), 1.25)]))
        z = {k: (q[SHORT][0] - q[LONG][0]) / math.hypot(q[SHORT][1], q[LONG][1]) for k, q in Q.items() if SHORT in q}
        R.append(row(r"short beam less long beam, in standard errors, smallest; worse at $d\ge11$", [least(min(z.values()), -2, 1), yes(all(x > 0 for k, x in z.items() if k[2] >= 11), "%d of %d" % (sum(x > 0 for k, x in z.items() if k[2] >= 11), sum(k[2] >= 11 for k in z)))]))
        R.append(row(r"part of the quotient from runs with $|J|>4$, largest", [below(max(q[LONG][3] for q in Q.values()), .03, 3)]))
        off = [(Q["stim", .002, d][LONG][0] - 1 - (a - b) / n) / math.hypot(Q["stim", .002, d][LONG][1], math.sqrt(a + b) / n) for d, (n, a, b) in COUNTED.items()]
        R.append(row(r"against the counts of Ref.~\cite{agia2026cluster}, circuit B, 0.2\,\%: largest difference in standard errors", [most(max(abs(x) for x in off), 2, 1)]))
    else:
        R.append(row(r"it grows with the distance in every row, from one distance to the next; largest value of all", [run("yes"), run("$<1.25$")]))
        R.append(row(r"short beam less long beam, in standard errors, smallest; worse at $d\ge11$", [run(r"$\ge-2$"), run("yes")]))
        R.append(row(r"part of the quotient from runs with $|J|>4$, largest", [run("$<0.03$")]))
        R.append(row(r"against the counts of Ref.~\cite{agia2026cluster}, circuit B, 0.2\,\%: largest difference in standard errors", [run(r"$\le2$")]))
    z = [r for r in (y or {}).get("rows", []) if "sign of J found" in r.get("common", {})]                                       # log 384, jobs law-tess-c1 to -c3: new runs with 4 < |J| <= 6, all with their odds
    a = [r for r in (y or {}).get("rows", []) if "far" in r and r["d"] >= 11]
    top = max((r["common"]["over the best"][LONG][0] for r in z), default=0.0)                                                   # a limit that is passed at one point is passed, whatever the others say
    R.append(row(r"new runs with $4<|J|\le6$, each with its odds, twelve points: errors that the search shares with the sign of $J$ add at most; the whole part from $|J|>4$ at $d\ge11$, largest", [
        below(top, .01, 3) if len(z) == 12 or top >= .01 else run("$<0.01$"), below(max(r["over the best"][LONG][3] for r in a), .04, 3) if len(z) == 12 else run("$<0.04$")]))
    R.append(row(r"what the sign of $J$ loses there against Table~\ref{stab:limit}, largest difference in standard errors (those that the table expects for so many runs, because at two points no such error was seen)", [
        most(max(abs(r["common"]["sign of J found"][0] - w) / math.sqrt(.81 * w * r["common"]["one"]) for r in z for w in [r["common"]["sign of J"]["4 to 6"]]), 2.5, 1)] if len(z) == 12 else [run(r"$\le2.5$")]))   # .81: squares over sum of the costs of the 66 errors seen
    A = [r for r in (y or {}).get("lines", []) if (r["code"], r["p"]) == ("stim", .002)]
    R.append(row(r"its logarithm is a straight line in the distance; slope in circuit B at 0.2\,\%, five distances", [rng(A[0]["kappa"], .003, .012, 4) if A and len(A[0]["distances"]) == 5 else run("0.003--0.012")]))
    return "expect_published", "Expected and found: the most accurate published decoders", R


def newest(v):
    """log 364 (how the errors fall with the distance) and 365 (two checks at larger distances)"""
    R = []
    # the distance
    y = late("distance_law.json") or {}
    B = {r["p"]: r for r in y.get("levels", []) if r["code"] == "stim"}
    two = [B[p] for p in (.0005, .001) if p in B]
    R.append([r"\emph{How the errors of matching fall with the distance, Eq.~(\ref{eq:distance}); circuit B, exact draws, $d\ge7$}", "", ""])
    R.append(row(r"$\chi^2$ per degree of freedom with the power 3/2 at 0.05; 0.1\,\%", [most(B[p]["law"]["chi2"] / B[p]["law"]["dof"], 2) if p in B else run(r"$\le2$") for p in (.0005, .001)]))
    if len(two) == 2:
        c = [sum(r["chi2 with 1, 3/2, 2"][i] for r in two) for i in range(3)]
        w = [(r["free"]["a"], r["free"]["a.se"]) for r in two]
        a = sum(x / e ** 2 for x, e in w) / sum(1 / e ** 2 for _x, e in w)
        R.append(row(r"the powers 1 and 2 are worse; power left free, mean of both noise levels", [yes(min(c[0], c[2]) > c[1], "%.0f, %.0f, %.0f" % tuple(c)), rng(a, 1.2, 1.9)]))
        off = []
        for p, D in ((.0005, (21, 25)), (.001, (21, 25, 31))):
            for d in D:
                e, i = y["expected"]["stim %g" % p][str(d)], B[p]["d"].index(d)
                off.append(abs(math.log(e["P"]) - B[p]["lnP"][i]) / math.hypot(e["se.lnP"], B[p]["se"][i]))
        R.append(row(r"$P$ told from distances up to 17 against the draws at $d=21$, 25 and 31: largest difference in standard errors", [most(max(off), 2.5, 1)]))
        far = [abs(x["ratio"] - 1) for r in two for x in r["law from 7 to 13"].values()]
        R.append(row(r"the law from $d=7$ to 13 against all larger distances: largest difference in \%", [most(100 * max(far), 10, 1)]))
    else:
        R.append(row(r"the powers 1 and 2 are worse; power left free, mean of both noise levels", [run("yes"), run("1.2--1.9")]))
        R.append(row(r"$P$ told from distances up to 17 against the draws at $d=21$, 25 and 31: largest difference in standard errors", [run(r"$\le2.5$")]))
        R.append(row(r"the law from $d=7$ to 13 against all larger distances: largest difference in \%", [run(r"$\le10$")]))
    y = late("free_law.json")
    if y:
        K, names = y["kinds"], ("sheet", "tilted", "block")
        R.append([r"\emph{Three simpler memories; $n$: directions in which a line of faults can be moved; power $n-\frac12$}", "", ""])
        R.append(row(r"$\chi^2$ per degree of freedom, repetition code with $d$ rounds ($n=1$); rotated code, perfect measurements ($n=1$); rotated code with $d$ rounds ($n=2$)", [most(K[k]["chi2"][1] / K[k]["dof"], 2) for k in names]))
        R.append(row(r"$\chi^2$ with a power larger or smaller by one half, less that of $n-\frac12$, the smaller of the two", [least(min(K[k]["chi2"][0], K[k]["chi2"][2]) - K[k]["chi2"][1], 9, 0) for k in names]))
        R.append(row(r"power left free, $n=1$: standard errors above $-1$", [least((K[k]["free"] + 1) / K[k]["free.se"], 5, 0) for k in names[:2]]))
    # two checks at larger distances (jobs law-two-a, -b and -g, two_read.py)
    Y = {(r["code"], r["p"], r["d"]): r["value"] for r in late("two_read.json") or []}
    N = {(r["p"], r["d"]): r["value"] for r in late("two_nets.json") or []}
    R.append([r"\emph{Behind both checks, $|D|\le9$ and $|J|\le3$, at larger distances: errors over those of matching}", "", ""])
    def worst(c, p, want, n=3):                                                                                                  # noqa: E306
        return [rng(Y[c, p, d]["G9 g3 worst"], lo, hi, n) if (c, p, d) in Y else run("%s--%s" % (lim(lo, n), lim(hi, n))) for d, lo, hi in want]
    R.append(row(r"worst decoder, circuit A, 0.1\,\%: $d=15$; 17; 21; 25", worst("ours", .001, ((15, .130, .175), (17, .080, .110), (21, .034, .052), (25, .019, .032)))))
    R.append(row(r"the same at 0.05\,\%: $d=17$; 21; 25", worst("ours", .0005, ((17, .058, .084), (21, .025, .038), (25, .016, .025)))))
    R.append(row(r"circuit B, 0.1\,\%: $d=15$; 17; 21", worst("stim", .001, ((15, .155, .220), (17, .090, .140), (21, .035, .065)))))
    q = [Y["ours", p, d]["G9 g3 best"] for p, d in ((.001, 15), (.001, 17), (.001, 21), (.001, 25), (.0005, 17), (.0005, 21), (.0005, 25)) if ("ours", p, d) in Y]
    R.append(row(r"all-knowing decoder, circuit A, all distances from 15 on", [span(q, .012, .022, 3) if len(q) == 7 else run("0.012--0.022")]))
    late_ = {k: Y[k] for k in [("stim", .0005, d) for d in (5, 7, 9, 11, 13, 15)] + [("stim", .002, 15)] if k in Y}                  # points that came after the sum of the two prices was seen
    over = lambda x, kind, s, G, g: x["G%d g%d %s" % (G, g, kind)] / (math.exp(s * g / 2) * x["J/P"] + math.exp(-G / 2))           # noqa: E731
    head = [r"\emph{The two prices add up, Eq.~(\ref{M-eq:add}): measured errors over this sum at points that came later, circuit B at 0.05\,\%, $d=5$ to 15, and at 0.2\,\%, $d=15$}", "", ""]
    if len(late_) == 7:
        both = [row(r"margins 9 and 3: worst decoder; all-knowing decoder; sign of $J$", [span([over(x, "worst", 1, 9, 3) for x in late_.values()], .88, 1.08, 2), span([over(x, "best", -1, 9, 3) for x in late_.values()], .80, 1.25, 2), span([over(x, "sign", 0, 9, 3) for x in late_.values()], .90, 1.22, 2)]),
                row(r"worst decoder, $d\ge9$, margins $G=6$, 8, 9 and $g=1$ to 4", [span([over(x, "worst", 1, G, g) for k, x in late_.items() if k[2] >= 9 for G in (6, 8, 9) for g in (1, 2, 3, 4)], .75, 1.20, 2)])]
    else:
        both = [row(r"margins 9 and 3: worst decoder; all-knowing decoder; sign of $J$", [run("0.88--1.08"), run("0.80--1.25"), run("0.90--1.22")]), row(r"worst decoder, $d\ge9$, margins $G=6$, 8, 9 and $g=1$ to 4", [run("0.75--1.20")])]
    z = Y.get(("ours", .001, 21))
    R.append(row(r"$d=21$, 0.1\,\%, A: correlated matching over the all-knowing decoder; matching over the worst one", [most(z["G9 g3 correlated"] / z["G9 g3 best"], 1.3), least(1 / z["G9 g3 worst"], 20, 1)] if z else [run(r"$\le1.30$"), run(r"$\ge20$")]))
    if (.001, 21) in N:
        w = {n: {d: N[.001, d]["G9 g3 " + n] for d in (13, 15, 17, 21) if (.001, d) in N} for n in ("fast", "accurate")}
        fall = all(a > b for x in w.values() for a, b in zip([x[d] for d in sorted(x)], [x[d] for d in sorted(x)][1:]))
        R.append(row(r"there: Fast; Accurate; both fall with the distance from $d=13$ on", [below(w["fast"][21], .045, 3), below(w["accurate"][21], .045, 3), yes(fall, "yes" if fall else "no")]))
    else:
        R.append(row(r"there: Fast; Accurate; both fall with the distance from $d=13$ on", [run("$<0.045$"), run("$<0.045$"), run("yes")]))
    R += [head] + both
    return "expect_newest", "Expected and found: how the errors fall with the distance, and two checks at larger distances", R


def joint(v):
    """log 402 and 403: the outcome of a joint measurement of two logical qubits (joint_measurement.py, joint_read.py)"""
    y = late("joint_read.json") or []
    one = {(r["what"], r["p"], r["d"]): r for r in y if "both" not in r}
    two = {r["d"]: r["both"] for r in y if "both" in r and r["p"] == .001}
    D, at = (5, 7, 9, 11), lambda r, k, g=3.0: r[k][r["margins"].index(g)]                                                        # noqa: E731
    out, mem = {d: one.get(("outcome", .001, d)) for d in D}, {d: one.get(("memory", .001, d)) for d in D}
    R = [[r"\emph{The outcome of a joint measurement by lattice surgery, noise 0.1\,\%, circuit B, critical runs}", "", ""]]
    R.append(row(r"$\sqrt{WB}/P$ against that of a memory of the same distance, largest difference at $g=1$, 2, 3; $d=5$; 7; 9; 11", [most(max(abs(at(out[d], "mean", g) - at(mem[d], "mean", g)) for g in (1.0, 2.0, 3.0)), .05, 3) if out[d] and mem[d] else run(r"$\le0.05$") for d in D]))
    R.append(row(r"$g=3$: worst decoder over matching; $d=7$; 9; 11", [rng(at(out[d], "W/P"), 3.6, 4.8) if out[d] else run("3.6--4.8") for d in D[1:]]))
    R.append(row(r"$g=3$: matching over the all-knowing decoder; $d=7$; 9; 11", [rng(at(out[d], "P/B"), 4.0, 5.6) if out[d] else run("4.0--5.6") for d in D[1:]]))
    R.append(row(r"wrong outcomes over wrong bits of a memory of $d$ rounds; $d=5$; 7; 9; 11", [rng(out[d]["P"] / mem[d]["P"], 1.5, 6) if out[d] and mem[d] else run("1.5--6") for d in D]))
    c = [abs(r["counted"]["sigma"]) for r in y if "counted" in r]
    R.append(row(r"drawn and counted error rates of matching, largest difference in standard errors", [most(max(c), 3, 1) if c else run(r"$\le3$")]))
    R.append(row(r"behind both checks, $|D|\le9$ and $|J|\le3$: worst decoder over matching; $d=7$; 9; 11", [rng(two[d]["worst"][two[d]["margins"].index(3)][0], lo, hi) if d in two else run("%s--%s" % (lim(lo, 2), lim(hi, 2))) for d, lo, hi in ((7, 1.15, 1.50), (9, .68, .90), (11, .38, .54))]))
    x = [two[d]["correlated"][two[d]["margins"].index(3)][0] for d in D if d in two]
    R.append(row(r"there: correlated matching below matching, and less at every larger distance", [yes(max(x) < 1 and all(a > b for a, b in zip(x, x[1:])), ", ".join("%.2f" % z for z in x)) if len(x) > 2 else run("yes")]))
    return "expect_joint", "Expected and found: an operation between two logical qubits", R


def present(v):
    """log 411: one check and two checks at the noise of present machines (now_count.py, now_read.py)"""
    X = late("now_read.json") or []
    if not X:
        return "expect_present", "", []
    AB, S = [r for r in X if r["code"] != "si1000"], [r for r in X if r["code"] == "si1000"]
    far, rule = [r for r in X if r["d"] >= 7], lambda r: r["rule"]["2"][0]                                                       # noqa: E731
    low = [r["worst"]["2"] for r in j("processors", "rule_margin.json") if r["from"] == "drawn" and r["G"] == 9 and r["d"] >= 7 and r["g0"] <= 3]
    R = [[r"\emph{One check and two checks at the noise of present machines, 0.2 to 0.5\,\%, ordinary simulated runs; written after two short tries}", "", ""]]
    R.append(row(r"margins 9 and 3: sum of the two prices over the count, circuits A and B, $d\ge9$, from 0.3\,\% on; SI1000", [span([r["sum over two 3"][0] for r in AB if r["d"] >= 9 and r["p"] >= .003], .90, 1.10), span([r["sum over two 3"][0] for r in S], 1.05, 1.25)]))
    half = min(r["two 3"][0] for r in X if r["p"] == .005)
    at13 = [r["two 3"][0] for r in AB if r["code"] == "stim" and r["d"] == 13 and r["p"] == .003]
    R.append(row(r"margins 9 and 3: worst decoder over matching at 0.5\,\%, smallest; circuit B, 0.3\,\%, $d=13$", [says(r"$>1$", num(half, 2), half > 1, half <= 1), rng(at13[0], .85, 1.05, better="low") if at13 else run("0.85--1.05")]))
    R.append(row(r"margins 9 and 1: worst decoder over matching, $d\ge7$, largest", [below(max(r["two 1"][0] for r in far), 1)]))
    R.append(row(r"odds of $r^2$: worst decoder over matching, $d\ge7$; drawn runs with $d\ge7$ and $g_0\le3$", [span([rule(r) for r in far], .80, 1.05, good="low"), span(low, .80, 1.05)]))
    R.append(row(r"one check, $g=3$: $\sqrt{WB}/P$, every point", [span([r["root"][0] for r in X], .85, 1.0)]))
    return "expect_present", "Expected and found: the noise of present machines", R


def yardstick(v):
    """log 415: the rule with correlated matching as the yardstick and the odds from all explanations as the judge (rule_any.py)"""
    X = late("rule_any.json") or []
    if not X:
        return "expect_yardstick", "", []
    C, Q = [r for r in X if r["from"] == "recorded"], [r for r in X if r["from"] == "drawn" and r["d"] >= 7]
    R = [[r"\emph{Two checks with the odds as the inner judge, the worst decoder heard up to the margin at which the sum says that it breaks even with correlated matching}", "", ""]]
    R.append(row(r"recorded runs of the larger processor of 2024, four sets, one of them with two noise models: worst decoder over correlated matching; all-knowing decoder over the odds", [span([r["worst over correlated"][0] for r in C], .88, 1.03), span([r["all-knowing over judge"][0] for r in C], .60, .85)]))
    R.append(row(r"drawn runs, $d\ge7$: worst decoder over correlated matching", [span([r["worst over correlated"][0] for r in Q], .85, 1.10, 2, good="low")]))
    one = lambda c: ((c or {}).get("two checks with the odds") or {}).get("G13")                                                 # noqa: E731
    a = one(next((r for r in (late("count_first.json") or {}).get("rows", []) if r["d"] == 11), None))                           # log 419: the first three files of the plain count, then all of them
    b = one(next((r for r in (late("count_si1000.json") or {}).get("rows", []) if r["d"] == 11 and r["runs"] > 2400000), None))
    for x, name in ((a, r"plain count on the test of the published decoders, $d=11$, 2\,354\,000 runs: worst decoder behind the margins 13 and 1 over correlated matching at its published rate; at the margin of break-even"),
                    (b, r"the same with more runs, all together; at the margin 1 below one by so many standard errors")):
        q = [rng(x[k]["over the yardstick"][0], lo, hi, 2, "low") if x else run("%s--%s" % (lim(lo, 2), lim(hi, 2))) for k, lo, hi in (("g1", .78, .92), ("break-even", .92, 1.05))]
        R.append(row(name, q + ([least((1 - x["g1"]["over the yardstick"][0]) / x["g1"]["over the yardstick"][1], 4, 1) if x else run(r"$\ge4$")] if name.startswith("the same") else [])))
    y = {r["d"]: r for r in (late("rule_any_failures.json") or {}).get("rows", [])}                                               # log 421: the same test from the failures of matching
    if y and a:
        R.append(row(r"the same test from the failures of matching, $G=9$, margin of break-even, $d=5$, 7, 9 and 11: worst decoder over correlated matching", [rng(y[d]["G9"]["worst over correlated"][0], .90, 1.02, 2, "low") for d in (5, 7, 9, 11)]))
        p, q = y[11]["G13"]["g1 over matching"], a["g1"]["over matching"]
        R.append(row(r"at $d=11$ with the margins 13 and 1, worst decoder over matching: from the failures against the plain count, in standard errors", [most(abs(p[0] - q[0]) / math.hypot(p[1], q[1]), 2, 1)]))
    return "expect_yardstick", "Expected and found: a harder yardstick for two checks", R


def learned(v):
    """not in the paper: noise learned from the events of a processor (log 357) and what its sensors read (log 362)"""
    R, y = [], late("readings_read.json") or {}
    g = y.get("guesses", {})
    at = lambda k: g[k]["value"] if k in g else None                                                                             # noqa: E731
    def num_or(x, lo, hi, n, better=None):                                                                                       # noqa: E306
        return rng(x, lo, hi, n, better) if x is not None else run("%s--%s" % (lim(lo, n), lim(hi, n)))
    R.append([r"\emph{Recorded runs, exact odds with a noise model and with readings of the sensors learned from the other runs}", "", ""])
    R.append(row(r"errors at $d=5$, 10 cycles, 200\,000 runs: with the readings; without them", [num_or(at("EV1"), 5330, 5580, 0, "low"), num_or(at("EV2"), 5430, 5660, 0, "low")]))
    R.append(row(r"part of the errors that the readings save there", [num_or(at("EV3"), .01, .03, 3, "high")]))
    R.append(row(r"errors there, mean of the odds with those of the owners' model", [num_or(at("EV4"), 5300, 5480, 0, "low")]))
    R.append(row(r"experiments of eight with fewer errors than with the owners' model", [least(at("EV5"), 7, 0) if "EV5" in g else run(r"$\ge7$")]))
    R.append(row(r"errors at $d=7$, 100\,000 runs each: 13; 10 cycles", [num_or(at("EV6"), 1440, 1580, 0, "low"), num_or(at("EV7"), 1030, 1150, 0, "low")]))
    R.append(row(r"the same: 30; 50 cycles", [num_or(at("EV8 30"), 4150, 4600, 0, "low"), num_or(at("EV8 50"), 6050, 6650, 0, "low")]))
    R.append(row(r"errors for a cycle in \%, from 10, 30 and 50 cycles, $d=7$", [num_or(at("EV9"), .135, .147, 3, "low")]))
    y = late("device_learn.json")
    G, say = (y["groups"], y["guesses"]) if y else ({}, {})
    whole = lambda k: G[k]["errors, whole"][0] if k in G else None                                                             # noqa: E731
    def num_or(x, lo, hi, n, better=None):
        return rng(x, lo, hi, n, better) if x is not None else run("%s--%s" % (lim(lo, n), lim(hi, n)))
    R.append([r"\emph{Recorded runs, exact odds with a noise model learned from their events}", "", ""])
    R.append(row(r"errors: $d=7$, 13 cycles, 100\,000 runs; $d=5$, 10 cycles, 200\,000 runs", [num_or(whole("d=7 13 cycles"), 1420, 1530, 0, "low"), num_or(whole("d=5 10 cycles"), 5330, 5530, 0, "low")]))
    x = G["d=7 30 cycles"]["ratio"]["ratio"] if "d=7 30 cycles" in G else None
    R.append(row(r"$d=7$, 30 cycles: errors over those of the deposited ensemble Libra", [num_or(x, .78, .85, 2, "low")]))
    x = say["LO4"]["per cent for a cycle"][0] if "LO4" in say else None
    R.append(row(r"$d=7$: errors for a cycle in \%", [below(x, .143, 3) if x is not None else run("$<0.143$")]))
    x = say["LO5"]["slope"][0] if "LO5" in say else None
    R.append(row(r"logarithm of the measured odds per unit of $L$, $|L|$ from 1 to 4, $d=7$", [num_or(x, .90, 1.02, 2)]))
    x = say["LO6"]["spread"] if "LO6" in say else None
    R.append(row(r"limits told by the failures of the deposited decoders: largest less smallest over their mean", [most(x, .08) if x is not None else run(r"$\le0.08$")]))
    z = late("start_compare.json") or {}                                               # start_compare.py: the fit from the standard model against the fit from the owners' model
    for t, k, hi, n in ((r"the fit starts from the standard model instead of the owners' model: errors at $d=5$, difference in \%", "LO7", 1.0, 1), (r"the same at $d=7$, 13 cycles, on the runs of both", "LO8", 2.0, 1)):
        R.append(row(t, [below(abs(z[k]["difference in %"]), hi, n) if k in z else run("$<%g$" % hi)]))
    y = late("tie_device_own.json")
    if y:
        q = [100 * abs(r["J"]["loss"] / r["J"]["counted"] - 1) for r in y["sets"].values()]
        R.append(row(r"processor with learned noise, joint gap: largest deviation in \%", [most(max(q), 8, 1)]))
        q = [abs(r["gain"] - r["law"]) for r in y["pairs"].values()] if y.get("pairs") else []
        R.append(row(r"there, mean of the exact odds of two noise models: errors over the geometric mean less $e^{-v/32}$, largest", [most(max(q), .02, 3) if q else run(r"$\le0.02$")]))
    else:
        R.append(row(r"processor with learned noise, joint gap: largest deviation in \%", [run(r"$\le8$")]))
        R.append(row(r"there, mean of the exact odds of two noise models: errors over the geometric mean less $e^{-v/32}$, largest", [run(r"$\le0.02$")]))
    return "expect_learned", "Expected and found: noise and readings of the sensors learned from recorded runs", R


def write(name, caption, rows):
    note = " Several values stand in the order of the first column; bold: outside of what was written; $\\dagger$: outside on the favorable side."
    t = [r"\begin{table}[tbp]", r"\caption{\label{stab:%s}%s.%s}" % (name, caption, note), r"\footnotesize", r"\begin{ruledtabular}",
         r"\begin{tabular}{lll}", r"quantity & expected & found \\", r"\colrule"]
    cell = lambda x, w: r"\cell{%s\textwidth}{%s}" % (w, x)                                                          # noqa: E731
    first = True
    for r in rows:
        if r[1] == "" and r[2] == "":
            t.append(("" if first else r"\colrule ") + r"\multicolumn{3}{l}{\cell{0.96\textwidth}{%s}} \\[1pt]" % r[0])
        else:
            t.append(" & ".join(cell(x, w) for x, w in zip(r, ("0.52", "0.20", "0.21"))) + r" \\[1pt]")
        first = False
    t += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}", ""]
    open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n").write("\n".join(t))


def main():
    os.makedirs(OUT, exist_ok=True)
    v = GU.V.values()
    parts = []
    away, elsewhere = (learned, taught, front), {a: 0 for a in ("all", "held", "good_side", "open")}                                 # questions that this paper does not treat: counted apart
    for part in (law, test, strips, shape, draws, squares, more_squares, drawn, best, rest, any_noise, recorded, ties_later, loss_lines, published_ones, newest, joint, present, yardstick, seven, alike, check, running) + away:
        before = dict(COUNT)
        name, caption, rows = part(v)
        if not rows:
            print("%-13s waits for its data" % name)
            continue
        cut = next((i for i, r in enumerate(rows) if name == "expect_published" and r[1] == "" and "Tesseract, a search" in r[0]), None)            # too long for one page: the search program gets its own table
        write(name, caption, rows[:cut])
        if cut:
            write("expect_search", "Expected and found: a public search program for the most likely faults", rows[cut:])
        k = {a: COUNT[a] - before[a] for a in ("all", "held", "good_side", "open")}
        if part in away:
            for a in elsewhere:
                elsewhere[a] += k[a]
                COUNT[a] -= k[a]
            before = {a: before[a] - k[a] for a in elsewhere}
        elif k["all"]:
            parts.append((caption.replace("Expected and found: ", ""), k))
        print("%-13s %2d rows; %3d statements, %3d held, %2d outside on the favorable side, %2d open%s" % ((name, len(rows)) + tuple(k[a] for a in ("all", "held", "good_side", "open")) + (" (not in the paper)" if part in away else "",)))
        for r in rows:
            print("    ", " | ".join(r))
    COUNT["failed"] = COUNT["all"] - COUNT["held"] - COUNT["open"]
    for a in elsewhere:
        COUNT["elsewhere." + a] = elsewhere[a]
    COUNT["elsewhere.failed"] = elsewhere["all"] - elsewhere["held"] - elsewhere["open"]
    late_ones = any(k["open"] for _c, k in parts)
    t = [r"\begin{table}[tbp]", r"\caption{\label{stab:expect}Statements that were written down before the run or the reading that they speak of. A statement names a number and its limits; a program compares them. "
         r"``Better'': outside of the limits on the favorable side. The full list, with every limit and every value, is the file \texttt{expected\_and\_found.pdf} of the public record. It also holds the statements about questions that this paper does not treat.}", r"\footnotesize", r"\begin{ruledtabular}",
         r"\begin{tabular}{lrrrr%s}" % ("r" if late_ones else ""), r"subject & statements & held & better & did not hold%s \\" % (" & open" if late_ones else ""), r"\colrule"]
    for c, k in parts + [("together", COUNT)]:
        n = [k["all"], k["held"], k["good_side"], k["all"] - k["held"] - k["good_side"] - k["open"]] + ([k["open"]] if late_ones else [])
        t.append((r"\colrule " if c == "together" else "") + " & ".join([c] + ["%d" % x for x in n]) + r" \\")
    t += [r"\end{tabular}", r"\end{ruledtabular}", r"\end{table}", ""]
    open(os.path.join(OUT, "expect_summary.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(t))
    json.dump(COUNT, open(os.path.join(HERE, "expectations.json"), "w", encoding="utf-8"), indent=1)
    print(COUNT)


if __name__ == "__main__":
    main()
