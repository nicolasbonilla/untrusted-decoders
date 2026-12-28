"""fig_test.py -- the law on processors: (a) odds in open runs against odds at the edge of the margin; (b) one curve for all machines, among runs that are alike; (c) one slope for any length; (d) long experiments from short ones"""
import math
import sys

import numpy as np

from style import *

fig = plt.figure(figsize=(COL2, 2.75))
a = fig.add_axes((0.050, 0.14, 0.285, 0.80))
r2 = fig.add_axes((0.405, 0.14, 0.275, 0.80))
b = fig.add_axes((0.765, 0.625, 0.225, 0.315))
c = fig.add_axes((0.765, 0.14, 0.225, 0.315))
phi = lambda x: .5 * math.erfc(-x / math.sqrt(2))                              # noqa: E731


def z_of(P):
    lo, hi = 0.0, 40.0
    for _ in range(80):
        z = (lo + hi) / 2
        lo, hi = (z, hi) if phi(-z) > P else (lo, z)
    return z


def closed(P, p):
    """Eq. (probit) over P"""
    z = z_of(P)
    t = abs(math.log((1 - p) / p)) / (2 * z)
    p = min(p, 1 - p)
    return ((1 - p) * phi(-z - t) + p * phi(-z + t)) / P


# a. the law itself: odds of the reference among all open runs against the odds at the edge of the margin, both counted; every data set with d >= 5, margins 1 to 5
F = load("processors", "place_curve.json")
WHO = {"2024": "Google 2024", "2024 dynamic": "Google 2024", "2024 color code": "color code", "2022": "Google 2022", "other maker": "IBM"}
BLACK = dict(marker="o", ls="", ms=1.9, mfc=INK, mec="none")                   # the test on data that had played no part
X72, C = load("processors", "fourth_processor.json"), load("processors", "colour_law.json")["cal"]
x = np.geomspace(1.001, 400, 300)
a.plot(x, np.sqrt(x), color=INK, lw=1.2, zorder=2)
a.plot(x, 3 * (x ** .25 - 1) / (1 - x ** -.75), color=INK2, lw=0.9, ls=(0, (4, 2)), zorder=1.9)
a.plot(x, x, color=INK2, lw=0.9, ls=(0, (1, 1.6)), zorder=1.8)
few = dict(ls="", mec="white", mew=0.3, alpha=0.9)


def dot(X, y, dx, dy, who):
    """a point with its own standard errors small enough to say something: 15 % in the odds at the edge, 8 % in the odds of the open runs"""
    if dx < .15 and dy < .08 and X > 1.02:
        col, m = DEV[who] if who else (INK, "o")
        a.plot([X], [y], marker=m, ms=3.2 if who else 1.9, mfc=col, zorder=3 if who else 4, **few)
        SEEN.setdefault(who or "test", []).append((X, y))


SEEN = {}
for r in load("processors", "edge_average_conditional.json")["groups"]:
    if r["d"] >= 5 and not r["device"].startswith("simulation"):
        for q in r["points"]:
            dot(math.exp(q["edge"]), math.exp(q["average"]), q["edge_error"], q["average_error"], r["device"])
for G, who in ((X72["groups"], None), (C["groups"], "color code")):
    for k, r in G.items():
        if not k.startswith("d3"):
            for g, (add, cut, _P) in r["costs"].items():
                n, X = r["shots"], r["edge"][g][2]
                dot(X, add / cut, r["edge"][g][1][1] if len(r["edge"][g][1]) > 1 else r["edge"][g][1][0], math.sqrt(1 / max(n * add, 1) + 1 / max(n * cut, 1)), who)
for r in load("processors", "odds_read.json")["points"]:
    if r["d"] >= 7:
        for g in range(5):
            X, y = r["edge"][g][0], r["edge"][g][1]
            if X and y:
                dot(X, y, r["edge"][g][3], r["edge"][g][3], "simulation")
a.set(xscale="log", yscale="log", xlim=(1, 300), ylim=(1, 22), xlabel="Odds $x$ at the edge of the margin", ylabel="Odds $y$ in all open runs"); a.grid(False)
a.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"]); a.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]); a.minorticks_off()
a.text(150, 14.6, r"$\sqrt{x}$", ha="right", va="center")
a.text(9.5, 12.5, "$y=x$", ha="right", va="center", color=INK2)
for k, (col, m) in DEV.items():
    a.plot([], [], ls="", marker=m, ms=4, mfc=col, mec="white", mew=0.4, label=NAME[k])
    if k == "Google 2024":
        a.plot([], [], label="2024, test", **dict(BLACK, ms=2.6))
a.legend(loc="lower right", handletextpad=0.0, borderaxespad=0.1, labelspacing=0.22, columnspacing=0.8, ncol=1)
for k, q in SEEN.items():
    if "--say" in sys.argv:
        print(k, len(q), "y over sqrt x: %.3f to %.3f" % (min(y / math.sqrt(X) for X, y in q), max(y / math.sqrt(X) for X, y in q)))

# b. one curve: p = 0.1, groups of runs that are alike, against the error rate of the group (scale: the quantile of the bell); line: Eq. (probit), nothing else; open: all runs of a machine
# together; simulation: whole experiments with d >= 9, counted or sampled near the tie
O = load("processors", "one_curve.json")
i = O["p"].index(.1)
at = lambda P: -z_of(P)                                                        # noqa: E731
x = np.linspace(at(6e-13), at(.42), 300)
r2.plot(x, [closed(phi(u), .1) / .6 for u in x], color=INK, lw=1.1, zorder=2)
r2.axhline(1, color=INK2, lw=0.7, ls=(0, (1, 1.6)), zorder=1)
col, m = DEV["simulation"]
q = [r for r in load("processors", "one_number.json")["counted"] if r["d"] >= 9]
r2.plot([at(r["P"]) for r in q], [r["ratio"][3] for r in q], ls="", marker=m, ms=2.6, mfc=col, mec="white", mew=0.3, alpha=0.9, zorder=2.5)
q = load("processors", "half_circle_ladder.json")
k = q["p"].index(.1)
q = [r for r in q["points"] if r["d"] >= 9]
r2.errorbar([at(r["P"]) for r in q], [r["ratio"][k] for r in q], yerr=[r["error"][k] for r in q], ls="", marker=m, ms=2.6, mfc=col, mec="white", mew=0.3, ecolor=col, elinewidth=0.5, alpha=0.9, zorder=2.5)
for k, who, rec in (("2024 d7", "Google 2024", "2024 d7"), ("2024 d5", "Google 2024", "2024 d5"), ("dynamic d5", "Google 2024", "2024 dynamic d5"), ("test d5", None, "2024 test d5"), ("color d5", "color code", "2024 color code d5"),
                    ("2022 d5", "Google 2022", "2022 d5"), ("other maker d5", "IBM", "other maker d5")):
    r = O["machines"][k]
    v = [q for q in r["groups"]["points"] if q["errors"] >= 300]
    col, m = DEV[who] if who else (INK, "o")
    r2.errorbar([at(q["P"]) for q in v], [q["curve"][i] for q in v], yerr=[q["se"][i] for q in v], ls="", marker=m, ms=3.6 if who else 2.4, mfc=col, mec="white" if who else "none", mew=0.4, ecolor=col, elinewidth=0.7, zorder=4 if who else 5)
    if who and k != "2024 d5" and k != "dynamic d5":
        r2.plot([at(F["conditional"][rec]["P"])], [F["conditional"][rec]["ratio"][F["p"].index(.1)]], ls="", marker=m, ms=5, mfc="white", mec=col, mew=1.1, zorder=6)
r2.set(xlim=(at(6e-13), at(.42)), ylim=(0.46, 1.12), xlabel="Error rate $P$ of the reference in $d$ cycles", ylabel="Mean of $W/3P$ and $3B/P$ at odds of 9"); r2.grid(False)
r2.set_xticks([at(P) for P in (1e-11, 1e-8, 1e-5, 1e-3, 1e-2, 1e-1, .3)], ["$10^{-11}$", "$10^{-8}$", "$10^{-5}$", "$10^{-3}$", "0.01", "0.1", "0.3"]); r2.set_yticks([.5, .6, .7, .8, .9, 1, 1.1], ["0.5", "0.6", "0.7", "0.8", "0.9", "1", "1.1"])
r2.text(at(6e-13) + .13, 1.05, "limit", ha="left", va="bottom", color=INK2)
r2.text(at(6e-13) + .13, 0.905, "from $P$ alone, Eq. (%s)" % equation("eq:probit", "6"), ha="left", va="center")
r2.annotate("all runs of the\nmachine together", (at(F["conditional"]["other maker d5"]["P"]) - .12, .585), (at(8e-4), .585), ha="center", va="center", linespacing=1.1, arrowprops=dict(arrowstyle="-", lw=0.6, color=INK2, shrinkA=1, shrinkB=1))

# c. one slope for any length, from the open runs of all data
L = {(r["device"], r["circuit"], r["d"], r["T"]): r for r in load("processors", "price_global_conditional.json")["groups"]}
E = load("processors", "edge_average_conditional.json")["groups"]
for dev, d, circ in (("Google 2022", 5, "standard"), ("IBM", 5, "heavy-hexagonal"), ("Google 2024", 7, "standard")):
    col, m = DEV[dev]
    R = sorted((r for r in E if r["device"] == dev and r["circuit"] == circ and r["d"] == d), key=lambda r: r["T"])
    R = [(r, next(q for q in r["points"] if q["g"] == 3)) for r in R if any(q["g"] == 3 for q in r["points"])]
    T, q = [r["T"] for r, _ in R], [L[(r["device"], r["circuit"], r["d"], r["T"])] for r, _ in R]
    b.errorbar(T, [x["global"] for x in q], yerr=[x["global_error"] for x in q], color=col, marker=m, mfc="white", mec=col, mew=0.8, lw=0.9, ls=":", ms=2.8, elinewidth=0.7)
    b.errorbar(T, [2 * p["average"] / 3 for _, p in R], yerr=[2 * p["average_error"] / 3 for _, p in R], color=col, marker=m, mec="white", mew=0.5, lw=1.1, ms=3.3, elinewidth=0.7)
s = C["scores"]["CL2"][1]
for k, face in (("whole runs", "white"), ("slope from open runs", PURPLE)):
    T = [int(t) for t in s[k] if int(t) >= 5]
    b.plot(T, [s[k][str(t)][0] for t in T], color=PURPLE, marker="v", mfc=face, mec=PURPLE if face == "white" else "white", mew=0.8 if face == "white" else 0.5, lw=0.9, ls=":" if face == "white" else "-", ms=2.8)
s = X72["scores"]["Q2"][1]
for k, face in (("whole runs", "white"), ("slope from open runs", INK)):
    b.plot([int(t) for t in s[k]], [q[0] for q in s[k].values()], color=INK, marker="o", mfc=face, mec=INK, mew=0.7, lw=0.8, ls=":" if face == "white" else "-", ms=2.2, zorder=6)
b.set(xlim=(0, 74), ylim=(0, 1.0), xlabel="Cycles", ylabel="Slope $a$")
b.text(73, 0.86, "open runs", ha="right", va="center")
b.text(73, 0.36, "whole runs", ha="right", va="center")

# d. the longest experiment of each group predicted from the shorter ones
X = load("processors", "signed_tail_conditional.json")["groups"]
c.plot([1e-4, 1], [1e-4, 1], color=INK2, lw=0.8, zorder=1)
for r in X:
    if r["d"] < 5:
        continue
    col, m = DEV[r["device"]]
    for what in ("worst", "beyond"):
        pts = [(r["margins"][g][what]["predicted"], r["margins"][g][what]["measured"]) for g in ("1", "2", "3", "4", "5")]
        pts = [p for p in pts if min(p) * r["shots"][-1] >= 20]
        drift = r["device"] == "Google 2024" and r["circuit"] == "standard" and r["d"] == 5
        c.plot([p[0] for p in pts], [p[1] for p in pts], ls="", marker=m, ms=3.0, mfc="white" if drift else col, mec=col if drift else "white", mew=0.8 if drift else 0.4, zorder=3)
for basis, (said, seen) in C["scores"]["CL4"][1]["shares (predicted, measured) of reference, worst, best"].items():
    c.plot(said[1:], seen[1:], ls="", marker="v", ms=3.2, mfc=PURPLE, mec="white", mew=0.4, zorder=4)
for r in X72["long"]:
    for said, seen in r[2:]:
        c.plot([said], [seen], zorder=5, **BLACK)
c.set(xscale="log", yscale="log", xlim=(2e-4, 1.3), ylim=(2e-4, 1.3), xlabel="Error predicted from shorter runs", ylabel="Measured")
c.text(1.1, 0.03, "worst", ha="right", va="center")
c.text(0.00035, 0.045, "all-knowing", ha="left", va="center")
c.set_xticks([1e-3, 1e-2, 1e-1, 1]); c.set_yticks([1e-3, 1e-1])
letter(a, "(a)", x=-0.09, y=1.0); letter(r2, "(b)", x=-0.13, y=1.0); letter(b, "(c)", x=-0.23, y=1.0); letter(c, "(d)", x=-0.23, y=1.0)
save(fig, "fig_test")
