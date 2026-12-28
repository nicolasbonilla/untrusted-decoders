"""fig_processors_short.py -- recorded runs of quantum processors: (a) error per cycle of a network with a silent mistake, alone and behind the check; (b) odds in open runs against odds at
the edge of the margin; (c) long experiments predicted from short ones"""
import math

import numpy as np

from style import *

V = values()
fig = plt.figure(figsize=(COL2, 2.55))
a = fig.add_axes((0.068, 0.155, 0.188, 0.775))
b = fig.add_axes((0.402, 0.155, 0.292, 0.775))
c = fig.add_axes((0.772, 0.155, 0.220, 0.775))

# a. error per cycle against the distance, larger processor of 2024, 13 cycles, margin 3
D = [3, 5, 7]
y = lambda w: [100 * V["open.d%d.c13.%s.cycle" % (d, w)] for d in D]           # noqa: E731
GREY = dict(color="#a6a6a6", lw=3.2, zorder=1)
line = dict(textcoords="offset points", ha="left", va="center", linespacing=1.05, annotation_clip=False)
a.plot(D, y("worst"), color=INK, marker="^", ms=5, mec="white", mew=0.6, lw=1.2)
a.plot(D, y("broken_fast"), color=ORANGE, marker="o", ms=5, mfc="white", mec=ORANGE, mew=1.1, lw=1.2, ls=":")
a.plot(D, y("broken_fast.g3"), color=ORANGE, marker="o", ms=5, mec="white", mew=0.6)
a.plot(D, y("ref"), **GREY)
a.plot(D, y("harmony_rl"), color=BLUE, marker="s", ms=5.2, mfc="white", mec=BLUE, mew=1.1, lw=1.0, ls=":")
a.plot(D, y("harmony_rl.g3"), color=BLUE, marker="s", ms=3.1, mec="none", lw=0)
a.set(yscale="log", xlim=(2.6, 7.2), ylim=(0.11, 4.2), xlabel="Code distance $d$", ylabel="Error per cycle (%)")
a.set_xticks(D); a.set_yticks([0.2, 0.5, 1, 2, 4], ["0.2", "0.5", "1", "2", "4"]); a.minorticks_off()
for w, s, dy in (("broken_fast", "network,\nalone", 0), ("worst", "worst,\nchecked", 1), ("broken_fast.g3", "network,\nchecked", 4), ("ref", "reference", 0), ("harmony_rl", "best", -5)):
    a.annotate(s, xy=(7, y(w)[2]), xytext=(7, dy), **line)

# b. the law: odds of the reference among all open runs against the odds at the edge of the margin, both counted; every data set with d >= 5, margins 1 to 5
BLACK = dict(marker="o", ls="", ms=1.9, mfc=INK, mec="none")                   # the test on data that had played no part
X72, C = load("processors", "fourth_processor.json"), load("processors", "colour_law.json")["cal"]
x = np.geomspace(1.001, 400, 300)
b.plot(x, np.sqrt(x), color=INK, lw=1.2, zorder=2)
b.plot(x, 3 * (x ** .25 - 1) / (1 - x ** -.75), color=INK2, lw=0.9, ls=(0, (4, 2)), zorder=1.9)
b.plot(x, x, color=INK2, lw=0.9, ls=(0, (1, 1.6)), zorder=1.8)
few = dict(ls="", mec="white", mew=0.3, alpha=0.9)


def dot(X, Y, dx, dy, who):
    """a point with its own standard errors small enough to say something: 15 % in the odds at the edge, 8 % in the odds of the open runs"""
    if dx < .15 and dy < .08 and X > 1.02:
        col, m = DEV[who] if who else (INK, "o")
        b.plot([X], [Y], marker=m, ms=3.2 if who else 1.9, mfc=col, zorder=3 if who else 4, **few)


for r in load("processors", "edge_average_conditional.json")["groups"]:
    if r["d"] >= 5 and not r["device"].startswith("simulation"):
        for q in r["points"]:
            dot(math.exp(q["edge"]), math.exp(q["average"]), q["edge_error"], q["average_error"], r["device"])
for G, who in ((X72["groups"], None), (C["groups"], "color code")):
    for k, r in G.items():
        if not k.startswith("d3"):
            for g, (add, less, _P) in r["costs"].items():
                n, X = r["shots"], r["edge"][g][2]
                dot(X, add / less, r["edge"][g][1][1] if len(r["edge"][g][1]) > 1 else r["edge"][g][1][0], math.sqrt(1 / max(n * add, 1) + 1 / max(n * less, 1)), who)
for r in load("processors", "odds_read.json")["points"]:
    if r["d"] >= 7:
        for g in range(5):
            X, Y = r["edge"][g][0], r["edge"][g][1]
            if X and Y:
                dot(X, Y, r["edge"][g][3], r["edge"][g][3], "simulation")
b.set(xscale="log", yscale="log", xlim=(1, 300), ylim=(1, 22), xlabel="Odds $x$ at the edge of the margin", ylabel="Odds $y$ in all open runs"); b.grid(False)
b.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"]); b.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]); b.minorticks_off()
b.text(150, 14.6, r"$\sqrt{x}$", ha="right", va="center")
b.text(9.5, 12.5, "$y=x$", ha="right", va="center", color=INK2)
for k, (col, m) in DEV.items():
    b.plot([], [], ls="", marker=m, ms=4, mfc=col, mec="white", mew=0.4, label=NAME[k])
    if k == "Google 2024":
        b.plot([], [], label="2024, test", **dict(BLACK, ms=2.6))
b.legend(loc="lower right", handletextpad=0.0, borderaxespad=0.1, labelspacing=0.22, columnspacing=0.8, ncol=1)

# c. the longest experiment of each group predicted from the shorter ones
c.plot([1e-4, 1], [1e-4, 1], color=INK2, lw=0.8, zorder=1)
for r in load("processors", "signed_tail_conditional.json")["groups"]:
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
c.set(xscale="log", yscale="log", xlim=(2e-4, 1.3), ylim=(2e-4, 1.3), xlabel="Error predicted from shorter runs", ylabel="Error measured")
c.text(1.1, 0.06, "worst", ha="right", va="center")
c.text(0.0004, 0.03, "all-knowing", ha="left", va="center")
c.set_xticks([1e-3, 1e-2, 1e-1, 1]); c.set_yticks([1e-3, 1e-2, 1e-1, 1])
letter(a, "(a)", x=-0.17, y=1.0); letter(b, "(b)", x=-0.13, y=1.0); letter(c, "(c)", x=-0.24, y=1.0)
save(fig, "fig_processors_short")
