"""fig_trust.py -- how far a decoder may be heard behind two checks: errors of the worst decoder over those of matching at odds of r, r^2 and r^3, r the lead of the inner judge (processors/rule_margin.json)"""
import math

import numpy as np

from style import *

fig = plt.figure(figsize=(COL1, 2.55))
a = fig.add_axes((0.125, 0.150, 0.860, 0.835))
R = [r for r in load("processors", "rule_margin.json") if r["G"] == 9 and not (r["from"] == "counted" and r["p"] < .003)]
x = np.geomspace(1.25, 900, 200)
floor = math.exp(-4.5)
for s, col in ((1, BLUE), (2, INK), (3, PURPLE)):
    a.plot(x, (1 - floor) * x ** (s / 2 - 1) + floor, color=col, lw=1.0, zorder=2)
for s, col in ((1, BLUE), (2, INK), (3, PURPLE)):
    for r in R:
        y, e = r["worst"][str(s)], r["worst se"][str(s)]
        if r["from"] == "recorded":
            a.plot([r["lead"]], [y], ls="", marker="*", ms=6.5, mfc=ORANGE, mec="white", mew=0.4, zorder=5)
        elif r["from"] == "counted":
            a.errorbar([r["lead"]], [y], yerr=[e], ls="", marker="D", ms=2.6, mfc=GREEN, mec="white", mew=0.3, ecolor=GREEN, elinewidth=0.6, zorder=3.4)
        else:
            fill = col if r["code"] == "ours" else "white"
            a.errorbar([r["lead"]], [y], yerr=[e], ls="", marker="o", ms=3.0, mfc=fill, mec=col, mew=0.7, ecolor=col, elinewidth=0.6, zorder=4)
a.set(xscale="log", yscale="log", xlim=(1.08, 900), ylim=(0.03, 12), xlabel="Lead $r$ of the inner judge over matching", ylabel="Errors of the worst decoder / matching"); a.grid(False)
a.set_xticks([2, 5, 10, 20, 50, 100, 200, 500], ["2", "5", "10", "20", "50", "100", "200", "500"]); a.set_yticks([.05, .1, .2, .5, 1, 2, 5, 10], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10"]); a.minorticks_off()
a.text(34, 7.6, "heard up to\nodds of $r^3$", color=PURPLE, ha="right", va="center", linespacing=1.1)
a.text(820, 1.13, "$r^2$", color=INK, ha="right", va="bottom")
a.text(6.0, .235, "up to\nodds of $r$", color=BLUE, ha="right", va="center", linespacing=1.1)
h = [plt.Line2D([], [], ls="", marker="o", ms=3.4, mfc=INK, mec=INK, label="circuit A"), plt.Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=INK, mew=0.7, label="circuit B"),
     plt.Line2D([], [], ls="", marker="*", ms=6.5, mfc=ORANGE, mec="white", mew=0.4, label="processor, recorded runs")]
if any(r["from"] == "counted" for r in R):
    h.append(plt.Line2D([], [], ls="", marker="D", ms=3, mfc=GREEN, mec="white", mew=0.3, label="simulation at 0.3 to 0.5 %, counted"))
a.legend(handles=h, loc="lower left", handletextpad=0.1, borderaxespad=0.2, labelspacing=0.25)
save(fig, "fig_trust")
