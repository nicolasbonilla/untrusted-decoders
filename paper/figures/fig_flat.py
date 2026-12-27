"""fig_flat.py -- the even part h of the law of the doubts: (a) computed, distance irons it out; (b) counted on processors, with the bell that the error rate alone gives"""
import math

import numpy as np

from style import *

fig = plt.figure(figsize=(COL1, 1.95))
a = fig.add_axes((0.095, 0.185, 0.385, 0.735))
b = fig.add_axes((0.605, 0.185, 0.385, 0.735))

# a. square surface code with bit flips of 5 %, exact odds, mean over the draws of the rates; light to dark with the distance; and a strip of 81 columns under circuit noise
X = load("processors", "exact_shape.json")
edge = [0.0] + X["margins"]
SHADE = {5: "#a9cdf5", 9: "#5a9be8", 17: "#0f4c97"}                            # one hue, light to dark: distance is an order, not an identity
for d, col in SHADE.items():
    r = next(q for q in X["points"] if q["code"] == "surface" and q["d"] == d and q["p"] == 0.05 and not q["equal rates"])
    a.stairs(r["h"], edge, color=col, lw=1.3, baseline=None, zorder=3 + d / 100)
r = next(q for q in X["points"] if q["code"] == "strip" and q["d"] == 81 and q["rows"] == 3 and q["layers"] == 2 and q["p"] == 0.005)
a.stairs(r["h"], edge, color=GREEN, lw=1.3, baseline=None, zorder=4)
a.set(xlim=(0, 6), ylim=(0, 2.9), xlabel="Doubt $x$ (log odds)", ylabel="$h(x)$"); a.set_xticks([0, 2, 4, 6]); a.set_yticks([0, 1, 2]); a.grid(False)
a.text(2.15, 2.62, "$d=5$", ha="left", va="center"); a.text(1.3, 1.29, "9", ha="center", va="center"); a.text(5.5, 0.80, "17", ha="center", va="center")
a.text(5.5, 1.13, "81 (strip)", ha="center", va="center")

# b. processors, counts; thin lines: exp(-x^2 / 8 z^2), z = |Phi^-1(P)|, P the error rate of the reference for a place of d cycles
D = load("processors", "doubt_shape.json")
SETS = [("2024", 7, BLUE, "o", 3.0, "2024, $d=7$"), ("2024 test", 5, INK, "o", 1.9, "2024, test"), ("2024 color code", 5, PURPLE, "v", 3.0, "color code"), ("2022", 5, ORANGE, "s", 2.6, "2022"),
        ("other maker", 5, GREEN, "^", 3.0, "other maker")]
t = np.linspace(0, 6, 200)
for i, (rec, d, col, m, ms, name) in enumerate(SETS):
    r = next(q for q in D if q["record"] == rec and q["d"] == d)
    k = [i for i, x in enumerate(r["x"]) if x <= 6 and r["h.se"][i] < 0.12]
    b.errorbar([r["x"][i] for i in k], [r["h"][i] for i in k], yerr=[r["h.se"][i] for i in k], ls="", marker=m, ms=ms, mfc=col, mec="white" if ms > 2 else "none", mew=0.3, ecolor=col, elinewidth=0.6, zorder=3)
    u, v = (0.35, 1.50 - 0.105 * i) if i < 3 else (3.35, 1.50 - 0.105 * (i - 3))
    b.plot([u], [v + 0.005], ls="", marker=m, ms=ms, mfc=col, mec="white" if ms > 2 else "none", mew=0.3)
    b.text(u + 0.25, v, name, ha="left", va="center", fontsize=6.5)
    if rec in ("2024", "2024 color code", "other maker"):
        b.plot(t, np.exp(-t ** 2 / (8 * r["z"] ** 2)), color=col, lw=0.7, zorder=2)
b.set(xlim=(0, 6), ylim=(0, 1.58), xlabel="Doubt $x$ (log odds)", ylabel="$h(x)$"); b.set_xticks([0, 2, 4, 6]); b.set_yticks([0, 0.5, 1]); b.grid(False)
letter(a, "a", x=-0.06); letter(b, "b", x=-0.06)
save(fig, "fig_flat")
