"""fig_limit.py -- what decoders lose to the best possible one: (a) at 0.1 % noise, with the worst decoder behind a check that knows the odds, (b) on the test of the most accurate published decoders, (c) loss counted against the
loss that the undecided runs tell"""
import numpy as np

from style import *

TRY = os.environ.get("LAW_LIMIT_DIR")                                             # another folder with results, only to try the layout
def night(name, *other):
    p = os.path.join(TRY, name) if TRY else os.path.join(HERE, "..", "..", *(other or ("processors",)), name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


fig = plt.figure(figsize=(COL2, 2.65))
a = fig.add_axes((0.066, 0.145, 0.285, 0.775)); b = fig.add_axes((0.408, 0.145, 0.262, 0.775)); c = fig.add_axes((0.738, 0.145, 0.252, 0.775))
TEAL = "#0b7285"
LOOK = {"P": (INK, "o", "matching"), "correlated": (GREEN, "s", "correlated matching"), "J": (PURPLE, "^", "joint gap"), "L worst 1": (ORANGE, "D", "any decoder behind\na check with $L$")}


def draw(ax, R, keys, **k):
    out = {}
    for key in keys:
        q = sorted((r["d"], r["value"][key], r["se"][key]) for r in R)
        col, m, _n = LOOK[key]
        ax.errorbar([v[0] for v in q], [v[1] for v in q], yerr=[v[2] for v in q], color=col, marker=m, ms=4, elinewidth=0.8, **k)
        out[key] = q
    return out


# (a) noise 0.1 %
R = night("limit_read.json") or []
A = [r for r in R if r["code"] == "ours" and r["p"] == 0.001]
B = [r for r in R if r["code"] == "stim" and r["p"] == 0.001 and r["d"] % 2]
if B:
    draw(a, B, ("P", "correlated", "J", "L worst 1"), lw=0.9, ls=(0, (3, 2)), mfc="white", mew=0.9, zorder=3)
if A:
    q = draw(a, A, ("P", "correlated", "J", "L worst 1"), lw=1.3, zorder=4)
T = sorted((r["d"], *r["over the best"]["tesseract-long-beam"][:2]) for r in (night("search_read.json") or {"rows": []})["rows"] if r["code"] == "ours" and r["p"] == 0.001)       # a public search with the events of both kinds
if T:
    a.errorbar([v[0] for v in T], [v[1] for v in T], yerr=[v[2] for v in T], color=TEAL, marker="X", ms=4.6, mew=0.4, mec="white", lw=1.3, elinewidth=0.8, zorder=5)
a.axhline(1, color=BLUE, lw=1.3, zorder=2)
a.set(yscale="log", ylim=(0.8, 140), xlim=(4.3, 15.7), xlabel="Distance", ylabel="Errors / best possible")
for key in ("P", "correlated", "J", "L worst 1"):
    a.plot([], [], color=LOOK[key][0], marker=LOOK[key][1], ms=4, lw=1.3, label=LOOK[key][2])
    if key == "J" and T:
        a.plot([], [], color=TEAL, marker="X", ms=4.6, mew=0.4, mec="white", lw=1.3, label="search (Tesseract)")
a.legend(loc="upper left", borderaxespad=0.1, labelspacing=0.3, handletextpad=0.5)
a.text(15.5, 0.965, "best possible", ha="right", va="top", fontsize=7)
a.set_xticks([5, 7, 9, 11, 13, 15])

# (b) the most accurate published decoders on the test on which they are compared (share_read.py)
Y = night("share_si1000.json")
if Y:
    R = sorted((r for r in Y["rows"] if r["code"] == "si1000" and r["p"] == 0.0015 and "best over matching" in r), key=lambda r: r["d"])
    far = max(r["d"] for r in R) > 11
    for key, col, m, name, at, side in (("PyMatching", INK, "o", "matching", 13 if far else 7, (-4, 4)), ("PyMatching with correlations", GREEN, "s", "correlated\nmatching", 23, (5, 6)),
                                        ("Libra", "#8a5a00", "v", "Libra", 23, (5, -7) if far else (5, -1)), ("AlphaQubit 2", "#d6336c", "^", "AlphaQubit 2", 23, (5, 7) if far else (5, 7))):
        q = [(r["d"], *r[key + " over the best"]) for r in R if key + " over the best" in r]
        b.errorbar([v[0] for v in q], [v[1] for v in q], yerr=[v[2] for v in q], color=col, marker=m, ms=4, lw=1.3, elinewidth=0.8, zorder=5 if m in "^v" else 4)
        near = min(q, key=lambda v: abs(v[0] - at))
        b.annotate(name, xy=near[:2], xytext=side, textcoords="offset points", ha="left" if side[0] > 0 else "right", va="center" if side[0] > 0 else "bottom", fontsize=7, linespacing=1.0, annotation_clip=False, color=col if m in "^v" else INK)
b.axhline(1, color=BLUE, lw=1.3, zorder=2)
last = max(r["d"] for r in Y["rows"]) if Y else 11
b.set(yscale="log", ylim=(0.8, 300 if last > 11 else 24), xlim=(2, 30.5 if last > 15 else 24 if last > 11 else 15.2), xlabel="Distance")               # room for the names at the end of the lines
b.set_xticks([3, 7, 11, 15, 19, 23] if last > 11 else [3, 5, 7, 9, 11])
a.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"]); a.minorticks_off()
b.set_yticks([1, 2, 5, 10, 20, 50, 100, 200] if last > 11 else [1, 2, 5, 10, 20], ["1", "2", "5", "10", "20", "50", "100", "200"][:8 if last > 11 else 5]); b.minorticks_off()

# (c) the loss that the undecided runs tell, against the loss counted in all runs (tie_law.py, tie_device.py)
W, F = night("tie_law.json") or [], night("tie_law_zero.json") or []
V = json.load(open(os.path.join(HERE, "..", "..", "results", "values.json"), encoding="utf-8"))                                      # the losses at p = 1e-6, corrected to the limit (values.py, near_zero)
for what, col, m in (("joint", PURPLE, "^"), ("matching", INK, "o")):
    for r in W:
        q = r[what]
        c.errorbar([q["tie"]["loss"]], [q["loss"]], xerr=[q["tie"]["se"]], yerr=[q["se"]], color=col, marker=m, ms=3.6, lw=0, elinewidth=0.6, mfc=col if r["code"] == "ours" else "white", mew=0.8, zorder=4)
    c.plot([r[what]["tie"]["loss"] for r in F if what in r], [r[what]["loss"] * (1 + V.get("zero.%s.%s.d%d.low" % ({"ours": "A", "stim": "B"}[r["code"]], r["basis"], r["d"]), 0)) for r in F if what in r], ls="", marker="x", ms=3.2, mew=0.8, color="#a9a9a9", zorder=3)
G = (night("tie_device.json") or {}).get("sets", {})
for name, r in G.items():
    if "even" in name:
        continue
    for key, col in (("J", PURPLE), ("D", INK)):
        c.plot([r[key]["loss"]], [r[key]["counted"]], ls="", marker="*", ms=7, color=ORANGE, mec=col, mew=0.6, zorder=5)
c.plot([1, 150], [1, 150], color=BLUE, lw=1.0, zorder=2)
c.set(xscale="log", yscale="log", xlim=(1, 150), ylim=(1, 150), xlabel="Loss told by the ties", ylabel="Loss counted")
c.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"]); c.set_yticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"]); c.minorticks_off()
c.text(1.55, 1.08, "joint gap", color=INK, fontsize=7, ha="left", va="bottom"); c.text(20, 60, "matching", color=INK, fontsize=7, ha="right", va="bottom")
c.plot([], [], ls="", marker="*", ms=7, color=ORANGE, mec=INK, mew=0.6, label="processor"); c.plot([], [], ls="", marker="x", ms=3.2, mew=0.8, color="#a9a9a9", label="$p=10^{-6}$")
c.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2, bbox_to_anchor=(1.02, 0.0))
letter(a, "(a)", x=-0.05, y=1.01); letter(b, "(b)", x=-0.05, y=1.01); letter(c, "(c)", x=-0.05, y=1.01)
save(fig, "fig_limit_try" if TRY else "fig_limit")
