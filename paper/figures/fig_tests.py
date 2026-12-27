"""fig_tests.py -- (a) error per round that no decoder behind the check can exceed (computed sums) and the worst decoder where it was sampled, margin 3; (b) decoders on critical runs: one check keeps
every decoder in a band around matching, for better and for worse; (c) behind two checks the whole band falls below matching and stays around the sign of J, the inner judge"""
import numpy as np

from style import *

TRY = os.environ.get("LAW_LIMIT_DIR")                                             # another folder with results, only to try the layout
def night(name):
    p = os.path.join(TRY, name) if TRY else os.path.join(HERE, "..", "..", "processors", name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


fig = plt.figure(figsize=(COL2, 2.95))
a = fig.add_axes((0.070, 0.132, 0.285, 0.80)); b = fig.add_axes((0.468, 0.132, 0.222, 0.80)); c2 = fig.add_axes((0.708, 0.132, 0.180, 0.80))

# (a) the bound
SHADE = {0.0005: "#8fbcf2", 0.001: "#4f95ea", 0.0015: "#1f6fd1", 0.002: "#154f97", 0.0025: "#0b2f5e"}       # one hue, light to dark, with the noise
S = {}
for z in open(os.path.join(HERE, "..", "..", "theory", "bound", "strip_ways.jsonl"), encoding="utf-8"):
    r = json.loads(z)
    if r["basis"] == "X" and r["p"] in SHADE:
        S.setdefault(r["p"], {})[r["d"]] = r["correlated"]["3.0" if "3.0" in r["correlated"] else "3"]
val = lambda y: y["paths"] + y["rest"]
C = load("processors", "bound_read.json")["points"]                            # counted (0.25 %, where nothing was sampled near the tie)
L = [r for r in load("processors", "ladder_read.json")["points"] if r["code"] == "ours" and r["T"] == r["d"]]
D0 = [r for r in load("processors", "draw_read.json")["points"] if r["code"] == "ours" and r["T"] == r["d"] and r["basis"] == "X"]
a.axhline(1e-12, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
for p, c in SHADE.items():
    D = sorted(d for d in S[p] if S[p][d]["rest"] < 0.1 * S[p][d]["paths"])       # beyond, the allowance for what was cut off dominates
    y = [val(S[p][d]) for d in D]
    a.plot(D, y, color=c, lw=1.5, marker=".", ms=3.5, zorder=3)
    a.annotate("%g %%" % (100 * p), xy=(D[-1], y[-1]), xytext=(5, 0), textcoords="offset points", ha="left", va="center", annotation_clip=False)
    q = {r["d"]: r["W.whole"][r["margins"].index(3.0)] * r["P"] / r["T"] for r in L if r["p"] == p}
    q.update({r["d"]: r["worst"][r["margins"].index(3.0)][0] / r["T"] for r in D0 if r["p"] == p})
    q = q or {r["d"]: r["worst"]["3.0"] / r["shots"] / r["T"] for r in C if r["p"] == p and r["basis"] == "X"}
    a.plot(sorted(q), [q[d] for d in sorted(q)], color=c, lw=0, marker="o", ms=4.4, mfc="white", mec=c, mew=1.1, zorder=4)
a.set(yscale="log", xlim=(3.8, 34.5), ylim=(1e-17, 2e-1), xlabel="Distance", ylabel="Error per round, any decoder")
a.set_xticks([5, 11, 17, 23, 29]); a.set_yticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3]); a.minorticks_off()

# (b) decoders on critical runs, circuit A, 0.1 %, behind one check with margin 3; (c) the same behind two checks, margins 9 and 3
LOOK = {"correlated": (GREEN, "s", "correlated matching"), "fast": (PURPLE, "v", "Fast"), "accurate": ("#d6336c", "^", "Accurate")}
P = sorted((r["d"], r["W.open"][r["margins"].index(3.0)], r["B.open"][r["margins"].index(3.0)]) for r in D0 if r["p"] == 0.001 and r["d"] <= 27)      # every run with |D| = 3 is open, as for the points
W = night("limit_worth.json")
Z = sorted((r for r in night("two_read.json") or [] if r["code"] == "ours" and r["p"] == 0.001 and r["d"] % 2), key=lambda r: r["d"])
N = sorted((r for r in night("two_nets.json") or [] if r["code"] == "ours" and r["p"] == 0.001 and r["d"] % 2), key=lambda r: r["d"])
KEY = "G9 g3 "
TWO = [(r["d"], r["value"][KEY + "worst"], r["value"][KEY + "best"]) for r in Z]
for ax, q in ((b, P), (c2, TWO)):
    x = [z[0] for z in q]
    ax.fill_between(x, [z[2] for z in q], [z[1] for z in q], color=ORANGE, alpha=0.13, lw=0, zorder=1)
    ax.plot(x, [z[1] for z in q], color=ORANGE, lw=1.4, zorder=3); ax.plot(x, [z[2] for z in q], color=BLUE, lw=1.4, zorder=3)
    ax.axhline(1, color=INK, lw=1.2, zorder=2)
    if W:
        z = sorted((r["d"], 1 / r["matching"]) for r in W if r["code"] == "ours" and r["p"] == 0.001 and r["d"] % 2)
        ax.plot([v[0] for v in z], [v[1] for v in z], color=INK2, lw=1.0, marker="D", ms=3.2, ls=(0, (1, 1.2)), zorder=4)
R = night("drawn_read.json")
if R:
    R = [r for r in R["points"] if r["code"] == "ours" and r["p"] == 0.001 and r["basis"] == "X" and r["T"] == r["d"]]
    for n, (c, m, nice) in LOOK.items():
        q = sorted((r["d"], r["decoders"][n]["behind"][r["g"].index(3.0)], r["decoders"][n]["alone"], r["decoders"][n]["up to"]) for r in R if n in r["decoders"] and 3.0 in r["g"])
        if q:
            b.errorbar([v[0] for v in q], [v[1][0] for v in q], yerr=[v[1][1] for v in q], color=c, marker=m, ms=4.2, lw=1.2, elinewidth=0.8, zorder=5)
            q = [v for v in q if v[3] >= 8]                                           # without the check only where runs with larger gaps were drawn as well
            b.errorbar([v[0] for v in q], [v[2][0] for v in q], yerr=[v[2][1] for v in q], color=c, marker=m, ms=4.2, mfc="white", mew=1.0, lw=0.9, ls=(0, (3, 2)), elinewidth=0.8, zorder=4)
            for v in q if n != "correlated" else []:                                  # beyond the largest gap that was drawn their errors still grow: lower bounds
                if v[0] >= 17:
                    b.annotate("", xy=(v[0], 2.1 * v[2][0]), xytext=(v[0], 1.12 * v[2][0]), arrowprops=dict(arrowstyle="-|>,head_width=0.10,head_length=0.18", color=c, lw=0.8, shrinkA=0, shrinkB=0), zorder=4)
for n, (c, m, nice) in LOOK.items():
    q = [(r["d"], r["value"][KEY + n], r["se"][KEY + n]) for r in (Z if n == "correlated" else N) if KEY + n in r["value"]]
    if q:
        c2.errorbar([v[0] for v in q], [v[1] for v in q], yerr=[v[2] for v in q], color=c, marker=m, ms=4.2, lw=1.2, elinewidth=0.8, zorder=5)
z = [(r["d"], r["value"][KEY + "sign"]) for r in Z]
c2.plot([v[0] for v in z], [v[1] for v in z], color=INK, lw=1.3, ls=(0, (4, 2)), zorder=6)
c2.annotate("sign of $J$", xy=(z[-1][0], z[-1][1]), xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=7, annotation_clip=False)
one = [b.plot([], [], color=c, marker=m, ms=4.2, lw=1.2)[0] for c, m, _n in LOOK.values()] + [b.plot([], [], color=INK2, marker="o", ms=4.2, mfc="white", mew=1.0, lw=0.9, ls=(0, (3, 2)))[0]]
b.legend(one, [n for _c, _m, n in LOOK.values()] + ["without the check"], loc="upper left", bbox_to_anchor=(-0.02, 1.02), ncol=1, fontsize=7, handlelength=1.8, labelspacing=0.3, handletextpad=0.5)
for ax, s in ((b, "one check"), (c2, "two checks")):
    ax.set(yscale="log", xlim=(3.6, 26.4), ylim=(4e-3, 120), xlabel="Distance")
    ax.set_xticks([5, 9, 13, 17, 21, 25]); ax.minorticks_off()
    ax.set_title(s, fontsize=7.5, pad=3)
b.set_ylabel("Errors / errors of matching"); b.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"]); c2.set_yticks([0.01, 0.1, 1, 10, 100], [""] * 5)
b.annotate("worst", xy=(P[-1][0], P[-1][1]), xytext=(0, 3), textcoords="offset points", ha="right", va="bottom", fontsize=7)
b.annotate("all-knowing", xy=(P[-1][0], P[-1][2]), xytext=(0, -3), textcoords="offset points", ha="right", va="top", fontsize=7, linespacing=1.0)
b.annotate("best possible", xy=(13.8, 0.0113), xytext=(0, 0), textcoords="offset points", ha="right", va="center", fontsize=7)
c2.annotate("matching", xy=(26.4, 1), xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=7, annotation_clip=False)
c2.annotate("worst", xy=(TWO[-1][0], TWO[-1][1]), xytext=(4, 1), textcoords="offset points", ha="left", va="center", fontsize=7, annotation_clip=False)
c2.annotate("all-knowing", xy=(TWO[-1][0], TWO[-1][2]), xytext=(4, -4), textcoords="offset points", ha="left", va="center", fontsize=7, annotation_clip=False)
letter(a, "(a)", x=-0.05, y=1.01); letter(b, "(b)", x=-0.05, y=1.01); letter(c2, "(c)", x=0.0, y=1.01)
save(fig, "fig_tests_try" if TRY else "fig_tests")
