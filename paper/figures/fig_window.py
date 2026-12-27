"""fig_window.py -- the two conditions of Theorem S1(iv) in a window that grows with the code: (a) slope of ln F at t = xd; (b) logarithm of the odds divided by the doubt (Supplemental Material)"""
from style import *

W = load("processors", "ladder_window.json")
P = {(r["code"], r["p"], r["d"]): r for r in W["points"]}
SHADE = {5: "#a9cdf6", 7: "#7fb3f0", 9: "#4f95ea", 13: "#1f6fd1", 17: "#154f97", 21: "#0b2f5e"}      # one hue, light to dark, with the distance
MARK = {5: "o", 7: "s", 9: "^", 13: "D", 17: "v", 21: "o"}
fig = plt.figure(figsize=(COL2, 2.5))
a = fig.add_axes((0.065, 0.165, 0.40, 0.775))
b = fig.add_axes((0.575, 0.165, 0.365, 0.775))
for d, c in SHADE.items():
    r = P["ours", .001, d]
    a.errorbar(W["x"], r["slope"], yerr=r["slope.se"], color=c, lw=1.2 if d > 9 else 0.9, marker=MARK[d], ms=3.4, mec="white", mew=0.4, elinewidth=0.6, label="$d=%d$" % d, zorder=2 + d / 10)
a.set(xlim=(-1.05, 1.05), ylim=(0.2, 0.72), xlabel="$t/d$", ylabel=r"Slope of $\ln F$ at $t$")
a.set_xticks([-1, -.5, 0, .5, 1], ["$-1$", "$-0.5$", "0", "0.5", "1"])
h = [plt.Line2D([], [], color=c, lw=1.2, marker=MARK[d], ms=3.6, mec="white", mew=0.4, label="$%d$" % d) for d, c in SHADE.items()]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 0.965), ncol=6, handletextpad=0.35, columnspacing=1.1, handlelength=1.7, title="Code distance $d$", title_fontsize=7.5)
for d, c in SHADE.items():
    r = P["ours", .001, d]
    q = [z for z in r["line"] if z[0] >= 2]
    b.errorbar([z[0] for z in q], [z[1] for z in q], yerr=[z[2] for z in q], color=c, lw=1.2 if d > 9 else 0.9, marker=MARK[d], ms=3.4, mec="white", mew=0.4, elinewidth=0.6, zorder=2 + d / 10)
b.set(xlim=(0, 21.8), ylim=(0.6, 1.2), xlabel="Doubt $t$", ylabel=r"$\ln\,[f(t)/f(-t)]\;/\;t$")
b.set_xticks([0, 5, 10, 15, 20])
top = b.secondary_xaxis("top", functions=(lambda t: .9 * t / 2.302585, lambda y: y * 2.302585 / .9))
top.set_xticks([0, 2, 4, 6, 8], ["1", "$10^2$", "$10^4$", "$10^6$", "$10^8$"]); top.spines["top"].set_visible(False); top.tick_params(length=2)
top.set_xlabel("Odds at a slope of 0.9", labelpad=3)
fig.axes[1].set_position((0.575, 0.165, 0.365, 0.66)); a.set_position((0.065, 0.165, 0.40, 0.66))
letter(a, "a", x=-0.10, y=1.02); letter(b, "b", x=-0.12, y=1.02)
save(fig, "fig_window")
