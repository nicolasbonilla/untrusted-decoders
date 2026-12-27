#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
doubt_shape.py -- the even part h of the law of the doubts, counted on the processors (doubts.jsonl.gz), for places of d cycles.

With W(g) and B(g) of a place (place_curve.py), dW = e^(x/2) h dx counts the places with a doubt of the size x in which the reference is right and dB = e^(-x/2) h dx (with the sign turned) those
in which it is wrong.  So h = sqrt(dW dB) / dx and the odds are dW / dB.  x = a |D|, with one slope a for each set, the least-squares line through the origin for |D| <= 5.  h is divided by its
mean over 0 <= x <= 1.  Error bars from the two counts of a bin.  If the doubts of a place are normal, h is the bell exp(-x^2 / 8 z^2) with z = |Phi^-1(P)|, which knows the error rate P of the
reference for a place alone.

usage: python doubt_shape.py OUT.json
"""
import json
import math
import sys

import law_from_doubts as L
import place_curve as C

STEP = 0.5


def main(dst):
    out = []
    for (rec, d), groups in L.sets().items():
        gs = [i * STEP for i in range(0, 20)]
        W, B, nr, nw, M, N = [0.0] * len(gs), [0.0] * len(gs), [0] * len(gs), [0] * len(gs), 0.0, 0.0
        for (_, cyc, _), (r, w, runs) in groups.items():
            if sum(w) - w[0] + (r[0] + w[0]) / 2 > .45 * runs:                                 # more than 45 % errors: left out everywhere (Appendix B)
                continue
            n = cyc / d
            P, v = C.place(r, w, n)
            if len(v) < 4 * STEP * (len(gs) - 1) + 1:                                          # beyond the last margin with closed errors nothing changes any more
                v = v + [v[-1]] * int(4 * STEP * (len(gs) - 1) + 1 - len(v))
            for i, g in enumerate(gs):
                a, b = v[int(4 * g)]
                W[i], B[i] = W[i] + runs * n * a, B[i] + runs * n * b
                nr[i], nw[i] = nr[i] + L.upto(r, g), nw[i] + L.upto(w, g)
            M, N = M + runs * n * P, N + runs * n
        bins = []
        for i in range(len(gs) - 1):
            dw, db, cr, cw = W[i + 1] - W[i], B[i] - B[i + 1], nr[i + 1] - nr[i], nw[i + 1] - nw[i]
            if dw > 0 and db > 0 and cw >= 20:
                bins.append((gs[i] + STEP / 2, math.log(dw / db), math.sqrt(dw * db), math.sqrt(1 / cr + 1 / cw)))
        use = [b for b in bins if b[0] <= 5]
        a = sum(b[0] * b[1] / b[3] ** 2 for b in use) / sum((b[0] / b[3]) ** 2 for b in use)
        unit = [b for b in bins if a * (b[0] + STEP / 2) <= 1 + a * STEP / 2]
        unit = sum(b[2] for b in unit) / len(unit)
        P = M / N
        z = C.z_of(P)
        i = gs.index(3.0)                                                                      # the margin 3: the two factors for a place, and what a normal law says for the same P and odds
        x = (W[i + 1] - W[i - 1]) / (B[i - 1] - B[i + 1])
        t = math.log(x) / (2 * z)
        two = {"odds at the edge": x, "W/P": W[i] / M, "P/B": M / B[i], "W/P, closed form": C.phi(t - z) / P, "P/B, closed form": P / C.phi(-t - z)}
        bell = lambda y: math.exp(-y * y / (8 * z * z))                                                                                       # noqa: E731, B023
        out.append({"record": rec, "d": d, "slope": a, "P of a place": P, "z": z, "x": [a * b[0] for b in bins], "margin 3": two, "log odds": [b[1] for b in bins], "h": [b[2] / unit for b in bins],
                    "h.se": [b[2] / unit * b[3] / 2 for b in bins], "off the bell": [b[2] / unit / bell(a * b[0]) - 1 for b in bins]})
        print("%-16s d=%d  a %.3f  P of a place %.4f  h %s | bell %s" % (rec, d, a, P, " ".join("%.2f" % (b[2] / unit) for b in bins[:14]), " ".join("%.2f" % bell(a * b[0]) for b in bins[:14])))
        print("                 ", {k: round(q, 2) for k, q in two.items()})
    json.dump(out, open(dst, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
