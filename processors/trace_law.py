#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
trace_law.py -- a law for what matching loses against the best possible decoder.

Matching on the graph of the bit looks at one kind of events.  A share 1 - f of the faults that it has to undo also leaves a trace in the other kind.  In the limit of low noise a run is lost by matching if
t = (d + 1)/2 faults (d odd) lie on a line of d places: the other t - 1 places are the lighter explanation.  With the traces of y of the t faults the other explanation needs y faults more: t - 1 + y against
t.  So the best decoder is wrong for y = 0 and, by a tie, for y = 1, and right for y >= 2:

    P(best) / P(matching) = Pr[ y <= 1 ],   y binomial with t trials and probability 1 - f            (d odd)
    P(best) / P(matching) = Pr[ y  = 0 ] = f^t,   t = d/2                                             (d even: a tie from the start)

This program finds f from every measured quotient.  Published counts: arXiv:2612.06400, Table VIII (circuit "stim", d rounds).

    python trace_law.py [limit_read files ...]
"""
import json
import math
import sys

PUBLISHED = {0.002: {5: (968, 2.13), 7: (3474, 3.82), 9: (1041, 6.68), 11: (1672, 13.8), 13: (214, 21.9), 15: (39, 39.0)},
             0.005: {5: (3227, 1.77), 7: (1495, 2.57), 9: (308, 4.16), 11: (141, 6.32)},
             0.0077: {5: (1432, 1.60), 7: (1509, 2.18), 9: (1343, 2.78)}}


def share(d, f):
    """P(best)/P(matching)"""
    if d % 2 == 0:
        return f ** (d // 2)
    t = (d + 1) // 2
    return f ** t + t * (1 - f) * f ** (t - 1)


def solve(d, x):
    lo, hi = 1e-6, 1 - 1e-9
    for _ in range(100):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if share(d, m) < x else (lo, m)
    return (lo + hi) / 2


def main():
    for p, row in PUBLISHED.items():
        out = []
        for d, (n, q) in row.items():
            s = math.sqrt(1 / n + 1 / (n * q))                                        # counts of both decoders, taken as independent (they are not: too large)
            out.append("d=%d %.3f(%.0f)" % (d, solve(d, 1 / q), 1000 * (solve(d, math.exp(s) / q) - solve(d, math.exp(-s) / q)) / 2))
        print("published, p=%g: f = %s" % (p, ", ".join(out)))
    for path in sys.argv[1:]:
        for r in json.load(open(path, encoding="utf-8")):
            q, s = r["value"]["P"], r["se"]["P"]
            print("%s %s d=%d p=%g: matching over best %.3f(%.0f), f = %.3f(%.0f)" % (r["code"], r["basis"], r["d"], r["p"], q, 1000 * s, solve(r["d"], 1 / q), 1000 * (solve(r["d"], 1 / (q - s)) - solve(r["d"], 1 / (q + s))) / 2))


if __name__ == "__main__":
    main()
