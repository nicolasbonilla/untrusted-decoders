#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qubits_test.py -- the test on which the published decoders are compared (SI1000 noise of 0.15 %, 120 rounds), in qubits: the distance at which each of them, and the best possible decoder, makes a wanted number of
errors per round.  Published errors per round from si1000_published.json, those of the best possible decoder from share_si1000.json ("limit").  Between two distances the logarithms run on a straight line, nothing is
continued beyond the last distance.  A code of distance d has 2 d^2 - 1 qubits, measuring ones included, and the distance is treated as a continuous number.  Standard errors: all points moved at random by theirs, 400 times.

    python qubits_test.py OUT.json share_si1000.json si1000_published.json
"""
import json
import math
import random
import sys

from qubits import TIMES, line, solve

NAMES = {"PyMatching": "matching", "PyMatching with correlations": "correlated", "Libra": "libra", "AlphaQubit 2": "alphaqubit2"}
TARGETS = (4, 5, 6, 7, 8, 9)


def main(out, share, published):
    load = lambda f: json.load(open(f, encoding="utf-8"))                            # noqa: E731
    P, S = load(published), {r["d"]: r["limit"] for r in load(share)["rows"] if r["code"] == "si1000" and r["p"] == .0015 and "limit" in r}
    E = {n: sorted((int(d), math.log(x["value"]), math.log(x["high"] / x["low"]) / 2 / 1.96) for d, x in P["decoders"][k].items()) for k, n in NAMES.items()}
    E["best"] = sorted((d, math.log(a), b / a) for d, (a, b) in S.items())
    size, spread = lambda d: 2 * d * d - 1, lambda x: math.sqrt(sum((a - sum(x) / len(x)) ** 2 for a in x) / (len(x) - 1))        # noqa: E731

    def once(R=None):
        got = {}
        for n, x in E.items():
            y = [a + b * R.gauss(0, 1) if R else a for _d, a, b in x]
            for k in TARGETS:
                got[k, n] = solve(lambda d: line([q[0] for q in x], y, d), -k * math.log(10), x[0][0], x[-1][0])            # noqa: B023
        return got
    R, res = random.Random(6), []
    X, Y = once(), [once(R) for _ in range(TIMES)]
    for k in TARGETS:
        if X[k, "best"] is None:
            continue
        r = {"target": k, "distance": {n: [X[k, n], spread([y[k, n] for y in Y if y[k, n]])] for n in E if X[k, n]}}
        r["qubits"] = {n: size(d) for n, (d, _s) in r["distance"].items()}
        r["saved by the best"] = {n: [1 - r["qubits"]["best"] / q, spread([1 - size(y[k, "best"]) / size(y[k, n]) for y in Y if y[k, n] and y[k, "best"]])] for n, q in r["qubits"].items() if n != "best"}
        res.append(r)
        print("one error in 10^%d rounds:" % k, ", ".join("%s d %.2f(%.0f) n %.0f" % (n, d, 100 * s, r["qubits"][n]) for n, (d, s) in r["distance"].items()), "| the best saves",
              ", ".join("%.1f(%.1f) %% of %s" % (100 * a, 100 * s, n) for n, (a, s) in r["saved by the best"].items()))
    json.dump({"distances": [x[0] for x in E["best"]], "rows": res}, open(out, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
