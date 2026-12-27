#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
three_values.py -- W, P and B are three values of one distribution function: with F(t) = Pr(D <= t), W = F(g), P = F(0), B = F(-g) (ties count half).
Remark of the Supplemental Material: in a repetition code in which the check counts faults (all weights equal), with independent faults of ANY probabilities, the number of
faults has a log-concave law, and so has its tail; hence W B <= P^2 for every margin.  Checked here with exact fractions for many random codes.  A second part shows that
with few parts of unequal weights the product can exceed P^2 (atoms), so that the condition on F is needed.

    python -I -X utf8 theory/three_values.py          writes theory/bound/three_values.json
"""
import json
import os
import random
from fractions import Fraction as Q
from itertools import product


def total(x):
    return sum(x, Q(0))


def count_law(p):
    """law of the number of faults, exact"""
    c = [Q(1)]
    for x in p:
        n = [Q(0)] * (len(c) + 1)
        for k, y in enumerate(c):
            n[k] += y * (1 - x)
            n[k + 1] += y * x
        c = n
    return c


def main():
    rng = random.Random(4)
    tests = bad = equal = 0
    for i in range(6000):
        d = rng.randint(1, 16)
        top = 999 if i % 2 else 200
        c = count_law([Q(rng.randint(1, top), 1000) for _ in range(d)])       # any probabilities, also above one half
        D = {d - 2 * k: y for k, y in enumerate(c)}                            # signed difference of the numbers of faults, positive if the majority is right
        P = total(y for t, y in D.items() if t < 0) + D.get(0, Q(0)) / 2
        for g in range(1 - d % 2, d + 2, 2):                                   # margins between two values of |D|: every rule that counting allows
            W, B = total(y for t, y in D.items() if t <= g), total(y for t, y in D.items() if t < -g)
            tests, bad, equal = tests + 1, bad + (W * B > P * P), equal + (W * B == P * P)
    print("equal weights, any probabilities, 1 to 16 bits: %d margins of 6000 codes, W B > P^2 in %d" % (tests, bad))
    worst = Q(0)
    for _ in range(3000):
        d = rng.randint(2, 6)
        w, p = [rng.randint(1, 6) for _ in range(d)], [Q(rng.randint(1, 499), 1000) for _ in range(d)]
        law = {}
        for e in product((0, 1), repeat=d):
            y, t = Q(1), 0
            for a, x, z in zip(e, p, w):
                y, t = y * (x if a else 1 - x), t + (-z if a else z)
            law[t] = law.get(t, 0) + y
        P = total(y for t, y in law.items() if t < 0) + law.get(0, Q(0)) / 2
        for g2 in range(1, 2 * sum(w), 2):
            g = Q(g2, 2)
            worst = max(worst, total(y for t, y in law.items() if t <= g) * total(y for t, y in law.items() if t < -g) / P ** 2)
    print("unequal weights, 2 to 6 parts: largest W B / P^2 = %.3f" % float(worst))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bound", "three_values.json")
    json.dump({"codes": 6000, "bits at most": 16, "margins": tests, "above": bad, "unequal weights, largest": float(worst)}, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
