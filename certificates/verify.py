#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify.py -- checks a certificate for the threshold that holds for EVERY decoder behind the check.  Python alone, no other library; all comparisons are between
whole numbers.

    python verify.py CERTIFICATE.json [CERTIFICATE.json ...]

THE STATEMENT.  Decoding graph of a memory experiment with the rotated surface code of any odd distance d and any number T of layers of detectors.  An edge between
two detectors has one of 12 displacements v_j (up to the sign six classes); every detector has one of the KINDS of surroundings that are listed: for each displacement
the probability k p / 15 of the edge that starts there (k = 0: no such edge), and the probability of an edge to the first and to the second side.  The check has the
whole-number weights W_c / 1000 for the six classes and one weight for the edges to each side.  The faults on any set of edges happen together with at most the product
of their probabilities.  Then for every margin g >= 0 and every decoder, even one that knows the faults and lies,

        P(wrong answer passes)  <=  C * exp(s g / 2) * N * r^(d-2),        N = T (d + 1) / 2 detectors next to the first side.

THE PROOF.  A wrong answer that passes comes with a path P from side to side in S + R_a (S: faults, R_a: the first explanation with this answer in the order below)
whose cost c(P) = weight of its edges that are no faults - weight of its faults is at most g.  So 1 <= exp(s (g - c(P)) / 2), and the probability is at most
exp(s g / 2) times the sum over all paths and all choices of the faults on them of the product of the letters

        exp(-s w / 2)  for an edge that is no fault,        q exp(s w / 2)  for one that is a fault.

THE RULE.  Explanations are ordered by weight, then by the sum of the numbers 17^c over their edges of class c, then by the sum of A_c . (twice the midpoint of the
edge).  Let R be a piece of P and H another way between its ends.  R_a + R + H explains the same events with the same answer and does not come before R_a, so
key(R) = key(edges that are no faults) - key(faults) <= key(H).  Two keys that agree in weight and in the second number have the same edges of every class, and then the
difference of the third number does not depend on the place.  Only ways H are used whose detectors lie in the coordinate box of the detectors of R: they are there at
every place of every code, because the detectors of a memory experiment are all points of a lattice in a box, and two detectors with a listed displacement are joined.

THE TABLE.  A state is an allowed word of K - 1 steps with its fault marks.  V > 0 is given for every state, and for every kind of detector at which the state can end

        sum over the next steps that exist there and that end no forbidden piece:  letter * r^(-advance) * V(next state)  +  letters of the edge to the second side  <=  V(state).

By induction over the number of steps, V(state) * r^(columns still to go) bounds everything that can follow.  Letters are rounded up to multiples of 2^-28.
"""
import itertools
import json
import math
import sys
import time
from decimal import Decimal, ROUND_CEILING, getcontext

if not __debug__:
    raise SystemExit("every check in here is an assert, and python -O would switch them off: run without -O")

getcontext().prec = 50
L1, V1 = 1 << 28, 1 << 30


def up(x):
    """a whole number that is at least x * 2^28"""
    return int((x * L1).to_integral_value(rounding=ROUND_CEILING)) + 1


def allowed_words(v, cls, W, A, K):
    """for l = 1 .. K the set of the words of l marked steps in which no piece is forbidden; a letter is 2 j + mark"""
    n = len(v)
    M1, M2 = 1 << 20, 1 << 46                                                                  # third number below 2^19, second below 2^25
    base = [W[cls[j]] * M2 + 17 ** cls[j] * M1 for j in range(n)]

    def walk(seq):
        """end, box and the key of every step of a way that starts at 0"""
        x, lo, hi, keys = (0, 0, 0), (0, 0, 0), (0, 0, 0), []
        for j in seq:
            y = tuple(a + b for a, b in zip(x, v[j]))
            keys.append(base[j] + sum(a * (b + c) for a, b, c in zip(A[cls[j]], x, y)))        # A . (x + y): twice the midpoint
            x, lo, hi = y, tuple(map(min, lo, y)), tuple(map(max, hi, y))
        return x, lo, hi, keys

    ways = {}
    walks = {seq: walk(seq) for l in range(1, K + 1) for seq in itertools.product(range(n), repeat=l)}
    for seq, (x, lo, hi, keys) in walks.items():
        ways.setdefault(x, []).append((sum(keys), lo, hi))
    for x in ways:
        ways[x].sort()
    best = {}

    def first(x, lo, hi):
        if (x, lo, hi) not in best:
            best[x, lo, hi] = next(k for k, a, b in ways[x] if all(p >= q for p, q in zip(a, lo)) and all(p <= q for p, q in zip(b, hi)))
        return best[x, lo, hi]

    words = [None, set()]
    for l in range(1, K + 1):
        if l > 1:
            words.append(set())
        for seq in itertools.product(range(n), repeat=l):
            x, lo, hi, keys = walks[seq]
            if x == (0, 0, 0):
                continue                                                                       # a path does not come back to a detector
            least = first(x, lo, hi)
            for marks in itertools.product((0, 1), repeat=l):
                if sum(-k if m else k for k, m in zip(keys, marks)) <= least:
                    w = tuple(2 * j + m for j, m in zip(seq, marks))
                    if l == 1 or (w[1:] in words[l - 1] and w[:-1] in words[l - 1]):
                        words[l].add(w)
    return words


def check(name):
    t, x = time.time(), json.load(open(name, encoding="utf-8"))
    v, kinds, K = [tuple(a) for a in x["displacements"]], x["kinds"], x["K"]
    n = len(v)
    neg = [v.index(tuple(-a for a in u)) for u in v]
    cls, classes = [None] * n, 0
    for j in range(n):
        if cls[j] is None:
            cls[j] = cls[neg[j]] = classes
            classes += 1
    W, A, side = x["weights"], x["order"], x["side_weights"]
    p, s, r = Decimal(x["p"]), Decimal(x["s"]), Decimal(x["r"])
    assert len(W) == classes == 6 and all(a > 0 for a in W + side) and 0 < r < 1 and 0 < s <= 1 and K >= 2
    assert max(abs(a) for u in A for a in u) * 3 * 2 * 3 * K * K < 1 << 19 and 17 ** 5 * 2 * K < 1 << 25
    for k in kinds:                                                                            # k: 12 edges, first side, second side
        assert len(k) == n + 2 and min(k) >= 0
    advance = [x["direction"] * u[x["axis"]] for u in v]
    w = [Decimal(a) / 1000 for a in W]
    e = {(j, m): ((s * w[cls[j]] / 2).exp() if m else (-s * w[cls[j]] / 2).exp()) * r ** (-advance[j]) for j in range(n) for m in (0, 1)}
    letter = [[0] * (2 * n) for _ in kinds]
    ends = [[0, 0] for _ in kinds]
    for i, k in enumerate(kinds):
        for j in range(n):
            if k[j]:
                letter[i][2 * j] = up(e[j, 0])
                letter[i][2 * j + 1] = up(e[j, 1] * k[j] * p / 15)
        for a in (0, 1):
            if k[n + a]:
                u = s * Decimal(side[a]) / 2000
                ends[i][a] = up((-u).exp() + (u.exp()) * k[n + a] * p / 15)
    words = allowed_words(v, cls, W, A, K)
    states, table = sorted(words[K - 1]), x["table"]
    assert len(states) == len(table) and min(table) > 0
    V = dict(zip(states, table))
    after = {}
    for u in words[K]:
        after.setdefault(u[:-1], []).append(u)
    count, tight = 0, 0
    at = [[i for i, k in enumerate(kinds) if k[neg[j]]] for j in range(n)]                     # the kinds at which step j can end: the way back exists there
    for z in states:
        go = [(u[-1], V[u[1:]]) for u in after.get(z, ())]
        for i in at[z[-1] // 2]:
            L = letter[i]
            left = sum(L[a] * b for a, b in go) + ends[i][1] * V1
            assert left <= L1 * V[z], "the certificate fails"
            count += 1
            tight = max(tight, Decimal(left) / (L1 * V[z]))
    # words shorter than K - 1 steps, down to the empty one behind the edge that leaves the first side: values rounded up
    U = V
    for l in range(K - 2, -1, -1):
        shorter, more = {}, {}
        for u in words[l + 1]:
            more.setdefault(u[:-1], []).append((u[-1], U[u]))
        for z in (words[l] if l else [()]):
            for i in (at[z[-1] // 2] if l else range(len(kinds))):
                q = -(-(sum(letter[i][a] * b for a, b in more.get(z, ())) + ends[i][1] * V1) // L1)
                if l:
                    shorter[z] = max(shorter.get(z, 1), q)
                else:
                    shorter[i] = q
        U = shorter
    C = max(Decimal(ends[i][0]) * U[i] / L1 / V1 for i in range(len(kinds)))
    assert C <= Decimal(x["C"]), "the constant is larger than the one that is stated"
    print("%s: p = %s, K = %d, %d kinds of detectors, %d states, %d inequalities hold (closest %.6f)\n    every d, T, g >= 0 and every decoder:  C exp(%s g) (T (d+1) / 2) r^(d-2),  r = %s,  C = %s (computed %.4f);  %.0f s" % (
        x["name"], x["p"], K, len(kinds), len(states), count, tight, s / 2, x["r"], x["C"], C, time.time() - t), flush=True)
    return count, C


if __name__ == "__main__":
    for f in sys.argv[1:]:
        check(f)
