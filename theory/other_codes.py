#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
other_codes.py -- how far must a local step that commits and forgets look, in codes that are not a surface code?

General statement (log, 2026-12-23 18:25 UTC).  Let P be a set of faults with no syndrome that flips a logical operator,
split into disjoint parts P = A + B + E with |A|, |B| <= t = floor((d - 1) / 2).  If the step clears E when E is alone and no
decision sees an event of E together with an event of A + E (the events of B), then A and B leave the same events after the
step and need opposite answers: no second decoder that receives only what is left is right on both.
Here: data faults of one kind only (one error type, perfect checks); a decision about a qubit sees every check at graph
distance <= 2 R - 1 from it (R = 1: its own checks), so two checks are seen together by some decision if and only if their
distance, counted in steps "share a qubit", is at most 2 R - 1.

For each code: all the lightest logical operators through one qubit of each kind (translations give the others), every
split, and the largest distance between the events of E and the events of B:   reach_needed = that distance (a step whose
decisions link checks only up to a smaller distance loses, whatever the second decoder is).
And the other side: the least number of faults F that look, in the view of the decision about qubit e, exactly like the
single fault e, without being equivalent to it.  If it is larger than t for every e, the rule "correct e only if every
explanation in view with at most t faults contains it" (one fixed lightest representative per class) clears every single
fault and never raises the number of faults: with it nothing is lost.

usage: python -I -X utf8 -B theory/other_codes.py surface 5 7 9 | colour 5 7 9 | bb 72 90 108 144
       python -I -X utf8 -B theory/other_codes.py bbview 288 3        (only the second side, one code, one reach R)
"""
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BB = {72: (6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], 12, 6),
      90: (15, 3, [(9, 0), (0, 1), (0, 2)], [(0, 0), (2, 0), (7, 0)], 8, 10),
      108: (9, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], 8, 10),
      144: (12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], 12, 12),
      288: (12, 12, [(3, 0), (0, 2), (0, 7)], [(0, 3), (1, 0), (2, 0)], 12, 18),
      360: (30, 6, [(9, 0), (0, 1), (0, 2)], [(0, 3), (25, 0), (26, 0)], 12, 24),      # distance: the published upper bound
      756: (21, 18, [(3, 0), (0, 10), (0, 17)], [(0, 5), (3, 0), (19, 0)], 16, 34)}    # distance: the published upper bound


def rank2(M):
    rows = [int("".join(map(str, r)), 2) for r in np.asarray(M, dtype=int).tolist()]
    r = 0
    while rows:
        p = rows.pop()
        if p:
            r += 1
            low = p & -p
            rows = [x ^ p if x & low else x for x in rows]
    return r


def bb_code(n):
    l, m, A, B, k, d = BB[n]
    def mat(terms):
        M = np.zeros((l * m, l * m), dtype=np.uint8)
        for i in range(l):
            for j in range(m):
                for a, b in terms:
                    M[i * m + j, ((i + a) % l) * m + (j + b) % m] ^= 1
        return M
    a, b = mat(A), mat(B)
    HX, HZ = np.hstack([a, b]), np.hstack([b.T, a.T])
    assert not ((HX.astype(int) @ HZ.T.astype(int)) & 1).any()
    assert n - rank2(HX) - rank2(HZ) == k
    return HX, HZ, d, [0, l * m]


def surface_code(d):
    """Rotated surface code, data faults of one kind: Z-type checks H, X-type stabilisers S."""
    q = lambda r, c: r * d + c
    H, S = [], []
    for r in range(-1, d):
        for c in range(-1, d):
            cells = [q(i, j) for i, j in ((r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)) if 0 <= i < d and 0 <= j < d]
            kind = (r + c) % 2
            if len(cells) == 4 or (len(cells) == 2 and ((kind == 0 and r in (-1, d - 1)) or (kind == 1 and c in (-1, d - 1)))):
                row = np.zeros(d * d, dtype=np.uint8)
                row[cells] = 1
                (H if kind else S).append(row)
    H, S = np.array(H), np.array(S)
    assert len(H) + len(S) == d * d - 1 and not ((H.astype(int) @ S.T.astype(int)) & 1).any()
    return S, H, d, list(range(d * d))


def colour_code(d):
    """Triangular 6.6.6 colour code: one kind of check (faults of the other kind), each check on 4 or 6 qubits."""
    w = d + (d - 1) // 2
    cells = [(x, y) for y in range(w) for x in range(w - y)]
    data = {c: i for i, c in enumerate(c for c in cells if (c[0] + 2 * c[1]) % 3 != 2)}
    H = []
    for x, y in cells:
        if (x + 2 * y) % 3 == 2:
            row = np.zeros(len(data), dtype=np.uint8)
            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)):
                if (x + a, y + b) in data:
                    row[data[(x + a, y + b)]] = 1
            H.append(row)
    H = np.array(H)
    n = len(data)
    assert n == (3 * d * d + 1) // 4 and len(H) == (n - 1) // 2 and rank2(H) == len(H), (n, len(H))
    assert not ((H.astype(int) @ H.T.astype(int)) & 1).any() and set(H.sum(axis=1).tolist()) <= {4, 6}
    return H, H, d, list(range(n))


class Code:
    """Faults = columns of H (checks that see them); S = stabilisers of the kind of the faults."""
    def __init__(self, S, H, d, starts):
        self.H, self.S, self.d, self.t, self.starts = H, S, d, (d - 1) // 2, starts
        self.m, self.n = H.shape
        self.cols = [sum(1 << int(c) for c in np.flatnonzero(H[:, q])) for q in range(self.n)]
        self.rows = [[int(q) for q in np.flatnonzero(H[c])] for c in range(self.m)]
        self.wmax = max(int(H[:, q].sum()) for q in range(self.n))
        # reduced basis of the stabilisers, to ask whether a set without events is trivial
        self.basis = {}
        for r in S:
            v = sum(1 << int(q) for q in np.flatnonzero(r))
            v = self.reduce(v)
            if v:
                self.basis[v.bit_length()] = v
        # distance between checks: steps "share a qubit"
        adj = (H.astype(int) @ H.T.astype(int)) > 0
        D = np.full((self.m, self.m), 99, dtype=int)
        np.fill_diagonal(D, 0)
        reach = np.eye(self.m, dtype=bool)
        for s in range(1, 60):
            new = (reach.astype(int) @ adj.astype(int)) > 0
            D[new & ~reach] = s
            if (new == reach).all():
                break
            reach = new
        self.D = D
        self.ball = [[sum(1 << int(c) for c in np.flatnonzero(D[a] <= s)) for a in range(self.m)] for s in range(0, int(D[D < 99].max()) + 2)]

    def reduce(self, v):
        while v:
            b = self.basis.get(v.bit_length())
            if b is None:
                return v
            v ^= b
        return 0

    def view(self, q, R):
        """Checks at graph distance <= 2 R - 1 from qubit q."""
        out = 0
        for c in np.flatnonzero(self.H[:, q]):
            out |= self.ball[min(R - 1, len(self.ball) - 1)][int(c)]
        return out

    def light_logicals(self, w):
        """Every set of w faults through a starting qubit, without events, that is not a product of stabilisers."""
        found = set()
        cols, rows, wm = self.cols, self.rows, self.wmax
        for q0 in self.starts:
            stack = [(cols[q0], 1 << q0, w - 1, 0)]
            while stack:
                s, F, left, ban = stack.pop()
                if not s:
                    if left == 0 and self.reduce(F):
                        found.add(F)
                    continue
                if bin(s).count("1") > wm * left:
                    continue
                c = (s & -s).bit_length() - 1
                b = ban
                for q in rows[c]:
                    bit = 1 << q
                    if F & bit or b & bit:
                        continue
                    stack.append((s ^ cols[q], F | bit, left - 1, b))
                    b |= bit
        return found


def bits(F):
    out = []
    while F:
        low = F & -F
        out.append(low.bit_length() - 1)
        F ^= low
    return out


def reach_needed(code, log):
    """Largest distance between the events of E and those of B over all lightest logical sets and splits."""
    d, t = code.d, code.t
    ne = d - 2 * t
    L = code.light_logicals(d)
    best, arg, hist = -1, None, {}
    for P in L:
        qs = bits(P)
        for E in itertools.combinations(qs, ne):
            sE = 0
            for q in E:
                sE ^= code.cols[q]
            if not sE:
                continue
            near = [0] * len(code.ball)
            for s in range(len(code.ball)):
                for c in bits(sE):
                    near[s] |= code.ball[s][c]
            rest = [q for q in qs if q not in E]
            for B in itertools.combinations(rest, t):
                sB = 0
                for q in B:
                    sB ^= code.cols[q]
                g = next(s for s in range(len(near)) if near[s] & sB)
                hist[g] = hist.get(g, 0) + 1
                if g > best:
                    best, arg = g, (list(E), list(B), [q for q in rest if q not in B])
    return best, arg, len(L), hist


def least_lookalike(code, R, cap):
    """Least number of faults F, not equivalent to the single fault e, that look like e in the view of the decision about e;
    None if there is none with at most cap faults.  Largest danger = the least over e."""
    best = None
    for e in code.starts:
        V = code.view(e, R)
        lim = cap if best is None else best - 1
        stack = [(code.cols[e], 1 << e, 0, 0)]
        while stack:
            s, G, used, ban = stack.pop()
            vis = s & V
            if not vis:
                if s and used <= lim:
                    lim, best = used - 1, used
                    continue
                if s:
                    continue
                continue            # no events at all: equivalent to e, or a logical set (at least d faults)
            if used + -(-bin(vis).count("1") // code.wmax) > lim:
                continue
            c = (vis & -vis).bit_length() - 1
            b = ban
            for q in code.rows[c]:
                bit = 1 << q
                if G & bit or b & bit:
                    continue
                stack.append((s ^ code.cols[q], G | bit, used + 1, b))
                b |= bit
    return best


def study(name, code, log=print):
    t0 = time.time()
    seen = {R: [bin(code.view(q, R)).count("1") for q in code.starts] for R in (1, 2, 3, 4, 5, 6)}
    r, arg, nL, hist = reach_needed(code, log)
    out = {"code": name, "faults": code.n, "checks": code.m, "d": code.d, "t": code.t, "faults_in_E": code.d - 2 * code.t, "lightest_logical_sets_through_the_starts": nL,
           "largest_distance_between_events_of_E_and_B": r, "example_E_B_A": arg, "splits_by_distance": hist, "largest_distance_between_checks": int(code.D[code.D < 99].max()), "views": {}}
    log("%s: %d faults, %d checks, d = %d (corrects %d); %d lightest logical sets through the starting qubits; events of E and of B at distance up to %d (largest distance in the code %d)  [%.0f s]"
        % (name, code.n, code.m, code.d, code.t, nL, r, out["largest_distance_between_checks"], time.time() - t0))
    for R in (1, 2, 3, 4, 5, 6):
        loses = (2 * R - 1) < r
        w = least_lookalike(code, R, code.t)
        out["views"][R] = {"checks_seen_max": max(seen[R]), "checks_seen_mean": float(np.mean(seen[R])), "any_rule_loses": loses, "least_lookalike_up_to_t": w}
        log("   R = %d: a decision sees up to %d of %d checks (%.0f %%); any rule that clears E loses: %s; least look-alike with at most %d faults: %s  [%.0f s]"
            % (R, max(seen[R]), code.m, 100.0 * max(seen[R]) / code.m, "yes" if loses else "not by this argument", code.t, w if w is not None else "none: nothing need be lost", time.time() - t0))
        if w is None and not loses:
            break
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    kind, sizes = sys.argv[1], [int(a) for a in sys.argv[2:]]
    if kind == "bbview":
        t0, (n, R) = time.time(), sizes
        code = Code(*bb_code(n))
        w = least_lookalike(code, R, code.t)
        rec = {"code": "bb %d" % n, "d": code.d, "t": code.t, "R": R, "checks": code.m, "checks_seen_max": max(bin(code.view(q, R)).count("1") for q in code.starts),
               "least_lookalike_up_to_t": w, "seconds": time.time() - t0}
        print(json.dumps(rec))
        json.dump(rec, open(os.path.join(HERE, "other_codes_bbview_%d_R%d.json" % (n, R)), "w", encoding="utf-8"), indent=1)
        sys.exit()
    res = []
    for s in sizes:
        code = Code(*{"surface": surface_code, "colour": colour_code, "bb": bb_code}[kind](s))
        res.append(study("%s %d" % (kind, s), code))
    json.dump(res, open(os.path.join(HERE, "other_codes_%s_%s.json" % (kind, "_".join(map(str, sizes)))), "w", encoding="utf-8"), indent=1)
