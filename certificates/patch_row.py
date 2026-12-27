#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
patch_row.py -- surface-code patches in a row, neighbours joined and separated any number of times: every joining measures the product Z Z of two logical qubits by lattice surgery.

circuit(d, rounds, seams, p): the patches (one more than there are seams) have distance d and start in |0...0>; seams[j] lists the joint phases of patch j and patch j + 1 as (first, last) round, counted
from 1; gates and noise are those of joint_measurement.py (Stim's own memory circuits with all four strengths equal to p).  With one seam and one phase this is the circuit of joint_measurement.py.

Every edge of the graph of the Z checks to a side belongs to one side.  The sides are the outer left and the outer right one and, for every seam, the pieces between its joint phases: before the first one, between
the first and the second, ..., after the last.  There is one observable for each side, the parity of the faults at it, made of measured values alone:
    left, right       the last readout of the outer column of qubits
    before phase 1    the product of the new checks in the first round of phase 1, which is the outcome of this joint measurement
    between phases    the product of the new checks in the last round of one phase and in the first round of the next
    after the last    the product of the new checks in its last round and of the readout of the two columns of qubits next to the seam.
The outcome of phase k is the parity of the faults at the first k pieces of its seam, up to detectors.

    python patch_row.py test
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for q in (os.path.join(HERE, "..", "..", "runs"), os.path.join(HERE, "..", "runs")):      # the place of joint_measurement.py in the workshop and in the public record
    if os.path.isdir(q):
        sys.path.insert(0, q)
import joint_measurement as JM  # noqa: E402


def sides(rounds, seams):
    """names of the sides in the order of the observables"""
    return ["left", "right"] + ["seam %d piece %d" % (j, k) for j, q in enumerate(seams) for k in range(len(q) + 1)]


def circuit(d, rounds, seams, p):
    import stim
    n = len(seams) + 1
    for q in seams:
        assert all(b - a >= 1 for a, b in q) and all(c - b >= 2 for (_a, b), (c, _d) in zip(q, q[1:])) and (not q or (q[0][0] >= 2 and q[-1][1] <= rounds - 1)), "two joint rounds or more, one round apart or more"
    width = n * (d + 1) - 1
    seam_x = [j * (d + 1) + d for j in range(n - 1)]
    joined_at = [{j for j, q in enumerate(seams) if any(a <= t <= b for a, b in q)} for t in range(rounds + 2)]              # rounds 1 .. rounds; nothing is joined before and after

    def layout(J):
        """checks and qubits while the seams J are joined"""
        checks, a = {}, 0
        for j in range(n):
            if j == n - 1 or j not in J:
                checks.update(JM.plaquettes(a * (d + 1), j * (d + 1) + d, d))
                a = j + 1
        qubits = [(x, y) for x in range(width) for y in range(d) if x not in seam_x or seam_x.index(x) in J]
        return checks, qubits
    everything = {q for J in joined_at for q in layout(J)[0]}
    number = {}
    for x in range(width):
        for y in range(d):
            number[("q", (x, y))] = len(number)
    for q in sorted(everything):
        number[("c", q)] = len(number)
    c = stim.Circuit()
    for (what, (a, b)), k in number.items():
        c.append("QUBIT_COORDS", [k], (2 * a + 1, 2 * b + 1) if what == "q" else (2 * a, 2 * b))
    records = [0]

    def measure(gate, targets, *noise):
        c.append(gate, targets, *noise)
        first = records[0]
        records[0] += len(targets)
        return range(first, first + len(targets))

    def rec(ks):
        return [stim.target_rec(k - records[0]) for k in ks]

    def detector(q, t, kind, ks):
        c.append("DETECTOR", rec(ks), (2 * q[0], 2 * q[1], t, kind))

    def one_round(checks, qubits):
        have, X = set(qubits), [number[("c", q)] for q in checks if checks[q] == 1]
        c.append("TICK")
        c.append("DEPOLARIZE1", [number[("q", q)] for q in qubits], p)
        c.append("H", X)
        c.append("DEPOLARIZE1", X, p)
        c.append("TICK")
        for k in range(4):
            pairs = []
            for (i, j), kind in checks.items():
                dx, dy = (JM.ORDER_X if kind else JM.ORDER_Z)[k]
                q = (i - 1 + (dx + 1) // 2, j - 1 + (dy + 1) // 2)
                if q in have:
                    a, b = number[("c", (i, j))], number[("q", q)]
                    pairs += [a, b] if kind else [b, a]
            c.append("CX", pairs)
            c.append("DEPOLARIZE2", pairs, p)
            c.append("TICK")
        c.append("H", X)
        c.append("DEPOLARIZE1", X, p)
        c.append("TICK")
        A = [number[("c", q)] for q in checks]
        c.append("X_ERROR", A, p)
        r = measure("MR", A)
        c.append("X_ERROR", A, p)
        return dict(zip(checks, r))

    name = {s: i for i, s in enumerate(sides(rounds, seams))}
    new_checks = lambda j: [q for q in everything if q[0] in (seam_x[j], seam_x[j] + 1) and sum(q) % 2 == 0]                   # noqa: E731
    column = lambda x: [(x, y) for y in range(d)]                                                                         # noqa: E731
    apart, data = layout(set())
    start = [number[("q", q)] for q in data] + [number[("c", q)] for q in apart]
    c.append("R", start)
    c.append("X_ERROR", start, p)
    last, phase, out = {}, [0] * (n - 1), {}
    for t in range(1, rounds + 1):
        opened = sorted(joined_at[t] - joined_at[t - 1])
        for j in opened:
            new = [number[("q", q)] for q in column(seam_x[j])]
            c.append("RX", new)
            c.append("Z_ERROR", new, p)
            fresh = [number[("c", q)] for q in new_checks(j)]
            c.append("R", fresh)
            c.append("X_ERROR", fresh, p)
        checks, qubits = layout(joined_at[t])
        now = one_round(checks, qubits)
        for q, kind in checks.items():
            if q in last:
                more = [out[(x, y)] for x in (q[0] - 1, q[0]) for y in (q[1] - 1, q[1]) if (x, y) in out] if kind == 1 else []
                detector(q, t - 1, kind, [now[q], last[q]] + more)
            elif t == 1 and kind == 0:
                detector(q, t - 1, kind, [now[q]])
        for j in opened:                                                                          # the first round of a phase: this is the outcome; with the last round of the phase before it is a side
            c.append("OBSERVABLE_INCLUDE", rec([now[q] for q in new_checks(j)]), name["seam %d piece %d" % (j, phase[j])])
            phase[j] += 1
        last.update(now)
        out = {}
        for j in sorted(joined_at[t] - joined_at[t + 1]):
            c.append("OBSERVABLE_INCLUDE", rec([now[q] for q in new_checks(j)]), name["seam %d piece %d" % (j, phase[j])])
            new = [number[("q", q)] for q in column(seam_x[j])]
            c.append("Z_ERROR", new, p)
            out.update(zip(column(seam_x[j]), measure("MX", new)))
            for q in new_checks(j):
                del last[q]
    ends = [number[("q", q)] for q in data]
    c.append("X_ERROR", ends, p)
    out = dict(zip(data, measure("M", ends)))
    for (i, j), kind in apart.items():
        if kind == 0:
            detector((i, j), rounds, kind, [last[(i, j)]] + [out[q] for q in ((i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)) if q in out])
    c.append("OBSERVABLE_INCLUDE", rec([out[q] for q in column(0)]), name["left"])
    c.append("OBSERVABLE_INCLUDE", rec([out[q] for q in column(width - 1)]), name["right"])
    for j in range(n - 1):
        c.append("OBSERVABLE_INCLUDE", rec([out[q] for x in (seam_x[j] - 1, seam_x[j] + 1) for q in column(x)]), name["seam %d piece %d" % (j, len(seams[j]))])
    return c


def test():
    """no events and no flips without noise; one phase between two patches is the circuit of joint_measurement.py; every bit needs d faults (two phases, d = 3; three patches, d = 3)"""
    for d, rounds, seams in ((3, 9, [[(2, 3), (5, 6)]]), (3, 8, [[(2, 4)], [(3, 6)]]), (5, 7, [[(3, 4)], [(2, 3), (5, 6)], []]), (3, 5, [[]])):
        c = circuit(d, rounds, seams, 0.0)
        D, O = c.compile_detector_sampler(seed=1).sample(40, separate_observables=True)
        assert not D.any() and not O.any(), "events without noise: stop"
        print("d = %d, %d rounds, seams %s: %d detectors, quiet without noise" % (d, rounds, seams, c.num_detectors))
    for d, T in ((3, (2, 3, 2)), (5, (1, 4, 2))):
        a, b = circuit(d, sum(T), [[(T[0] + 1, T[0] + T[1])]], 1e-3), JM.circuit(d, 1e-3, T)

        def edges(c, keep):
            at = {i: tuple(int(round(x)) for x in y) for i, y in c.get_detector_coordinates().items()}
            z = {}
            for e in c.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened():
                if e.type == "error":
                    k = (tuple(sorted(at[t.val] for t in e.targets_copy() if t.is_relative_detector_id())), tuple(sorted(keep[t.val] for t in e.targets_copy() if t.is_logical_observable_id() and t.val in keep)))
                    z[k] = z.get(k, 0) + e.args_copy()[0]
            return z
        x, y = edges(a, {2: 0, 0: 1, 1: 2}), edges(b, {0: 0, 1: 1, 2: 2})
        assert x.keys() == y.keys() and all(abs(x[k] - y[k]) < 1e-9 for k in x), "not the circuit of joint_measurement.py: stop"
        print("d = %d, T = %s: the %d kinds of single errors of joint_measurement.py" % (d, T, len(x)))
    for d, rounds, seams in ((3, 11, [[(3, 5), (7, 9)]]), (3, 7, [[(3, 5)], [(2, 4)]])):
        c = circuit(d, rounds, seams, 1e-3)
        for i, s in enumerate(sides(rounds, seams)):
            one = c.copy()
            m = one.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened()
            w = shortest(m, i)
            print("d = %d, %d rounds, seams %s, side %s: %d faults" % (d, rounds, seams, s, w))
            assert w >= d, "fewer than d faults: stop"


def shortest(m, bit):
    """least number of faults that trigger nothing among the detectors of the Z checks and flip the bit: a shortest path in the doubled graph"""
    import stim
    at = m.get_detector_coordinates()
    Z = {i for i, x in at.items() if int(round(x[3])) == 0}
    near = {}
    for e in m:
        if e.type != "error":
            continue
        D = [t.val for t in e.targets_copy() if t.is_relative_detector_id() and t.val in Z]
        f = any(t.is_logical_observable_id() and t.val == bit for t in e.targets_copy())
        assert len(D) <= 2
        if D:
            a, b = D[0], D[1] if len(D) == 2 else "side"
            near.setdefault(a, set()).add((b, f)); near.setdefault(b, set()).add((a, f))
    best, level, seen = None, {("side", False)}, {("side", False)}
    n = 0
    while level and best is None:
        n += 1
        after = set()
        for a, f in level:
            for b, h in near[a]:
                z = (b, f ^ h)
                if z == ("side", True):
                    best = n
                if z not in seen and b != "side":
                    seen.add(z); after.add(z)
        level = after
    return best


if __name__ == "__main__":
    test()
