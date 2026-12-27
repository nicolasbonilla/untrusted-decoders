#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
patch_grid.py -- computations with surface-code patches on a grid: neighbours side by side are joined and separated to measure Z Z, neighbours above each other to measure X X, in any order and any number of times.

circuit(d, rounds, H, V, start, end, p):  patch (a, b) stands in column a and row b.  H[(a, b)] lists the joint phases (first, last round) of (a, b) and (a + 1, b), V[(a, b)] those of (a, b) and (a, b + 1);
start[(a, b)] and end[(a, b)] are 0 for |0...0> and readout in the Z basis, 1 for |+...+> and readout in the X basis.  Gates and noise are those of joint_measurement.py (Stim's own memory circuits with all four
strengths equal to p).  A patch is never joined sideways and upwards in the same round or in two successive rounds (rules()).

The detectors of one kind (0: Z checks, 1: X checks) fill every second point of a box, but for the missing places: missing().  An edge that crosses a gap (for kind 0 the gap between two patches above each other, for
kind 1 that between two patches side by side) is there only while the two patches are joined: is_open().

    python patch_grid.py            tests: no events without noise, the detectors are where missing() says, a row of patches is the circuit of patch_row.py, and a CNOT gate
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for q in (os.path.join(HERE, "..", "..", "runs"), os.path.join(HERE, "..", "runs")):      # the place of joint_measurement.py in the workshop and in the public record
    if os.path.isdir(q):
        sys.path.insert(0, q)
import joint_measurement as JM  # noqa: E402


def size(H, V, start):
    return 1 + max(a for a, _b in start), 1 + max(b for _a, b in start)


def rules(rounds, H, V, start, end, shortest=3):
    """stops if the plan is not one that the circuit and the theorem allow"""
    nx, ny = size(H, V, start)
    assert set(start) == set(end) == {(a, b) for a in range(nx) for b in range(ny)}
    assert all((a, b) in start and (a + 1, b) in start for a, b in H) and all((a, b) in start and (a, b + 1) in start for a, b in V)
    side = {q: set() for q in start}
    up = {q: set() for q in start}
    for S, busy, step in ((H, side, (1, 0)), (V, up, (0, 1))):
        for (a, b), q in S.items():
            assert all(g - f + 1 >= shortest for f, g in q) and all(f2 - g1 >= 2 for (_f, g1), (f2, _g) in zip(q, q[1:])) and (not q or (q[0][0] >= 2 and q[-1][1] <= rounds - 1)), "a joining is too short, or too close to another one"
            for f, g in q:
                for z in ((a, b), (a + step[0], b + step[1])):
                    busy[z].update(range(f, g + 1))
    for q in start:
        assert not any(t + s in up[q] for t in side[q] for s in (-1, 0, 1)), "a patch is joined sideways and upwards without a round between"


def plaquettes(x0, x1, y0, y1):
    """checks of a patch with the columns x0 .. x1 - 1 and the rows y0 .. y1 - 1: kind 0 for Z and 1 for X; X checks at the left and right sides, Z checks above and below"""
    out = {}
    for i in range(x0, x1 + 1):
        for j in range(y0, y1 + 1):
            kind = (i + j) % 2
            if (i in (x0, x1) and kind == 0) or (j in (y0, y1) and kind == 1):
                continue
            out[(i, j)] = kind
    return out


def circuit(d, rounds, H, V, start, end, p, marks=None):
    """marks: a dictionary that is filled with the numbers of the results: ("outcome", s, t) of the new checks in the first round t of a joining, ("seam", s, t) of the qubits between the patches after its last round t,
    by qubit, "read" of the last readout, by qubit; s = ("H" or "V", a, b)"""
    import stim
    n = d + 1
    nx, ny = size(H, V, start)
    on = lambda q, t: any(f <= t <= g for f, g in q)                                                                     # noqa: E731
    seam_qubits = {}
    for (a, b) in H:
        seam_qubits[("H", a, b)] = [(a * n + d, b * n + y) for y in range(d)]
    for (a, b) in V:
        seam_qubits[("V", a, b)] = [(a * n + x, b * n + d) for x in range(d)]
    new_checks = {("H", a, b): [(i, j) for i in (a * n + d, a * n + d + 1) for j in range(b * n, b * n + d + 1) if (i + j) % 2 == 0] for a, b in H}
    new_checks.update({("V", a, b): [(i, j) for j in (b * n + d, b * n + d + 1) for i in range(a * n, a * n + d + 1) if (i + j) % 2 == 1] for a, b in V})
    joined = [set() for _ in range(rounds + 2)]
    for name, S in (("H", H), ("V", V)):
        for (a, b), q in S.items():
            for t in range(1, rounds + 1):
                if on(q, t):
                    joined[t].add((name, a, b))

    def layout(J):
        checks, qubits, done = {}, [], set()
        for a in range(nx):
            for b in range(ny):
                qubits += [(a * n + x, b * n + y) for x in range(d) for y in range(d)]
                if (a, b) in done:
                    continue
                a1, b1 = a, b
                while ("H", a1, b) in J:
                    a1 += 1
                while ("V", a, b1) in J:
                    b1 += 1
                if ("H", a - 1, b) in J or ("V", a, b - 1) in J:
                    continue                                                                                             # belongs to a rod that begins elsewhere
                done.update((u, w) for u in range(a, a1 + 1) for w in range(b, b1 + 1))
                checks.update(plaquettes(a * n, a1 * n + d, b * n, b1 * n + d))
        for s in J:
            qubits += seam_qubits[s]
        return checks, sorted(qubits)
    lay = [layout(J) for J in joined]
    number = {}
    for q in sorted({q for _c, Q in lay for q in Q}):
        number[("q", q)] = len(number)
    for q in sorted({q for c_, _q in lay for q in c_}):
        number[("c", q)] = len(number)
    c = stim.Circuit()
    for (what, (a, b)), k in number.items():
        c.append("QUBIT_COORDS", [k], (2 * a + 1, 2 * b + 1) if what == "q" else (2 * a, 2 * b))
    records = [0]

    def measure(gate, targets):
        c.append(gate, targets)
        first = records[0]
        records[0] += len(targets)
        return range(first, first + len(targets))

    def detector(q, t, kind, ks):
        c.append("DETECTOR", [stim.target_rec(k - records[0]) for k in ks], (2 * q[0], 2 * q[1], t, kind))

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
    apart, data = lay[1]
    assert not joined[1] and not joined[rounds]
    of = lambda q: (min(q[0] // n, nx - 1), min(q[1] // n, ny - 1))                                                       # the patch of a qubit or of a check (while the patches are apart)   # noqa: E731
    for basis in (0, 1):
        z = [number[("q", q)] for q in data if start[of(q)] == basis]
        if z:
            c.append("RX" if basis else "R", z)
            c.append("Z_ERROR" if basis else "X_ERROR", z, p)
    z = [number[("c", q)] for q in apart]
    c.append("R", z)
    c.append("X_ERROR", z, p)
    last, out = {}, {}
    marks = {} if marks is None else marks
    for t in range(1, rounds + 1):
        opened = sorted(joined[t] - joined[t - 1])
        for s in opened:
            new = [number[("q", q)] for q in seam_qubits[s]]
            c.append("RX" if s[0] == "H" else "R", new)
            c.append("Z_ERROR" if s[0] == "H" else "X_ERROR", new, p)
            fresh = [number[("c", q)] for q in new_checks[s]]
            c.append("R", fresh)
            c.append("X_ERROR", fresh, p)
        checks, qubits = lay[t]
        now = one_round(checks, qubits)
        for q, kind in checks.items():
            if q in last:
                around = [(x, y) for x in (q[0] - 1, q[0]) for y in (q[1] - 1, q[1])]
                more = [out[z] for z in around if z in out and out[z] is not None and seam_kind[z] == ("H" if kind else "V")]
                detector(q, t - 1, kind, [now[q], last[q]] + more)
            elif t == 1 and start[of(q)] == kind:
                detector(q, t - 1, kind, [now[q]])
        for s in opened:
            marks["outcome", s, t] = [now[q] for q in new_checks[s]]
        last.update(now)
        out, seam_kind = {}, {}
        for s in sorted(joined[t] - joined[t + 1]):
            new = [number[("q", q)] for q in seam_qubits[s]]
            c.append("Z_ERROR" if s[0] == "H" else "X_ERROR", new, p)
            for q, r in zip(seam_qubits[s], measure("MX" if s[0] == "H" else "M", new)):
                out[q], seam_kind[q] = r, s[0]
                marks.setdefault(("seam", s, t), {})[q] = r
            for q in new_checks[s]:
                del last[q]
    read = {}
    for basis in (0, 1):
        Q = [q for q in data if end[of(q)] == basis]
        if Q:
            z = [number[("q", q)] for q in Q]
            c.append("Z_ERROR" if basis else "X_ERROR", z, p)
            read.update(zip(Q, measure("MX" if basis else "M", z)))
    marks["read"] = read
    for (i, j), kind in apart.items():
        if end[of((i, j))] == kind:
            detector((i, j), rounds, kind, [last[(i, j)]] + [read[q] for q in ((i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)) if q in read and of(q) == of((i, j))])
    return c


def missing(d, rounds, H, V, start, end, kind):
    """(places with a detector, places without one) of the kind: points (i, j, l) with i + j even (kind 0) or odd (kind 1), l = 0 .. rounds"""
    n = d + 1
    nx, ny = size(H, V, start)
    there, lost = set(), set()
    S = H if kind == 0 else V
    for i in range(nx * n):
        for j in range(ny * n):
            if (i + j) % 2 != kind:
                continue
            q = (i // n, j // n)
            k = i % n if kind == 0 else j % n                                                                            # 0 and d: the two columns (rows) next to the sides, whose checks exist only while the patch is joined there
            seam = None
            if k == d:
                seam = q
            elif k == 0:
                seam = (q[0] - 1, q[1]) if kind == 0 else (q[0], q[1] - 1)
            for l in range(rounds + 1):
                if seam is None:
                    ok = (l >= 1 or start[q] == kind) and (l <= rounds - 1 or end[q] == kind)
                else:
                    ok = any(f <= l <= g - 1 for f, g in S.get(seam, ()))
                (there if ok else lost).add((i, j, l))
    return there, lost


def crossing(d, kind, x, y):
    """the gap that lies between two places: None or (column, row) of the lower or left one of the two patches"""
    n = d + 1
    if kind == 0:
        b, c = sorted((x[1] // n, y[1] // n))
        return None if b == c else b
    a, c = sorted((x[0] // n, y[0] // n))
    return None if a == c else a


def is_open(d, H, V, kind, x, y):
    """whether an edge between the places x and y, x with a detector, can exist: it crosses no gap, or the two patches are joined and both layers lie in the time of the joining"""
    g = crossing(d, kind, x, y)
    if g is None:
        return True
    n = d + 1
    q = (x[0] // n, g) if kind == 0 else (g, x[1] // n)
    return any(f - 1 <= min(x[2], y[2]) and max(x[2], y[2]) <= e for f, e in (V if kind == 0 else H).get(q, ()))


def cnot(d, J, basis, p):
    """a CNOT gate: control (0, 0) in |+>, target (1, 1) in |0>, auxiliary patch (1, 0) in |+>, joined to the control (Z Z), then to the target (X X), and read out in the Z basis; control and target are read out in the
    basis given.  The circuit and the results whose parity is fixed: the pair is left in the state that a CNOT gate makes, with the corrections that the outcomes tell"""
    f, g = 2, J + 3
    start = {(0, 0): 1, (1, 0): 1, (1, 1): 0, (0, 1): 0}
    end = {(0, 0): basis, (1, 0): 0, (1, 1): basis, (0, 1): 0}
    H, V, m = {(0, 0): [(f, f + J - 1)], (0, 1): []}, {(0, 0): [], (1, 0): [(g, g + J - 1)]}, {}
    c = circuit(d, g + J, H, V, start, end, p, m)
    n, read = d + 1, m["read"]
    if basis == 0:                                                                                                       # Z of the control on its last column, Z of the others on their first one
        z = m["outcome", ("H", 0, 0), f] + [read[(d - 1, y)] for y in range(d)] + [read[(n, y)] for y in range(d)] + [read[(n, n + y)] for y in range(d)] + [m["seam", ("V", 1, 0), g + J - 1][(n, d)]]
    else:                                                                                                                # X of the control on its last row, X of the target on its first one
        z = m["outcome", ("V", 1, 0), g] + [read[(x, d - 1)] for x in range(d)] + [read[(n + x, n)] for x in range(d)] + [m["seam", ("H", 0, 0), f + J - 1][(d, d - 1)]]
    return c, z


def test():
    import numpy as np
    import stim

    def quiet(d, rounds, plan_, name):
        c = circuit(d, rounds, *plan_, 0.0)
        assert not c.compile_detector_sampler(seed=1).sample(64).any(), "events without noise: stop"
        at = {tuple(int(round(z)) for z in x) for x in c.get_detector_coordinates().values()}
        for kind in (0, 1):
            assert {(x[0] // 2, x[1] // 2, x[2]) for x in at if x[3] == kind} == missing(d, rounds, *plan_, kind)[0], "a detector is not where it was thought: stop"
        print("%s, d = %d, %d rounds: %d detectors, quiet without noise, all in their places" % (name, d, rounds, len(at)))
    for d, nx, ny, rounds, seed in ((3, 1, 1, 4, 0), (3, 2, 1, 9, 1), (3, 1, 2, 9, 2), (3, 2, 2, 14, 3), (3, 3, 2, 16, 5), (5, 2, 2, 12, 6)):
        quiet(d, rounds, plan(nx, ny, rounds, seed), "%d x %d patches" % (nx, ny))

    import patch_row as PR

    def edges(c):
        at = {i: tuple(int(round(x)) for x in y) for i, y in c.get_detector_coordinates().items()}
        z = {}
        for e in c.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened():
            if e.type == "error":
                k = tuple(sorted(at[t.val] for t in e.targets_copy() if t.is_relative_detector_id()))
                z[k] = z.get(k, 0) + e.args_copy()[0]
        return z
    for d, rounds, seams in ((3, 9, [[(2, 4), (6, 8)]]), (3, 9, [[(2, 4)], [(3, 6)]])):
        n = len(seams) + 1
        x = edges(circuit(d, rounds, {(a, 0): q for a, q in enumerate(seams)}, {}, {(a, 0): 0 for a in range(n)}, {(a, 0): 0 for a in range(n)}, 1e-3))
        y = edges(PR.circuit(d, rounds, seams, 1e-3))
        x.pop((), None), y.pop((), None)
        assert x.keys() == y.keys() and all(abs(x[k] - y[k]) < 1e-9 for k in x), "not the circuit of patch_row.py: stop"
        print("d = %d, %d rounds, %s: the %d kinds of single errors of patch_row.py" % (d, rounds, seams, len(x)))
    for basis in (0, 1):
        for d, J in ((3, 3), (5, 5), (5, 3), (3, 5)):
            c, z = cnot(d, J, basis, 0.0)
            m = c.compile_sampler(seed=2).sample(400)
            assert not np.bitwise_xor.reduce(m[:, z], axis=1).any() and all(0 < m[:, k].sum() < 400 for k in z[:1]), "the parity of the CNOT gate is not fixed: stop"
            c, z = cnot(d, J, basis, 1e-3)
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(k - c.num_measurements) for k in z], 0)
            w = len(c.shortest_graphlike_error())
            assert w == min(d, J), "fewer faults than expected flip the parity of the CNOT gate: stop"
            print("CNOT gate, d = %d, joinings of %d rounds, read out in the %s basis: the parity of %d results is fixed without noise; %d faults flip it without an event" % (d, J, "ZX"[basis], len(z), w))


def plan(nx, ny, rounds, seed, longest=6, busy=0.6):
    """a random plan that rules() allows"""
    R = random.Random(seed)
    patches = [(a, b) for a in range(nx) for b in range(ny)]
    start, end = {q: R.randrange(2) for q in patches}, {q: R.randrange(2) for q in patches}
    H, V = {(a, b): [] for a in range(nx - 1) for b in range(ny)}, {(a, b): [] for a in range(nx) for b in range(ny - 1)}
    side, up = {q: set() for q in patches}, {q: set() for q in patches}
    seams = [("H", q) for q in H] + [("V", q) for q in V]
    for _ in range(12 * len(seams) * rounds):
        name, (a, b) = R.choice(seams)
        J = R.randint(3, longest)
        f = R.randint(2, max(2, rounds - J))
        g = f + J - 1
        if g > rounds - 1 or R.random() > busy:
            continue
        S, mine, other, two = (H, side, up, ((a, b), (a + 1, b))) if name == "H" else (V, up, side, ((a, b), (a, b + 1)))
        if any(f <= g2 + 1 and f2 <= g + 1 for f2, g2 in S[(a, b)]):
            continue
        if any(t + s in other[q] for q in two for t in (f, g) for s in (-1, 0, 1)) or any(t in other[q] for q in two for t in range(f, g + 1)):
            continue
        S[(a, b)] = sorted(S[(a, b)] + [(f, g)])
        for q in two:
            mine[q].update(range(f, g + 1))
    rules(rounds, H, V, start, end)
    return H, V, start, end


if __name__ == "__main__":
    test()
