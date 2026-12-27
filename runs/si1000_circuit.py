#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
si1000_circuit.py -- memory experiment of the XZZX rotated surface code with CZ gates and the noise SI1000 (superconducting-inspired, cycles of 1000 ns), written from the public descriptions:

  Gidney, Newman, Fowler, Broughton, Quantum 5, 605 (2021): two-qubit gate p, other gates and idle qubits p/10, reset 2p, measurement 5p, qubits that wait for a measurement or a reset 2p;
  Senior et al., arXiv:2512.07737, Sec. A.3.2 and Figs. S5, S6: measurement and reset are two operations with a full set of noise each, qubits that wait for them get p/10 and 2p, and the order of the layers.

One round: H on the ancillas; CZ with the upper left data qubit; H on the data qubits; CZ with lower left and upper right (one kind of checks) or upper right and lower left (the other kind); H on the data qubits;
CZ with the lower right one; H on the ancillas; measurement of the ancillas; their reset.  Data qubits with an odd sum of coordinates start and end in the other basis.  Exchanging rows and columns exchanges the
two kinds of checks, so that both memories have the same statistics and one is enough.

Detectors carry the coordinates (column, row, round) in the convention of stim (neighbouring checks of one kind are two apart along the diagonals), so that every program of this folder takes the circuit.

    python si1000_circuit.py test            the circuit without noise has fixed detectors and a fixed bit; shortest undetected error; errors of matching per round
"""
from __future__ import annotations

import sys


def circuit(d, rounds, p, ends=True):
    """ends=False: the first preparation and the last reading of the data qubits make no errors, so that no path runs along them (for counts in the bulk of a long run)"""
    import stim
    data = [(x, y) for y in range(d) for x in range(d)]
    checks = [(x, y) for y in range(-1, d) for x in range(-1, d) if (0 <= x < d - 1 and 0 <= y < d - 1) or
              (y == -1 and 0 <= x < d - 1 and x % 2 == 0) or (y == d - 1 and 0 <= x < d - 1 and x % 2 == 1) or
              (x == -1 and 0 <= y < d - 1 and y % 2 == 1) or (x == d - 1 and 0 <= y < d - 1 and y % 2 == 0)]
    q = {c: i for i, c in enumerate(data)}                                            # data qubits first
    a = {c: len(data) + i for i, c in enumerate(checks)}
    kind = {c: (c[0] + c[1]) % 2 for c in checks}                                     # 0: known from the start
    D, A, every = list(q.values()), list(a.values()), list(range(len(data) + len(checks)))
    turned = [q[c] for c in data if (c[0] + c[1]) % 2 == 1]
    steps = {0: ((0, 0), (0, 1), (1, 0), (1, 1)), 1: ((0, 0), (1, 0), (0, 1), (1, 1))}   # upper left, then lower left and upper right or the other way round, lower right
    C = stim.Circuit()
    for c, i in q.items():
        C.append("QUBIT_COORDS", [i], [2 * c[0] + 1, 2 * c[1] + 1])
    for c, i in a.items():
        C.append("QUBIT_COORDS", [i], [2 * c[0] + 2, 2 * c[1] + 2])

    def put(name, on, x=None):
        if on and (x is None or x > 0):
            C.append(name, on, *([] if x is None else [x]))

    def h(on, noise=True):
        put("H", on)
        put("DEPOLARIZE1", every, p / 10 if noise else 0)
        C.append("TICK")
    put("R", D)
    put("X_ERROR", D, 2 * p if ends else 0)
    put("R", A)
    put("X_ERROR", A, 2 * p)
    C.append("TICK")
    h(turned, ends)
    for r in range(rounds):
        h(A)
        for layer in range(4):
            if layer in (1, 3):
                h(D)
            pairs = [(q[x, y], a[c]) for c in checks for x, y in [(c[0] + steps[kind[c]][layer][0], c[1] + steps[kind[c]][layer][1])] if (x, y) in q]
            flat = [i for z in pairs for i in z]
            if len(set(flat)) != len(flat):
                raise SystemExit("two gates on one qubit: stop")
            put("CZ", flat)
            put("DEPOLARIZE2", flat, p)
            put("DEPOLARIZE1", [i for i in every if i not in set(flat)], p / 10)
            C.append("TICK")
        h(A)
        put("X_ERROR", A, 5 * p)
        put("M", A)
        put("DEPOLARIZE1", D, p / 10)
        put("DEPOLARIZE1", D, 2 * p)
        C.append("TICK")
        for c, i in a.items():
            now = stim.target_rec(a[c] - len(data) - len(checks))
            if r == 0 and kind[c] == 0:
                C.append("DETECTOR", [now], [2 * c[0] + 2, 2 * c[1] + 2, 0])
            elif r > 0:
                C.append("DETECTOR", [now, stim.target_rec(a[c] - len(data) - 2 * len(checks))], [2 * c[0] + 2, 2 * c[1] + 2, r])
        put("R", A)
        put("X_ERROR", A, 2 * p)
        put("DEPOLARIZE1", D, p / 10)
        put("DEPOLARIZE1", D, 2 * p)
        C.append("TICK")
    h(turned, ends)
    put("X_ERROR", D, 5 * p if ends else 0)
    put("M", D)
    for c in checks:
        if kind[c] == 0:
            z = [stim.target_rec(q[c[0] + u, c[1] + v] - len(data)) for u in (0, 1) for v in (0, 1) if (c[0] + u, c[1] + v) in q]
            C.append("DETECTOR", z + [stim.target_rec(a[c] - len(data) - len(data) - len(checks))], [2 * c[0] + 2, 2 * c[1] + 2, rounds])
    C.append("OBSERVABLE_INCLUDE", [stim.target_rec(q[x, 0] - len(data)) for x in range(d)], 0)
    return C


def test():
    import numpy as np
    import pymatching
    for d in (3, 5, 7):
        c = circuit(d, d, 0.0015)
        s = circuit(d, d, 0.0).compile_detector_sampler(seed=1).sample(200, append_observables=True)
        m = c.detector_error_model(decompose_errors=True)
        print("d=%d: %d qubits, %d detectors, fixed without noise: %s, shortest undetected error %d" % (d, c.num_qubits, c.num_detectors, not s.any(), len(m.shortest_graphlike_error())))
        assert not s.any() and c.num_qubits == 2 * d * d - 1 and c.num_detectors == d * (d * d - 1) and len(m.shortest_graphlike_error()) == d
    for d, T, n in ((3, 24, 400000), (5, 24, 400000), (7, 24, 400000)):
        c = circuit(d, T, 0.0015)
        m = c.detector_error_model(decompose_errors=True)
        x, o = c.compile_detector_sampler(seed=7).sample(n, separate_observables=True)
        r = []
        for kw in ({}, {"enable_correlations": True}):
            k = int((pymatching.Matching.from_detector_error_model(m, **kw).decode_batch(x, **kw)[:, 0] != o[:, 0]).sum())
            r.append("%.3g +- %.1g (%d)" % ((1 - (1 - 2 * k / n) ** (1 / T)) / 2, np.sqrt(max(k, 1)) / n / T, k))
        print("d=%d, %d rounds, 0.15 %%: errors per round of matching %s, with correlations %s" % (d, T, *r), flush=True)


if __name__ == "__main__":
    test()
