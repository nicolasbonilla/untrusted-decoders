#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
grid_layout.py -- a place for every patch and a list of joinings for every circuit of CNOT gates, by the rules of Theorem S6.  It shows that the theorem covers all such circuits; it does not try to save patches or time.

The logical qubits rest at the places (4 i + 1, i + 1).  Neighbours come together for a gate: the upper one moves three places to the left and stands above and to the right of the lower one.  Two places touch both of them, and an
auxiliary patch in either place makes a CNOT gate in one of the two directions.  An auxiliary patch has the control beside it and the target above or below it; on its other sides stand a patch that is kept in |0>, beside it, and
one that is kept in |+>, above or below it.  A gate is four joinings: with the patch in |+> (this measures X of the auxiliary patch), with the control, with the target, with the patch in |0> (this measures Z).  Then the auxiliary
patch can be used again.  A patch moves to the next place in three joinings: the new place with a patch in |+>, the old with the new place, the old place with a patch in |+>.

    python grid_layout.py [CIRCUITS [OUT.json]]            random circuits of up to five qubits: the joint measurements act as the CNOT gates, the plan keeps the rules, and the circuit of the patches is quiet without noise
"""
import json
import random
import sys

import patch_grid as PG


def places(i):
    """the places that qubits i and i + 1 need: a name for each"""
    x, y = 4 * i + 1, i + 1
    return {"low": (x, y), "right": (x + 1, y), "above": (x, y + 1), "high": (x + 1, y + 1), "way 1": (x + 2, y + 1), "way 2": (x + 3, y + 1), "rest": (x + 4, y + 1),
            "zero right": (x + 2, y), "zero left": (x - 1, y + 1),
            "plus right": (x + 1, y - 1), "plus above": (x, y + 2), "plus high": (x + 1, y + 2), "plus 1": (x + 2, y + 2), "plus 2": (x + 3, y), "plus rest": (x + 4, y)}


HELPER = {"right": "plus right", "above": "plus above", "high": "plus high", "way 1": "plus 1", "way 2": "plus 2", "rest": "plus rest"}


def joinings(gates):
    """gates: list of (control, target), neighbours.  The joined pairs of places, one after the other"""
    out = []
    for c, t in gates:
        assert abs(c - t) == 1, "only neighbours: stop"
        q = places(min(c, t))
        J = lambda a, b: out.append(tuple(sorted((q[a], q[b]))))

        def move(a, b):
            J(b, HELPER[b]), J(a, b), J(a, HELPER[a])
        for a, b in (("rest", "way 2"), ("way 2", "way 1"), ("way 1", "high")):
            move(a, b)
        a, control, target, zero = ("right", "low", "high", "zero right") if c < t else ("above", "high", "low", "zero left")
        J(a, HELPER[a]), J(control, a), J(a, target), J(a, zero)
        for a, b in (("high", "way 1"), ("way 1", "way 2"), ("way 2", "rest")):
            move(a, b)
    return out


def plan(n, gates, J, starts, ends):
    """the plan (H, V, start, end) of patch_grid.py on a full rectangle, and its number of rounds"""
    helpers = {places(i)[k] for i in range(n - 1) for k in places(i) if k.startswith("plus")}
    zero = {places(i)[k] for i in range(n - 1) for k in places(i) if k.startswith("zero")}
    work = {places(i)[k] for i in range(n - 1) for k in places(i) if not k.startswith(("plus", "zero"))}
    assert not (helpers & zero or helpers & work or zero & work), "a place has two uses: stop"
    nx, ny = 1 + max(x for x, _y in helpers | zero | work), 1 + max(y for _x, y in helpers | zero | work)
    start = {(a, b): int((a, b) in helpers) for a in range(nx) for b in range(ny)}
    end = dict(start)
    for i in range(n):
        start[(4 * i + 1, i + 1)], end[(4 * i + 1, i + 1)] = starts[i], ends[i]
    H, V = {(a, b): [] for a in range(nx - 1) for b in range(ny)}, {(a, b): [] for a in range(nx) for b in range(ny - 1)}
    f = 2
    for (a, b), (c, d) in joinings(gates):
        assert (c - a, d - b) in ((1, 0), (0, 1)), "not neighbours: stop"
        (H if c > a else V)[(a, b)].append((f, f + J - 1))
        f += J + 1
    return (H, V, start, end), f - 1, len(helpers | zero | work)


def acts(n, gates, seed, ideal=None):
    """whether the joint measurements for the gates leave the qubits, up to signs, in the state that the gates (or those of the list ideal) make, from random starts in |0> and |+>"""
    import stim
    rnd = random.Random(seed)
    starts = [rnd.randrange(2) for _ in range(n)]
    (H, V, start, _e), _r, _m = plan(n, gates, 3, starts, starts)
    at = {q: i for i, q in enumerate(sorted(start))}
    s = stim.TableauSimulator(seed=seed)
    for q, z in start.items():
        s.do(stim.CircuitInstruction("RX" if z else "R", [at[q]]))
    when = sorted([(f, "Z", q, (q[0] + 1, q[1])) for q, z in H.items() for f, _g in z] + [(f, "X", q, (q[0], q[1] + 1)) for q, z in V.items() for f, _g in z])
    for _f, b, x, y in when:
        s.do(stim.CircuitInstruction("MPP", [stim.target_pauli(at[x], b), stim.target_combiner(), stim.target_pauli(at[y], b)]))
    ok = True
    for i in range(n):                                                                         # the stabilizers of the start, carried through the gates
        x, kind = {i}, starts[i]
        for c, t in ideal or gates:
            if kind and c in x:
                x ^= {t}
            if not kind and t in x:
                x ^= {c}
        p = ["I"] * len(at)
        for k in x:
            p[at[(4 * k + 1, k + 1)]] = "X" if kind else "Z"
        ok &= s.peek_observable_expectation(stim.PauliString("".join(p))) != 0
    return ok


def main(circuits=200, out=None):
    rnd, seen = random.Random(1), 0
    for k in range(circuits):
        n = rnd.randrange(2, 6)
        gates = []
        for _ in range(rnd.randrange(1, 13)):
            i = rnd.randrange(n - 1)
            gates.append((i, i + 1) if rnd.random() < 0.5 else (i + 1, i))
        assert acts(n, gates, k), "not the circuit: stop"
        p, rounds, _m = plan(n, gates, 3, [0] * n, [0] * n)
        PG.rules(rounds, *p)
        seen += not acts(n, gates[:-1], k, gates)                                              # a gate too few: it shows unless the state is the same with and without it
    assert seen > circuits / 4, "the test hardly sees a missing gate: stop"
    print("%d random circuits of up to 12 CNOT gates and 5 qubits: the joinings act as the gates, and keep the rules; without the last gate %d of them would not pass" % (circuits, seen))
    if out:
        json.dump({"places for a qubit": len(places(0)) - 1, "random circuits": circuits, "seen without the last gate": seen}, open(out, "w", encoding="utf-8"), indent=1)
    for gate in ((0, 1), (1, 0)):
        p, rounds, m = plan(2, [gate], 3, [1, 0], [0, 0])
        c = PG.circuit(3, rounds, *p, 0.0)
        assert not c.compile_detector_sampler(seed=1).sample(64).any(), "events without noise: stop"
        print("gate %s: %d joinings, %d rounds with d = J = 3, %d places in use; %d detectors, quiet without noise" % (gate, len(joinings([gate])), rounds, m, c.num_detectors))


if __name__ == "__main__":
    main(*[int(x) for x in sys.argv[1:2]], *sys.argv[2:3])
