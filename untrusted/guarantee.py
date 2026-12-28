"""The proven bound (Theorem 3 of the paper): behind the check EVERY decoder errs with probability at most

    C exp(s g / 2) * T (d + 1) / 2 * r^(d - 2)

in a memory experiment of the rotated surface code with odd distance d, T layers of detectors and circuit noise of strength p, with margin g.  The constants
come from the certificates in ../certificates; `python certificates/check_all.py` verifies them with whole numbers and no library.

    check = Check(circuit.detector_error_model(decompose_errors=True), margin=3, weights=certified_weights(circuit, p=0.001))

is the check of the theorem for Stim's circuit: one weight for each of six directions in space and time, and one for each side.

`joint_bound` is the same for joint measurements of logical qubits by lattice surgery, any number of them along a row of such patches: for all outcomes Z Z and all bits Z at the end together
(Theorem S5 of the extended version, S2 of the paper; `python certificates/verify_joint.py` verifies the constants).  `grid_bound` is the same for whole
computations, patches on a grid that are joined in both bases: every circuit of CNOT gates (Theorem 8; `python certificates/verify_grid.py`).
"""
import json
import math
import os

import numpy as np

FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "certificates")
STRENGTHS = ("0.0005", "0.0010", "0.0015", "0.0020", "0.0025")


def certificate(circuit, basis, p):
    """the certificate for the smallest listed strength that is not below p; None above the proven threshold.  circuit: "stim" or "ours" (that of the paper)"""
    good = [q for q in STRENGTHS if float(q) >= p - 1e-12]
    return json.load(open(os.path.join(FOLDER, "table_%s_%s_%s.json" % (circuit, basis, good[0])), encoding="utf-8")) if good else None


def bound(d, layers, p, margin=3.0, circuit="stim"):
    """largest probability of a wrong answer behind the check, in either basis.  layers: layers of detectors, which is cycles + 1 in Stim's circuit."""
    if d < 3 or d % 2 == 0:
        raise ValueError("odd distance, 3 or more")
    x = [certificate(circuit, b, p) for b in "XZ"]
    if None in x:
        return None
    return min(1.0, max(float(c["C"]) * math.exp(float(c["s"]) * margin / 2) * layers * (d + 1) / 2 * float(c["r"]) ** (d - 2) for c in x))


def distance_needed(error, layers, p, margin=3.0, circuit="stim"):
    """smallest odd distance at which the proven bound is below `error`; None above the proven threshold.  The sums of the paper need less distance."""
    if certificate(circuit, "X", p) is None:
        return None
    return next((d for d in range(3, 2001, 2) if bound(d, layers, p, margin, circuit) <= error), None)


def joint_bound(d, patches, rounds, p, joined=None, joinings=0, margin=3.0):
    """largest probability that behind the check any bit of a row of patches is wrong: the outcomes Z Z of all joint measurements and the bit Z of every patch at the end; None above the largest listed noise.
    Neighbours are joined at most `joinings` times, each time for `joined` rounds or more (three at least)."""
    if d < 3 or d % 2 == 0 or patches < 1 or rounds < 1 or (joinings and (joined is None or joined < 3)):
        raise ValueError("odd distance, 3 or more; every joining lasts three rounds or more")
    good = [x for x in json.load(open(os.path.join(FOLDER, "joint", "checked.json"), encoding="utf-8")) if x["p"] >= p - 1e-12]
    if not good:
        return None
    x = min(good, key=lambda y: y["p"])
    (C, C2), (r, r2) = x["C"], x["r"]
    return min(1.0, math.exp(x["s"] * margin / 2) * patches * (d + 1) * (rounds + 2 * joinings + 1) * (C * r ** (d - 2) + (C2 * r2 ** (joined - 2) if joinings else 0.0)))


def grid_bound(d, patches, rounds, p, joined, margin=3.0):
    """largest probability that behind the check any parity of outcomes that is fixed without noise is wrong, in a computation with patches on a grid, joined Z Z side by side and X X above each other in any order (every
    circuit of CNOT gates, with preparations and measurements in both bases); errors of both kinds together; None above the largest listed noise.  Every joining lasts `joined` rounds or more (seven at least)."""
    if d < 7 or d % 2 == 0 or patches < 1 or rounds < 1 or joined < 7:
        raise ValueError("odd distance, 7 or more; every joining lasts seven rounds or more")
    good = [x for x in json.load(open(os.path.join(FOLDER, "grid", "checked.json"), encoding="utf-8")) if x["p"] >= p - 1e-12]
    if not good:
        return None
    x = min(good, key=lambda y: y["p"])
    both = sum(C * r ** ((joined if i % 2 else d) - 2) for i, (C, r) in enumerate(zip(x["C"], x["r"])))
    return min(1.0, math.exp(x["s"] * margin / 2) * patches * (d + 1) * (rounds + d) * both)


def certified_weights(circuit, p, basis=None):
    """weights of the check in the theorem, for a memory experiment made by stim.Circuit.generated("surface_code:rotated_memory_x" or "_z", ...)"""
    X = circuit.get_detector_coordinates()
    basis = basis or ("X" if any(i.name == "RX" or i.name == "MX" for i in circuit.flattened()) else "Z")
    c = certificate("stim", basis, p)
    if c is None:
        raise ValueError("above the proven threshold")
    steps, axis = [tuple(v) for v in c["displacements"]], c["axis"]
    classes = {}
    for v in steps:
        if v not in classes:
            classes[v] = classes[tuple(-a for a in v)] = len(classes) // 2

    def weights(graph):
        x = np.array([X[int(d)][:3] for d in graph.detectors]) / np.array([2.0, 2.0, 1.0])
        first = (x[:, axis].min() if c["direction"] > 0 else x[:, axis].max())
        w = np.zeros(graph.m)
        for e, (a, b) in enumerate(zip(graph.u, graph.v)):
            if b < graph.n:
                w[e] = c["weights"][classes[tuple(int(z) for z in np.rint(x[b] - x[a]))]]
            else:
                w[e] = c["side_weights"][0 if x[a, axis] == first else 1]
        return w / 1000
    return weights
