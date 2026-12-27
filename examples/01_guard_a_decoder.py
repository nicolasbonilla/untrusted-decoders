"""Four decoders that nobody should trust, alone and behind the check.

    python examples/01_guard_a_decoder.py

A coin; a liar, who knows the right answer and gives the wrong one; matching that never sees the last layer of events; and matching with a mistake in its
table of weights.  The check does not know which of them it has in front.
"""
import os
import sys

import numpy as np
import pymatching
import stim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from untrusted import Check  # noqa: E402

NOISE, ROUNDS, RUNS, MARGIN = 0.005, 5, 40000, 3.0

rows = {}
for d in (3, 5, 7):
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=ROUNDS, after_clifford_depolarization=NOISE,
                                     before_measure_flip_probability=NOISE, after_reset_flip_probability=NOISE, before_round_data_depolarization=NOISE)
    dem = circuit.detector_error_model(decompose_errors=True)
    shots, truth = circuit.compile_detector_sampler(seed=7).sample(RUNS, separate_observables=True)
    truth = truth[:, 0].astype(np.uint8)
    matching, mistaken = pymatching.Matching.from_detector_error_model(dem), pymatching.Matching.from_detector_error_model(dem)
    for u, v, data in list(mistaken.edges()):
        if v is not None and u % 7 == 0:                                                       # one detector in seven has cheap edges by mistake
            mistaken.add_edge(u, v, fault_ids=data["fault_ids"], weight=0.05, merge_strategy="replace")
    X = circuit.get_detector_coordinates()
    layer = np.array([X[i][2] for i in range(circuit.num_detectors)])
    decoders = {"a coin": np.random.default_rng(1).integers(0, 2, RUNS),
                "a liar": 1 - truth,
                "matching without the last layer": matching.decode_batch(shots & (layer < layer.max()))[:, 0],
                "matching with a wrong table": mistaken.decode_batch(shots)[:, 0]}

    check = Check(dem, MARGIN)
    weights = check.explanations(shots)                                                        # two matchings for every run
    for name, answers in decoders.items():
        safe = check.decide(weights, answers)
        rows.setdefault(name, []).append((np.count_nonzero(answers != truth), np.count_nonzero(safe != truth)))
    D = check.doubt(weights, truth)
    rows.setdefault("matching, the reference", []).append((np.count_nonzero(D < 0), None))

print("circuit noise %.1f %%, %d rounds, %d runs, margin %g (odds of %.0f)\n" % (100 * NOISE, ROUNDS, RUNS, MARGIN, np.exp(MARGIN)))
print("%-34s%18s%18s%18s" % ("wrong answers", "distance 3", "distance 5", "distance 7"))
for name, r in rows.items():
    print("%-34s" % name + "".join("%18s" % (a if b is None else "%d -> %d" % (a, b)) for a, b in r))
print("\nleft: alone, right: behind the check")
