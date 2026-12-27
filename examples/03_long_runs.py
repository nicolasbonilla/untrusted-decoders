"""Short experiments predict what the worst and an all-knowing decoder can do in long ones.

    python examples/03_long_runs.py

The doubts of runs with 5, 10 and 15 rounds are read, two straight lines are drawn for every margin, and runs with 40 rounds are predicted and then sampled.
"""
import os
import sys

import stim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from untrusted import Check, Lengths, curves  # noqa: E402

DISTANCE, NOISE, RUNS, SHORT, LONG = 5, 0.005, 40000, (5, 10, 15), 40


def doubts(rounds, seed):
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=DISTANCE, rounds=rounds, after_clifford_depolarization=NOISE,
                                     before_measure_flip_probability=NOISE, after_reset_flip_probability=NOISE, before_round_data_depolarization=NOISE)
    check = Check(circuit.detector_error_model(decompose_errors=True))
    shots, truth = circuit.compile_detector_sampler(seed=seed).sample(RUNS, separate_observables=True)
    return check.doubt(check.explanations(shots), truth[:, 0])


lines = Lengths(margins=(0, 1, 2, 3))
for T in SHORT:
    lines.add(T, doubts(T, seed=T))
said, seen = lines.predict(LONG), curves(doubts(LONG, seed=99), (1, 2, 3))
print("distance %d, noise %.1f %%, %d runs each; read: %s rounds; predicted: %d rounds\n" % (DISTANCE, 100 * NOISE, RUNS, ", ".join(map(str, SHORT)), LONG))
print("%-31s%12s%12s" % ("errors in %", "predicted", "sampled"))
print("%-31s%12.2f%12.2f" % ("reference", 100 * said["reference"], 100 * seen["reference"]))
for i, g in enumerate((1, 2, 3)):
    print("%-31s%12.2f%12.2f" % ("worst decoder, margin %d" % g, 100 * said["worst"][i + 1], 100 * seen["worst"][i]))
    print("%-31s%12.2f%12.2f" % ("all-knowing decoder, margin %d" % g, 100 * said["all-knowing"][i + 1], 100 * seen["all-knowing"][i]))
