"""The whole check is one more edge of the decoding graph.

    python examples/06_one_more_edge.py

The check does what the best decoder would do with one more bit that shows the right answer and is wrong with probability 1 / (1 + e^margin).  So nothing new has
to be written.  Take the noise model of the circuit, turn the logical bit into one more detector, and add one fault that flips this detector alone.  Then the usual
matching program, fed with the events and with the answer of the untrusted decoder, says whether the answer has to be overruled.
"""
import os
import sys
import time

import numpy as np
import pymatching
import stim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from untrusted import check_model  # noqa: E402

NOISE, MARGIN = 0.003, 3.0

print("circuit noise %.1f %%, margin %g\n" % (100 * NOISE, MARGIN))
print("%-10s%8s%22s%22s%22s%16s" % ("distance", "runs", "matching", "a coin, checked", "a liar, checked", "time"))
for d, runs in ((5, 40000), (9, 20000), (13, 5000), (17, 2000)):
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=d, after_clifford_depolarization=NOISE,
                                     before_measure_flip_probability=NOISE, after_reset_flip_probability=NOISE, before_round_data_depolarization=NOISE)
    model = circuit.detector_error_model(decompose_errors=True)
    shots, truth = circuit.compile_detector_sampler(seed=11).sample(runs, separate_observables=True)
    truth = truth[:, 0].astype(np.uint8)

    matching = pymatching.Matching.from_detector_error_model(model)                              # the usual decoder ...
    judge = pymatching.Matching.from_detector_error_model(check_model(model, MARGIN))            # ... and the same program as a check

    matching.decode_batch(shots[:100])
    start = time.perf_counter()
    usual = matching.decode_batch(shots)[:, 0]
    alone = time.perf_counter() - start

    def guard(answers):
        return answers ^ judge.decode_batch(np.column_stack([shots, answers]).astype(np.uint8))[:, 0]

    coin = np.random.default_rng(1).integers(0, 2, runs).astype(np.uint8)
    judge.decode_batch(np.zeros((1, model.num_detectors + 1), dtype=np.uint8))                    # the first call prepares the graph
    start = time.perf_counter()
    checked = guard(coin)
    both = time.perf_counter() - start
    print("%-10d%8d%22d%22s%22s%16s" % (d, runs, np.count_nonzero(usual != truth), "%d -> %d" % (np.count_nonzero(coin != truth), np.count_nonzero(checked != truth)),
                                        "%d -> %d" % (runs, np.count_nonzero(guard(1 - truth) != truth)), "x %.1f" % (both / alone)))
print("\nwrong answers, alone -> behind the check; time: one checked answer of the coin, in units of one usual matching")
print("(`untrusted.Check` leaves out the events that do not decide the bit and takes about half of this time.)")
