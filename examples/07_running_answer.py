"""Long runs: the more a decoder says, the less its mistakes cost.

    python examples/07_running_answer.py

In a long run there is a doubt somewhere almost always, and a check that looks only at the final answer then lets every mistake pass.  A decoder that works in real
time can say after every round which answer it would give if the run ended there.  In the graph this is one more row: one detector for every layer, each with an edge
of its own.  It is still one matching, and it runs along with the computation.  The guarantee is the same as before; only the mistakes of ordinary decoders cost less.
"""
import os
import sys

import numpy as np
import pymatching
import stim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from untrusted import Check, RunningCheck, running_model  # noqa: E402

DISTANCE, NOISE, MARGIN = 7, 0.005, 3.0


def circuit(rounds):
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=DISTANCE, rounds=rounds, after_clifford_depolarization=NOISE,
                                  before_measure_flip_probability=NOISE, after_reset_flip_probability=NOISE, before_round_data_depolarization=NOISE)


print("distance %d, circuit noise %.1f %%, margin %g; errors over those of the reference\n" % (DISTANCE, 100 * NOISE, MARGIN))
print("%8s%8s%11s   %-28s%8s%16s%18s" % ("rounds", "runs", "reference", "decoder", "alone", "final answer", "running answer"))
for rounds, runs in ((10, 40000), (50, 10000), (200, 2500)):
    c = circuit(rounds)
    model = c.detector_error_model(decompose_errors=True)
    shots, truth = c.compile_detector_sampler(seed=5).sample(runs, separate_observables=True)
    truth = truth[:, 0].astype(np.uint8)
    check, running = Check(model, MARGIN), RunningCheck(model, MARGIN)
    w = check.explanations(shots)
    reference = np.count_nonzero((w[:, 1] < w[:, 0]) != truth)

    matching = pymatching.Matching.from_detector_error_model(running_model(model))                  # matching that reports its running answer
    layer = np.array([x[-1] for _i, x in sorted(model.get_detector_coordinates().items())])
    slow = shots.copy()
    slow[:, layer % 10 == 9] = 0                                                                    # every tenth layer of events is lost
    noise = np.random.default_rng(3).random((runs, running.layers)) < 0.02                          # a memory that flips one entry in fifty
    decoders = {"every tenth layer is lost": matching.decode_batch(slow), "faulty memory": matching.decode_batch(shots) ^ noise, "matching": matching.decode_batch(shots)}
    for i, (name, says) in enumerate(decoders.items()):
        final = (says.sum(axis=1) % 2).astype(np.uint8)
        errors = [np.count_nonzero(x != truth) / reference for x in (final, check(shots, final), running(shots, says))]
        print("%8s%8s%11s   %-28s%8.2f%16.2f%18.2f" % (*((rounds, runs, reference) if i == 0 else ("", "", "")), name, *errors), flush=True)
