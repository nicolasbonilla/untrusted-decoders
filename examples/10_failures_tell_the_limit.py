"""How far is a decoder from the best possible one?  Its own failures tell: no other run is needed, and nothing else has to be known about it.

    python examples/10_failures_tell_the_limit.py                                    # matching and correlated matching, distance 5, circuit noise 0.3 %, 200,000 runs
    python examples/10_failures_tell_the_limit.py my_module:my_decoder 7 0.003 500000  # yours: my_decoder(circuit, events) -> one bit for each run

For a run that a decoder got wrong let L be the odds (logarithm) for the right answer, from all explanations of the events.  The best decoder would still get it wrong with probability min(1, e^-L), and the
mean of this over the failures is P(best) / P(decoder).  Whichever decoder has failed, the limit comes out the same.  Needs numba; the first call compiles for about a minute.
"""
import importlib
import os
import sys

import numpy as np
import pymatching
import stim

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."), os.getcwd()]
try:
    from untrusted.limit import BestPossible  # noqa: E402
except ModuleNotFoundError as e:
    raise SystemExit("This example needs one more package. Please run:  pip install %s" % e.name)

FAILURES = 1000                                                                       # odds are computed for at most so many of them


def matching(circuit, events):
    return pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True)).decode_batch(events)[:, 0]


def correlated(circuit, events):
    return pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True), enable_correlations=True).decode_batch(events, enable_correlations=True)[:, 0]


decoders = {"matching": matching, "correlated matching": correlated}
if len(sys.argv) > 1:
    module, name = sys.argv[1].split(":")
    decoders[name] = getattr(importlib.import_module(module), name)
d, p, n = (int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (5, 0.003, 200000)
circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d, after_clifford_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p,
                                 before_round_data_depolarization=p)
events, truth = circuit.compile_detector_sampler(seed=1).sample(n, separate_observables=True)
truth = truth[:, 0].astype(np.uint8)
best = BestPossible(circuit)
print("distance %d, %d rounds, circuit noise %g %%, %d runs" % (d, d, 100 * p, n))
print("%-22s %9s %12s %22s %24s" % ("decoder", "failures", "error rate", "times the best one's", "so the limit is at"))
for name, decode in decoders.items():
    wrong = np.flatnonzero(np.asarray(decode(circuit, events), dtype=np.uint8) != truth)
    P = len(wrong) / n
    use = wrong[:FAILURES]
    left, error = best.left(events[use], truth[use])
    print("%-22s %9d %12.3e %15.2f +- %.2f %17.2e +- %.0e" % (name, len(wrong), P, 1 / left, error / left ** 2, P * left, P * left * np.hypot(error / left, 1 / np.sqrt(len(wrong)))))
