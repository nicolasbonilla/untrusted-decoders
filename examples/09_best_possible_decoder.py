"""The best possible decoder on ordinary runs of any surface-code memory: how much do matching and correlated matching leave on the table?

    python examples/09_best_possible_decoder.py                  # distance 5, circuit noise 0.3 %, 40,000 runs
    python examples/09_best_possible_decoder.py 7 0.003 100000   # distance, noise, runs

No decoder, trained or not, can make fewer errors than the last column in the long run.  Needs numba (pip install numba); the first call compiles for about a minute.
"""
import os
import sys
import time

import numpy as np
import pymatching
import stim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    from untrusted.limit import BestPossible  # noqa: E402
except ModuleNotFoundError as e:
    raise SystemExit("This example needs one more package. Please run:  pip install %s" % e.name)

d, p, n = (int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (5, 0.003, 40000)
circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d, after_clifford_depolarization=p, before_measure_flip_probability=p, after_reset_flip_probability=p,
                                 before_round_data_depolarization=p)
decoder = BestPossible(circuit)
events, truth = circuit.compile_detector_sampler(seed=1).sample(n, separate_observables=True)
truth = truth[:, 0]
decoder(events[:200])                                                                 # compiles
t = time.time()
best, matching, joint, asked = decoder(events, steps=True)
t_best = time.time() - t
model = circuit.detector_error_model(decompose_errors=True)
correlated = pymatching.Matching.from_detector_error_model(model, enable_correlations=True)
correlated.decode_batch(events[:200], enable_correlations=True)
t = time.time()
other = correlated.decode_batch(events, enable_correlations=True)[:, 0]
t_other = time.time() - t
print("distance %d, %d rounds, circuit noise %g %%, %d runs" % (d, d, 100 * p, n))
for name, a in (("matching", matching), ("correlated matching", other), ("sign of the joint gap", joint), ("best possible decoder", best)):
    k = int((a != truth).sum())
    print("   %-24s %6d errors   %.3e +- %.1e" % (name, k, k / n, np.sqrt(max(k, 1)) / n))
print("runs in which the joint gap was asked for: %.2g %%, the exact odds: %.2g %%" % (100 * asked[0] / n, 100 * asked[1] / n))
print("mean time per round: %.2f us, correlated matching %.2f us (one core)" % (1e6 * t_best / n / d, 1e6 * t_other / n / d))
