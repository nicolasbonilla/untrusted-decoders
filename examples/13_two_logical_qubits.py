"""Not only memories: two logical qubits are measured together by lattice surgery, and nobody has to trust the decoder that reads the outcome.

    python examples/13_two_logical_qubits.py [NOISE] [RUNS]          default 0.003 and 100000 (about a minute)

Two patches of d x d qubits are watched for d rounds, joined for d rounds and watched apart for d rounds more.  The outcome of the join is the product Z1 Z2 of the two logical bits.
It is wrong if a chain of faults crosses the seam in time, from the joining to the splitting, or comes to the seam from an outer side.  The first kind of error does not exist in a memory.
The check needs nothing new: the outcome is one more observable of the circuit, and `observable=0` asks for it.  The circuit is made by runs/joint_measurement.py, in Stim, with the
gates and the noise of Stim's memory experiments.
"""
import os
import sys
import time

import numpy as np
import pymatching

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.environ.get("UNTRUSTED_RUNS", os.path.join(HERE, "..", "runs"))]
from untrusted import Check, TwoChecks  # noqa: E402
from joint_measurement import circuit  # noqa: E402

NOISE, RUNS, BLOCK = float(sys.argv[1]) if len(sys.argv) > 1 else 0.003, int(sys.argv[2]) if len(sys.argv) > 2 else 100000, 20000

print("circuit noise %g %%, %d joint measurements of two logical qubits\n" % (100 * NOISE, RUNS))
print("%-46s%12s%12s" % ("wrong outcomes over those of matching", "distance 3", "distance 5"))
rows, t0 = {}, time.time()
for d in (3, 5):
    c = circuit(d, NOISE)
    dem = c.detector_error_model(decompose_errors=True)
    one, two = Check(dem, margin=3.0, observable=0), TwoChecks(dem, outer=9.0, inner=3.0, observable=0)
    correlated = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    sampler, count = c.compile_detector_sampler(seed=13), {}
    for _ in range(max(1, RUNS // BLOCK)):
        shots, bits = sampler.sample(min(RUNS, BLOCK), separate_observables=True)
        truth, gaps = bits[:, 0].astype(np.uint8), two.gaps(shots)
        for name, answers in (("a liar", 1 - truth), ("correlated matching", correlated.decode_batch(shots, enable_correlations=True)[:, 0])):
            for place, given in (("alone", answers), ("behind one check", one(shots, answers)), ("behind both", two.pass_on(gaps, answers))):
                count[name + ", " + place] = count.get(name + ", " + place, 0) + np.count_nonzero(given != truth)
        count["matching"] = count.get("matching", 0) + np.count_nonzero((gaps[0] < 0) != truth)
    for name, k in count.items():
        rows.setdefault(name, []).append((k, count["matching"]))
for name, r in rows.items():
    if name != "matching":
        print("%-46s" % name + "".join("%12s" % ("%.3g" % (k / m)) for k, m in r))
print("%-46s" % "matching: wrong outcomes counted" + "".join("%12d" % k for k, _m in rows["matching"]))
print("\n%.0f seconds" % (time.time() - t0))
