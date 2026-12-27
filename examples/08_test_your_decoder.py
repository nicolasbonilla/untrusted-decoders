"""Test a decoder at error rates that nobody can count, with ten thousand questions for each distance.

    python examples/08_test_your_decoder.py                      # matching with correlations, as an example
    python examples/08_test_your_decoder.py my_module:my_decoder # yours

`my_decoder(circuit, events)` gets a stim.Circuit and an array (runs, detectors) of bool and returns one answer, 0 or 1, for every run.  It may be a network, a program, anything: the runs come from
the noise of the circuit, given that a wrong answer could pass the check, and the error rate behind the check is the probability of such a run times the share in which the final answer is wrong.
"""
import glob
import importlib
import os
import sys
import time

import pymatching

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from untrusted import CriticalRuns  # noqa: E402


def correlated(circuit, events):
    dem = circuit.detector_error_model(decompose_errors=True)
    return pymatching.Matching.from_detector_error_model(dem, enable_correlations=True).decode_batch(events, enable_correlations=True)[:, 0]


decoder = correlated
if len(sys.argv) > 1:
    sys.path.insert(0, os.getcwd())
    module, name = sys.argv[1].split(":")
    decoder = getattr(importlib.import_module(module), name)

files = sorted(glob.glob(os.path.join(HERE, "..", "critical_runs", "*.npz")))
if not files:
    raise SystemExit("critical_runs/ is empty; get the files with the repository, or draw your own with examples/12_draw_critical_runs.py")
print("error rate of a whole memory experiment behind the check, margin 3\n")
print("%-7s%4s%8s%8s%12s%12s%12s%14s%24s%8s" % ("circuit", "d", "noise", "runs", "worst", "matching", "all-knowing", "this decoder", "95 % limits", "s"))
for path in files:
    runs = CriticalRuns(path)
    start = time.time()
    rate, low, high = runs.error(decoder(runs.circuit, runs.events))
    p = runs.point
    print("%-7s%4d%7g%%%8d%12.2e%12.2e%12.2e%14.2e%12.2e%12.2e%8.1f" % (p["circuit"] + ", " + p["basis"], p["distance"], 100 * p["noise"], len(runs), runs.worst()[0], runs.reference()[0], runs.all_knowing()[0], rate, low, high,
                                                                        time.time() - start))
print("\nworst and all-knowing: what no decoder behind this check can exceed or undercut, on the same runs; the second one is told the right answers")
