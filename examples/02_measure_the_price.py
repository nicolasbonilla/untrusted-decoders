"""What can the worst and an all-knowing decoder do behind the check?  Measured by counting, next to the square-root law.

    python examples/02_measure_the_price.py [distance] [noise in %] [runs]

No decoder is needed: the doubts D of the reference say everything.  "edge" and "all" are the odds, right against wrong, of the reference at the edge of the
margin and among all open runs.  The law says all = sqrt(edge), whatever the unit of the weights.
"""
import math
import os
import sys

import stim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from untrusted import Check, closed_form, curves, edge_and_average, half_circle, one_more_qubit  # noqa: E402

a = sys.argv[1:]
d, noise, runs = int(a[0]) if a else 7, float(a[1]) / 100 if len(a) > 1 else 0.005, int(a[2]) if len(a) > 2 else 200000

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=d, after_clifford_depolarization=noise, before_measure_flip_probability=noise,
                                 after_reset_flip_probability=noise, before_round_data_depolarization=noise)
check = Check(circuit.detector_error_model(decompose_errors=True))
shots, truth = circuit.compile_detector_sampler(seed=11).sample(runs, separate_observables=True)
D = check.doubt(check.explanations(shots), truth[:, 0])

margins = (1, 2, 3, 4)
c = curves(D, margins)
P = c["reference"]
added, removed = [w - P for w in c["worst"]], [P - b for b in c["all-knowing"]]
slope = 2 / 3 * math.log(added[2] / removed[2])                                               # how well the weights know the odds; 1 is perfect
worst, knowing = closed_form(P, margins, slope)
print("distance %d, %d rounds, noise %.2f %%, %d runs: the reference errs in %d; slope %.2f\n" % (d, d, 100 * noise, runs, round(P * runs), slope))
print("margin    worst / reference   all-knowing / ref.    odds at the edge    odds of all open runs    all / sqrt(edge)")
print("          counted   formula     counted   formula")
for i, g in enumerate(margins):
    edge, all_ = edge_and_average(D, g)
    print("%4g %11.2f %9.2f %11.2f %9.2f %16.1f %20.1f %20.2f" % (g, c["worst"][i] / P, worst[i] / P, c["all-knowing"][i] / P, knowing[i] / P, edge, all_, all_ / math.sqrt(edge)))
rates = (0.4, 0.3, 0.2, 0.1, 0.05)
print("\nOne more qubit that shows the right answer and is wrong with probability p leaves this share of the errors:\n")
for name, row in (("p", rates), ("counted", one_more_qubit(D, rates)), ("from the error rate alone", half_circle(rates, P)), ("half circle", half_circle(rates))):
    print("%-26s" % name + " ".join("%7.3f" % x for x in row))
