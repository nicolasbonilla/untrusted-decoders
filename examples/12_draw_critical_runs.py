"""Draw your own critical runs, without waiting for a single failure: odd distance, noise up to 0.3 %, margin up to 12.

    python examples/12_draw_critical_runs.py [CIRCUIT] [DISTANCE] [NOISE] [MARGIN] [RUNS] [FILE]          default B 7 0.001 9 10000 my_runs.npz (about a minute)

CIRCUIT is A (basis X) or B (basis Z, the memory experiment that Stim generates), with as many rounds as columns.  The runs are drawn one by one and independently from the noise of the circuit,
given that the doubt D of matching is at most MARGIN: no run is a neighbour of another one, nothing is extrapolated, and it makes no difference whether such a run happens once in 10^3 or once in 10^15 times.
The file has the form of those in critical_runs/, and untrusted.CriticalRuns reads it.  Memory and time of the preparation grow with the distance: seconds at 7, some minutes and 3 GB at 17.

With the margin 9 the runs test two checks, the second one inside the first (examples/11_two_checks.py).
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.environ.get("UNTRUSTED_RUNS", os.path.join(HERE, "..", "runs"))]
from untrusted import CriticalRuns  # noqa: E402
import drawn_decoders as DD  # noqa: E402
import exact_draw as ED  # noqa: E402

a = sys.argv[1:] + ["B", "7", "0.001", "9", "10000", "my_runs.npz"][len(sys.argv) - 1:]
circuit, d, p, margin, want, path = a[0].upper(), int(a[1]), float(a[2]), float(a[3]), int(a[4]), a[5]
if circuit not in ("A", "B") or d < 3 or d % 2 == 0 or not 0 < p <= 0.003 or not 0 <= margin <= 12:
    raise SystemExit("CIRCUIT A or B, an odd DISTANCE from 3 on, NOISE up to 0.003 and a MARGIN up to 12")
point = {"code": "ours", "d": d, "T": d, "basis": "X", "p": p, "unit": 0.5} if circuit == "A" else {"code": "stim", "d": d, "T": d + 1, "basis": "Z", "p": p}

start = time.time()
model = ED.Exact(point)
draw, whole, matching = ED.Draw(model, margin, 20261226), DD.Whole(model), DD.Classical(model.circuit)
print("circuit %s, distance %d, %d rounds, noise %g %%: list of all sets of faults ready after %.0f s" % (circuit, d, d, 100 * p, time.time() - start))
part, pairs = [], 20000
while sum(len(x[0]) for x in part) < want:
    row, edge, D, S = draw.some(pairs)
    if len(D):
        dets, truth = whole.events(*whole.complete(row, edge, len(D), draw.rng), len(D))        # the faults that matching does not see are drawn as well
        part.append((D, np.packbits(dets, axis=1), truth, np.stack(list(matching(dets).values()), axis=1) != truth[:, None]))
    if time.time() - start > 1800:
        raise SystemExit("half an hour is over: take fewer runs or a smaller distance")
D, events, truth, wrong = (np.concatenate(x)[:want] for x in zip(*part))
W = draw.walks.scale * draw.kept / draw.pairs                                                   # the probability of a critical run, from all draws
about = {"circuit": circuit, "distance": d, "rounds": d, "basis": point["basis"], "noise": p}
np.savez_compressed(path, point=json.dumps(about), circuit=np.frombuffer(str(model.circuit).encode(), dtype=np.uint8), margin=margin, W=W, W_error=1 / math.sqrt(draw.kept), truth=truth.astype(np.uint8),
                    gap=D.astype(np.float32), detectors=model.circuit.num_detectors, events=events, check_weights=model.w.astype(np.float64), names=["plain", "correlated"], wrong=wrong.astype(np.uint8))
runs = CriticalRuns(path)
print("%d critical runs in %s after %.0f s; one run of the circuit in %.3g is critical at the margin %g\n" % (len(runs), path, time.time() - start, 1 / runs.W, margin))
P = runs.reference()[0]
if P == 0:
    print("The file is ready. Matching makes no error in these runs: draw more of them to compare decoders.")
    sys.exit()
print("errors of a whole experiment: matching %.3g.  Over these:" % P)
print("%-34s%14s%14s%26s" % ("", "worst decoder", "all-knowing", "correlated matching"))
for name, g, inner in (("behind a check with the margin 3", 3.0, None), ("behind two, margins %g and 3" % margin, margin, 3.0)):
    if g <= margin:
        rate, low, high = runs.error(runs.answers["correlated"], g, inner=inner)
        print("%-34s%14.3g%14.3g%12.3g (%.3g to %.3g)" % (name, runs.worst(g, inner=inner)[0] / P, runs.all_knowing(g, inner=inner)[0] / P, rate / P, low / P, high / P))
print("\nall-knowing: a decoder that is told the right answer in every run in which it is asked")
