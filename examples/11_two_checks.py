"""One check has a price, two have none: errors behind them, over the errors of matching in the same runs.

    python examples/11_two_checks.py [NOISE] [RUNS]          default 0.003 and 200000 (about a minute)

The liar knows the right answer and gives the wrong one.  Behind one check he errs four times as often as matching at every distance.  Behind two his errors fall
with the distance, faster than those of matching.  The noise is that of today's best machines divided by two or three; with less noise the liar loses sooner
(paper, Fig. 2(c)), but then errors are too rare to be counted like this.

How far may a decoder be heard that nobody knows?  The last lines say it for each distance: the inner margin at which even the worst one errs about as often as matching.
"""
import os
import sys
import time

import numpy as np
import pymatching
import stim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from untrusted import TwoChecks  # noqa: E402

NOISE, RUNS, BLOCK = float(sys.argv[1]) if len(sys.argv) > 1 else 0.003, int(sys.argv[2]) if len(sys.argv) > 2 else 200000, 50000

print("circuit noise %g %%, as many rounds as columns, %d runs\n" % (100 * NOISE, RUNS))
print("%-34s%14s%14s%14s" % ("errors over those of matching", "distance 5", "distance 7", "distance 9"))
rows, rule, t0 = {}, [], time.time()
for d in (5, 7, 9):
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d, after_clifford_depolarization=NOISE,
                                     before_measure_flip_probability=NOISE, after_reset_flip_probability=NOISE, before_round_data_depolarization=NOISE)
    dem = circuit.detector_error_model(decompose_errors=True)
    two, correlated = TwoChecks(dem, outer=9.0, inner=3.0), pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    sampler, count, coin, seen = circuit.compile_detector_sampler(seed=5), {}, np.random.default_rng(1), []
    for _ in range(max(1, RUNS // BLOCK)):
        shots, truth = sampler.sample(min(RUNS, BLOCK), separate_observables=True)
        truth, gaps = truth[:, 0].astype(np.uint8), two.gaps(shots)
        one = lambda x: np.where(np.abs(gaps[0]) <= 3.0, x, gaps[0] < 0)                       # noqa: E731    a single check with the margin 3
        for name, answers in {"a liar": 1 - truth, "a coin": coin.integers(0, 2, len(truth)), "correlated matching": correlated.decode_batch(shots, enable_correlations=True)[:, 0]}.items():
            for place, given in (("alone", answers), ("behind one check", one(answers)), ("behind both", two.pass_on(gaps, answers))):
                count[name + ", " + place] = count.get(name + ", " + place, 0) + np.count_nonzero(given != truth)
        count["matching"] = count.get("matching", 0) + np.count_nonzero((gaps[0] < 0) != truth)
        seen.append((gaps[0], gaps[1], truth))
    rule.append(two.heard_up_to([np.concatenate(x) for x in list(zip(*seen))[:2]], np.concatenate([x[2] for x in seen])))
    for name, k in count.items():
        rows.setdefault(name, []).append((k, count["matching"]))
for name, r in rows.items():
    if name != "matching":
        print("%-34s" % name + "".join("%14s" % ("%.3g" % (k / m)) for k, m in r))
print("%-34s" % "matching: errors counted" + "".join("%14d" % k for k, _m in rows["matching"]))
print("\n%-34s" % "heard up to an inner margin of" + "".join("%14.2f" % g for g, _w in rule))
print("%-34s" % "the worst decoder, at this margin" + "".join("%14.3g" % w for _g, w in rule))
print("\n%.0f seconds" % (time.time() - t0))
