"""What the judge of rule_any.py costs in time: the joint gap where |D| <= 9, the odds from all explanations where |J| <= 4 as well.  Process time of one core, runs from the collection of critical runs.

    python rule_any_time.py OUT.json rule_any.json FOLDER_OF_CRITICAL_RUNS RUNS
"""
import json
import os
import sys
import time

import numpy as np

from untrusted import CriticalRuns, TwoChecks
from untrusted.limit import BestPossible

G, NEAR = 9.0, 4.0


def main(out, rule, folder, runs):
    share, rows = {(r["code"], r["d"]): r for r in json.load(open(rule, encoding="utf-8")) if r["from"] == "drawn" and r["p"] == .001}, []
    for name, code in (("A_X", "ours"), ("B_Z", "stim")):
        for d in (5, 7, 9, 11, 13):
            c = CriticalRuns(os.path.join(folder, "%s_d%02d_p01.npz" % (name, d)))
            two = TwoChecks(c.circuit.detector_error_model(decompose_errors=True), outer=G)
            E = c.events[np.abs(c.gap) <= G][:40 * int(runs)]
            two.gaps(E[:8])
            t = time.process_time()
            _D, J = two.gaps(E)
            joint = (time.process_time() - t) / len(E)
            E = E[np.abs(J) <= NEAR][:int(runs) + 1]
            best = BestPossible(c.circuit)
            best.odds(E[:1])                                                         # the first call compiles
            t = time.process_time()
            best.odds(E[1:])
            sums = (time.process_time() - t) / (len(E) - 1)
            r = share[code, d]
            a, b = r["open"], r["quick"]["sums needed"]
            rows.append({"code": code, "d": d, "runs": len(E) - 1, "joint gap, s": joint, "sums, s": sums, "open": a, "sums needed": b, "mean per round, s": (a * joint + b * sums) / d})
            print("%s d %2d: joint gap %.4f s, sums %.2f s (%d runs); one experiment in %.3g and in %.3g; on average %.3g us per round" % (code, d, joint, sums, len(E) - 1, 1 / a, 1 / b, 1e6 * rows[-1]["mean per round, s"]), flush=True)
            json.dump(rows, open(out, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
