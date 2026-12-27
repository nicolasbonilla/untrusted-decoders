"""The power of the distance in three simple memories (free_directions.json): ln P = ln A + a ln d - sigma d + k/d for d >= 7.

    python free_law.py FREE.json OUT.json

n: number of directions in which a line of faults can be moved; the guess is a = n - 1/2 (log, entry 364, written before the draws).
chain: repetition code with perfect measurements (n = 0), P is a binomial sum and is computed here.
"places": the same with the exact number of places (free_directions.places) instead of d^n, times d^-1, d^-1/2 and 1.
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import distance_law as DL                                                        # noqa: E402
from free_directions import places                                                # noqa: E402

N = {"chain": 0, "sheet": 1, "tilted": 1, "block": 2}


def chain(p, d):
    """ln of the chance that more than half of d qubits have an error (d odd)"""
    t = [math.lgamma(d + 1) - math.lgamma(k + 1) - math.lgamma(d - k + 1) + k * math.log(p) + (d - k) * math.log1p(-p) for k in range((d + 1) // 2, d + 1)]
    m = max(t)
    return m + math.log(sum(math.exp(x - m) for x in t))


def main():
    G = {}
    for r in json.load(open(sys.argv[1])):
        G.setdefault((r["kind"], r["p"]), []).append((r["d"], r["lnP"], r["se"]))
    for p in (.02, .05, .1):
        G["chain", p] = [(d, chain(p, d), 0.0) for d in (7, 9, 11, 13, 17, 21, 31, 41)]
    out = {"levels": [], "kinds": {}}
    for (kind, p), v in sorted(G.items()):
        n = N[kind]
        F = [DL.fit(v, n + x) for x in (-1.0, -.5, 0.0)]
        free = DL.fit(v, None)
        if F[1] is None or F[1]["dof"] < 1:
            continue
        m = [(d, y - places(kind, d), e) for d, y, e in v]
        Q, near = [DL.fit(m, x) for x in (-1.0, -.5, 0.0)], DL.fit(m, None)
        r = {"places": {"chi2": [f["chi2"] for f in Q], "law": Q[1], "free": near}, "kind": kind, "p": p, "n": n, "d": sorted(x[0] for x in v), "lnP": [y for _d, y, _e in sorted(v)], "se": [e for _d, _y, e in sorted(v)], "chi2": [f["chi2"] for f in F], "dof": F[1]["dof"], "law": F[1], "free": free}
        out["levels"].append(r)
        print("%-7s p %.4f n=%d points %d: chi2 of the powers %g, %g, %g: %s (dof %d); free %.2f(%.2f); sigma %.4f k %.2f; P at d = %d: %.2e" % (
            kind, p, n, F[1]["n"], n - 1, n - .5, n, " ".join("%.1f" % x for x in r["chi2"]), r["dof"], free["a"] if free else 0, free["a.se"] if free else 0, F[1]["sigma"], F[1]["k"], r["d"][-1], math.exp(r["lnP"][-1])))
    for kind in N:
        L = [r for r in out["levels"] if r["kind"] == kind]
        if not L:
            continue
        w = [(r["free"]["a"], r["free"]["a.se"]) for r in L if r["free"] and r["free"]["dof"] > 0]
        s = sum(1 / e ** 2 for _a, e in w)
        out["kinds"][kind] = {"n": N[kind], "chi2": [sum(r["chi2"][i] for r in L) for i in range(3)], "dof": sum(r["dof"] for r in L), "free": sum(a / e ** 2 for a, e in w) / s, "free.se": s ** -.5,
                              "points": sum(r["law"]["n"] for r in L), "least P": min(math.exp(min(r["lnP"])) for r in L), "largest d": max(max(r["d"]) for r in L)}
        w = [(r["places"]["free"]["a"], r["places"]["free"]["a.se"]) for r in L if r["free"] and r["free"]["dof"] > 0]
        s = sum(1 / e ** 2 for _a, e in w)
        out["kinds"][kind]["places"] = {"chi2": [sum(r["places"]["chi2"][i] for r in L) for i in range(3)], "free": sum(a / e ** 2 for a, e in w) / s, "free.se": s ** -.5}
        print("   with the places counted:", {k: np.round(v, 2).tolist() for k, v in out["kinds"][kind]["places"].items()})
        print(kind, {k: (np.round(v, 2).tolist() if not isinstance(v, int) else v) for k, v in out["kinds"][kind].items() if k not in ("least P", "places")}, "%.1e" % out["kinds"][kind]["least P"])
    json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
