"""draw_histograms.py -- the histogram of the drawn gaps at distance 3 against the list of all sets of up to six faults (3.9 million), four times with other random numbers.
Bins of 1/4, joined to their neighbours until each expects 20 draws.  python draw_histograms.py OUT.json   (about 12 minutes of one core)"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runs"))


def main(a):
    import exact_draw as ED
    G, R = 8.0, []
    for pt in ({"code": "ours", "d": 3, "T": 3, "basis": "X", "p": 0.001, "unit": 0.5}, {"code": "stim", "d": 3, "T": 3, "basis": "Z", "p": 0.001}):
        M = ED.Exact(pt)
        law = {x: q for x, q in ED.enumerated(M).items() if x <= G + 1e-9}
        W, x = sum(law.values()), np.array(sorted(law))
        for seed in (11, 101, 102, 103):
            A, D = ED.Draw(M, G, seed), []
            while A.kept < 1500000:
                D.append(np.round(A.some(100000)[2], 3))
            D, one, n = np.concatenate(D), A.walks.scale / A.pairs, A.kept
            cut = np.arange(-60.0, G + 0.6, 0.25) + 0.105                              # no value of D near the end of a bin
            have, want = np.histogram(D, cut)[0], np.histogram(x, cut, weights=np.array([law[y] / W * n for y in x]))[0]
            h, w, H, V = 0.0, 0.0, [], []
            for i in range(len(want)):
                h, w = h + have[i], w + want[i]
                if w >= 20:
                    H.append(h)
                    V.append(w)
                    h = w = 0.0
            H[-1], V[-1] = H[-1] + h, V[-1] + w
            H, V = np.array(H), np.array(V)
            R.append({"code": pt["code"], "seed": seed, "runs": n, "deviation": (one * n - W) / (one * math.sqrt(n * (1 - n / A.pairs))), "chi2 joined": float(((H - V) ** 2 / V).sum()), "dof joined": len(H) - 1})
            print(R[-1], flush=True)
            json.dump({"what": "drawn gaps at distance 3 against the list of all sets of up to six faults, four times with other random numbers; bins of 1/4, joined to their neighbours until each expects 20 draws", "results": R},
                      open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
