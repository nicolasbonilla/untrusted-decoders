"""outer_share.py -- the part of the two checks |D| <= G and |J| <= g that is due to the outer one: Pr(D < -G) over the error rate of matching, from the runs drawn from the list (files <tag>_two_<k>.npz).
What the best possible decoder makes behind both checks is this, plus what the inner check adds where |D| <= G.
And "worst G", Pr(D <= G) over the error rate of matching: what a liar makes behind the outer check alone, for instance if the program of the inner one is wrong.

    python outer_share.py OUT.json FILE_two_0.npz ..."""
import json
import math
import sys

import numpy as np


def main(a):
    pts, out = {}, []
    for path in a[1:]:
        z = np.load(path, allow_pickle=False)
        if "L" in z.files:
            pt = json.loads(str(z["point"]))
            pts.setdefault((pt["code"], pt["basis"], pt["p"], pt["d"]), []).append((pt["G"], float(z["pairs"]) / float(z["scale"]), z["D"].astype(np.float64)))
    for k, files in sorted(pts.items()):
        D = np.concatenate([x for _g, _s, x in files])
        f = np.zeros(len(D))
        for G, s, _x in files:
            f += np.where(D <= G + 1e-6, s, 0.0)
        f = 1 / f
        P = (f * ((D < -1e-6) + .5 * (np.abs(D) <= 1e-6))).sum()
        r = {"code": k[0], "basis": k[1], "p": k[2], "d": k[3]}
        for G in (6.0, 9.0):
            q = f * (D < -G - 1e-6)
            r["outer %g" % G], r["outer %g.se" % G] = float(q.sum() / P), float(math.sqrt((q ** 2).sum()) / P)
        for G in (3.0, 6.0, 9.0):
            q = f * (D <= G + 1e-6)
            r["worst %g" % G], r["worst %g.se" % G] = float(q.sum() / P), float(math.sqrt((q ** 2).sum()) / P)
        out.append(r)
        print(r, flush=True)
    json.dump(out, open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
