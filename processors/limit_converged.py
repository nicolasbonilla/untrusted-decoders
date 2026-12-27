"""limit_converged.py -- how much of the error rate of the best possible decoder comes from runs whose exact odds had not settled when the sweep stopped.
The sweep is repeated with wider cuts until two results for L differ by less than 0.05 (field E); a run that never got there keeps its last result.  For each point: the share of P_best from runs with E above 0.05, 0.3 and 1, and what
P_best would change by at most if one more step moved every L as much as the last one did, sum of c (1 - exp(-E)) over sum of c.

    python limit_converged.py OUT.json FILE_two_0.npz ..."""
import json
import sys

import numpy as np

half = lambda x: (x < -1e-6) + .5 * (np.abs(x) <= 1e-6)                                                                         # noqa: E731


def main(a):
    pts, out = {}, []
    for path in a[1:]:
        z = np.load(path, allow_pickle=False)
        if "L" in z.files:
            pt = json.loads(str(z["point"]))
            pts.setdefault((pt["code"], pt["basis"], pt["p"], pt["d"]), []).append((pt["G"], z))
    for (code, basis, p, d), files in sorted(pts.items()):
        q = {k: np.concatenate([z[k] for _g, z in files]).astype(np.float64) for k in ("D", "J", "L", "E", "V")}
        f = np.zeros(len(q["D"]))
        for G, z in files:
            f += np.where(q["D"] <= G + 1e-6, float(z["pairs"]) / float(z["scale"]), 0.0)
        f, top = 1 / f, max(G for G, _z in files)
        L, known = q["L"], np.isfinite(q["L"])
        e = np.exp(-np.clip(np.where(known, L, 0), -60, 60))
        c = np.where(q["D"] < -top - 1e-6, 1.0, 1 / (1 + e)) * f * q["V"]
        X = np.where(known, L, q["J"])
        w = np.where(known, c, f * q["V"]) * half(X) + np.where(known, c * e, 0.0) * half(-X)
        w = np.where(q["V"] > 0, w, 0.0)
        E = np.abs(np.where(known, q["E"], 0.0))
        none = known & ~np.isfinite(E)
        E = np.where(np.isfinite(E), E, 0.0)
        out.append({"code": code, "basis": basis, "p": p, "d": d, "runs with odds": int(known.sum()), "runs without a second width": int(none.sum()), "share without a second width": float(w[none].sum() / w.sum()),
                    "without odds": float(w[~known].sum() / w.sum()), "above": {str(t): float(w[E > t].sum() / w.sum()) for t in (.05, .3, 1.0)}, "runs above": {str(t): float((E[known] > t).mean()) for t in (.05, .3, 1.0)},
                    "one more step": float((w * (1 - np.exp(-E))).sum() / w.sum())})
        r = out[-1]
        print(code, p, d, "share of P_best from runs with a last step above 0.05 / 0.3 / 1: %s; one more step: at most %.4f; without a second width %.5f; sign of J instead %.4f" % (
            " / ".join("%.4f" % x for x in r["above"].values()), r["one more step"], r["share without a second width"], r["without odds"]), flush=True)
    json.dump(out, open(a[0], "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
