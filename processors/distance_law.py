"""How the errors of the reference fall with the distance: ln P = ln A + a ln d - sigma d + k/d.

    python distance_law.py OUT.json DRAWS.json SUMS.jsonl [LADDER.json]

DRAWS   draw_read.json: P of exact draws of critical runs, with standard errors.
SUMS    finite_ways.jsonl: the exact sum over all lines of the chance that the line is critical (no statistics).
LADDER  ladder_read.json: P at T = d from the ladder; only used to predict points that have not been drawn.

The value expected for a is 3/2.  A critical run is a line of faults from side to side.  It can be moved in two directions, which
gives d T = d^2 places, and its gap has to end within a fixed distance of the tie, which costs 1/sqrt(d) (Bahadur and Rao).  The
error per round, P/T, then falls like d^(1/2) exp(-sigma d), and the factor between two distances still grows with d.
"places": the two sides at which no line can end forbid some of the places; with their exact number instead of d^2 (free_directions.places) the power is -1/2.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from free_directions import places                                                # noqa: E402

FLOOR = .002                                                                      # added to every standard error of ln P


def columns(d, free):
    return np.stack([np.ones_like(d), -d, 1 / d] + ([np.log(d)] if free else []), 1)


def fit(points, a=1.5, lo=7, hi=99, floor=FLOOR):
    """[(d, lnP, se)] -> the fitted numbers, chi2 and the covariance; a = None leaves the exponent free"""
    v = sorted(x for x in points if lo <= x[0] <= hi)
    d, y, e = (np.array(z, float) for z in zip(*v))
    e = np.hypot(e, floor)
    X = columns(d, a is None)
    if len(d) < X.shape[1]:
        return None
    A, z = X / e[:, None], (y - (0 if a is None else a * np.log(d))) / e
    C = np.linalg.inv(A.T @ A)
    b = C @ A.T @ z
    return {"n": len(d), "dof": len(d) - len(b), "chi2": float(((z - A @ b) ** 2).sum()), "lnA": float(b[0]), "sigma": float(b[1]), "sigma.se": float(C[1, 1] ** .5), "k": float(b[2]), "k.se": float(C[2, 2] ** .5),
            "a": float(b[3]) if a is None else a, "a.se": float(C[3, 3] ** .5) if a is None else 0.0, "cov": C.tolist()}


def at(f, d):
    """the fitted law at distance d: ln P and its standard error"""
    x = columns(np.array([float(d)]), False)[0]
    return float(x @ [f["lnA"], f["sigma"], f["k"]] + f["a"] * np.log(d)), float((x @ np.array(f["cov"]) @ x) ** .5)


def level(points, sums=None):
    """everything about one circuit at one noise level"""
    P = {d: (y, e) for d, y, e in points}
    r = {"d": sorted(P), "lnP": [P[d][0] for d in sorted(P)], "se": [P[d][1] for d in sorted(P)]}
    r["law"], r["free"] = fit(points), fit(points, None)
    r["chi2 with 1, 3/2, 2"] = [f["chi2"] if f else None for f in (fit(points, a) for a in (1.0, 1.5, 2.0))]
    m = [(d, y - places("circuit", d), e) for d, y, e in points]
    r["places"] = {"chi2 with -1, -1/2, 0": [f["chi2"] if f else None for f in (fit(m, a) for a in (-1.0, -.5, 0.0))], "law": fit(m, -.5), "free": fit(m, None)}
    f = fit(m, -.5, hi=13)
    if f and max(D0 := sorted(P)) > 13:
        r["places"]["law from 7 to 13"] = {str(d): dict(zip(("ratio", "se"), (float(np.exp(at(f, d)[0] + places("circuit", d) - P[d][0])), float(np.hypot(at(f, d)[1], P[d][1]))))) for d in D0 if d > 13}
    if r["law"]:
        r["factor in the end"] = float(np.exp(2 * r["law"]["sigma"]))
        r["factor in the end.se"] = 2 * r["factor in the end"] * r["law"]["sigma.se"]
    D = r["d"]
    per = {d: P[d][0] - np.log(d) for d in D}                                     # error per round, T = d
    r["factor per two steps, error per round"] = {"%d-%d" % (a, b): float(np.exp(-2 * (per[b] - per[a]) / (b - a))) for a, b in zip(D[:-1], D[1:])}
    for use in ((5, 7), (5, 7, 9)):                                               # what a constant factor gives
        if all(u in P for u in use):
            s = np.polyfit(use, [per[u] for u in use], 1)
            r["constant factor from " + ", ".join(map(str, use))] = {str(d): float(np.exp(np.polyval(s, d) - per[d])) for d in D if d > max(use)}
    f = fit(points, hi=13)
    if f and max(D) > 13:                                                         # the law from distances up to 13, against the larger ones
        r["law from 7 to 13"] = {str(d): dict(zip(("ratio", "se"), (float(np.exp(at(f, d)[0] - P[d][0])), float(np.hypot(at(f, d)[1], P[d][1]))))) for d in D if d > 13}
    if sums:
        q = [(d, y, 0.0) for d, y in sums]
        g = fit(q, floor=1.0)
        if g:
            v = [(d, y) for d, y in sums if d >= 7]
            r["sum over all lines"] = {"d": [d for d, _ in v], "largest difference from the law": float(max(abs(at(g, d)[0] - y) for d, y in v)), "sigma": g["sigma"], "k": g["k"]}
    return r


def main():
    out, draws, sums = sys.argv[1:4]
    B = {}
    for line in open(sums, encoding="utf-8"):
        r = json.loads(line)
        if r["T"] == r["d"] and "3.0" in r["correlated"] and r.get("code", "ours") == "ours":
            v = r["correlated"]["3.0"]
            B.setdefault((r["basis"], r["p"]), {})[r["d"]] = float(np.log(v["paths"] + v["rest"]))
    G = {}
    for r in json.load(open(draws))["points"]:
        if r["spoil"] is None and r["T"] == r["d"]:
            G.setdefault((r["code"], r["basis"], r["p"]), []).append((r["d"], r["lnP"], r["se.lnP"]))
    res = {"levels": [], "floor": FLOOR}
    for (code, basis, p), v in sorted(G.items()):
        res["levels"].append({"code": code, "basis": basis, "p": p, **level(v, sorted(B.get((basis, p), {}).items()) if code == "ours" else None)})
    L = [r for r in res["levels"] if r["law"] and r["law"]["dof"] > 0]
    res["all"] = {"points": sum(r["law"]["n"] for r in L), "dof": sum(r["law"]["dof"] for r in L), "chi2 with 1, 3/2, 2": [sum(r["chi2 with 1, 3/2, 2"][i] for r in L) for i in range(3)]}
    w = [(r["free"]["a"], r["free"]["a.se"]) for r in res["levels"] if r["free"] and r["free"]["dof"] > 0]
    s = sum(1 / e ** 2 for _, e in w)
    res["all"]["exponent"], res["all"]["exponent.se"] = sum(a / e ** 2 for a, e in w) / s, s ** -.5
    w = [(r["places"]["free"]["a"], r["places"]["free"]["a.se"]) for r in res["levels"] if r["free"] and r["free"]["dof"] > 0]
    s = sum(1 / e ** 2 for _, e in w)
    res["all"]["places"] = {"chi2 with -1, -1/2, 0": [sum(r["places"]["chi2 with -1, -1/2, 0"][i] for r in L) for i in range(3)], "exponent": sum(a / e ** 2 for a, e in w) / s, "exponent.se": s ** -.5}
    if len(sys.argv) > 4:                                                         # points still to be drawn, from the ladder up to d = 17
        res["expected"] = {}
        T = {}
        for r in json.load(open(sys.argv[4]))["points"]:
            if r.get("spoil") is None and r["T"] == r["d"]:
                T.setdefault((r["code"], r["p"]), []).append((r["d"], r["lnP"], r["se"]["lnP"]))
        for (code, p), v in sorted(T.items()):
            f = fit(v, lo=5)
            if f and f["dof"] > 0:
                res["expected"]["%s %g" % (code, p)] = {str(d): dict(zip(("P", "se.lnP"), (float(np.exp(at(f, d)[0])), at(f, d)[1]))) for d in (15, 17, 19, 21, 25, 31)}
    json.dump(res, open(out, "w"), indent=1)
    for r in res["levels"]:
        f = r["law"]
        print("%s %s %.4f n %d: sigma %.4f(%.4f) k %.2f chi2 %.1f of %d; 1, 3/2, 2: %s; free %.2f(%.2f); factor in the end %.2f" % (r["code"], r["basis"], r["p"], f["n"], f["sigma"], f["sigma.se"], f["k"], f["chi2"], f["dof"],
              " ".join("%.1f" % x for x in r["chi2 with 1, 3/2, 2"]), *((r["free"]["a"], r["free"]["a.se"]) if r["free"] else (0, 0)), r["factor in the end"]))
        for key in r:
            if key.startswith("constant") or key.startswith("law from"):
                print("    ", key, {d: (round(x, 2) if isinstance(x, float) else (round(x["ratio"], 3), round(x["se"], 3))) for d, x in r[key].items()})
        if "sum over all lines" in r:
            print("     sum:", r["sum over all lines"])
    print(res["all"])
    for k, v in res.get("expected", {}).items():
        print(k, {d: "%.3g(%.0f%%)" % (x["P"], 100 * x["se.lnP"]) for d, x in v.items()})


if __name__ == "__main__":
    main()
