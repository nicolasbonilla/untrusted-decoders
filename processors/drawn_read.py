#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
drawn_read.py -- decoders on critical runs (drawn_decoders.py): their errors behind the check and alone, at error rates that nobody can count, and the guesses DT1 to DT12 of the log (entries 331 to 333).
Written before any result of the jobs law-drawn-* was opened.

A sample with the margin G holds independent runs with D <= G; one pair drawn stands for the probability scale / pairs.  Several samples of one experiment are put together: runs with the doubt x are
counted in all samples with G >= x and divided by the sum of pairs / scale of the same samples.  For circuit B (D is any real number, bins of 1/32) the bin that holds G itself is left out.

  behind   error of a decoder behind the check with margin g over that of the reference: every run with D < -g is an error, and those with |D| <= g in which its answer is wrong
  v        share of the critical runs (D <= g) in which the final answer is wrong; v W is the error rate
  open     share of wrong answers among the open runs, |D| <= g
  alone    errors of the decoder without a check in runs with D <= "up to" (the largest margin at which it was asked) over those of the reference; where the margins go far enough these are all of its errors
           ("alone to 8": only those with D <= 8, for the guesses DT3 and DT9; "by D": the same in steps of one)
The guesses DN1 to DN4, DN6 to DN8 (log, entry 355) were added before any result of law-drawn-4 and -5 was there; DN5 is read by two_read.py.
Standard errors: every run is one independent count, decoder and reference in the same runs.

    python -X utf8 -B drawn_read.py OUT.json FILE_drawn.json ...
"""
import json
import math
import sys

import numpy as np

GS = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]


def together(files):
    P = {}
    for name in files:
        for r in json.load(open(name, encoding="utf-8"))["points"]:
            if r.get("spoil"):
                continue
            P.setdefault((r["code"], r["p"], r["d"], r["T"], r["basis"]), []).append(r)
    return P


def point(key, S):
    code, p, d, T, basis = key
    edge = 1 if code == "stim" else 0
    H, names = {}, sorted(set(n for s in S for n in s["names"]))
    top = [int(round(s["G"] * 32)) - edge for s in S]
    unit = [s["pairs"] / s["scale"] for s in S]
    for i, s in enumerate(S):
        for x, c, m in s["table"]:
            if x <= top[i]:
                a = tuple((c >> s["names"].index(n)) & 1 if n in s["names"] else -1 for n in names)
                H[(x, a)] = H.get((x, a), 0) + m
    x = np.array([k[0] for k in H]) / 32.0
    A = np.array([k[1] for k in H], dtype=float).reshape(len(x), len(names))
    n = np.array(list(H.values()), dtype=float)
    # the exposure of a run: all samples that can hold it and that asked the decoder
    seen = np.stack([[sum(u for u, t, s in zip(unit, top, S) if t >= int(round(v * 32)) and (nm is None or nm in s["names"])) for v in x.tolist()] for nm in [None] + names], axis=1)
    ref = np.where(x < 0, 1.0, np.where(x == 0, 0.5, 0.0))
    G = max(top) / 32.0
    r = {"code": code, "p": p, "d": d, "T": T, "basis": basis, "G": sorted(s["G"] for s in S), "runs": int(sum(s["kept"] for s in S)), "decoders": {}}
    P = float((n * ref / seen[:, 0]).sum())
    r["P"], r["P.se"] = P, math.sqrt(float((n * (ref / seen[:, 0]) ** 2).sum()))

    def ratio(f, h, e):
        """sum of f over sum of h, both in the same runs, e: exposure"""
        a, b = float((n * f / e).sum()), float((n * h / e).sum())
        q = a / b
        return [q, math.sqrt(float((n * ((f - q * h) / e) ** 2).sum())) / b]
    gs = [g for g in GS if g <= G]
    r["g"] = gs
    r["W"] = [ratio((x <= g).astype(float), ref, seen[:, 0]) for g in gs]
    r["B"] = [ratio((x < -g).astype(float), ref, seen[:, 0]) for g in gs]
    r["open wrong, reference"] = [ratio(ref * (np.abs(x) <= g), (np.abs(x) <= g).astype(float), seen[:, 0]) for g in gs]
    for k, nm in enumerate(names):
        q = A[:, k] >= 0
        w, e = np.where(q, A[:, k], 0.0), np.where(q, seen[:, k + 1], np.inf)
        z = {"behind": [], "v": [], "open": [], "alone": None}
        here = q.astype(float)
        for g in gs:
            f = np.where(x < -g, 1.0, np.where(np.abs(x) <= g, w, 0.0)) * here
            z["behind"].append(ratio(f, ref * here, e))
            z["v"].append(ratio(f, (x <= g) * here, e))
            z["open"].append(ratio(w * (np.abs(x) <= g), (np.abs(x) <= g) * here, e))
        z["alone"] = ratio(w, ref * here, e)
        far = max(s["G"] for s in S if nm in s["names"])
        z["up to"] = far
        z["alone to 8"] = ratio(w * (x <= min(8, far)), ref * here, e)
        z["by D"] = [[a + 1] + ratio(w * (x > a) * (x <= a + 1), ref * here, e) for a in range(-int(far), int(far))]
        z["errors with D above"] = {str(t): ratio(w * (x > t), w, e) for t in (0, 4, 8, 12) if t < G}
        r["decoders"][nm] = z
    return r


def judge(R):
    A = {r["d"]: r for r in R if r["code"] == "ours" and r["p"] == 0.001 and r["T"] == r["d"] and r["basis"] == "X"}
    s = {}
    at = lambda d, n, what, g=3.0: (A[d]["decoders"][n][what][A[d]["g"].index(g)] if d in A and n in A[d]["decoders"] and g in A[d]["g"] else None)      # noqa: E731
    row = lambda n, what, D, g=3.0: {d: [round(v, 4) for v in at(d, n, what, g)] for d in D if at(d, n, what, g)}                                      # noqa: E731
    far = [9, 11, 13, 17, 21]
    v = row("correlated", "behind", far)
    low = {d: A[d]["B"][A[d]["g"].index(3.0)][0] for d in v}
    u = [v[d][0] for d in sorted(v)]
    s["DT1 correlated behind the check 0.35 to 0.75 at d = 9 to 21, falling, never below B/P"] = {"values": v, "B/P": low, "falls": all(a > b for a, b in zip(u, u[1:])), "holds": bool(v) and all(.35 <= x <= .75 for x in u) and all(a > b for a, b in zip(u, u[1:])) and all(v[d][0] >= low[d] for d in v)}
    v = row("fast", "behind", far)
    u = [x[0] for x in v.values()]
    s["DT2 Fast behind the check 1.0 to 1.6 at d = 9 to 21, no trend beyond 30 %"] = {"values": v, "holds": len(u) > 1 and all(1.0 <= x <= 1.6 for x in u) and max(u) / min(u) <= 1.3}
    al = {n: {d: [round(q, 3) for q in A[d]["decoders"][n]["alone to 8"]] for d in A if n in A[d]["decoders"]} for n in ("fast", "accurate", "correlated", "plain")}
    f = al["fast"]
    s["DT3 Fast without a check (D <= 8) at least 1.5 at d = 13 and growing from 9 to 13 to 17 to 21"] = {"values": f, "holds": all(d in f for d in (9, 13, 17, 21)) and f[13][0] >= 1.5 and f[9][0] < f[13][0] < f[17][0] < f[21][0]}
    v = {n: row(n, "open", [9, 21]) for n in ("fast", "accurate", "correlated", "plain")}
    q = {n: max(x[9][0], x[21][0]) / min(x[9][0], x[21][0]) for n, x in v.items() if len(x) == 2}
    s["DT4 share of wrong answers among the open runs changes by at most 1.5 from d = 9 to 21, every decoder"] = {"values": v, "factor": q, "holds": bool(q) and all(x <= 1.5 for x in q.values())}
    v = row("correlated", "behind", [17, 21])
    s["DT5 correlated within 10 % of B/P at d = 17, 21"] = {"values": {d: [v[d], A[d]["B"][A[d]["g"].index(3.0)][0]] for d in v}, "holds": len(v) == 2 and all(v[d][0] <= 1.1 * A[d]["B"][A[d]["g"].index(3.0)][0] for d in v)}
    v = row("correlated", "open", [17, 21])
    s["DT6 correlated wrong in less than 2 % of the open runs at d = 17, 21"] = {"values": v, "holds": len(v) == 2 and all(x[0] < .02 for x in v.values())}
    a, b, c = (row(n, "behind", [7, 9, 11, 13, 17, 21]) for n in ("accurate", "fast", "correlated"))
    s["DT7 Accurate behind the check better than Fast at every d from 7 to 21"] = {"values": {d: [a[d], b[d]] for d in a if d in b}, "holds": len(a) == 6 and all(a[d][0] < b[d][0] for d in a)}
    s["DT8 no network behind the check beats correlated matching, d = 7 to 21"] = {"values": {d: [a[d][0], b[d][0], c[d][0]] for d in a if d in b and d in c}, "holds": len(a) == 6 and all(min(a[d][0], b[d][0]) >= c[d][0] for d in a if d in c)}
    q = {n: al[n][21][0] / al[n][9][0] for n in ("fast", "accurate") if 9 in al[n] and 21 in al[n]}
    s["DT9 without a check (D <= 8) both networks grow by more than 3 against the reference from d = 9 to 21"] = {"values": {n: al[n] for n in ("fast", "accurate")}, "factor": q, "holds": len(q) == 2 and all(x > 3 for x in q.values())}
    v = {d: A[d]["decoders"]["correlated"]["errors with D above"].get("12") for d in far if d in A and "correlated" in A[d]["decoders"] and max(A[d]["G"]) >= 16}
    s["DT10 less than 5 % of the errors of correlated matching without a check have D > 12, d >= 9"] = {"values": v, "holds": bool(v) and all(x[0] < .05 for x in v.values())}
    w = {d: A[d]["decoders"]["correlated"]["alone"] for d in v}
    D = sorted(w)
    q = {"%d-%d" % (i, j): (w[i][0] / w[j][0]) ** (2 / (j - i)) for i, j in zip(D, D[1:])}
    s["DT11 its errors without a check over the reference fall by 1.5 to 2.2 per step of two, d = 9 to 21"] = {"values": w, "factor per step of two": q, "holds": bool(q) and all(1.5 <= x <= 2.2 for x in q.values())}
    q = {}
    for d in v:
        for i, g in enumerate(A[d]["g"]):
            q["%d, %g" % (d, g)] = A[d]["decoders"]["correlated"]["behind"][i][0] / (A[d]["B"][i][0] + w[d][0])
    s["DT12 correlated behind the check at most 1.35 (B(g) + its errors without a check), d >= 9, g = 1 to 8"] = {"values": q, "holds": bool(q) and all(x <= 1.35 for x in q.values())}
    wide = [d for d in far if d in A and "fast" in A[d]["decoders"] and A[d]["decoders"]["fast"]["up to"] >= 20]
    for k, n, lo, hi in (("DN1", "fast", 1.1, 3.5), ("DN2", "accurate", .6, 1.6)):
        v = {d: A[d]["decoders"][n]["alone"] for d in wide}
        s["%s %s without a check, D <= 20, over the reference between %g and %g, d = 9 to 21" % (k, n, lo, hi)] = {"values": v, "holds": len(v) == 5 and all(lo <= x[0] <= hi for x in v.values())}
    v = {d: A[d]["decoders"]["fast"]["errors with D above"]["8"] for d in wide if d >= 17}
    s["DN3 more than half of the errors of Fast without a check have D > 8, d = 17 and 21"] = {"values": v, "holds": len(v) == 2 and all(x[0] > .5 for x in v.values())}
    v = {}
    for d in wide:
        q = {a: x for a, x, _se in A[d]["decoders"]["fast"]["by D"]}
        v[d] = [(q[19] + q[20]) / 2, max(q.values())]
    s["DN4 the errors of Fast per unit of D between 18 and 20 are below half of their highest value"] = {"values": v, "holds": len(v) == 5 and all(x < .5 * y for x, y in v.values())}
    F = {(r["p"], r["d"]): r for r in R if r["code"] == "ours" and r["T"] == r["d"] and r["basis"] == "X"}
    get = lambda p, d, n: F[p, d]["decoders"][n]["behind"][F[p, d]["g"].index(3.0)] if (p, d) in F and n in F[p, d]["decoders"] else None                 # noqa: E731
    v = {n: {d: get(.0005, d, n) for d in (9, 13, 17, 21, 25)} for n in ("fast", "accurate")}
    ok = all(x is not None for q in v.values() for x in q.values())
    low = {d: F[.0005, d]["B"][F[.0005, d]["g"].index(3.0)][0] for d in (9, 13, 17, 21, 25) if (.0005, d) in F}
    end = {n: F[.0005, 25]["P"] * v[n][25][0] for n in v} if ok else {}
    s["DN6 0.05 %: both networks behind the check between B/P and 0.75 and falling; final error rate below 1e-17 at d = 25"] = {
        "values": v, "B/P": low, "error rates at d = 25": end, "holds": ok and all(low[d] <= x[0] <= .75 for q in v.values() for d, x in q.items())
        and all(q[a][0] > q[b][0] for q in v.values() for a, b in ((9, 13), (13, 17), (17, 21), (21, 25))) and all(x < 1e-17 for x in end.values())}
    v = {n: get(.001, 25, n) for n in ("fast", "accurate")}
    s["DN7 0.1 %, d = 25: Fast 0.25 to 0.36, Accurate 0.22 to 0.30"] = {"values": v, "holds": all(v.values()) and .25 <= v["fast"][0] <= .36 and .22 <= v["accurate"][0] <= .30}
    v = {d: [get(.002, d, "fast"), get(.001, d, "fast")] for d in (9, 13)}
    s["DN8 0.2 %: Fast behind the check at most 1.3 times its value at 0.1 %, d = 9 and 13"] = {"values": v, "holds": all(x and y for x, y in v.values()) and all(x[0] <= 1.3 * y[0] for x, y in v.values())}
    return s


if __name__ == "__main__":
    R = [point(k, S) for k, S in sorted(together(sys.argv[2:]).items(), key=str)]
    J = judge(R)
    json.dump({"points": R, "guesses": J}, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
    for r in R:
        i = r["g"].index(3.0) if 3.0 in r["g"] else -1
        print("%s %s d=%d T=%d p=%g: %d runs, P %.4g(%.1f%%), W/P %.3f, B/P %.3f" % (r["code"], r["basis"], r["d"], r["T"], r["p"], r["runs"], r["P"], 100 * r["P.se"] / r["P"], r["W"][i][0], r["B"][i][0]))
        for n, z in r["decoders"].items():
            print("   %-11s behind at 3: %.4f(%.4f)  v %.4f(%.4f)  wrong in open runs %.4f(%.4f)  alone up to D = %g: %.4f(%.4f)" % ((n,) + tuple(z["behind"][i]) + tuple(z["v"][i]) + tuple(z["open"][i]) + (max(r["G"]),) + tuple(z["alone"])))
    for k, v in J.items():
        print(k, "->", v["holds"])
