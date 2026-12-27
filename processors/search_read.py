#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
search_read.py -- how far a decoder that searches for the most likely faults (Tesseract) is from the best possible one, at rates that nobody can count.  Reads the results of search_answers.py.

near (|J| <= 4): the runs that were decoded are stored runs of limit_read.py with their exact odds L.  An answer that is not the likelier one costs tanh(|L| / 2) of the weight of its run.  The files of different
margins are put together as there; if only the first runs of a file were decoded, the file counts as if it had ended there.
far (|J| > 4): new critical runs with |D| <= 9; L was computed where an answer was not the sign of J.  Runs with D < -9 are counted as they are.  An error that all programs have in common with the sign of J is
not seen in this way.  "shared" says what such errors cost where every L is known (|J| <= 4), over what the sign of J loses there.  In a second set of runs ("odds" in its settings) L was computed for all with
4 < |J| <= 6: it adds these common errors, and more runs for the others.
errors of the decoder / errors of the best possible one = 1 + (near + far) / P_best, P_best from limit_read.json.
Standard errors, near: a few runs carry much of the weight, and a small set may miss them.  So the squares are summed over ALL stored runs, each with the share of the cost that the decoder pays in its class of |L|
(CLASS), times the share of the runs that was decoded.  Far: jackknife over 40 random parts.  Then the error of P_best.
Control: the answers of correlated matching and the sign of J are known for all stored runs; "control" holds their loss in the decoded runs, its standard error, and their loss in all.

    python search_read.py OUT.json limit_read.json RESULTS_FOLDER_WITH_THE_STORED_RUNS ... -- SEARCH_FOLDER ...
"""
import glob
import json
import math
import os
import sys

import numpy as np

PARTS = 40
CLASS = np.array([0, .25, .5, 1, 1.5, 2, 3, 4, 6, 1e9])                              # classes of |L|


def jack(x, part):
    s = np.bincount(part, weights=x, minlength=PARTS)
    return float(s.sum()), float(math.sqrt((PARTS - 1) / PARTS * ((s.sum() - s) * 1.0 - (s.sum() - s).mean()) @ ((s.sum() - s) - (s.sum() - s).mean())))


def near(path, stored):
    z = np.load(path, allow_pickle=False)
    part, files = json.loads(str(z["part"])), {}
    for k in z.files:
        if "|" in k:
            f, n = k.split("|")
            files.setdefault(f, {})[n] = z[k].astype(int)
    A = []
    for f, w in files.items():
        o, t = np.load(stored[f], allow_pickle=False), np.load(stored[f.replace("_open_", "_two_")], allow_pickle=False)
        m, n = len(next(iter(w.values()))), len(t["D"])
        code, names = t["code"][o["row"][:m]].astype(int), [str(x) for x in t["names"]]
        if ((code >> names.index("correlated")) & 1 != w["correlated"]).any():
            raise SystemExit("%s: matching with correlations does not give the stored answers: stop" % f)
        looked, unit = int(o["row"][m]) if m < len(o["row"]) else int(o["covered"]), float(o["pairs"]) / n / float(o["scale"])
        A.append({"G": float(json.loads(str(o["point"]))["G"]), "each": unit * looked, "whole": unit * int(o["covered"]), "w": w, **{k: o[k][:m].astype(float) for k in ("D", "J", "L", "V")},
                  "all": {**{k: o[k].astype(float) for k in ("D", "J", "L", "V")}, "correlated": (t["code"][o["row"]].astype(int) >> names.index("correlated")) & 1}})
    D, J, L, V = (np.concatenate([a[k] for a in A]) for k in ("D", "J", "L", "V"))
    draws = lambda x, which: sum(np.where(x <= a["G"] + 1e-6, a[which], 0.0) for a in A)                           # noqa: E731
    E = draws(D, "each")
    w = {n: np.concatenate([a["w"][n] for a in A]) for n in A[0]["w"]}
    w["sign of J"] = (J < 0).astype(int)
    p = np.random.default_rng(3).integers(PARTS, size=len(D))
    cost = V / E * np.tanh(np.abs(L) / 2)
    all_, J_ = np.logical_and.reduce([(v == 1) != (L < 0) for v in w.values()]), (J < 0) != (L < 0)                # wrong for all programs and for the sign of J
    cut = [(np.abs(J) > lo - (lo == 0)) & (np.abs(J) <= lo + 1 + 1e-6) for lo in range(4)]
    shared = {"sign of J": [float((cost * J_)[c].sum()) for c in cut], "all": [float((cost * all_)[c].sum()) for c in cut], "all, squares": [float(((cost * all_)[c] ** 2).sum()) for c in cut],
              "runs": [[int(J_[c].sum()), int(all_[c].sum())] for c in cut]}
    kind, loss, control = lambda x: np.clip(np.searchsorted(CLASS, np.abs(x), side="right") - 1, 0, len(CLASS) - 2), {}, {}
    for n, v in w.items():
        off, K = (v == 1) != (L < 0), len(CLASS) - 1
        pays, var, whole = np.bincount(kind(L), weights=cost * off, minlength=K) / np.maximum(np.bincount(kind(L), weights=cost, minlength=K), 1e-300), 0.0, 0.0
        for a in A:
            x = a["all"]
            c, sure = x["V"] * np.tanh(np.abs(x["L"]) / 2), {"correlated": x["correlated"], "sign of J": (x["J"] < 0).astype(int)}.get(n)
            s = pays[kind(x["L"])] if sure is None else ((sure == 1) != (x["L"] < 0)).astype(float)
            var += a["each"] / a["whole"] * float(((c / draws(x["D"], "each")) ** 2 * s).sum())
            whole += float((c / draws(x["D"], "whole") * s).sum())
        loss[n] = (float((cost * off).sum()), math.sqrt(var))
        if n in ("correlated", "sign of J"):
            control[n] = (*loss[n], whole)
    out = {"runs": len(D), "shared": shared, "loss": loss, "control": control, "loss at |J| <= 3": {n: jack(cost * ((v == 1) != (L < 0)) * (np.abs(J) <= 3), p) for n, v in w.items()},
           "not the likelier answer": {n: float(((V / E) * ((v == 1) != (L < 0))).sum() / (V / E).sum()) for n, v in w.items()}}
    return part, out


BEAM, EDGE = "tesseract-long-beam", (4.0, 6.0, 8.0, 1e9)


def far(paths):
    """all files of one point.  Every run counts 1 / (draws in which one like it would have been decoded), the draws of a file being its number of pairs over the scale of its weights; the errors in common with
    the sign of J and all programs that decoded all files are looked for only in the files with all odds"""
    A = []
    for f in paths:
        z = np.load(f, allow_pickle=False)
        part = json.loads(str(z["part"]))
        share = [next((s for top, s in sorted(map(tuple, part["share"])) if hi <= top), 0.0) for hi in EDGE[1:]]
        A.append({"part": part, "all": part.get("odds", 0.0) >= EDGE[1], "N": float(z["pairs"]) / float(z["scale"]), "share": share, "drawn": int(z["drawn"]), **{k: z[k].astype(float) for k in ("D", "J", "L")},
                  "w": {**{k.split("|")[1]: z[k].astype(int) for k in z.files if k.startswith("wrong|")}, "sign of J": z["J wrong"].astype(int)}})
    both = [n for n in A[0]["w"] if all(n in a["w"] for a in A)]
    names = both + sorted({n for a in A for n in a["w"]} - set(both))
    for a in A:
        a["same"] = np.logical_and.reduce([a["w"][n] == a["w"]["sign of J"] for n in both])
    G, out, seen, joint, R = A[0]["part"]["point"]["G"], {}, {}, [], np.random.default_rng(4)
    draws = lambda n, i, every: sum(a["N"] * a["share"][i] for a in A if n in a["w"] and (a["all"] or not every))                 # noqa: E731
    for a in A:
        a["p"] = R.integers(PARTS, size=len(a["D"]))
    for n in names:
        x, common, p, e, q = [], [], [], 0, 0
        for a in A:
            if n not in a["w"]:
                continue
            v, J, L = a["w"][n], a["J"], a["L"]
            known, inside, i = np.isfinite(L), a["D"] >= -G - 1e-6, np.clip(np.searchsorted(EDGE, np.abs(J), side="left") - 1, 0, 2)
            off, same = (v == 1) != np.where(known, L < 0, J < 0), a["same"] & (v == a["w"]["sign of J"])
            one = np.array([1 / draws(n, k, False) if draws(n, k, False) else 0.0 for k in range(3)])[i]
            cost = np.where(inside, np.where(known, np.tanh(np.abs(np.nan_to_num(L)) / 2), 1.0) * off, off * np.where(v == 1, 1.0, -1.0))
            full = a["all"] & (i == 0) & same
            if n == "sign of J" and a["all"]:                                        # what the sign of J loses at 4 < |J| <= 6, from the runs with all odds alone: limit_read.py knows it from other runs
                joint.append((np.where(i == 0, cost, 0.0) / draws(n, 0, True), a["p"]))
            x.append(np.where(same, 0.0, cost * one))
            common.append(np.where(full, cost / (draws(n, 0, True) or np.inf), 0.0))
            p.append(a["p"]); e, q = e + int((off & ~same & inside & (i == 0)).sum()), q + int((off & full & inside).sum())
        x, common, p = np.concatenate(x), np.concatenate(common), np.concatenate(p)
        out[n] = [*jack(x + common, p), *jack(common, p)]
        seen[n] = [e, q]
    at = [(a, (a["D"] >= -G - 1e-6) & (np.abs(a["J"]) <= EDGE[1])) for a in A]                       # the strip 4 < |J| <= 6: all errors of Tesseract at |J| > 4 that were seen lie there
    runs, N = [sum(int(s.sum()) for a, s in at if a["all"] or not every) for every in (False, True)], [sum(a["N"] * a["share"][0] for a in A if a["all"] or not every) for every in (False, True)]
    beam = [(a, s, a["w"][BEAM], np.where(np.isfinite(a["L"]), a["L"] < 0, a["J"] < 0)) for a, s in at if BEAM in a["w"]]
    return A[0]["part"]["point"], {"strip": [runs[0], runs[0] / N[0], 1 / N[0], sum(int((((v == 1) != y) & s).sum()) for _a, s, v, y in beam), sum(int((((v == 1) != y) & ~s & (a["D"] >= -G - 1e-6)).sum()) for a, s, v, y in beam)],
                                   "all odds": [runs[1], 1 / N[1] if N[1] else None], "sign of J there": jack(*(np.concatenate([x[k] for x in joint]) for k in (0, 1))) if joint else None, "errors in the strip, seen by another program and common to all": seen,
                                   "runs": sum(len(a["D"]) for a in A), "drawn": sum(a["drawn"] for a in A), "loss": out, "not the sign of J": {n: sum(int((a["w"][n] != a["w"]["sign of J"]).sum()) for a in A if n in a["w"]) for n in names}}


def main(dst, limit, stored, results):
    P = {(q["code"], q["basis"], q["p"], q["d"]): q for q in json.load(open(limit, encoding="utf-8"))}
    where = {os.path.basename(f)[:-4]: f for s in stored for f in glob.glob(os.path.join(s, "*_open_*.npz")) + glob.glob(os.path.join(s, "*_two_*.npz"))}
    R = {}
    for folder in results:
        for f in sorted(glob.glob(os.path.join(folder, "*_near_*.npz"))):
            part, q = near(f, where)
            R.setdefault(tuple(part[k] for k in ("code", "basis", "p", "d")), {})["near"] = q
        for f in sorted(glob.glob(os.path.join(folder, "*_far_*.npz"))):
            pt = json.loads(str(np.load(f, allow_pickle=False)["part"]))["point"]
            R.setdefault(tuple(pt[k] for k in ("code", "basis", "p", "d")), {}).setdefault("files", []).append(f)
        for f in glob.glob(os.path.join(folder, "*_search.json")):
            for x in json.load(open(f, encoding="utf-8"))["parts"]:
                k = tuple((x["point"] if x["what"] == "far" else x)[y] for y in ("code", "basis", "p", "d"))
                R[k].setdefault("seconds for one run", {}).setdefault(x["what"], x["one run"])
    for q in R.values():
        if "files" in q:
            q["far"] = far(q.pop("files"))[1]
    rows = []
    for k, q in sorted(R.items()):
        best, se = P[k]["value"]["best"], P[k]["se"]["best"]
        row = dict(zip(("code", "basis", "p", "d"), k), best=best, **q)
        for n in q.get("near", q.get("far"))["loss"]:
            a, b = q["near"]["loss"][n] if "near" in q else (0.0, 0.0), q["far"]["loss"][n] if "far" in q else (0.0, 0.0)
            r = (a[0] + b[0]) / best
            row.setdefault("over the best", {})[n] = [1 + r, math.sqrt((a[1] ** 2 + b[1] ** 2) / best ** 2 + (r * se / best) ** 2), a[0] / best, b[0] / best]
        if "near" in q:
            row["control"] = {n: [x / best for x in c] for n, c in q["near"]["control"].items()}
        row["known"] = {"correlated": [P[k]["value"]["correlated"], P[k]["se"]["correlated"]], "sign of J": [P[k]["value"]["J"], P[k]["se"]["J"]], "matching": [P[k]["value"]["P"], P[k]["se"]["P"]]}
        if "far" in q:                                                               # what a single wrong answer at 4 < |J| <= 6 adds: the errors above do not know of it where none was seen
            a = q["far"]["strip"]
            row["one far error"], row["strip"] = a[2] / best, {"runs": a[0], "over the best": a[1] / best, "wrong": a[3], "wrong beyond": a[4]}
            b, v = q["far"]["all odds"], P[k]["value"]
            row["common"] = {"runs": b[0], "one": b[1] / best if b[0] else None, "seen": q["far"]["errors in the strip, seen by another program and common to all"], "over the best": {n: [x[2] / best, x[3] / best] for n, x in q["far"]["loss"].items()},
                             "sign of J": {"4 to 6": v["J beyond J 4"] - v["best beyond J 4"] - v["J beyond J 6"] + v["best beyond J 6"], "beyond 6": v["J beyond J 6"] - v["best beyond J 6"]}}
            if q["far"]["sign of J there"]:
                row["common"]["sign of J found"] = [x / best for x in q["far"]["sign of J there"]]
            print("   strip: runs %d, with all odds %d; errors seen by another program and common to all %r; common %r; the sign of J loses %.4f there and %.4f beyond" % (
                a[0], b[0], row["common"]["seen"], {n: [round(y, 4) for y in x] for n, x in row["common"]["over the best"].items()}, row["common"]["sign of J"]["4 to 6"], row["common"]["sign of J"]["beyond 6"]))
        rows.append(row)
        print("%s %s p=%g d=%d best %.3g(%.1f%%):" % (*k, best, 100 * se / best), "; ".join("%s %.3f(%.0f) near %.3f far %.3f" % (n, x[0], 1000 * x[1], x[2], x[3]) for n, x in row["over the best"].items()),
              "| known: correlated %.3f(%.0f) J %.3f(%.0f)" % (*[y * z for y, z in zip(row["known"]["correlated"], (1, 1000))], *[y * z for y, z in zip(row["known"]["sign of J"], (1, 1000))]))
    shared = {}
    for low in (5, 9):                                                               # what errors common to all programs and the sign of J cost, over what the sign of J loses, by |J| = 0-1, 1-2, 2-3, 3-4
        a = [(q["near"]["shared"], P[k]["value"]["best"]) for k, q in R.items() if "near" in q and k[3] >= low]
        J_, all_, var = (np.sum([np.array(x[n]) / b ** m for x, b in a], axis=0) for n, m in (("sign of J", 1), ("all", 1), ("all, squares", 2)))
        shared["d >= %d" % low] = {"share": [float(x) for x in all_ / J_], "se": [float(x) for x in var ** .5 / J_], "whole": [float(all_.sum() / J_.sum()), float(var.sum() ** .5 / J_.sum())],
                                   "runs": np.sum([x["runs"] for x, _b in a], axis=0).tolist()}
        print("common to all over the loss of the sign of J, d >= %d:" % low, ", ".join("%.3f(%.3f)" % x for x in zip(shared["d >= %d" % low]["share"], shared["d >= %d" % low]["se"])), "whole %.3f(%.3f)" % tuple(shared["d >= %d" % low]["whole"]))
    lines = []                                                                       # errors over those of the best possible decoder as an exponential of the distance, e^(kappa (d - d0)), the long beam
    for c, b, p in sorted({(r["code"], r["basis"], r["p"]) for r in rows}):
        A = [(r["d"], *r["over the best"]["tesseract-long-beam"][:2]) for r in rows if (r["code"], r["basis"], r["p"]) == (c, b, p)]
        if len(A) < 3:
            continue
        d, z, w = np.array([a[0] for a in A], float), np.log([a[1] for a in A]), np.array([(a[1] / a[2]) ** 2 for a in A])
        m, q = (w @ d) / w.sum(), (w @ z) / w.sum()
        k = (w @ ((d - m) * (z - q))) / (w @ (d - m) ** 2)
        lines.append({"code": c, "basis": b, "p": p, "distances": [a[0] for a in A], "kappa": float(k), "kappa.se": float((w @ (d - m) ** 2) ** -.5), "d0": float(m - q / k), "chi2": float(w @ (z - q - k * (d - m)) ** 2), "dof": len(A) - 2})
        print("line", {a: (round(x, 5) if isinstance(x, float) else x) for a, x in lines[-1].items()})
    json.dump({"rows": rows, "lines": lines, "shared": shared}, open(dst, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    i = sys.argv.index("--")
    main(sys.argv[1], sys.argv[2], sys.argv[3:i], sys.argv[i + 1:])
