"""sites_test.py -- how good the law of the sites is, and with what it was given.  The loss of matching at any noise is written with two counts (S: mechanisms that touch the way or complete it, A: those that hide a fault of the other
way) and phi, the probability that the likelier single error of a place is the wrong one near zero noise.  Four ways to get phi:
  "calibrated"  measured at 1e-6 for d = 5, 7, 9, beyond: the count on the shortest lines less 0.25/d (the 0.25 was read off d = 5, 7, 9) -- the form that was written down before the 25 points were known,
  "counted"     the count on the shortest lines alone, nothing measured and nothing calibrated,
  "measured"    measured at 1e-6 wherever that has been done, d = 5 to 13 (d = 11, 13 were measured after the form had been written; the odds were summed up to |J| = 6 there, which makes the loss a little too small),
  "limit"       from the limit p -> 0 itself, computed from sets of (d + 1) / 2 faults (theory/doubtful_sets.json) for d = 5 to 13; beyond: the count on the shortest lines less s/d, where s is the mean difference
                times d at these distances in both circuits.  No run is decoded for it.

    python sites_test.py OUT.json"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import noise_law as NL                                                                                                         # noqa: E402
import trace_law as TL                                                                                                         # noqa: E402
import trace_sites as TS                                                                                                       # noqa: E402

load = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))                                                       # noqa: E731


def main(out):
    touch = {(r["code"], r["d"]): r for r in load("trace_touch.json") if NL.BASIS[r["code"]] == r["basis"]}
    plain = {(r["code"], r["d"]): r["phi"] for r in load("trace_circuit.json") if NL.BASIS[r["code"]] == r["basis"]}
    zero = {(r["code"], r["d"]): (r["value"]["P"], r["se"]["P"]) for n in ("limit_zero.json", "limit_zero_far.json") for r in load(n) if NL.BASIS[r["code"]] == r["basis"] and r["p"] < 1e-5 and r["d"] in (5, 7, 9, 11, 13)}
    seen = {k: TL.solve(k[1], 1 / v[0]) for k, v in zero.items()}
    less = {k: v - NL.LESS / k[1] for k, v in plain.items()}
    code = {"A": "ours", "B": "stim"}
    rows = json.load(open(next(f for f in (os.path.join(HERE, "..", q, "doubtful_sets.json") for q in ("theory", "theory")) if os.path.exists(f)), encoding="utf-8"))
    limit = {(code[r["circuit"]], r["d"]): r["over matching, weights"]["best"] for r in rows if r["draws"] and NL.BASIS[code[r["circuit"]]] == r["basis"]}
    exact = {k: TL.solve(k[1], b[0]) for k, b in limit.items()}
    mean = sum((plain[k] - v) * k[1] for k, v in exact.items()) / len(exact)
    ways = {"calibrated": {**less, **{k: v for k, v in seen.items() if k[1] <= 9}}, "counted": plain, "measured": {**less, **seen}, "limit": {**{k: v - mean / k[1] for k, v in plain.items()}, **exact}}
    S = load("trace_sites.json")
    sets = {"known": S["known"], "new": S["found"], "new, d = 11 and 13": [r for r in S["found"] if r["d"] in (11, 13)]}
    res = {"shift": {"%s d%d" % k: (plain[k] - v) * k[1] for k, v in sorted(seen.items())}, "zero": {"%s d%d" % k: v for k, v in sorted(zero.items())},
           "shift, limit": {"%s d%d" % k: (plain[k] - v) * k[1] for k, v in sorted(exact.items())}, "shift, limit, mean": mean, "test": {}, "points": []}
    for w, phi in ways.items():
        for name, R in sets.items():
            law = [1 / TS.left(r["d"], phi[r["code"], r["d"]], touch[r["code"], r["d"]]["touch"], touch[r["code"], r["d"]]["accidental"], r["p"]) for r in R]
            off = [r["loss"] / q - 1 for r, q in zip(R, law)]
            res["test"][w + ", " + name] = {"n": len(R), "rms": math.sqrt(sum(math.log(1 + x) ** 2 for x in off) / len(off)), "min": min(off), "max": max(off), "low": sum(x > 0 for x in off)}
            if name == "new":
                res["points"] += [{"way": w, "code": r["code"], "p": r["p"], "d": r["d"], "loss": r["loss"], "law": q} for r, q in zip(R, law)]
    json.dump(res, open(out, "w", encoding="utf-8", newline="\n"), indent=1)
    print("count less measured, times d:", {k: round(v, 3) for k, v in res["shift"].items()})
    for k, v in res["test"].items():
        print("%-28s n=%d rms %.3f, loss over law - 1 from %+.3f to %+.3f, law too low at %d" % (k, v["n"], v["rms"], v["min"], v["max"], v["low"]))


if __name__ == "__main__":
    main(sys.argv[1])
