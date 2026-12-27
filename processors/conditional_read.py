#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
conditional_read.py -- reads the run of conditional.py: the guarded decoder with weights that depend on the shot through the other
kind of checks, on the published answers of a real processor and on simulated controls.  Written before the run was opened.
Control first: with the plain weights the counts must be the ones of device_weights.py (another program, author's computer).
Then the guesses H1 to H5 of the log entry of 2026-12-23 22:19 UTC.

usage: python -I -X utf8 -B conditional_read.py FOLDER_OF_THE_SESSION --control FOLDER_WITH_JSON_OF_device_weights --json OUT.json
"""
import argparse
import glob
import hashlib
import json
import os

PUB = ("corr_rl", "corr_si", "harmony_rl", "harmony_si", "libra_rl")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("folder")
    a.add_argument("--control")
    a.add_argument("--json", required=True)
    o = a.parse_args()
    rows, left = [], []
    for q in sorted(glob.glob(os.path.join(o.folder, "**", "*_conditional.json"), recursive=True)):
        with open(q, encoding="utf-8") as fh:
            j = json.load(fh)
        for e in j["experiments"]:
            e["tag"] = j["tag"]
            rows.append(e)
        left += j["not_done"]
    print("%d experiments, not done: %r" % (len(rows), left))
    res = {"program_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), "not_done": left, "control": [], "by_distance": {}, "others": []}
    if o.control:
        other = {}
        for q in glob.glob(os.path.join(o.control, "*.json")):
            with open(q, encoding="utf-8") as fh:
                j = json.load(fh)
            for e in j.get("experiments", []) if isinstance(j.get("experiments"), list) else []:
                other[e["experiment"]] = e
        worst = 0.0
        for e in rows:
            if e["source"] in other and e["shots"] == other[e["source"]]["shots"]:
                p, r = e["rules"]["plain"], other[e["source"]]["rules"]["weights"]
                d = {"experiment": e["source"], "D": [e["D_plain"], r["D"]], "both": [p["both_answers_proven"], r["both_answers_proven"]], "fallback_errors": [p["fallback_errors"], r["fallback"]["errors"]]}
                for k in PUB:
                    if k in p["decoders"] and k in r["decoders"]:
                        d[k] = [p["decoders"][k]["errors"], r["decoders"][k]["errors"], p["decoders"][k]["guarded_errors"], r["decoders"][k]["guarded_errors"]]
                        worst = max(worst, abs(d[k][2] - d[k][3]) / max(1, d[k][3]))
                        if d[k][0] != d[k][1]:
                            raise SystemExit("%s: the published answers are not the same: stop" % e["source"])
                res["control"].append(d)
        n = len(res["control"])
        print("CONTROL, plain weights against the other program: %d experiments; shots with both answers proven %d and %d; errors of the fallback %d and %d; largest relative difference of a guarded count %.4f"
              % (n, sum(d["both"][0] for d in res["control"]), sum(d["both"][1] for d in res["control"]), sum(d["fallback_errors"][0] for d in res["control"]), sum(d["fallback_errors"][1] for d in res["control"]), worst))
        res["control_worst"] = worst
    dev = [e for e in rows if e["tag"] == "devw"]
    for d in sorted({e["d"] for e in dev}):
        R = [e for e in dev if e["d"] == d]
        n = sum(e["shots"] for e in R)
        t = {"experiments": len(R), "shots": n, "rules": {}}
        print("d = %d: %d experiments, %d shots" % (d, len(R), n))
        for rule in ("plain", "conditional"):
            q = {"both_share": sum(e["rules"][rule]["both_answers_proven"] for e in R) / n, "fallback_errors": sum(e["rules"][rule]["fallback_errors"] for e in R), "decoders": {}}
            print("  %-11s both answers proven %.1f %%; errors of its own matching %d" % (rule, 100 * q["both_share"], q["fallback_errors"]))
            for k in PUB + ("library_correlated", "library_plain"):
                x = [e["rules"][rule]["decoders"][k] for e in R if k in e["rules"][rule]["decoders"]]
                if len(x) != len(R):
                    continue
                c = {f: sum(v[f] for v in x) for f in ("errors", "guarded_errors", "kept", "repairs", "spoils")}
                c["change"], c["error_of_the_change"], c["kept_share"] = c["guarded_errors"] / c["errors"] - 1, (c["repairs"] + c["spoils"]) ** 0.5 / c["errors"], c["kept"] / n
                q["decoders"][k] = c
                print("     %-18s errors %6d -> %6d (%+.1f %%, +- %.1f), kept %.2f %%" % (k, c["errors"], c["guarded_errors"], 100 * c["change"], 100 * c["error_of_the_change"], 100 * c["kept_share"]))
            t["rules"][rule] = q
        res["by_distance"][str(d)] = t
    for e in rows:
        if e["tag"] != "devw":
            r = {"source": e["source"], "shots": e["shots"], "rules": e["rules"]}
            res["others"].append(r)
            print("%s: %d shots" % (e["source"], e["shots"]))
            for rule, q in e["rules"].items():
                print("  %-11s own matching %d errors; both proven %.2f %%; %s" % (rule, q["fallback_errors"], 100.0 * q["both_answers_proven"] / e["shots"],
                      "; ".join("%s %d -> %d" % (k, v["errors"], v["guarded_errors"]) for k, v in q["decoders"].items() if not k.startswith("lightest"))))
    B = res["by_distance"]
    if set(B) == {"3", "5", "7"}:
        g = lambda d, rule, k: B[str(d)]["rules"][rule]["decoders"][k]  # noqa: E731
        own = lambda d: B[str(d)]["rules"]["conditional"]["fallback_errors"] / g(d, "conditional", "corr_rl")["errors"]  # noqa: E731
        res["guesses"] = {
            "H1 that matching alone within 5 % of the published corr_rl": {str(d): [own(d), abs(own(d) - 1) <= 0.05] for d in (3, 5, 7)},
            "H2 at d = 5 the guard costs corr_rl at most 2 %, harmony_rl at most 5 %": {k: [g(5, "conditional", k)["change"], g(5, "conditional", k)["change"] <= lim] for k, lim in (("corr_rl", .02), ("harmony_rl", .05))},
            "H3 SI1000 priors: guarded not above unguarded": {str(d): {k: [g(d, "conditional", k)["change"], g(d, "conditional", k)["change"] <= 0] for k in ("corr_si", "harmony_si")} for d in (3, 5, 7)},
            "H4 kept at least 99.5 % at d = 5": {k: [g(5, "conditional", k)["kept_share"], g(5, "conditional", k)["kept_share"] >= 0.995] for k in PUB[:4]},
            "H5 both proven within 5 points of the plain weights": {str(d): [B[str(d)]["rules"]["conditional"]["both_share"] - B[str(d)]["rules"]["plain"]["both_share"], abs(B[str(d)]["rules"]["conditional"]["both_share"] - B[str(d)]["rules"]["plain"]["both_share"]) <= .05] for d in (3, 5, 7)},
            "AGAINST: cost above half of the cost with plain weights": {str(d): {k: g(d, "conditional", k)["change"] > 0.5 * g(d, "plain", k)["change"] for k in PUB[:4] if g(d, "plain", k)["change"] > 0} for d in (3, 5, 7)}}
        print(json.dumps(res["guesses"], indent=1))
    with open(o.json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
