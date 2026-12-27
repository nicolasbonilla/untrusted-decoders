#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
frame_read.py -- reads the run of frame.py (the same shots of a real processor with c and with c + 1 layers) and compares it, shot
by shot, with the outcomes published by the evaluation arXiv:2609.04557 (CC0, read as data).  Written before the run was opened.
Scores the guesses F1 to F5 of the log entry of 2026-12-23 22:52 UTC.

usage: python -I -X utf8 -B frame_read.py FOLDER_OF_THE_SESSION DIR_OF_THEIR_OUTCOMES --json OUT.json [--model fast|accurate]
"""
import argparse
import glob
import hashlib
import json
import os

import numpy as np


def published(folder, model, spec):
    patch, basis, r = spec.split(":")
    d, q = patch.split("_at_")
    p = os.path.join(folder, "ising_%s_%s_%s_%s.outcomes.npz" % (model, d, basis, q))
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=False)
    k = [x for x in z.files if ("|r%s|" % r) in x]
    if len(k) != 1:
        return None
    return np.unpackbits(z[k[0]])[:int(k[0].split("|n")[1])].astype(bool)


def per_cycle(e, n, c):
    x = 1 - 2 * e / n
    return (1 - x ** (1 / c)) / 2 if x > 0 else float("nan")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("folder")
    a.add_argument("outcomes")
    a.add_argument("--json", required=True)
    a.add_argument("--model", default="fast")
    o = a.parse_args()
    recs = []
    for q in sorted(glob.glob(os.path.join(o.folder, "**", "*_frame.json"), recursive=True)):
        with open(q, encoding="utf-8") as fh:
            j = json.load(fh)
        if j["model"] != o.model:
            raise SystemExit("this run used the %s network" % j["model"])
        for e in j["experiments"]:
            z = np.load(os.path.join(os.path.dirname(q), "%s_%s.npz" % (j["tag"], e["source"].replace(":", "_"))), allow_pickle=False)
            ob, r = z["obs"], {k: (z[k] != z["obs"]) for k in ("released_c", "released_c1", "plain_c", "plain_c1")}
            if any(int(r[k].sum()) != e["errors"][k] for k in r) or len(ob) != e["shots"]:
                raise SystemExit("%s: arrays and record do not agree: stop" % e["source"])
            pub = published(o.outcomes, o.model, e["source"])
            t = {"experiment": e["source"], "d": e["d"], "cycles": e["cycles"], "basis": e["basis"], "shots": len(ob), "errors": e["errors"], "per_cycle": {k: per_cycle(v, len(ob), e["cycles"]) for k, v in e["errors"].items()},
                 "events_dropped_per_shot": e["events_dropped_per_shot"],
                 "discordant_c1": [int((r["released_c1"] & ~r["plain_c1"]).sum()), int((~r["released_c1"] & r["plain_c1"]).sum())]}
            if pub is not None:
                p = pub[:len(ob)]
                t.update(published_errors=int(p.sum()), same_outcome_c=int((r["released_c"] == p).sum()), same_outcome_c1=int((r["released_c1"] == p).sum()))
            recs.append(t)
            print("%-18s %6d shots: published %s; c layers: released %d (same outcome as published on %s), plain %d; c + 1 layers: released %d, plain %d (only released wrong %d, only plain %d)"
                  % (t["experiment"], t["shots"], t.get("published_errors"), e["errors"]["released_c"], "%.4f %%" % (100 * t["same_outcome_c"] / len(ob)) if pub is not None else "?", e["errors"]["plain_c"],
                     e["errors"]["released_c1"], e["errors"]["plain_c1"], *t["discordant_c1"]))
    res = {"program_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), "model": o.model, "experiments": recs, "pooled": {}}
    for d in sorted({t["d"] for t in recs}):
        for c in sorted({t["cycles"] for t in recs if t["d"] == d}):
            R = [t for t in recs if t["d"] == d and t["cycles"] == c]
            n = sum(t["shots"] for t in R)
            E = {k: sum(t["errors"][k] for t in R) for k in R[0]["errors"]}
            q = {"experiments": len(R), "shots": n, "errors": E, "per_cycle_mean": {k: float(np.mean([t["per_cycle"][k] for t in R])) for k in E}, "discordant_c1": [sum(t["discordant_c1"][i] for t in R) for i in (0, 1)]}
            if all("published_errors" in t for t in R):
                q["published_errors"] = sum(t["published_errors"] for t in R)
                q["same_outcome_c"] = sum(t["same_outcome_c"] for t in R) / n
                q["same_outcome_c_least"] = min(t["same_outcome_c"] / t["shots"] for t in R)
            res["pooled"]["d%d_c%d" % (d, c)] = q
            b, s = q["discordant_c1"]
            print("POOLED d = %d, %d cycles, %d shots: per shot published %.4f; c layers released %.4f, plain %.4f; c + 1 layers released %.4f, plain %.4f; ratio released / plain %.3f (+- %.3f)"
                  % (d, c, n, q.get("published_errors", float("nan")) / n, E["released_c"] / n, E["plain_c"] / n, E["released_c1"] / n, E["plain_c1"] / n, E["released_c1"] / E["plain_c1"], (b + s) ** 0.5 / E["plain_c1"]))
    q = {d: res["pooled"].get("d%d_c13" % d) for d in (3, 5, 7)}
    if all(q.values()) and all("published_errors" in v for v in q.values()):
        f = lambda d, k: q[d]["errors"][k] / q[d]["shots"]  # noqa: E731
        res["guesses"] = {
            "F1 same outcome as published on at least 99.9 % in each experiment": {str(d): q[d]["same_outcome_c_least"] >= 0.999 for d in q},
            "F2 plain without the last layer within 10 % (d = 7), 35 % (d = 3, 5) of the network": {str(d): abs(f(d, "plain_c") / f(d, "released_c") - 1) <= (0.10 if d == 7 else 0.35) for d in q},
            "F3 with the last layer at most 0.20 (d = 7) and 0.6 (d = 5) of the published errors": {str(d): q[d]["errors"]["released_c1"] / q[d]["published_errors"] <= lim for d, lim in ((7, 0.20), (5, 0.6))},
            "F4 falls 3 -> 5 -> 7 with the last layer; without it does not fall 5 -> 7": [f(3, "released_c1") > f(5, "released_c1") > f(7, "released_c1"), f(7, "released_c") >= f(5, "released_c")],
            "F5 with the last layer 0.60 to 0.95 of plain matching": {str(d): 0.60 <= f(d, "released_c1") / f(d, "plain_c1") <= 0.95 for d in q},
            "AGAINST: F1 below 95 % anywhere, or worse than plain at d = 7 with the last layer": [min(v["same_outcome_c_least"] for v in q.values()) < 0.95, f(7, "released_c1") > f(7, "plain_c1")]}
        print(json.dumps(res["guesses"], indent=1))
    with open(o.json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
