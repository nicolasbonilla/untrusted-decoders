#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run.py -- carries out one run of the paper

    python runs/run.py                       lists the runs
    python runs/run.py NAME [OUT]            carries one out; most take hours on four cores, some need a graphics card
    python runs/run.py NAME [OUT] --small    only its first points with few samples: minutes, to see that everything works

The names and everything that belongs to a run stand in jobs.json; the outputs go to runs/output/NAME (small ones to runs/output/small/NAME), where the programs in
processors/ look for them.  Public records are fetched from Zenodo when they are needed (LAW_ZIPS: folder for them).  Runs that use a released network look for its
weight file under LAW_WEIGHTS_DIR.
"""
import json
import multiprocessing
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def small(q):
    q = json.loads(json.dumps(q))
    q["tasks"], q["limit_s"] = q["tasks"][:1], 900
    t = q["tasks"][0]
    t.update(workers=2, limit_s=600)
    for x in t.get("points", []):
        if t["kind"] == "ladder":
            x.update(ladders=8, steps=2000, burn=100, parts=2, limit_s=30)
        elif t["kind"] == "exact":
            x[-2:] = [2, 4000]                                                       # draws of the rates, samples for each
        else:
            x[-1] = 2 * t.get("chunk", 1000)
    if "points" in t:
        t["points"] = t["points"][:2]
    if "sources" in t:
        t["sources"], t["shots"] = t["sources"][:1], {k: 200 for k in t["shots"]} if isinstance(t.get("shots"), dict) else 500
    if t["kind"] == "colour":
        t.update(datasets=t["datasets"][:1], patches=["d3_east"], bases=["X"], cycles=[5], full={"d5": 20, "d3": 40})
    return q


def main(a):
    few, a = "--small" in a, [x for x in a if x != "--small"]
    jobs = json.load(open(os.path.join(HERE, "jobs.json"), encoding="utf-8"))
    if not a:
        for n, q in jobs.items():
            print("%-16s %s" % (n, ", ".join(sorted({t["kind"] for t in q["tasks"]}))))
        return 0
    os.environ.setdefault("LAW_ZIPS", os.path.join(HERE, "output", "records"))
    import kjob
    q = small(jobs[a[0]]) if few else jobs[a[0]]
    if "fork" not in multiprocessing.get_all_start_methods():                       # Windows
        for t in q["tasks"]:
            t.setdefault("start", "spawn")
    return kjob.main(dict(q, name=a[0], out=a[1] if len(a) > 1 else os.path.join(HERE, "output", *(["small"] if few else []), a[0])))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
