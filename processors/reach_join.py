"""reach_join.py -- the decoder in three steps on ordinary runs (reach.py): adds up several sets of runs, point by point; the sets are kept one by one under "sets".

    python reach_join.py OUT.json FILE_reach.json ..."""
import json
import sys


def add(a, b):
    """numbers are added, lists entry by entry, dicts key by key"""
    if isinstance(a, dict):
        return {k: add(a[k], b[k]) for k in a}
    if isinstance(a, list):
        return [add(x, y) for x, y in zip(a, b)]
    return a + b


def main(out, files):
    where, order, sums = ("code", "d", "T", "basis", "p"), [], ("runs", "seconds", "errors", "worse than this", "better than this", "steps")
    sets = [json.load(open(f, encoding="utf-8")) for f in files]
    assert all(s["complete"] for s in sets) and all(s["decoders"] == sets[0]["decoders"] for s in sets)
    P = {}
    for i, s in enumerate(sets):
        for r in s["points"]:
            k = tuple(r[w] for w in where)
            q = {x: r[x] for x in sums}
            if k not in P:
                order.append(k)
                P[k] = dict({w: r[w] for w in where}, **q, sets=[])
            else:
                P[k].update({x: add(P[k][x], q[x]) for x in sums})
            P[k]["sets"].append({"set": i, "runs": r["runs"], "errors": r["errors"]})
    json.dump({"decoders": sets[0]["decoders"], "points": [P[k] for k in order], "complete": True}, open(out, "w", encoding="utf-8"), indent=1)
    for k in order:
        print(*k, P[k]["runs"], P[k]["errors"], len(P[k]["sets"]), "set(s)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
