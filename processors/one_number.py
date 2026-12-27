#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
one_number.py -- the error rate alone against the whole curve (closed form of half_circle_read.py), on all stored runs, and the same for the test y / sqrt(x) of the paper.

For every set of runs (device, code, circuit, distance, length): error P of one place (d cycles of a processor; the whole run of a simulation with d layers), curve E(p) of one more qubit,
odds x at the edge and y among the open runs at the margins 1 to 5; next to each measured value the one that follows from P.  Several sets: sums over the places (H, G, M of the paper).
Added: the 36 whole experiments of law-odds, -odds2 (histograms with bins of 1/8), the exact odds of theory/bound/price_exact*.jsonl and the strips of theory/long_codes.jsonl.
How much the length of a place matters: the same with places of d / 2 and 2 d cycles.

    python -X utf8 -B one_number.py OUT.json
"""
import collections
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import beliefs_read as R                                                      # noqa: E402
import half_circle_read as HC                                                 # noqa: E402

PS, phi = HC.PS, HC.phi


def z_of(P):
    lo, hi = 0.0, 40.0
    for _ in range(100):
        z = (lo + hi) / 2
        lo, hi = (z, hi) if phi(-z) > P else (lo, z)
    return z


def both(P, u):
    """(W, B) of the closed form where the true odds at the edge are exp(u)"""
    z = z_of(P)
    return phi(-z + u / (2 * z)), phi(-z - u / (2 * z))


def edge(H, G):
    """x, y at the margins 1 to 5"""
    w, k = R.PER // 2, np.arange(1, 6) * R.PER
    with np.errstate(all="ignore"):
        return (H[k + w] - H[k - w]) / (G[k + w] - G[k - w]), H[k] / G[k]


def rows(sets):
    """sets: list of (hist in blocks, zero in blocks, places in a run); measured and expected values of their sum"""
    def tot(drop=None):
        c = [R.costs(h.sum(axis=0) - (0 if drop is None else h[drop]), z.sum() - (0 if drop is None else z[drop])) for h, z, _n in sets]
        return sum(x[0] for x in c), sum(x[1] for x in c), sum(x[2] for x in c)

    def all_(q):
        x, y = edge(q[0], q[1])
        return np.concatenate([HC.curve(*q), np.log(y) - .5 * np.log(x), np.log(x)])
    q = tot()
    v, se = all_(q), HC.jack([all_(tot(b)) for b in range(len(sets[0][0]))])
    m = [(R.costs(h.sum(axis=0), z.sum())[2], n) for h, z, n in sets]
    x = np.exp(v[10:15])
    out = {"ratio": v[:5].tolist(), "ratio.se": se[:5].tolist(), "law": np.exp(v[5:10]).tolist(), "law.se": (np.exp(v[5:10]) * se[5:10]).tolist(), "x": x.tolist(), "shots": int(sum(h.sum() + z.sum() for h, z, _n in sets)), "sets": len(sets),
           "points": HC.points(*q)}                                                # (p, E / P) at the margins 1 to 5, p = 1 / (1 + x)
    for name, f in (("", 1.0), (" half", .5), (" double", 2.0)):
        P = [(.5 * (1 - math.exp(-2 * a / n * f)), a) for a, n in m]
        out["form" + name] = (sum(a * HC.form(p) for p, a in P) / sum(a for p, a in P)).tolist()
        e = []
        for a_ in x:
            u = math.log(a_)
            wb = [both(p, u) + (p, a / p) for p, a in P]
            e.append(sum(c * (w - p) for w, b, p, c in wb) / sum(c * (p - b) for w, b, p, c in wb) / math.exp(u / 2))
        out["law form" + name] = e
    out["P place"] = [min(.5 * (1 - math.exp(-2 * a / n)) for a, n in m), max(.5 * (1 - math.exp(-2 * a / n)) for a, n in m)]
    return out


def processors():
    import fourth_processor as FP
    import price_final as F
    res, rng = collections.OrderedDict(), np.random.default_rng(3)
    os.chdir(os.path.join(HERE, "..", "runs", "output"))
    for (dev, circuit, d, T), v in F.files("conditional").items():
        D = [x for x in (load(f) for f, load in v) if x is not None]
        if D and d >= 5:
            res[("simulation" if dev.startswith("simulation") else dev), circuit, d, T, dev] = np.concatenate(D).astype(np.float64)
    files = collections.defaultdict(list)
    for f in sorted(glob.glob("law-g72-*/g72*_g72_*.npz")):
        m = re.search(r"_g72_(\d\d)_d(\d)_at_q\d+_\d+_[XZ]_(\d+)\.npz", f)
        if m.group(2) == "5":
            files[5, int(m.group(3)), m.group(1)].append(f)
    for (d, T, s), v in sorted(files.items()):
        res["test", "standard", d, T, s] = np.concatenate([FP.read(f)["D"] for f in v]).astype(np.float64)
    for k, D in HC.colour("law-colour").items():
        if k[1] >= 5:
            res[("color",) + k] = D
    out, fam = {"sets": [], "families": {}}, collections.defaultdict(list)
    for k, D in res.items():
        P = float((D < 0).mean() + .5 * (D == 0).mean())
        if P * len(D) < 200 or P > .45:
            continue
        h, z = HC.blocks(D, rng)
        s = (h, z, 1.0 if k[0] == "simulation" else k[3] / k[2])
        r = rows([s])
        out["sets"].append(dict({"device": k[0], "circuit": k[1], "d": k[2], "T": k[3], "sample": k[4], "P": P}, **r))
        for name in (k[0], "%s %s d%d" % (k[0], k[1], k[2])):
            fam[name].append(s)
        if k[0] == "test":
            fam["test sample " + k[4]].append(s)
            fam["test cycles %d" % k[3]].append(s)
        if k[0] == "color":
            fam["color cycles %d" % k[3]].append(s)
        if k[0] == "Google 2024":
            fam["Google 2024 %s d%d cycles %d" % (k[1], k[2], k[3])].append(s)
    for name, v in fam.items():
        out["families"][name] = r = rows(v)
        if len(name.split()) < 4:
            print("%-34s %3d  curve %s | closed form %s || y/sqrt(x) %s | from P %s | x %s | P %.4f-%.4f" % (name, len(v), " ".join("%.3f" % a for a in r["ratio"]), " ".join("%.3f" % a for a in r["form"]),
                  " ".join("%.3f" % a for a in r["law"]), " ".join("%.3f" % a for a in r["law form"]), " ".join("%.1f" % a for a in r["x"]), r["P place"][0], r["P place"][1]), flush=True)
    return out


def counted():
    out = []
    for f in ("law-odds/own_odds.json", "law-odds2/two_odds.json"):
        for r in json.load(open(os.path.join(HERE, "..", "runs", "output", *f.split("/")), encoding="utf-8"))["points"]:
            h, n, K0 = np.array(r["hist"], dtype=float), r["wrong"] + 0.0, 129
            W = np.array([1.0] + [(n + h[K0:K0 + k].sum()) / n for k in range(1, 80)])
            B = np.array([1.0] + [(n - h[K0 - k:K0].sum()) / n for k in range(1, 80)])
            P = r["wrong"] / r["shots"]
            q = np.array([((1 - p) * B + p * W).min() for p in PS]) / HC.CIRCLE
            out.append({"code": r["noise"], "d": r["d"], "p": r["p"], "P": P, "errors": r["wrong"], "ratio": q.tolist(), "form": HC.form(P).tolist()})
    return out


def exact():
    """codes with exact odds: at the margin Gamma the best use of a qubit with p = 1 / (1 + Gamma); mean of the draws of the rates"""
    out = collections.defaultdict(list)
    for name, code in (("price_exact.jsonl", "surface"), ("price_exact_color.jsonl", "color")):
        for z in open(os.path.join(HERE, "..", "theory", "bound", name), encoding="utf-8"):
            r = json.loads(z)
            e = r.get("exact", r)
            low = e.get("beyond") or e["lost"]
            out[code, r["d"], r["p"]].append((e["wrong"], {float(g): (e["price"][g], low[g]) for g in e["price"]}))
    res = []
    for (code, d, p0), v in sorted(out.items()):
        q = []
        for P, c in v:
            for g, (W, B) in sorted(c.items()):
                p = 1 / (1 + math.exp(g))
                w, b = both(P, g)
                q.append([g, ((1 - p) * B + p * W) / (2 * math.sqrt(p * (1 - p))), ((1 - p) * b + p * w) / P / (2 * math.sqrt(p * (1 - p)))])
        res.append({"code": code, "d": d, "p": p0, "P": [P for P, _c in v], "values": q})
    return res


def strips():
    """long codes: at every margin the best use of a qubit with p = 1 / (1 + x), x = Gamma^a the odds at the edge, a = 2 tilt; over the half circle"""
    out = []
    for z in open(os.path.join(HERE, "..", "theory", "long_codes.jsonl"), encoding="utf-8"):
        r = json.loads(z)
        W = r.get("W/P") or r.get("price")
        B = r.get("B/P") or r.get("lost")
        if W is None:
            k = [a for a in r if isinstance(r[a], list)]
            raise SystemExit("lists of the file: %s" % k)
        q = []
        for g, w, b in zip(r["margins"], W, B):
            x = math.exp(2 * r["tilt"] * g)
            q.append([g, 1 / (1 + x), (x * b + w) / (1 + x), (x * b + w) / (2 * math.sqrt(x))])
        out.append({k: r[k] for k in ("d", "m", "T", "p", "check", "lnP")} | {"values": q})
    return out


def main(a):
    here = os.path.abspath(a[0])
    out = {"p": PS, "counted": counted(), "exact": exact(), "strips": strips()}
    out.update(processors())
    json.dump(out, open(here, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
