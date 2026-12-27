#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
half_circle_read.py -- what one more qubit is worth, measured.  Give the check a bit that shows the right answer and is flipped with probability p: with the best margin for this p the error
rate is E(p) = min over g of (1 - p) B(g) + p W(g).  Law of large codes: E(p) = 2 sqrt(p (1 - p)) P, a half circle, whatever the code, the noise and the table of the check.
Nothing is fitted and no scale is needed: the best margin for p is where the odds at the edge are (1 - p) / p.  Long experiments place by place (paper, Eq. (HG)): with
K = Pr(|D| > g), S = E[sign D; |D| > g]:  W -> M + H, B -> M - G, P -> M.

Finite codes.  If D has a normal law, with any mean and width (that is, for every table and every unit of the weights), the error rate P = Phi(-z) alone fixes the curve:
    E(p) = (1 - p) Phi(-z - u / 2z) + p Phi(-z + u / 2z),    u = ln[(1 - p) / p].
For processors P is the error of d cycles, read from the error of the whole run.  "form": this curve over the half circle; for several sets the mean with the errors as weights.

    python -X utf8 -B half_circle_read.py OUT.json                         all stored runs of the processors (folder runs/output)
    python -X utf8 -B half_circle_read.py OUT.json --tables FOLDER          the same runs with several tables of the noise (law-beliefs), guesses HC1 to HC4 of the log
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

PS = (.4, .3, .2, .1, .05)
CIRCLE = np.array([2 * math.sqrt(p * (1 - p)) for p in PS])
P_ = np.array(PS)[:, None]
NG = 9 * R.PER                                                                # margins up to 9 are tried


def curve(H, G, M, n=NG):
    """E(p) / (half circle) for the values PS; H, G, M: sums over groups"""
    W, B = 1 + H[:n] / M, 1 - G[:n] / M
    ok = np.isfinite(W) & np.isfinite(B)
    return ((1 - P_) * B[ok] + P_ * W[ok]).min(axis=1) / CIRCLE


def phi(x):
    return .5 * math.erfc(-x / math.sqrt(2))


def form(P):
    """the closed form over the half circle, from the error rate alone"""
    lo, hi = 0.0, 40.0
    for _ in range(100):
        z = (lo + hi) / 2
        lo, hi = (z, hi) if phi(-z) > P else (lo, z)
    v = [2 * math.sqrt(p * (1 - p)) * P for p in PS]
    u = [math.log((1 - p) / p) for p in PS]
    return np.array([((1 - p) * phi(-z - b / (2 * z)) + p * phi(-z + b / (2 * z))) / a for p, a, b in zip(PS, v, u)])


def points(H, G, M):
    """(p, E / P) at the margins 1 to 5, p from the odds at the edge"""
    out, w = [], R.PER // 2
    for g in range(1, 6):
        k = g * R.PER
        x = (H[k + w] - H[k - w]) / (G[k + w] - G[k - w])
        p = 1 / (1 + x)
        out.append([float(p), float((1 - p) * (1 - G[k] / M) + p * (1 + H[k] / M))])
    return out


def hist(D):
    k = np.clip(np.floor(D * R.PER).astype(np.int64), -R.CLIP * R.PER, R.CLIP * R.PER - 1) + R.CLIP * R.PER
    neg = D < 0
    k[neg] = np.clip(-np.floor(-D[neg] * R.PER).astype(np.int64) - 1, -R.CLIP * R.PER, -1) + R.CLIP * R.PER      # mirror images fall into mirror bins
    z = D == 0
    return np.bincount(k[~z], minlength=2 * R.CLIP * R.PER), int(z.sum())


def blocks(D, rng, m=10):
    i = rng.permutation(len(D))
    q = [hist(D[b]) for b in np.array_split(i, m)]
    return np.array([x[0] for x in q]), np.array([x[1] for x in q])


def jack(J):
    J = np.array(J)
    return np.sqrt((len(J) - 1) / len(J) * ((J - J.mean(axis=0)) ** 2).sum(axis=0))


def measure(groups):
    """groups: list of (hist in blocks, zero in blocks, places of d cycles in a run); sums over the groups, one block left out at a time"""
    def tot(drop=None):
        c = [R.costs(h.sum(axis=0) - (0 if drop is None else h[drop]), z.sum() - (0 if drop is None else z[drop])) for h, z, _n in groups]
        return sum(x[0] for x in c), sum(x[1] for x in c), sum(x[2] for x in c)
    q = tot()
    m = [(R.costs(h.sum(axis=0), z.sum())[2], n) for h, z, n in groups]
    f = sum(a * form(.5 * (1 - math.exp(-2 * a / n))) for a, n in m) / sum(a for a, n in m)
    return curve(*q), jack([curve(*tot(b)) for b in range(len(groups[0][0]))]), points(*q), q[2], f


def colour(folder):
    """the color code: groups of one patch, basis and number of cycles; weights of the calibrated model"""
    import colour_law as CL
    return {("color", int(k[0][1]), k[2], "%s %s" % (k[0], k[1])): CL.signed(v) for k, v in CL.collect(folder)["cal"].items()}


def whole(W):
    """(H, G, M) with nothing open, and with all runs open whose whole number |D| is at most 0, 1, ..., 8"""
    n, c, K, S = W.sum(), R.CLIP, [1.0], []
    S0 = (W[c + 1:].sum() - W[:c].sum()) / n
    S = [S0]
    for g in range(9):
        hi, lo = W[c + g + 1:].sum(), W[:c - g].sum()
        K.append((hi + lo) / n)
        S.append((hi - lo) / n)
    K, S = np.array(K), np.array(S)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -.5 * np.log(K * S / S0), -.5 * np.log(K * S0 / S), -.5 * math.log(S0)


def processors():
    import fourth_processor as FP
    import price_final as F
    res, rng = collections.OrderedDict(), np.random.default_rng(3)
    root = os.path.join(HERE, "..", "runs", "output")
    os.chdir(root)
    for (dev, circuit, d, T), v in F.files("conditional").items():
        D = [x for x in (load(f) for f, load in v) if x is not None]
        if D:
            res[("simulation" if dev.startswith("simulation") else dev), circuit, d, T, dev] = np.concatenate(D).astype(np.float64)
    files = collections.defaultdict(list)
    for f in sorted(glob.glob("law-g72-*/g72*_g72_*.npz")):
        m = re.search(r"_g72_(\d\d)_d(\d)_at_q\d+_\d+_[XZ]_(\d+)\.npz", f)
        files[int(m.group(2)), int(m.group(3)), m.group(1)].append(f)
    for (d, T, s), v in sorted(files.items()):
        res["Google 2024, test", "standard", d, T, s] = np.concatenate([FP.read(f)["D"] for f in v]).astype(np.float64)
    groups = {}
    for k, D in res.items():
        P = float((D < 0).mean() + .5 * (D == 0).mean())
        if P * len(D) >= 200 and P <= .45:
            groups[k] = blocks(D, rng) + (P, len(D))
    for name, D in colour("law-colour").items():
        P = float((D < 0).mean() + .5 * (D == 0).mean())
        if P * len(D) >= 200 and P <= .45:
            groups[("color code",) + name] = blocks(D, rng) + (P, len(D))
    out = {"p": PS, "groups": [], "pooled": {}}
    fam = collections.defaultdict(list)
    for k, (h, z, P, n) in groups.items():
        n1 = 1.0 if k[0] == "simulation" else k[3] / k[2]                         # simulations: runs of d (or m) layers count as one place
        r, e, pts, M, f = measure([(h, z, n1)])
        out["groups"].append({"device": k[0], "circuit": k[1], "d": k[2], "T": k[3], "sample": k[4], "shots": n, "P": P, "ratio": r.tolist(), "error": e.tolist(), "form": f.tolist(), "points": pts})
        fam[k[0], "d=3" if k[2] == 3 else "d>=5"].append((h, z, n1))
        fam[k[0], "%s d=%d" % (k[1], k[2])].append((h, z, n1))
    for k, v in fam.items():
        r, e, pts, M, f = measure(v)
        out["pooled"][", ".join(k)] = {"groups": len(v), "ratio": r.tolist(), "error": e.tolist(), "form": f.tolist(), "points": pts, "shots": int(sum(h.sum() + z.sum() for h, z, _n in v))}
        print("%-44s %3d sets  " % (", ".join(k), len(v)) + "  ".join("%.3f(%s)" % (a, ("%.3f" % b)[-3:]) for a, b in zip(r, e)) + "   over the closed form " + " ".join("%.3f" % a for a in r / f), flush=True)
    return out


def tables(folder):
    data = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(folder, "*_d[57]_at_*.npz"))):
        m = re.search(r"_(?:g72_(\d\d)_)?(d\d)_at_q\d+_\d+_([XZ])_(\d+)\.npz", f)
        z = np.load(f, allow_pickle=False)
        key = ("smaller" if m.group(1) else "larger", m.group(2), m.group(1) or "", int(m.group(4)))
        for k in z.files:
            if k.startswith("H_"):
                q = data[key].setdefault(k[2:], [0, 0, 0])
                for i, y in enumerate((z[k], z["zero_" + k[2:]], z["whole_" + k[2:]])):
                    q[i] = q[i] + y.astype(np.int64)
    out = {"p": PS, "sets": {}, "scores": {}}
    for name in sorted({k[:2] for k in data}):
        keys = [k for k in sorted(data) if k[:2] == name]
        S = out["sets"]["%s %s" % name] = {}
        for t in ("rl", "pij", "un", "si", "day", "x4", "x16", "one"):
            if not all(t in data[k] for k in keys):
                continue
            if t == "one":                                                    # whole numbers: few margins, a polygon around the half circle
                def tot(drop=None):
                    c = [whole(data[k][t][2].sum(axis=0) - (0 if drop is None else data[k][t][2][drop])) for k in keys]
                    return sum(x[0] for x in c), sum(x[1] for x in c), sum(x[2] for x in c)
                q = tot()
                S[t] = {"ratio": curve(*q).tolist(), "error": jack([curve(*tot(b)) for b in range(10)]).tolist(), "M": q[2]}
                continue
            r, e, pts, M, f = measure([(data[k][t][0], data[k][t][1], k[3] / int(k[1][1])) for k in keys])
            S[t] = {"ratio": r.tolist(), "error": e.tolist(), "form": f.tolist(), "points": pts, "M": M}
    lim = {"smaller d5": ((1, .02), (2, .03), (3, .05)), "larger d7": ((1, .04), (2, .06), (3, .10))}
    for k, S in out["sets"].items():
        q = {t: [S[t]["ratio"][i] / S["rl"]["ratio"][i] for i, _ in lim[k]] for t in S if t not in ("rl", "one")}
        out["scores"]["HC1" if k.startswith("smaller") else "HC3"] = [all(abs(x - 1) <= (l if t != "x16" else 1.5 * l) for t, v in q.items() for x, (_, l) in zip(v, lim[k])), q]
    if "smaller d5" in out["sets"]:
        S = out["sets"]["smaller d5"]
        box = {1: (.96, 1.01), 2: (.92, 1.01), 3: (.84, 1.0)}
        out["scores"]["HC2"] = [all(lo <= S[t]["ratio"][i] <= hi for t in S if t != "one" for i, (lo, hi) in box.items()), {t: S[t]["ratio"][1:4] for t in S}]
        out["scores"]["HC5"] = [all(.985 * S[t]["form"][i] <= S[t]["ratio"][i] <= 1.005 for t in S if t != "one" for i in (1, 2, 3)), {t: [a / b for a, b in zip(S[t]["ratio"], S[t]["form"])] for t in S if t != "one"}]
        if "one" in S:
            out["scores"]["HC4"] = [S["one"]["ratio"][3] >= S["rl"]["ratio"][3], S["one"]["ratio"]]
    for k, S in out["sets"].items():
        for t, r in S.items():
            print("%-11s %-4s " % (k, t) + "  ".join("%.3f(%s)" % (a, ("%.3f" % b)[-3:]) for a, b in zip(r["ratio"], r["error"])) + ("" if "form" not in r else "   closed form " + " ".join("%.3f" % a for a in r["form"])))
    for k, q in out["scores"].items():
        print(k, "YES" if q[0] else "NO", json.dumps(q[1]))
    return out


def main(a):
    here = os.getcwd()
    o = os.path.abspath(a[0])
    out = tables(os.path.abspath(a[2])) if len(a) > 1 and a[1] == "--tables" else processors()
    os.chdir(here)
    json.dump(out, open(o, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
