#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
odds_read.py -- reads the histograms of the odds D of the right answer (runs/odds_sample.py; jobs law-odds and law-odds2) and scores
the guesses OD1 to OD6 of the log (entries 270 and 272).  Written before any of the results was opened.

    python odds_read.py OUT.json own_odds.json two_odds.json
    python odds_read.py --self-test

Bins: index 0 is D < -16; index k is [-16 + (k-1)/8, +1/8); the last one is beyond.  D = 0 belongs to index 129.
A tie (|D| < 1e-9) counts one half on each side.
"""
import json
import math
import sys
from statistics import NormalDist

PHI, INV = NormalDist().cdf, NormalDist().inv_cdf
K0, PER = 129, 8                                                                                         # first bin with D >= 0; bins in one unit
TILT = {0.001: 0.919, 0.002: 0.910, 0.003: 0.903, 0.006: 0.89}
MIN = 1000                                                                                               # benefit counts at g = 3


def slope(h):
    """maximum likelihood a in Pr(+ | |D| = x) = 1/(1 + exp(-a x)), |x| <= 4, middle of the bins"""
    pairs = [((i + 0.5) / PER, h[K0 + i], h[K0 - 1 - i]) for i in range(4 * PER)]
    a = 1.0
    for _ in range(60):
        g = c = 0.0
        for x, p, m in pairs:
            q = 1 / (1 + math.exp(-a * x))
            g += x * (p - (p + m) * q); c += x * x * (p + m) * q * (1 - q)
        if c <= 0:
            return float("nan"), float("nan")
        step = g / c
        a += step
        if abs(step) < 1e-12:
            break
    return a, 1 / math.sqrt(c)


def point(r):
    h, n = r["hist"], r["shots"]
    if not n or not r["wrong"]:
        return None
    half = r["zero"] / 2
    left = sum(h[:K0])                                                                                   # D < 0 as binned; rounding may put a tie on either side
    P = r["wrong"] / n
    out = {k: r[k] for k in ("noise", "d", "T", "basis", "p", "shots", "wrong", "zero")}
    out["left_minus_wrong"] = left - r["wrong"]
    out["P"] = P
    out["a"], out["a_error"] = slope(h)
    out["harm"], out["benefit"], out["s"], out["s_error"], out["price"], out["lost"] = [], [], [], [], [], []
    for g in range(1, 7):
        H, B = sum(h[K0:K0 + PER * g]), sum(h[K0 - PER * g:K0])
        out["harm"].append(H); out["benefit"].append(B)
        ok = H > 0 and B > 0
        out["s"].append(2 * math.log(H / B) / g if ok else None)
        out["s_error"].append(2 / g * math.sqrt(1 / H + 1 / B) if ok else None)
        out["price"].append((r["wrong"] + H) / r["wrong"]); out["lost"].append((r["wrong"] - B) / r["wrong"])
    wb = out["price"][3] * out["lost"][3]
    out["width4"] = -16 / math.log(wb) if 0 < wb < 1 else None
    if out["s"][2] is not None and 0 < P < 0.5:
        z, a = abs(INV(P)), out["s"][2]
        out["z"] = z
        out["price_form"] = [PHI(-z + a * g / (2 * z)) / P for g in range(1, 7)]
        out["lost_form"] = [PHI(-z - a * g / (2 * z)) / P for g in range(1, 7)]
        a = out["a"]                                                                                     # the same with the slope of the mirror symmetry (not part of the guess)
        out["price_form_slope"] = [PHI(-z + a * g / (2 * z)) / P for g in range(1, 7)]
        out["lost_form_slope"] = [PHI(-z - a * g / (2 * z)) / P for g in range(1, 7)]
    out["edge"] = []                                                                                     # y / sqrt(x), counts only; window of one half on both sides of the margin
    for g in range(1, 6):
        e = PER // 2
        up, dn = sum(h[K0 + PER * g - e:K0 + PER * g + e]), sum(h[K0 - PER * g - e:K0 - PER * g + e])
        H, B = out["harm"][g - 1], out["benefit"][g - 1]
        out["edge"].append([up / dn, H / B, (H / B) / math.sqrt(up / dn), math.sqrt(1 / H + 1 / B + 0.25 * (1 / up + 1 / dn))] if min(up, dn, H, B) >= 20 else None)
    out["enough"] = out["benefit"][2] >= MIN
    return out


def score(P):
    by = {(q["noise"], q["d"], q["basis"], q["p"]): q for q in P}
    get = lambda noise, d, p, basis="X": by.get((noise, d, basis, p))
    S = {}
    # OD1: s(g)/a between 0.95 and 1.03 for g = 2, 3, 4 at every point with d >= 7 and enough counts
    rows = [[q["noise"], q["d"], q["basis"], q["p"], g, q["s"][g - 1] / q["a"], q["s_error"][g - 1] / q["a"]] for q in P if q["d"] >= 7 and q["enough"] for g in (2, 3, 4)]
    bad = [r for r in rows if not 0.95 <= r[5] <= 1.03]
    S["OD1"] = {"holds": bool(rows) and not bad, "inside": len(rows) - len(bad), "of": len(rows), "range": [min(r[5] for r in rows), max(r[5] for r in rows)] if rows else None, "outside": bad}
    # OD2: the width at g = 4 grows with the distance by a factor 1.5 to 3.5
    S["OD2"] = {"rows": [], "holds": True}
    for noise in ("own", "stim"):
        for p, far in ((0.005, 13), (0.003, 11)):
            a, b = get(noise, 5, p), get(noise, far, p)
            if a and b and a["width4"] and b["width4"] and b["enough"]:
                f = b["width4"] / a["width4"]
                S["OD2"]["rows"].append([noise, p, far, a["width4"], b["width4"], f]); S["OD2"]["holds"] &= 1.5 <= f <= 3.5
            else:
                S["OD2"]["rows"].append([noise, p, far, "not enough counts"])
    # OD3: the price at g = 6 over exp(3 a) moves towards one from d = 5 to d = 13 at 0.4 and 0.5 %
    S["OD3"] = {"rows": [], "holds": True}
    for noise in ("own", "stim"):
        for p in (0.004, 0.005):
            row = [[q["d"], q["price"][5] / math.exp(3 * q["a"])] for q in sorted(P, key=lambda q: q["d"]) if q["noise"] == noise and q["p"] == p and q["basis"] == "X" and q["d"] <= 13]
            if len(row) >= 2:
                S["OD3"]["rows"].append([noise, p, row])
                if row[0][0] == 5 and row[-1][0] == 13:
                    S["OD3"]["holds"] &= abs(row[-1][1] - 1) < abs(row[0][1] - 1)
    # OD4: a within 0.05 of the tilt at which the proof is best; below that tilt at 0.6 %
    rows = [[q["d"], q["p"], q["a"], q["a_error"], TILT[q["p"]]] for q in P if q["noise"] == "own" and q["p"] in TILT and q["enough"]]
    S["OD4"] = {"rows": rows, "holds": all((r[2] < r[4]) if r[1] == 0.006 else abs(r[2] - r[4]) <= 0.05 for r in rows)}
    # OD5: the two circuits agree in a within 0.05
    rows = [[d, p, get("own", d, p)["a"], get("stim", d, p)["a"]] for p in (0.003, 0.005) for d in (5, 7, 9, 11, 13) if get("own", d, p) and get("stim", d, p)]
    S["OD5"] = {"rows": rows, "holds": bool(rows) and all(abs(r[2] - r[3]) <= 0.05 for r in rows), "largest": max((abs(r[2] - r[3]) for r in rows), default=None)}
    # OD6: closed form: price within 5 % at g = 1..6, lost within 10 % at g = 1..5, d >= 7 and p >= 0.3 %; at 0.1 % up to 30 %
    rows = []
    for q in P:
        if q["d"] >= 7 and q["enough"] and "z" in q:
            pr = [x / y - 1 for x, y in zip(q["price"], q["price_form"])]
            lo = [x / y - 1 for x, y in zip(q["lost"][:5], q["lost_form"][:5])]
            rows.append({"point": [q["noise"], q["d"], q["basis"], q["p"]], "P": q["P"], "price": pr, "lost": lo, "price_off": max(map(abs, pr)), "lost_off": max(map(abs, lo)),
                         "with the slope (not part of the guess)": [max(abs(x / y - 1) for x, y in zip(q["price"], q["price_form_slope"])), max(abs(x / y - 1) for x, y in zip(q["lost"][:5], q["lost_form_slope"][:5]))]})
    main = [r for r in rows if r["point"][3] >= 0.003]
    low = [r for r in rows if r["point"][3] == 0.001]
    S["OD6"] = {"rows": rows, "holds": bool(main) and all(r["price_off"] <= 0.05 and r["lost_off"] <= 0.10 for r in main),
                "price inside": [sum(r["price_off"] <= 0.05 for r in main), len(main)], "lost inside": [sum(r["lost_off"] <= 0.10 for r in main), len(main)],
                "largest": [max((r["price_off"] for r in main), default=None), max((r["lost_off"] for r in main), default=None)],
                "0.1 % largest": max((max(r["price_off"], r["lost_off"]) for r in low), default=None)}
    S["AGAINST"] = {"no growth of the width": any(r[-1] <= 1 for r in S["OD2"]["rows"] if isinstance(r[-1], float)), "price at g = 6 moves away": not S["OD3"]["holds"]}
    return S


def self_test():
    """a normal law with the mirror symmetry of slope a: s(g)/a near one, closed form exact, width s2"""
    a, s = 0.8, 9.0                                                                                      # D normal with mean a s^2/2 and variance s^2
    m = a * s * s / 2
    F = NormalDist(m, s).cdf
    n = 10 ** 12
    cut = [-16 + k / PER for k in range(32 * PER + 1)]
    h = [F(-16) * n] + [(F(y) - F(x)) * n for x, y in zip(cut, cut[1:])] + [(1 - F(16)) * n]
    assert abs(cut[K0 - 1]) < 1e-12
    q = point({"noise": "own", "d": 7, "T": 7, "basis": "X", "p": 0.005, "shots": n, "wrong": F(0) * n, "zero": 0, "hist": h})
    assert abs(q["a"] / a - 1) < 1e-3, q["a"]
    assert abs(q["left_minus_wrong"]) < 1e-3 * n
    z = abs(INV(F(0)))
    assert abs(z - a * s / 2) < 1e-9
    for g in range(1, 7):
        assert abs(q["price"][g - 1] / (F(g) / F(0)) - 1) < 1e-9 and abs(q["lost"][g - 1] / (F(-g) / F(0)) - 1) < 1e-9
        assert abs(PHI(-z + a * g / (2 * z)) / F(0) / q["price"][g - 1] - 1) < 1e-9
    assert all(abs(x / y - 1) < 0.05 for x, y in zip(q["price"] + q["lost"][:5], q["price_form"] + q["lost_form"][:5])), "closed form"   # a from g = 3 is a little low
    assert all(abs(x / y - 1) < 0.002 for x, y in zip(q["price"] + q["lost"][:5], q["price_form_slope"] + q["lost_form_slope"][:5])), "closed form with the slope"
    assert all(abs(e[2] - 1) < 0.06 for e in q["edge"]), q["edge"]
    print("self-test passed: a %.4f, width %.1f, s/a %s, y/sqrt(x) %s" % (q["a"], q["width4"], ["%.3f" % (x / q["a"]) for x in q["s"]], ["%.3f" % e[2] for e in q["edge"]]))


def main(argv):
    if argv[1:] == ["--self-test"]:
        return self_test()
    out, files = argv[1], argv[2:]
    P, info = [], []
    for f in files:
        x = json.load(open(f, encoding="utf-8"))
        info.append({"complete": x["complete"], "seconds": x["seconds"], "points": len(x["points"]), "without shots": sum(not r["shots"] for r in x["points"])})
        P += [q for q in (point(r) for r in x["points"]) if q]
    S = score(P)
    json.dump({"files": info, "points": P, "scores": S}, open(out, "w", encoding="utf-8"), indent=1)
    print("files:", info)
    for q in sorted(P, key=lambda q: (q["noise"], q["basis"], q["p"], q["d"])):
        print("%-4s %s d=%-2d p=%.3f n=%-9d wrong=%-8d P=%.3e zero=%-6d a=%.3f(%.3f) s/a=%s width4=%s price=%s lost=%s y/sx=%s%s" % (
            q["noise"], q["basis"], q["d"], q["p"], q["shots"], q["wrong"], q["P"], q["zero"], q["a"], q["a_error"],
            "/".join("%.3f" % (s / q["a"]) if s else "-" for s in q["s"]), "%.0f" % q["width4"] if q["width4"] else "-",
            "/".join("%.2f" % v for v in q["price"]), "/".join("%.3f" % v for v in q["lost"]), "/".join("%.3f" % e[2] if e else "-" for e in q["edge"]), "" if q["enough"] else "  (few)"))
    for k, v in S.items():
        if k == "OD6":
            v = {a: b for a, b in v.items() if a != "rows"}
        print(k, json.dumps(v)[:1500])


if __name__ == "__main__":
    main(sys.argv)
