#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
values.py -- every number of the paper, computed from the stored results of the study.

    python -I -X utf8 -B values.py                    prints the values (and writes values.json)
    python -I -X utf8 -B values.py --check main.tex   compares every \\val{key}{text} of the TeX file with its value

In the TeX file a number is written \\val{key}{485}: the text is what is printed, the key says where it comes from.  The check reads
the text as a number (thin spaces and commas dropped) and asks for the value of the key at the same number of decimals; a key that
ends in % asks for 100 times the value.  Keys that are not known, and numbers that do not agree, are errors.
"""
import glob
import json
import math
import os
import re
import sys
from statistics import NormalDist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def j(*p):
    return json.load(open(os.path.join(ROOT, *p), encoding="utf-8"))


def device(v):
    d = j("processors", "device_read_abc.json")
    for g in d["groups"]:
        if g.get("kind") == "device" or str(g.get("group", "")).startswith("device") or "device" in json.dumps(g)[:200]:
            v.setdefault("_device_groups", []).append(g)
    for f, n in (("conditional_read.json", "shot"),):
        c = j("processors", f)["by_distance"]
        for dd, x in c.items():
            v["dev.d%s.shots" % dd] = x["shots"]
            for rule, y in x["rules"].items():
                v["dev.d%s.%s.fallback" % (dd, rule)] = y["fallback_errors"]
                v["dev.d%s.%s.both" % (dd, rule)] = y["both_share"]
                for name, z in y["decoders"].items():
                    v["dev.d%s.%s" % (dd, name)] = z["errors"]
                    v["dev.d%s.%s.%s.guarded" % (dd, rule, name)] = z["guarded_errors"]
                    v["dev.d%s.%s.%s.change" % (dd, rule, name)] = z["change"]
                    v["dev.d%s.%s.%s.kept" % (dd, rule, name)] = z["kept_share"]
    jn = j("processors", "joins_read.json")
    for dd in ("3", "5", "7"):
        x = jn["d" + dd]
        for name, y in x["decoders"].items():
            v["join.d%s.%s" % (dd, name)] = y["errors"]
            for g, z in y["dial"].items():
                v["join.d%s.%s.g%g" % (dd, name, float(g))] = z["errors"]
    e = j("processors", "envelope_read.json")["groups"]
    for name, y in e.items():
        m = re.match(r"willow d(\d) (\d+) cycles", name)
        if m:
            for rule, z in y.items():
                for g, (b, w) in z["ends"].items():
                    k = "env.d%s.c%s.%s.g%g" % (m.group(1), m.group(2), rule, float(g))
                    v[k + ".best"], v[k + ".worst"], v[k + ".worst/matching"] = b, w, w / z["matching_errors"]


def cycles(v):
    """the released Fast network on the processor data, every number of cycles, and the published decoders on the same shots"""
    pre = {"device": "cyc.d%d.c%d.", "model_rl": "model.d%d.c%d."}
    for g in j("processors", "device_read_abc.json")["groups"]:
        kind, d, T, p, _net = g["key"]
        k0 = pre[kind] % (d, T) if kind in pre else "uni.d%d.p%s." % (d, str(p).replace("0.", ""))
        for name, x in g["decoders"].items():
            k = k0 + name.replace("their_", "pub_")
            v[k0 + "shots"], v[k] = x["shots"], x["errors"]
            for a, b in (("ratio_to_plain", "/plain"), ("ratio_low", ".lo"), ("ratio_high", ".hi"), ("per_cycle", ".per_cycle"), ("guarded", ".guarded")):
                if x.get(a) is not None:
                    v[k + b] = x[a]
    v["dev.shots"] = sum(v["dev.d%d.shots" % d] for d in (3, 5, 7))


def places(v, p=None, q=None):
    """long experiments: one bit for the run and place by place; corrections mended along the path on which the check fails"""
    p, q = p or os.path.join(ROOT, "processors", "places_read.json"), q or os.path.join(ROOT, "processors", "mend_read.json")
    pc = lambda e, n, T: 0.5 * (1 - (1 - 2 * e / n) ** (1.0 / T)) if 2 * e < n else float("nan")                                         # noqa: E731
    if os.path.exists(p):
        r = json.load(open(p, encoding="utf-8"))
        for name, c in r["cells"].items():
            d, T = (int(x[1:]) for x in name.split("_"))
            k, n, m = "pl.d%d.c%d." % (d, T), c["shots"], c["matching"]
            v[k + "shots"], v[k + "differs"], v[k + "open"] = n, c["differs"] / n, c["open"] / n
            for a, x in c.items():
                if a in ("shots", "differs", "open"):
                    continue
                b = a.replace("|one bit|", ".bit").replace("|place|", ".pl").replace("released, one kind", "onekind").replace("|proof", ".proof").replace("_", "")
                v[k + b], v[k + b + "/matching"], v[k + b + ".rate/matching"] = x, x / max(m, 1), pc(x, n, T) / pc(m, n, T) if m else float("nan")
            v[k + "matching.rate"] = pc(m, n, T)
        for a, t in r["tests"].items():
            k = "plt.%s." % a.replace(" ", "_").replace(",", "")
            v[k + "errors"], v[k + "against"], v[k + "p"], v[k + "ratio"] = t["errors"], t["against"], t["p"], t["errors"] / max(t["against"], 1)
            b, c = t["only_first_wrong"], t["only_second_wrong"]
            s = 1.96 * math.sqrt(b + c) / max(t["against"], 1)
            v[k + "lo"], v[k + "hi"], v[k + "shots"], v[k + "worse"], v[k + "better"] = v[k + "ratio"] - s, v[k + "ratio"] + s, t["shots"], b, c
        if r.get("referee"):
            v["pl.referee.places"], v["pl.referee.right"] = r["referee"]["places"], r["referee"]["network_right"]
            for a, x, s in zip(("constant", "gap", "score"), r["referee"]["constant_gap_score"], r["referee"]["standard_errors"]):
                v["pl.referee." + a], v["pl.referee.%s.se" % a] = x, s
    if os.path.exists(q):
        for name, c in json.load(open(q, encoding="utf-8"))["cells"].items():
            d, T = (int(x[1:]) for x in name.split("_"))
            for who, x in c.items():
                for a in ("shots", "alone", "mended", "matching", "one_kind", "mended/alone", "mended/matching", "p", "flips_per_mended_shot", "share_mended", "most_flips"):
                    v["mend.d%d.c%d.%s.%s" % (d, T, who, a)] = x[a]


def twice(v):
    """the guarded decoders on the 13-cycle shots, computed again by the short program that shares no code with the first"""
    x = j("processors", "second_program_check.json")
    for d in ("d3", "d5", "d7"):
        v["twice.%s.shots" % d], v["twice.%s.ties" % d] = x[d]["shots"], x[d]["deviations"]["both answers have a proof"]
        assert x[d]["deviations"]["answer of matching"] == 0 and x[d]["deviations"]["lightest explanation without a proof"] == 0
        assert x[d]["deviations"]["both answers have a proof"] == x[d]["deviations"]["of these, two lightest explanations of equal weight, one with a proof and one without"]
        assert x[d]["errors"]["pred_harmony_rl"] == [v["join.%s.pub_harmony_rl" % d], v["join.%s.pub_harmony_rl.g3" % d]]
    v["twice.shots"], v["twice.ties"] = (sum(v["twice.%s.%s" % (d, a)] for d in ("d3", "d5", "d7")) for a in ("shots", "ties"))


def layers(v):
    """the law in concatenated codes (theory/concatenated.py): A, a repetition of three and a parity of three in turn; shor, Shor's code concatenated with itself, by levels and kind of flips"""
    x = optional("theory", "concatenated.json")
    if not x:
        return
    named = [("A.d%d" % q["d"], q) for q in x["levels"]["rows"]]                         # after a parity the value of the repetition before it is overwritten
    named += [("shor.K%d.%s" % (q["K"], q["kind"]), q) for q in x["shor"]] + [(k, x[k]) for k in ("narrow", "wider", "equal", "outside")]
    for name, q in named:
        k = "conc.%s." % name
        v[k + "P"], v[k + "width"] = q["P"], q["width"]
        for a, y in (("W", q["W/P/sqrt"]), ("B", q["B/P*sqrt"])):
            v[k + a + ".off"], v[k + a + ".min"], v[k + a + ".max"] = max(abs(z - 1) for z in y), min(y), max(y)


def strips(v):
    """long codes: strips of the surface code under circuit noise (theory/long_codes.py, row_check.py)"""
    f = os.path.join(ROOT, "theory", "long_codes.jsonl")
    if not os.path.exists(f):
        return
    off, slope, bell = {}, {}, {}
    low = lambda x: 0.5 * math.erfc(x / math.sqrt(2))                            # Phi(-x)                                          # noqa: E731
    for r in map(json.loads, open(f, encoding="utf-8")):
        k = "row.%s.m%d.T%d.p%g.d%d." % (r["check"].replace(":4", "").replace(":", ""), r["m"], r["T"], r["p"], r["d"])
        v[k + "P"], v[k + "var"] = math.exp(r["lnP"]), r["var"]
        for i, g in enumerate(r["margins"]):
            v[k + "mean.g%g" % g], v[k + "mean.g%g.se" % g] = r["mean"][i], r["mean.se"][i]
            v[k + "a.g%g" % g], v[k + "a.g%g.se" % g] = 2 * r["s"][i], 2 * r["s.se"][i]
            v[k + "W.g%g" % g], v[k + "B.g%g" % g] = r["W/P"][i], r["B/P"][i]
            # the closed form of finite codes for the same error of the reference, with a ln(Gamma) in the place of ln(Gamma)
            z = -NormalDist().inv_cdf(math.exp(r["lnP"]))
            h = 2 * r["s"][r["margins"].index(4.0)] * g / (2 * z)
            b = v[k + "bell.g%g" % g] = math.sqrt(low(z - h) * low(z + h)) / low(z)
            if r["m"] != r["d"] and g <= 6:
                bell[r["d"]] = max(bell.get(r["d"], (0, 0, 0)), (abs(r["mean"][i] / b - 1), r["mean.se"][i] / b, abs(r["mean"][i] / b - 1) / (r["mean.se"][i] / b)))
            if r["m"] != r["d"] and g in (1.0, 2.0, 3.0, 4.0):
                c = (r["check"].split(":")[0], r["d"])
                off[c] = max(off.get(c, 0), abs(r["mean"][i] - 1))
                slope.setdefault((r["check"].split(":")[0], r["d"], r["check"], r["m"], r["T"], r["p"]), []).append(2 * r["s"][i])
        if r["m"] != r["d"]:
            v["row.dmax"] = max(v.get("row.dmax", 0), r["d"])
            v["row.%s.d%d.P.min" % (r["check"].split(":")[0], r["d"])] = min(v.get("row.%s.d%d.P.min" % (r["check"].split(":")[0], r["d"]), 1), math.exp(r["lnP"]))
            v["row.%s.d%d.P.max" % (r["check"].split(":")[0], r["d"])] = max(v.get("row.%s.d%d.P.max" % (r["check"].split(":")[0], r["d"]), 0), math.exp(r["lnP"]))
    for d in (5, 7, 9):
        v["row.square.d%d" % d] = v["row.true.m%d.T2.p0.003.d%d.mean.g4" % (d, d)]
    v["row.P.min"], v["row.P.max"] = min(v["row.%s.d81.P.min" % c] for c in ("true", "wrong", "weights")), max(v["row.%s.d81.P.max" % c] for c in ("true", "wrong", "weights"))
    for k in ("row.P.min", "row.P.max"):                                                                # m x 10^-e
        v[k + ".e"] = -math.floor(math.log10(v[k]))
        v[k + ".m"] = v[k] * 10.0 ** v[k + ".e"]
    for (c, d), x in off.items():
        v["row.%s.d%d.off" % (c, d)] = x
    for d, x in bell.items():
        v["row.bell.d%d.off" % d] = x[0]
    for d in {k[1] for k in off}:
        v["row.all.d%d.off" % d] = max(x for (c, e), x in off.items() if e == d)
        for c in {k[0] for k in off}:
            z = [a for k, q in slope.items() if k[:2] == (c, d) for a in q]
            if z:
                v["row.%s.d%d.a.min" % (c, d)], v["row.%s.d%d.a.max" % (c, d)] = min(z), max(z)
    for q in j("theory", "row_check.json")["growth"]:
        v["row.ratio.m%d.T%d.p%g" % (q["m"], q["T"], q["p"])] = q["ratio2"]


def counted(v):
    """whole memory experiments, T = d, circuit noise: the law of D counted (processors/odds_read.json), next to the closed form with a g in the place of ln(Gamma)"""
    P = j("processors", "odds_read.json")["points"]
    v["counted.points"], v["counted.shots"] = len(P), sum(q["shots"] for q in P)
    W, B, B6, root = [], [], [], []
    for q in P:
        k = "counted.%s.%s.p%g.d%d." % (q["noise"], q["basis"], q["p"], q["d"])
        v[k + "P"], v[k + "a"], v[k + "a.se"], v[k + "shots"] = q["P"], q["a"], q["a_error"], q["shots"]
        for i in range(6):
            v[k + "W.g%d" % (i + 1)], v[k + "B.g%d" % (i + 1)] = q["price"][i], q["lost"][i]
            v[k + "mean.g%d" % (i + 1)] = math.sqrt(q["price"][i] * q["lost"][i])
            v[k + "form.g%d" % (i + 1)] = math.sqrt(q["price_form_slope"][i] * q["lost_form_slope"][i])
            if i < 5 and q["edge"][i]:
                v[k + "root.g%d" % (i + 1)], v[k + "root.g%d.se" % (i + 1)] = q["edge"][i][2:4]
                if q["d"] >= 9 and i < 4:
                    root.append(q["edge"][i][2])
            if q["d"] >= 7 and q["p"] >= 0.003 and q["enough"]:
                a, b = q["price"][i] / q["price_form_slope"][i], q["lost"][i] / q["lost_form_slope"][i]
                if i < 4:
                    W.append(a)
                    B.append(b)
                if i == 5:
                    B6.append(b)
    v["counted.W.off"], v["counted.B.low"], v["counted.B.high"], v["counted.B.high.g6"] = max(abs(x - 1) for x in W), min(B) - 1, max(B) - 1, max(B6) - 1
    v["counted.root.min"], v["counted.root.max"] = min(root), max(root)


def expected_short(v):
    """the same for the statements that belong to the paper on the price (paper/expectations.py; run it first)"""
    x = optional("paper", "expectations.json")
    if x:
        for k in x:
            v["expect." + k] = x[k]


def optional(*p):
    p = os.path.join(ROOT, *p)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def frames(v):
    """the released network on the processor with c and with c + 1 layers of events, against the published outcomes (frame_read.py)"""
    x = optional("processors", "frame_read.json")
    for name, q in (x or {"pooled": {}})["pooled"].items():
        k = "frame.%s." % name.replace("_", ".")
        v[k + "shots"], v[k + "experiments"] = q["shots"], q["experiments"]
        for a, y in q["errors"].items():
            v[k + a] = y
        v[k + "released_c1/plain_c1"] = q["errors"]["released_c1"] / q["errors"]["plain_c1"]
        if "published_errors" in q:
            v[k + "published"], v[k + "same"], v[k + "same_least"] = q["published_errors"], q["same_outcome_c"], q["same_outcome_c_least"]
            v[k + "different"] = round((1 - q["same_outcome_c"]) * q["shots"])
            v[k + "published/released_c1"] = q["published_errors"] / q["errors"]["released_c1"]
    if x:
        P = [q for q in x["pooled"].values() if "published_errors" in q]
        v["frame.shots"], v["frame.different"] = sum(q["shots"] for q in P), sum(round((1 - q["same_outcome_c"]) * q["shots"]) for q in P)
        v["frame.same"], v["frame.experiments"] = 1 - v["frame.different"] / v["frame.shots"], sum(q["experiments"] for q in P)


def from_error_rate(P, places, lx):
    """ln(y / sqrt(x)) that Eq. (probit) gives from the error rate P of a run of `places` places alone, at true odds exp(lx) at the edge of the margin (one_number.py)"""
    from statistics import NormalDist
    N, q = NormalDist(), .5 * (1 - (1 - 2 * P) ** (1 / places))
    z = -N.inv_cdf(q)
    t = lx / (2 * z)
    return math.log((N.cdf(-z + t) - q) / (q - N.cdf(-z - t))) - .5 * lx


def price(v):
    """the price of an untrusted decoder: counts at the edge of the margin and on average (edge_average.py), harm and benefit (harm_benefit.py),
    exact odds and the closed form (probit_law.py), one number for any length (price_global.py), short runs that predict long ones (signed_tail.py)"""
    x = optional("processors", "edge_average_conditional.json")
    if not x:
        return
    sel = {"google24": ("Google 2024", 5), "google22": ("Google 2022", 5), "ibm": ("IBM", 5), "sim": ("simulation", 5), "google24.d3": ("Google 2024", 3), "google22.d3": ("Google 2022", 3), "ibm.d3": ("IBM", 3)}
    n = 0
    for name, (dev, d) in sel.items():
        R = [r for r in x["groups"] if r["device"].startswith(dev) and (r["d"] == 3 if d == 3 else r["d"] >= 5)]
        if d == 5:
            n += len(R)
        v["edge.%s.groups" % name], v["edge.%s.shots" % name] = len(R), sum(r["shots"] for r in R)
        for g in (1.0, 2.0, 3.0, 4.0, 5.0):
            pts = [q for r in R for q in r["points"] if q["g"] == g and q["edge_error"] < 0.35 * abs(q["edge"]) and q["average_error"] < 0.2]
            if len(pts) < 2:
                continue
            w = [1 / (q["average_error"] ** 2 + 0.25 * q["edge_error"] ** 2) for q in pts]
            m = sum(a * (q["average"] - 0.5 * q["edge"]) for a, q in zip(w, pts)) / sum(w)
            e = sorted(q["edge"] for q in pts)
            med = e[len(e) // 2] if len(e) % 2 else (e[len(e) // 2 - 1] + e[len(e) // 2]) / 2
            k = "edge.%s.g%g" % (name, g)
            one = [q["average"] - 0.5 * q["edge"] for q in pts]
            chi = sum(a * (y - m) ** 2 for a, y in zip(w, one)) / (len(w) - 1)                                          # the sets scatter more than their own errors say
            v[k], v[k + ".se"], v[k + ".edge"], v[k + ".chi"] = math.exp(m), math.exp(m) / math.sqrt(sum(w)) * math.sqrt(max(1, chi)), math.exp(med), chi
            v[k + ".min"], v[k + ".max"] = math.exp(min(one)), math.exp(max(one))
            if d == 5:                                                                                                       # what Eq. (probit) says from the error rate of each set, averaged with the same weights
                like = [(r, q) for r in R for q in r["points"] if q["g"] == g and q["edge_error"] < 0.35 * abs(q["edge"]) and q["average_error"] < 0.2]
                assert [q for _, q in like] == pts
                v[k + ".form"] = math.exp(sum(a * from_error_rate(r["P"], r["T"] / r["d"], q["edge"]) for a, (r, q) in zip(w, like)) / sum(w))
            v["edge.%s.off.g%g" % (name, g)] = abs(1 - v[k])
    v["edge.groups"] = n
    v["edge.shots"] = sum(r["shots"] for r in x["groups"] if not r["device"].startswith("simulation"))
    v["edge.groups.all"] = len(x["groups"])
    for name in ("google24", "google22"):
        v["edge.%s.d3.min" % name] = min(v[k] for k in v if k.startswith("edge.%s.d3.g" % name) and k.endswith(".min"))
        v["edge.%s.d3.max" % name] = max(v[k] for k in v if k.startswith("edge.%s.d3.g" % name) and k.endswith(".max"))
    for r in x["groups"]:                                                        # the slope a = 2 ln y / g at g = 3, from all runs of a data set
        q = {p["g"]: p for p in r["points"]}.get(3.0)
        if q and not r["device"].startswith("simulation") and r["circuit"] in ("standard", "heavy-hexagonal"):
            k = "slope3.%s.d%d.c%d" % (r["device"][-4:] if r["device"].startswith("Google") else "ibm", r["d"], r["T"])
            v[k], v[k + ".se"] = 2 * q["average"] / 3, 2 * q["average_error"] / 3
    for dev, d, lo in (("2024", 7, 10), ("2022", 5, 7)):
        y = [v[k] for k in v if k.startswith("slope3.%s.d%d.c" % (dev, d)) and not k.endswith(".se") and int(k.rsplit("c", 1)[1]) >= lo]
        v["slope3.%s.d%d.min" % (dev, d)], v["slope3.%s.d%d.max" % (dev, d)] = min(y), max(y)
    for r in j("processors", "price_global_conditional.json")["groups"]:
        if r["circuit"] == "standard" and r["device"].startswith("Google"):
            v["global.%s.d%d.c%d" % (r["device"][-4:], r["d"], r["T"])] = r["global"]
    for r in j("processors", "probit_law.json")["exact"]:
        k = "exact.%s.d%d.p%g." % (r["code"], r["d"], 100 * r["p"])
        k = k if k + "P" not in v else k[:-1] + "b."
        v[k + "P"] = r["P"]
        for g in r["price"]:
            v[k + "price/law.g%g" % float(g)], v[k + "lost/law.g%g" % float(g)] = r["price"][g], r["lost"][g]
        for a in ("price", "lost"):                                              # how far the closed form is off, all margins
            v[k + a + ".off"] = max(abs(y - 1) for y in r[a].values())
            if r["d"] <= 9:
                v["exact.small.off"] = max(v.get("exact.small.off", 0), v[k + a + ".off"])
    for f, code in (("price_exact.jsonl", "surface"), ("price_exact_color.jsonl", "color")):
        for z in open(os.path.join(ROOT, "theory", "bound", f), encoding="utf-8"):
            r = json.loads(z)
            pr = r["price"] if code == "color" else (r.get("exact") or {}).get("price")
            if not pr:
                continue
            k = "exact.%s.d%d.p%g." % (code, r["d"], 100 * r["p"])
            k = k if k + "raw.g1" not in v else k[:-1] + "b."
            for g, y in pr.items():
                v[k + "raw.g%g" % float(g)] = y
    for r in j("processors", "signed_tail_conditional.json")["groups"]:
        k = "tail.%s.%s.d%d." % (r["device"].replace("Google ", ""), r["circuit"], r["d"])
        v[k + "T"] = r["T"][-1]
        for g, y in r["margins"].items():
            for a in ("worst", "beyond"):
                v[k + a + ".g" + g + ".predicted"], v[k + a + ".g" + g + ".measured"] = y[a]["predicted"], y[a]["measured"]


def grid_inside(kind):
    """the largest q of every displacement (and its opposite: the same edge) at a detector without an edge to a side, in the circuits of Theorem S6 (units p / 15)"""
    K = json.load(open(os.path.join(os.path.dirname(HERE), "certificates", "grid", "kinds_grid.json"), encoding="utf-8"))
    D, n = K["displacements"][kind], len(K["displacements"][kind])
    inside = [x[1:] for x in K["kinds"][kind] if all(x[1:1 + n]) and not x[1 + n]]
    q = {tuple(a): max(x[i] for x in inside) for i, a in enumerate(D)}
    return {a: max(b, q[tuple(-t for t in a)]) for a, b in q.items()}


def bound(v):
    """the proven numbers: sums of the explicit bound (theory/bound), growth and constants of the threshold, the one-line bound for other codes"""
    base = os.path.join(ROOT, "theory", "bound")
    if not os.path.isdir(base):
        return
    for f in ("strip_whole",):
        for z in open(os.path.join(base, f + ".jsonl"), encoding="utf-8"):
            r = json.loads(z)
            for g, y in r["correlated"].items():
                if not isinstance(y, dict):                                       # the crude bound with one exponential, number of steps
                    continue
                v["strip.p%g.d%d.%s.g%g" % (100 * r["p"], r["d"], r["basis"], float(g))] = y["paths"] + y["rest"]
    for z in open(os.path.join(base, "finite_whole.jsonl"), encoding="utf-8"):
        r = json.loads(z)
        for g, y in r["correlated"].items():
            if not isinstance(y, dict):
                continue
            v["finite.p%g.d%d.%s.g%g" % (100 * r["p"], r["d"], r["basis"], float(g))] = y["paths"] + y["rest"]
    # the rule with ways instead of single edges (dangerous_ways.py), whole runs with T = d and an endless experiment per round
    S = {}
    for f, k in (("finite_ways", "way.finite"), ("strip_ways", "way.strip")):
        if os.path.exists(os.path.join(base, f + ".jsonl")):
            for z in open(os.path.join(base, f + ".jsonl"), encoding="utf-8"):
                r = json.loads(z)
                for g, y in r["correlated"].items():
                    if isinstance(y, dict):
                        x = v["%s.p%g.d%d.%s.g%g" % (k, 100 * r["p"], r["d"], r["basis"], float(g))] = y["paths"] + y["rest"]
                        if f == "strip_ways" and float(g) == 3 and r["basis"] == "X":
                            S.setdefault(100 * r["p"], {})[r["d"]] = x
    for p, r in S.items():                                                       # smallest computed distance below 1e-12 per round, margin 3
        ok = [d for d, x in r.items() if x < 1e-12]
        if ok:
            v["way.below.p%g" % p] = min(ok)
    A = {}                                                                       # any number of rounds: (layers of detectors) x (this number)
    if os.path.exists(os.path.join(base, "same_ways.jsonl")):                    # same_check.py: with the weights of a certificate in halves
        for z in open(os.path.join(base, "same_ways.jsonl"), encoding="utf-8"):
            r = json.loads(z)
            for g, y in r["correlated"].items():
                if not isinstance(y, dict):
                    continue
                x = v["any.p%g.d%d.%s.g%g" % (100 * r["p"], r["d"], r["basis"], float(g))] = y["paths"] + y["rest"]
                if float(g) == 3:
                    A.setdefault(100 * r["p"], {}).setdefault(r["d"], []).append(x)
    for p, r in A.items():
        v["any.below.p%g" % p] = min(d for d, x in r.items() if len(x) == 2 and max(x) < 1e-12)
        v["any.below.p%g.sum" % p] = sum(r[v["any.below.p%g" % p]]) / 1e-12                                                    # both kinds of logical error added up
    x = optional("theory", "bound", "rule_test.json")
    if x:
        for k in [q for q in ("sums", "certificates", "joint") if q in x]:
            v["rule.%s.pieces" % k], v["rule.%s.paths" % k] = sum(r["pieces"] for r in x[k]), sum(r["paths"] for r in x[k])
            v["rule.%s.found" % k] = sum(r["forbidden"]["rule"] for r in x[k])
            v["rule.%s.order" % k] = sum(r["forbidden"][{"sums": "ties the other way"}.get(k, "opposite order")] for r in x[k])
        if "joint, edges to the sides too heavy" in x:
            v["rule.joint.raised"], v["rule.joint.raised.pieces"] = [sum(f(r) for r in x["joint, edges to the sides too heavy"]) for f in (lambda r: r["forbidden"]["rule"], lambda r: r["pieces"])]
    # what a sampled worst decoder does, and how far the bound is above it (bound_read.py)
    x = optional("processors", "bound_read.json")
    if x:
        v["samp.shots"], v["samp.circuits"] = sum(r["shots"] for r in x["points"]), len(x["points"])
        for r in x["points"]:
            k = "samp.p%g.d%d.%s" % (100 * r["p"], r["d"], r["basis"])
            for g in ("0.0", "3.0", "6.0"):
                n = r["worst"][g]
                v["%s.g%g" % (k, float(g))] = n / r["shots"]
                if "ways" in r["bound"] and n:
                    v["%s.g%g.bound" % (k, float(g))], v["%s.g%g.over" % (k, float(g))] = r["bound"]["ways"][g], r["bound"]["ways"][g] / (n / r["shots"])
    # the certificates of the threshold, checked with whole numbers (certificates/check_all.py)
    f = os.path.join(ROOT, "certificates", "checked.json")
    if os.path.exists(f):
        C = [r for r in json.load(open(f, encoding="utf-8")) if r["holds"]]
        for r in C:
            who, basis = r["file"][:-5].split("_")[1:3]
            k = "thr.%s.p%g." % (who, 100 * r["p"])
            for a, y in (("r", r["r"]), ("C", r["C"]), ("half", r["s"] / 2), ("n", r["inequalities"])):
                v[k + basis + "." + a] = y
                v[k + a] = max(v.get(k + a, 0), y)
            v["thr.states"], v["thr.kinds"], v["thr.K"] = r["states"], r["kinds"], r["K"]
            low = lambda d, r=r: r["C"] * math.exp(1.5 * r["s"]) * (d + 1) / 2 * r["r"] ** (d - 2) < 1e-12                    # one layer, margin 3   # noqa: E731
            v[k + "from"] = max(v.get(k + "from", 0), next(d for d in range(3, 4001, 2) if low(d) and low(d + 2)))
        n = [r["inequalities"] for r in C]
        v["thr.tables"], v["thr.n.min"], v["thr.n.max"], v["thr.n"] = len(C), min(n), max(n), sum(n)
    f = os.path.join(ROOT, "certificates", "joint", "checked.json")     # joint measurements along a row of patches (verify_joint.py)
    if os.path.exists(f):
        C, K = [r for r in json.load(open(f, encoding="utf-8")) if r["holds"]], json.load(open(os.path.join(os.path.dirname(f), "kinds_joint.json"), encoding="utf-8"))
        old = {tuple(k[:12]) for k in json.load(open(os.path.join(ROOT, "certificates", "kinds_stim_Z.json"), encoding="utf-8"))["kinds"]}
        v["thr.joint.tables"], v["thr.joint.n"], v["thr.joint.p.max"] = sum(len(r["r"]) for r in C), sum(r["inequalities"] for r in C), max(100 * r["p"] for r in C)
        v["thr.joint.kinds"], v["thr.joint.kinds.new"] = len(K["kinds"]), sum(tuple(k[:12]) not in old for k in K["kinds"])
        v["thr.joint.circuits.one"], v["thr.joint.circuits.more"] = K["circuits with one joining"], K["circuits with more"]
        v["thr.joint.circuits"], v["thr.joint.kinds.one"] = K["circuits with one joining"] + K["circuits with more"], K["kinds in circuits with one joining"]
        if "histories of a seam" in K:
            v["thr.joint.histories"], v["thr.joint.histories.pairs"] = K["histories of a seam"], K["pairs of histories"]
        first = lambda f, e: next(d for d in range(3, 4001, 2) if f(d) < e and f(d + 2) < e)                                                                 # noqa: E731
        for r in C:
            k = "thr.joint.p%g." % (100 * r["p"])
            (c, c2), (q, q2), h = r["C"], r["r"], math.exp(1.5 * r["s"])                                                                                       # margin 3
            v[k + "r"], v[k + "C"], v[k + "r.time"], v[k + "C.time"], v[k + "half"] = q, c, q2, c2, r["s"] / 2
            low = lambda d: h * (d + 1) * (1 + 1 / d) * (c * q ** (d - 2) + c2 * q2 ** (d - 2))                                                                # for a patch and a round of a long row; every joining and every pause lasts d rounds   # noqa: E731
            v[k + "one"], v[k + "from"] = first(low, 1), first(low, 1e-12)
            if abs(r["p"] - 0.0005) < 1e-9 and late("joint_read.json"):                                                                                            # the formula for two patches, one joining of d rounds, over the sum of the list for the outcome
                q_ = [h * 2 * (x["d"] + 1) * (3 * x["d"] + 3) * (c * q ** (x["d"] - 2) + c2 * q2 ** (x["d"] - 2)) / x["list"][x["margins"].index(3.0)]
                      for x in late("joint_read.json") if x["what"] == "outcome" and "both" not in x and abs(x["p"] - r["p"]) < 1e-9 and x["d"] >= 7]
                v["joint.formula.over.min"], v["joint.formula.over.max"] = min(q_), max(q_)
    f = os.path.join(ROOT, "certificates", "grid", "checked.json")      # computations with patches on a grid (verify_grid.py)
    if os.path.exists(f):
        C, K = [r for r in json.load(open(f, encoding="utf-8")) if r["holds"]], json.load(open(os.path.join(os.path.dirname(f), "kinds_grid.json"), encoding="utf-8"))
        v["thr.grid.tables"], v["thr.grid.n"], v["thr.grid.p.max"] = sum(len(r["r"]) for r in C), sum(r["inequalities"] for r in C), max(100 * r["p"] for r in C)
        v["thr.grid.states"], v["thr.grid.states.max"] = min(min(r["states"]) for r in C), max(max(r["states"]) for r in C)
        v["thr.grid.kinds"], v["thr.grid.kinds.place"] = max(len({tuple(k[1:]) for k in K["kinds"][z]}) for z in "01"), max(len(K["kinds"][z]) for z in "01")
        assert len({len({tuple(k[1:]) for k in K["kinds"][z]}) for z in "01"}) == len({len(K["kinds"][z]) for z in "01"}) == 1, "the text says: as many for the X checks"
        v["thr.grid.circuits"], v["thr.grid.detectors"], v["thr.grid.histories"], v["thr.grid.starts"], v["thr.grid.bases"] = (K[z] for z in ("circuits", "detectors", "inner histories", "starts", "bases"))
        first = lambda f, e: next(d for d in range(7, 4001, 2) if f(d) < e and f(d + 2) < e)                                                                 # noqa: E731
        for r in C:
            k, h = "thr.grid.p%g." % (100 * r["p"]), math.exp(1.5 * r["s"])                                                                                    # margin 3
            for i, z in enumerate(("Z", "Z.time", "X", "X.time")):
                v[k + z + ".r"], v[k + z + ".C"] = r["r"][i], r["C"][i]
            low = lambda d: h * (d + 1) * 1.1 * sum(c * q ** (d - 2) for c, q in zip(r["C"], r["r"]))                                                          # for a patch and a round, joinings of d rounds, R >= 10 d; both kinds of errors   # noqa: E731
            v[k + "one"], v[k + "from"] = first(low, 1), first(low, 1e-12)
        v["thr.grid.layout"] = json.load(open(os.path.join(os.path.dirname(f), "layout.json"), encoding="utf-8"))["places for a qubit"]                             # grid_layout.py
        q = {k: grid_inside(k) for k in ("0", "1")}
        assert q["0"][1, 1, 0] == q["1"][1, 1, 0] and all(sorted(set(q[k].values()) - {29}) == a for k, a in (("0", [8, 16, 42, 46]), ("1", [8, 16, 42, 66]))), "the text says: the others are those of a memory"
        v["thr.grid.q.diagonal"] = q["0"][1, 1, 0]                                     # the one edge whose weight is not that of a memory: units p / 15
        L = json.load(open(os.path.join(os.path.dirname(f), "lemma.json"), encoding="utf-8"))["tests"]
        for a, z in (("windows", "windows"), ("ways", "ways"), ("crossing", "crossing"), ("computations", "computations")):
            v["thr.grid.lemma." + a] = sum(x[z] for x in L)
        for a in ("wider", "longer"):
            v["thr.grid.lemma." + a + ".n"], v["thr.grid.lemma." + a] = (sum(x[a][i] for x in L) for i in (0, 1))
        v["thr.grid.lemma.parities"], v["thr.grid.lemma.patches"] = sum(sum(x["parities"]) for x in L), max(x["grid"][0] * x["grid"][1] for x in L)
    f = os.path.join(ROOT, "certificates", "half", "checked.json")      # the same, with weights in whole multiples of one half
    if os.path.exists(f):
        C = [r for r in json.load(open(f, encoding="utf-8")) if r["holds"]]
        v["thr.half.tables"] = len(C)
        for r in C:
            k = "thr.half.p%g." % (100 * r["p"])
            low = lambda d, r=r: r["C"] * math.exp(1.5 * r["s"]) * (d + 1) / 2 * r["r"] ** (d - 2) < 1e-12                    # one layer, margin 3   # noqa: E731
            for a, y in (("r", r["r"]), ("C", r["C"]), ("half", r["s"] / 2), ("from", next(d for d in range(3, 4001, 2) if low(d) and low(d + 2)))):
                v[k + a] = max(v.get(k + a, 0), y)
    f = os.path.join(base, "any_code.json")
    if os.path.exists(f):
        for r in json.load(open(f, encoding="utf-8")):
            k = "code1." + {"surface code, standard circuit, one kind": "surface", "surface code, standard circuit, both kinds": "surface2", "color code, xyz circuit": "color",
                            "bicycle code [[72,12,6]], one kind": "bb72", "bicycle code [[144,12,12]], one kind": "bb144"}[r["circuit"]]
            v[k + ".p"], v[k + ".at"], v[k + ".size"], v[k + ".bits"] = r["p*"], r["mechanisms at a detector"], r["largest mechanism"], r["observables"]


def open_shots(v):
    """the check with the margin alone (open_shots.py): processor of 2024 cell by cell and pooled by distance, the other records pooled; margin 3 if nothing is said"""
    x = optional("processors", "open_shots.json")
    if not x:
        return
    per = lambda P, T: 0.5 * (1 - (1 - 2 * P) ** (1.0 / T)) if P < 0.5 else 0.5
    # the two extreme decoders do not make errors that cancel: a run is lost at the first open place.  With K the share of closed runs and S their right minus wrong ones, both
    # multiply along the run, and the error per cycle that adds up is -ln(K S) / 2T for the worst and -ln(S / K) / 2T for the best (for one place with few errors: W and B)
    worst = lambda W, B, T: -0.5 * math.log((1 - W + B) * (1 - W - B)) / T
    best = lambda W, B, T: -0.5 * math.log((1 - W - B) / (1 - W + B)) / T
    pool, ratios, change = {}, [], {}
    for name, r in x["fine"].items():
        rec, d, T, det = name.split("|")
        if rec != "willow":
            continue
        k, n, T = "open.d%s.c%s." % (d, T), float(r["shots"]), int(T)
        v[k + "shots"] = r["shots"]
        for a, y in (("ref", r["reference"]), ("worst", r["worst"]["3.0"]), ("best", r["best"]["3.0"])):
            v[k + a], v[k + a + ".P"] = y, y / n
        W, B = v[k + "worst.P"], v[k + "best.P"]
        v[k + "ref.cycle"], v[k + "worst.cycle"], v[k + "best.cycle"] = per(v[k + "ref.P"], T), worst(W, B, T), best(W, B, T)
        v[k + "worst.cycle/ref"] = v[k + "worst.cycle"] / v[k + "ref.cycle"]
        v[k + "worst/ref"], v[k + "best/ref"], v[k + "open"] = r["worst"]["3.0"] / r["reference"], r["best"]["3.0"] / r["reference"], (r["worst"]["3.0"] - r["best"]["3.0"]) / n
        ratios.append(v[k + "worst/ref"])
        share = lambda e: (e - r["best"]["3.0"]) / (r["worst"]["3.0"] - r["best"]["3.0"])      # share u of wrong answers among the open runs  # noqa: E731, B023
        v[k + "ref.u"] = share(r["reference"])
        for a, q in r["decoders"].items():
            y = q["check"]["3.0"]
            v[k + a + ".u"] = share(y["errors"])
            v[k + a], v[k + a + ".P"], v[k + a + ".cycle"] = q["alone"], q["alone"] / n, per(q["alone"] / n, T)
            v[k + a + ".g3"], v[k + a + ".g3.P"], v[k + a + ".g3.cycle"] = y["errors"], y["errors"] / n, per(y["errors"] / n, T)
            v[k + a + ".g3/alone"] = y["ratio"]
            if y["kept"] is not None:
                v[k + a + ".kept"] = y["kept"]
            z = pool.setdefault((d, a), [0, 0, 0, 0])
            for i, u in enumerate((q["reference"], q["alone"], y["errors"], y["repairs"] + y["spoils"])):
                z[i] += u
    v["open.ratio.min"], v["open.ratio.max"], v["open.cells"] = min(ratios), max(ratios), len(ratios)
    # W B / P^2 of whole runs (d >= 5, error of the reference at most 30 %) against Eq. (probit) at the measured odds x of the edge and the measured P: keys wb.*
    from statistics import NormalDist
    N, off = NormalDist(), {}
    for name, r in x["fine"].items():
        rec, d, T = name.split("|")[:3]
        P = r["reference"] / r["shots"]
        if int(d) < 5 or not 0 < P <= 0.3:
            continue
        for g in (1, 2, 3):
            lo, hi, m = "%.1f" % (g - .5), "%.1f" % (g + .5), "%.1f" % g
            up, dn = r["worst"][hi] - r["worst"][lo], r["best"][lo] - r["best"][hi]
            if up <= 0 or dn <= 0:
                continue
            z = -N.inv_cdf(P)
            t = math.log(up / dn) / (2 * z)
            y, e = r["worst"][m] * r["best"][m] / r["reference"] ** 2, N.cdf(-z + t) * N.cdf(-z - t) / P ** 2
            off.setdefault(rec, []).append((y, e))
            if rec == "willow":
                k = "wb.d%s.c%s.g%d" % (d, T, g)
                v[k], v[k + ".form"] = y, e
    for rec, q in off.items():
        k = "wb.%s." % {"willow": "large", "dyn": "dynamic", "syc": "2022"}.get(rec, rec.replace(" ", "."))
        v[k + "n"], v[k + "off"], v[k + "min"], v[k + "max"] = len(q), max(abs(a - b) for a, b in q), min(a for a, _ in q), max(a for a, _ in q)
    z = [v["open.d%s.c%s.worst.cycle/ref" % tuple(q.split("|")[1:3])] for q in x["fine"] if q.startswith("willow|")]
    v["open.ratio.cycle.min"], v["open.ratio.cycle.max"] = min(z), max(z)
    kept = []
    for (d, a), (ref, alone, behind, moved) in pool.items():
        k = "open.d%s.all.%s" % (d, a)
        v[k + ".alone"], v[k + ".g3"], v[k + ".g3/alone"] = alone, behind, behind / alone
        if a in ("harmony_rl", "libra_rl"):                                              # the two published decoders that beat the reference at every distance
            v[k + ".kept"], v[k + ".kept.hw"] = (ref - behind) / (ref - alone), 1.96 * math.sqrt(moved) / (ref - alone)
            kept.append(v[k + ".kept"])
    v["open.kept.min"], v["open.kept.max"] = min(kept), max(kept)
    for d in ("3", "5"):                                                                 # by how much an error per cycle falls from one distance to the next, 13 cycles
        e = str(int(d) + 2)
        for a in ("ref", "worst", "best", "harmony_rl", "harmony_rl.g3", "broken_fast", "broken_fast.g3"):
            v["open.lambda.%s%s.%s" % (d, e, a)] = v["open.d%s.c13.%s.cycle" % (d, a)] / v["open.d%s.c13.%s.cycle" % (e, a)]
    rest, shots, worst = [], 0, []
    for name, r in x["pooled"].items():
        rec, d = name.split("|")
        k = "open.%s.d%s." % (rec.replace(" ", "_"), d)
        v[k + "shots"], v[k + "ref"], v[k + "worst/ref"] = r["shots"], r["reference"], r["worst"]["3.0"] / r["reference"]
        for a, q in r["decoders"].items():
            v[k + a + ".g3/alone"] = q["check"]["3.0"]["ratio"]
            if rec != "willow":
                rest.append(q["check"]["3.0"]["ratio"])
        if rec != "willow":
            shots += r["shots"]
            worst.append(v[k + "worst/ref"])
    v["open.rest.min"], v["open.rest.max"], v["open.rest.shots"], v["open.rest.worst.min"], v["open.rest.worst.max"] = min(rest), max(rest), shots, min(worst), max(worst)
    v["open.shots"] = sum(r["shots"] for r in x["pooled"].values())
    ours = ("broken_fast", "broken_accurate", "released")                                 # answers that the check gets from us or as a damaged decoder; the others were deposited with the data
    pub = [q["check"]["3.0"]["ratio"] for r in x["pooled"].values() for a, q in r["decoders"].items() if a not in ours]
    v["open.published.cells"], v["open.published.better"], v["open.published.loss"] = len(pub), sum(y < 1 for y in pub), max(pub) - 1
    for a in ("ref", "harmony_rl"):                                                       # the group that short runs do not predict: error per cycle at 30 cycles over that of its neighbours, d = 5
        near = [v["open.d5.c%d.%s.cycle" % (c, a)] for c in (10, 13, 50) if "open.d5.c%d.%s.cycle" % (c, a) in v]
        v["open.drift." + a] = v["open.d5.c30.%s.cycle" % a] / (sum(near) / len(near))


def ensemble(v):
    """an ensemble of matchings as a second judge, and what a network adds to it (ensemble_read.py, ensemble_law.py)"""
    x = optional("processors", "ensemble_read.json")
    if x:
        for k, r in x["sets"].items():
            for a, y in r["errors"].items():
                v["ens.%s.%s" % (k, a)] = y
            v["ens.%s.members" % k], v["ens.%s.shots" % k] = r["members"], r["shots"]
            v["ens.%s.ensemble/matching" % k] = r["errors"]["ensemble"] / r["errors"]["matching"]
        for t, y in x["tests"].items():
            v["ens." + t], v["ens.%s.lo" % t], v["ens.%s.hi" % t] = y["ratio"]
            v["ens.%s.p" % t], v["ens.%s.before" % t], v["ens.%s.after" % t] = y["p"], y["before"], y["after"]
        for k, net in (("d7_c13", "acc"), ("d5_c13", "acc"), ("d7_c13", "fast"), ("d5_c13", "fast")):
            v["ens.worth.%s.%s" % (net, k)] = x["sets"][k][net]["worth"]
    x = optional("processors", "ensemble_law.json")
    if x:
        for k, y in x["pooled"].items():
            w, g = k.split(" g=")
            v["ens.law.%s.g%s" % (w, g)], v["ens.law.%s.g%s.se" % (w, g)] = y
        at3 = lambda r: [q for q in r["points"] if q["g"] == 3][0]
        a = {k: at3(r["members"][max(r["members"], key=int)])["slope"] for k, r in x["groups"].items()}
        b = {k: at3(r["matching"])["slope"] for k, r in x["groups"].items()}
        e = [r["equal worst"]["ratio"] for r in x["groups"].values()]
        v["ens.slope.min"], v["ens.slope.max"], v["ens.slope.matching.min"], v["ens.slope.matching.max"] = min(a.values()), max(a.values()), min(b.values()), max(b.values())
        v["ens.equal.min"], v["ens.equal.max"], v["ens.shots"] = min(e), max(e), sum(r["matching"]["shots"] for r in x["groups"].values())


def by_place(v):
    """the check with the margin alone, applied to the one bit of a run or place by place (places_margin.py), margin 3 if nothing is said"""
    x = optional("processors", "places_margin.json")
    if not x:
        return
    for d in (5, 7):
        C = [c for c in x["cells"].values() if c["d"] == d]
        for who in ("released", "late", "other"):
            for a, what in (("alone", who), ("bit", who + "|one bit|3"), ("place", who + "|place|3")):
                y = [c[what] / c["reference"] for c in C]
                v["place.d%d.%s.%s.min" % (d, who, a)], v["place.d%d.%s.%s.max" % (d, who, a)] = min(y), max(y)
            r = x["pooled"]["d%d|%s|3" % (d, who)]
            v["place.d%d.%s.ratio" % (d, who)], v["place.d%d.%s.half" % (d, who)], v["place.d%d.%s.lo" % (d, who)], v["place.d%d.%s.hi" % (d, who)] = r["ratio"], r["half"], r["ratio"] - r["half"], r["ratio"] + r["half"]
        y = [c["worst|3"] / c["reference"] for c in C]
        v["place.d%d.worst.min" % d], v["place.d%d.worst.max" % d] = min(y), max(y)
        v["place.d%d.shots" % d] = sum(c["shots"] for c in C)
    for k, c in x["cells"].items():
        for who in ("released", "late", "other"):
            v["place.%s.%s.alone" % (k, who)], v["place.%s.%s.bit" % (k, who)], v["place.%s.%s.place" % (k, who)] = (c[w] / c["reference"] for w in (who, who + "|one bit|3", who + "|place|3"))
    v["place.cycles.max"] = max(c["cycles"] for c in x["cells"].values())
    t = optional("processors", "places_read.json")
    if t:                                                                        # the network as a second opinion, margin 1: places over the bit
        for d, k in ((7, "L3a"), (5, "L3b")):
            v["place.opinion.d%d" % d] = t["tests"][k]["errors"] / t["tests"][k]["against"]


def color_law(v):
    """the square-root law and the check with the margin alone in the colour code (colour_law.py), weights of the shot, margin 3 if nothing is said"""
    x = optional("processors", "colour_law.json")
    if not x:
        return
    c = x["cal"]
    v["clr.groups"], v["clr.shots"], v["clr.wrong"] = len(c["groups"]), sum(r["shots"] for r in c["groups"].values()), sum(r["errors"] for r in c["groups"].values())
    v["clr.record.shots"] = x["shots of the record"]
    for g, q in c["law"].items():
        k = "clr.g" + g
        v[k], v[k + ".se"], v[k + ".edge"], v["clr.off.g" + g] = q["y/sqrt(x)"], q["error"] * math.sqrt(max(1, q["chi2"] / q["dof"])), q["x median"], abs(1 - q["y/sqrt(x)"])
        y = [(e[1][0] ** -2, e[0][0], from_error_rate(r["errors"] / r["shots"], int(n.split(" c")[1]) / 5, math.log(e[2]))) for n, r in c["groups"].items() for e in [r["edge"]["%.1f" % float(g)]] if e]
        assert abs(math.exp(sum(a * b for a, b, _ in y) / sum(a for a, _, _ in y)) - v[k]) < 1e-9
        v[k + ".form"] = math.exp(sum(a * b for a, _, b in y) / sum(a for a, _, _ in y))
    S = c["scores"]
    a, w = S["CL2"][1]["slope from open runs"], S["CL2"][1]["whole runs"]
    y = [q[0] for t, q in a.items() if int(t) >= 5]
    v["clr.slope.min"], v["clr.slope.max"], v["clr.whole.first"], v["clr.whole.last"] = min(y), max(y), w["5"][0], w["29"][0]
    y = [q for t, q in S["CL3"][1].items() if int(t) >= 5]
    v["clr.price.min"], v["clr.price.max"] = min(y), max(y)
    for n, q in S["CL4"][1]["predicted / measured"].items():
        v["clr.pred." + n] = q
    v["clr.pred.off"] = max(abs(q - 1) for q in S["CL4"][1]["predicted / measured"].values())
    for d in ("d5", "d3"):
        for n, q in c["decoders"][d].items():
            k = "clr.%s.%s" % (d, n)
            v[k + ".alone"], v[k + ".behind"], v[k + ".ratio"], v[k + ".hw"] = q["alone"] / q["reference"], q["behind"] / q["reference"], q["ratio"], q["half width"]
            if q["kept"] is not None:
                v[k + ".kept"] = q["kept"]
    y = S["CL6"][1]
    v["clr.lambda.ref"], v["clr.lambda.worst"] = y["factor of the lightest explanation, of the worst decoder, mean over 5 to 29 cycles"]
    v["clr.lambda.falls"], v["clr.lambda.groups"] = y["groups where the worst decoder's error falls"]
    for i, q in enumerate(x["defect"]["d5 X c3"]):
        v["clr.defect.%d.network" % i], v["clr.defect.%d.network.behind" % i], v["clr.defect.%d.ref" % i] = q["network"], q["network behind"], q["reference"]
    y = [q[n] for r in x["defect"].values() for q in r for n in ("reference", "integer_cal", "integer_si", "chromobius_rl", "chromobius_si")]
    v["clr.d5.network.gain"] = 1 - v["clr.d5.network.alone"]
    v["law.off.surface"] = max(v["edge.%s.off.g%d" % (n, g)] for n in ("google24", "google22", "sim") for g in range(1, 6))
    v["law.off.max"] = max([v["clr.off.g%d" % g] for g in range(1, 6)] + [v["edge.%s.off.g%d" % (n, g)] for n in ("google24", "google22") for g in range(1, 6)])
    v["clr.defect.models.min"], v["clr.defect.n"] = min(y), sum(len(r) for r in x["defect"].values())


def processor72(v):
    """the test on data that had played no part: standard circuit on the smaller processor of 2024, 35 samples in time (fourth_processor.py, limits written before);
    the same runs with weights that do not depend on the run (fourth_processor_tables.py); "place" = additive along the run, margin 3 if nothing is said"""
    x, t = optional("processors", "fourth_processor.json"), optional("processors", "fourth_processor_tables.json")
    if not x or not t:
        return
    F, S, C = t["files"], x["scores"], t["conditional"]
    v["p72.groups"], v["p72.samples"], v["p72.shots"], v["p72.errors"] = len(x["groups"]), len(C["by sample"]), C["shots"], C["errors"]
    v["p72.shots3"], v["p72.shots.all"], v["p72.read"], v["p72.lost"] = F["shots d3"], F["shots d3"] + F["shots d5"], F["experiments d3"] + F["experiments d5"], 1050 - F["experiments d3"] - F["experiments d5"]
    v["edge.shots.all"] = v["edge.shots"] + v["p72.shots.all"]
    for name, r in (("p72.", C), ("p72.plain.", t["plain"])):
        for g, (y, e, m) in r["law"].items():
            v["%sg%s" % (name, g)], v["%sg%s.se" % (name, g)], v["%sg%s.edge" % (name, g)], v["%soff.g%s" % (name, g)] = y, e, m, abs(1 - y)
        for X, q in r["at equal x"].items():
            v["%sx%s.W" % (name, X)], v["%sx%s.B" % (name, X)], v["%sx%s.mean" % (name, X)] = q["W/P"], q["B/P"], q["sqrt(WB)/P"]
    for g in "12345":                                                              # the samples scatter more than their own errors say
        y = [r["law"][g] for r in C["by sample"].values()]
        w = [(q[0] / q[1]) ** 2 for q in y]
        m = sum(a * math.log(q[0]) for a, q in zip(w, y)) / sum(w)
        chi = sum(a * (math.log(q[0]) - m) ** 2 for a, q in zip(w, y)) / (len(w) - 1)
        v["p72.g%s.chi" % g], v["p72.g%s.se" % g] = chi, v["p72.g%s.se" % g] * math.sqrt(max(1, chi))
        y = [(e[1][0] ** -2, e[0][0], from_error_rate(r["errors"] / r["shots"], int(n.split(" c")[1]) / 5, math.log(e[2]))) for n, r in x["groups"].items() if " d5 " in n for e in [r["edge"]["%.1f" % float(g)]] if e]
        assert abs(math.exp(sum(a * b for a, b, _ in y) / sum(a for a, _, _ in y)) / v["p72.g" + g] - 1) < 5e-3, (g, math.exp(sum(a * b for a, b, _ in y) / sum(a for a, _, _ in y)), v["p72.g" + g])
        v["p72.g%s.form" % g] = math.exp(sum(a * b for a, _, b in y) / sum(a for a, _, _ in y))
    like = ("edge.google24", "p72", "clr")
    if all("%s.g%d.form" % (n, g) in v for n in like for g in range(1, 6)):                                              # two processors of 2024 and the color code against Eq. (probit), averages of Table tab:edge
        y = {g: max(abs(v["%s.g%d" % (n, g)] / v["%s.g%d.form" % (n, g)] - 1) for n in like) for g in range(1, 6)}
        v["edge.like.off4"], v["edge.like.off5"] = max(y[g] for g in range(1, 5)), y[5]
        for n in ("edge.google22", "edge.ibm"):
            v[n + ".form.off"] = max(abs(v["%s.g%d" % (n, g)] / v["%s.g%d.form" % (n, g)] - 1) for g in range(1, 6))
    box = {"1": (.95, 1.04), "2": (.95, 1.04), "3": (.92, 1.01), "4": (.88, .99)}                                      # limits written down before (fourth_processor.py, Q1)
    for g, (a, b) in box.items():
        v["p72.box.g%s.lo" % g], v["p72.box.g%s.hi" % g] = a, b
        assert a <= v["p72.g" + g] <= b
    v["p72.plain/shot"] = t["plain"]["errors"] / C["errors"]
    v["p72.plain.scatter"] = t["scores"]["Z4"][1][0] / t["scores"]["Z4"][1][1]          # over the samples: spread of ln sqrt(WB)/P over that of half ln(W/B)
    v["p72.plain.bargain.off"] = max(abs(v["p72.plain.x%s.%s" % (X, q)] / v["p72.x%s.%s" % (X, q)] - 1) for X in "49" for q in "WB")
    i3 = t["margins"].index(3.0)
    a, w, p = S["Q2"][1]["slope from open runs"], S["Q2"][1]["whole runs"], S["Q3"][1]
    for T in a:
        v["p72.slope.c" + T], v["p72.slope.c%s.se" % T], v["p72.whole.c" + T], v["p72.worst.c" + T], v["p72.best.c" + T] = a[T][0], a[T][1], w[T][0], p[T], C["by length"][T]["B/P"][i3]
    v["p72.slope.min"], v["p72.slope.max"] = min(q[0] for q in a.values()), max(q[0] for q in a.values())
    v["p72.worst.min"], v["p72.worst.max"] = min(p.values()), max(p.values())
    q = S["Q4"][1]["predicted / measured, all samples"]
    v["p72.pred.worst"], v["p72.pred.best"], v["p72.pred.worst.off"], v["p72.pred.best.off"] = q["worst"], q["best"], abs(q["worst"] - 1), abs(q["best"] - 1)
    v["p72.pred.worst.sample.off"] = max(abs(r[2][0] / r[2][1] - 1) for r in x["long"])
    q = C["by sample"].values()
    for k, y in (("cycle", [r["error per cycle"] for r in q]), ("sample.worst", [r["W/P"][i3] for r in q]), ("sample.best", [r["B/P"][i3] for r in q]), ("sample.slope", [r["slope"][0] for r in q]), ("sample.g3", [r["law"]["3"][0] for r in q])):
        v["p72.%s.min" % k], v["p72.%s.max" % k] = min(y), max(y)
    v["p72.cycle.ratio"] = v["p72.cycle.max"] / v["p72.cycle.min"]
    for T, r in x["distance"].items():
        v["p72.lambda.ref.c" + T], v["p72.lambda.worst.c" + T] = r["factor of the reference"], r["factor of the worst"]
        v["p72.falls.c" + T] = r["samples where the worst decoder's error falls"][0]
    v["p72.lambda.worst.min"], v["p72.lambda.worst.max"] = (f(v["p72.lambda.worst.c" + T] for T in x["distance"]) for f in (min, max))
    for n, r in x["decoders"].items():
        v["p72.dec.%s.ratio" % n], v["p72.dec.%s.alone" % n] = r["ratio"], r["alone"] / r["reference"]
        if r["kept"] is not None:
            v["p72.dec.%s.kept" % n] = r["kept"]
    y = [r["ratio"] for r in x["decoders"].values()]
    v["p72.dec.min"], v["p72.dec.max"], v["p72.dec.n"], v["p72.dec.better"] = min(y), max(y), len(y), sum(z < 1 for z in y)
    v["use.shots"], v["use.cells"], v["use.better"], v["use.loss"] = v["open.shots"] + v["p72.shots"], v["open.published.cells"] + len(y), v["open.published.better"] + v["p72.dec.better"], max(v["open.published.loss"], max(y) - 1)
    v["law.off.surface"] = max([v["law.off.surface"]] + [v["p72.off.g%d" % g] for g in range(1, 6)])
    v["law.off.max"] = max(v["law.off.max"], v["law.off.surface"])


def three(v):
    """W, P, B as three values of one distribution function: the check that only counts (theory/three_values.py)"""
    x = optional("theory", "bound", "three_values.json")
    if x:
        v["three.codes"], v["three.margins"], v["three.above"], v["three.bits"] = x["codes"], x["margins"], x["above"], x["bits at most"]


def edge(v):
    """the check as one more edge of the decoding graph, against two matchings and a margin; its time against ordinary matching of all events (theory/one_edge.py)"""
    x = optional("theory", "one_edge.json")
    if not x:
        return
    v["edge.runs"], v["edge.compared"], v["edge.different"], v["edge.margins"] = x["total"]["runs"], x["total"]["compared"], x["total"]["different"], len(x["margins"])
    v["edge.compared.M"] = x["total"]["compared"] / 1e6
    q = [r for r in x["rows"] if r["d"] >= 7 and r["layers"] <= 101]
    for k in x["rows"][0]["time"]:
        t = sorted(r["time"][k] for r in q)
        v["edge.time." + k], v["edge.time.%s.min" % k], v["edge.time.%s.max" % k] = t[len(t) // 2], t[0], t[-1]
    ends(v, "edge.long", [y for r in x["rows"] if r["layers"] > 900 for y in r["time"].values()])


def live(v):
    """what a decoder says and what its mistakes cost: the final bit, the running answer, the whole correction; simulation (theory/one_row.py, one_row_places.py), then processor (row_device.py)"""
    x = optional("theory", "one_row.json")
    if x:
        y = {(r["d"], r["rounds"]): r["errors"] for r in (optional("theory", "one_row_places.json") or {"rows": []})["rows"]}
        name = {"another run": "other", "wrong table": "table", "correlated matching": "corr", "one round late": "late", "liar": "liar"}
        got = {}
        for r in x["rows"]:
            k, P = "live.d%d.r%d." % (r["d"], r["rounds"]), r["errors"]["reference"][0]
            v[k + "runs"], v[k + "reference"], v[k + "p"] = r["runs"], P, r["p"]
            for long, s in name.items():
                for a, e in zip(("alone", "bit", "run"), r["errors"][long]):
                    v[k + s + "." + a] = e / P
                    got.setdefault(s + "." + a, []).append(e / P)
                e = y.get((r["d"], r["rounds"]), {}).get(long)
                if e:
                    v[k + s + ".place"] = e[1] / P
                    got.setdefault(s + ".place", []).append(e[1] / P)
            a, b, c = r["errors"]["correlated matching"]
            for s, e in (("bit", b), ("run", c)):
                got.setdefault("kept." + s, []).append((P - e) / (P - a))
            for long, s in dict(name, reference="reference").items():
                for a, e in zip(("bit", "run"), r["time"][long]):
                    v[k + "time.%s.%s" % (s, a)] = e
                    got.setdefault("time." + a, []).append(e)
                    got.setdefault("time.%s.%s" % ("long" if r["rounds"] >= 1000 else "short", a), []).append(e)
            if r["errors"]["liar"][1] != r["errors"]["liar"][2]:
                raise SystemExit("one_row.json: the liar does not err equally often behind the two checks: stop")
        for k, z in got.items():
            v["live.%s.min" % k], v["live.%s.max" % k] = min(z), max(z)
        v["live.runs"], v["live.rounds.max"], v["live.step"] = sum(r["runs"] for r in x["rows"]), max(r["rounds"] for r in x["rows"]), x["step"]
    x = optional("processors", "row_device.json")
    if not x:
        return
    c = {}
    for k, r in x["rows"].items():
        e = c.setdefault((k.split("_")[0], int(k.split(":")[2])), {})
        e["runs"], e["reference"] = e.get("runs", 0) + r["runs"], e.get("reference", 0) + r["reference"]
        for who in ("released", "late", "other"):
            e[who] = [a + b for a, b in zip(e.get(who, [0] * 4), r[who])]
    for who in ("released", "late", "other"):
        for i, a in enumerate(("alone", "bit", "run", "place")):
            z = []
            for (d, n), e in sorted(c.items()):
                v["ans.%s.c%d.%s.%s" % (d, n, who, a)] = e[who][i] / e["reference"]
                z.append(e[who][i] / e["reference"])
            v["ans.%s.%s.min" % (who, a)], v["ans.%s.%s.max" % (who, a)] = min(z), max(z)
            v["ans.%s.%s" % (who, a)] = sum(e[who][i] for e in c.values()) / sum(e["reference"] for e in c.values())
    v["ans.runs"], v["ans.cycles.max"] = sum(e["runs"] for e in c.values()), max(n for _, n in c)


def circle(v):
    """what one more qubit is worth, for places of d cycles: the measured curve against the half circle and against Eq. (probit), which knows the error rate alone (place_curve.py; simulated
    experiments and exact odds: one_number.py, half_circle.py): keys circ.*; the same in groups of runs that are alike (one_curve.py): keys curve.*"""
    x, y = optional("processors", "one_number.json"), optional("theory", "bound", "half_circle.json")
    if not x or not y:
        return

    def phi(t):
        return .5 * math.erfc(-t / math.sqrt(2))

    # y / sqrt(x) of all runs of a collection against what Eq. (probit) says from the error rate alone (one_number.py): keys yx.*
    for n, k in (("large", "Google 2024"), ("test", "test"), ("color", "color"), ("2022", "Google 2022"), ("ibm", "IBM")):
        r = x["families"].get(k)
        if r:
            for i in range(5):
                h = "yx.%s.g%d" % (n, i + 1)
                v[h], v[h + ".form"], v[h + ".se"] = r["law"][i], r["law form"][i], r["law.se"][i]
            v["yx.%s.off" % n] = max(abs(a / b - 1) for a, b in zip(r["law"], r["law form"]))
    if all("yx.%s.off" % n in v for n in ("large", "test", "color")):
        v["yx.like.off"] = max(v["yx.%s.off" % n] for n in ("large", "test", "color"))
    F = j("processors", "place_curve.json")
    fam = {"d5": "2024 d5", "d7": "2024 d7", "dyn": "2024 dynamic d5", "hex": "2024 dynamic hexagonal d5", "iswap": "2024 dynamic iswap d5", "walk": "2024 dynamic walking d5", "test": "2024 test d5",
           "color": "2024 color code d5", "2022": "2022 d5", "ibm": "other maker d5"}
    for w in ("conditional", "plain"):
        for n, k in fam.items():
            q = F[w].get(k)
            if not q:
                continue
            h = "circ.%s.%s" % (n, "plain." if w == "plain" else "")
            v[h + "sets"], v[h + "runs"], v[h + "P"], v[h + "P.min"], v[h + "P.max"] = q["sets"], q["runs"], q["P"], q["P of the sets"][0], q["P of the sets"][1]
            for i, p in enumerate(F["p"]):
                a = h + "p%02d" % round(100 * p)
                v[a], v[a + ".se"], v[a + ".form"], v[a + ".over"], v[a + ".over.se"], v[a + ".in"] = q["ratio"][i], q["se"][i], q["form"][i], q["over"][i], q["over.se"][i], 1 - q["ratio"][i]
    surface = ("d5", "d7", "dyn", "test")
    for a, names in (("surface", surface), ("color", ("color",)), ("2022", ("2022",)), ("ibm", ("ibm",)), ("d7", ("d7",))):                  # how far Eq. (probit) is off
        for w, t in (("", ""), ("plain.", "plain.")):
            if "circ.%s.%sp10" % (names[0], w) in v:
                v["circ.off.%s.%sp10" % (a, t)] = max(abs(v["circ.%s.%sp%s.over" % (n, w, p)] - 1) for n in names for p in ("40", "30", "20", "10"))
                v["circ.off.%s.%sp05" % (a, t)] = max(abs(v["circ.%s.%sp05.over" % (n, w)] - 1) for n in names)
    v["circ.runs"], v["circ.nsets"] = sum(v["circ.%s.runs" % n] for n in surface + ("color",)), sum(v["circ.%s.sets" % n] for n in surface + ("color",))
    q = [r["over"][3] - 1 for r in F["samples"]]
    v["circ.samples"], v["circ.samples.in3"], v["circ.samples.max"] = len(q), sum(abs(a) <= .03 for a in q), max(map(abs, q))
    one, half, twice = F["length"]["1"], F["length"]["2"], F["length"]["0.5"]         # places of d, d / 2 and 2 d cycles
    v["circ.length.off"] = max(abs(q[fam[n]][i] / one[fam[n]][i] - 1) for q in (half, twice) for n in surface + ("color",) for i in range(4))
    v["circ.length.off.2022"] = max(abs(q[fam["2022"]][i] / one[fam["2022"]][i] - 1) for q in (half, twice) for i in range(4))
    C = optional("processors", "one_curve.json")
    if C:
        names = {"2024 d7": "d7", "2024 d5": "d5", "dynamic d5": "dyn", "test d5": "test", "color d5": "color", "2022 d5": "2022", "other maker d5": "ibm"}
        for k, r in C["machines"].items():
            for what, t in (("one group", "one"), ("groups", "like")):
                q, h = r[what], "curve.%s.%s." % (names[k], t)
                v[h + "out"], v[h + "P.min"], v[h + "P.max"], v[h + "n"] = q["left out"], q["P"][0], q["P"][1], q["n"]
                for i, p in enumerate(C["p"]):
                    v[h + "p%d" % round(100 * p)], v[h + "p%d.se" % round(100 * p)] = q["over the closed form"][i], q["over the closed form, se"][i]
                v[h + "off"] = max(abs(a - 1) for a in q["over the closed form"])
        v["curve.runs"], v["curve.groups"] = sum(r["runs"] for r in C["machines"].values()), C["groups"]
        v["curve.like.off"] = max(v["curve.%s.like.off" % n] for n in names.values())
        v["curve.like.P.min"], v["curve.like.P.max"] = min(v["curve.%s.like.P.min" % n] for n in names.values()), max(v["curve.%s.like.P.max" % n] for n in names.values())
        v["curve.like.n"] = sum(v["curve.%s.like.n" % n] for n in names.values())
        q = [(z["errors"], z["curve"][3] / z["closed"][3] - 1) for r in C["machines"].values() for z in r["groups"]["points"]]      # the points of Fig. 4(b) one by one, p = 0.1
        many, few = [x for e, x in q if e > 5000], [x for e, x in q if e <= 5000]
        v["curve.point.n"], v["curve.point.many.low"], v["curve.point.many.high"], v["curve.point.few.high"] = len(q), -min(many), max(many), max(few)
    c = [r for r in x["counted"] if r["d"] >= 9 and r["p"] >= .003]
    v["circ.counted"], v["circ.counted.off"] = len(c), max(abs(a / b - 1) for r in c for a, b in zip(r["ratio"][:4], r["form"][:4]))
    v["circ.counted.P.min.e4"], v["circ.counted.P.max"] = 1e4 * min(r["P"] for r in c), max(r["P"] for r in c)
    r = [q for r in x["strips"] if r["d"] == 81 for q in r["values"] if q[0] <= 4]
    v["circ.strips"], v["circ.strips.off"] = len(r), max(abs(q[3] - 1) for q in r)
    e = [q for r in x["exact"] if r["code"] == "surface" and r["d"] == 13 and r["p"] == .05 for q in r["values"]]
    v["circ.exact.off"] = max(abs(q[1] / q[2] - 1) for q in e)
    e = [abs(q[1] / q[2] - 1) for r in x["exact"] if r["d"] <= 9 for q in r["values"] if q[0] <= 2.2]
    v["circ.small.off"] = max(e + [abs(a / b - 1) for r in x["counted"] if r not in c for a, b in zip(r["ratio"][:4], r["form"][:4])])
    for n in (3, 9):                                                           # the closed form over the half circle at p = 0.1
        lo, hi = 0.0, 40.0
        for _ in range(100):
            z = (lo + hi) / 2
            lo, hi = (z, hi) if phi(-z) > 10. ** -n else (lo, z)
        u = math.log(9)
        v["form.p10.P%d" % n] = 1 - (.9 * phi(-z - u / (2 * z)) + .1 * phi(-z + u / (2 * z))) / 10. ** -n / .6
    r = y["growth"]
    long_ = [q for k, q in r.items() if int(k) >= 31]
    v["circ.rep.long"], v["circ.rep.long.out"] = sum(q["of"] for q in long_), sum(q["outside"] + q["below the closed form"] for q in long_)
    u = optional("processors", "half_circle_plain.json")
    if u:
        for n, k in (("d7", "Google 2024, d=7"), ("d5", "Google 2024, d=5"), ("2022", "Google 2022, d=5"), ("ibm", "IBM, d=5")):
            q = u["families"][k]
            v["two.%s.errors" % n], v["two.%s.sets" % n] = q["plain"]["errors"] / q["conditional"]["errors"], q["sets"]
    m, w = optional("processors", "run_to_run.json"), optional("processors", "uneven_runs.json")
    if m and w:
        for n, k in (("ibm", "other maker d=5"), ("ibm3", "other maker d=3"), ("2024.d5", "Google 2024 d=5"), ("2024.d7", "Google 2024 d=7"), ("test", "test d=5"), ("2022", "Google 2022 d=5"),
                     ("walking", "walking d=5"), ("hexagonal", "hexagonal d=5"), ("iswap", "iswap d=5")):
            v["even.%s.scatter" % n] = m[k]["scatter"]
            for t, a in zip(m[k]["cycles"], m[k]["quotient"]):
                v["even.%s.c%d" % (n, t)] = a
        v["even.good.min"], v["even.good.max"] = (g(v["even.%s.scatter" % n] for n in ("2024.d5", "2024.d7", "test", "2022", "walking", "hexagonal", "iswap")) for g in (min, max))
        for s_, q in w["scatter"].items():
            k = "uneven.s%s" % s_.replace("0.", "")
            v[k + ".read"], v[k + ".P5"] = q["scatter read"], q["P"][0]
            for i, p in enumerate(w["p"]):
                v[k + ".p%02d" % round(100 * p)], v[k + ".p%02d.se" % round(100 * p)] = q["ratio"][i], q["error"][i]
        v["uneven.runs"], v["uneven.noise"] = w["runs"], w["noise"]
    v["plus.codes"], v["plus.differences"] = y["one more bit"]["codes"], y["one more bit"]["differences"]


def known(v):
    """the public failing sets of the two released networks behind the check (processors/known_failures.json): keys known.*"""
    x = json.load(open(os.path.join(ROOT, "processors", "known_failures.json"), encoding="utf-8"))
    v["known.sets"], v["known.margin"], v["known.margin.equal"] = x["total"]["sets"], x["margin"], x["margin with equal weights"]
    v["known.equal"] = x["total"]["equal"]
    for p in ("0.001", "0.002", "0.003", "0.006"):
        v["known.p" + p], v["known.alone.p" + p] = x["total"]["noise " + p], x["total"]["noise %s, matching alone" % p]
    v["known.d.min"], v["known.d.max"] = min(r["d"] for r in x["rows"]), max(r["d"] for r in x["rows"])
    v["known.faults.min"], v["known.faults.max"] = min(r["faults"][0] for r in x["rows"]), max(r["faults"][1] for r in x["rows"])


def rare(v):
    """the limit of low noise for whole square codes (theory/bound/low_noise.json and low_noise_test.json): keys rare.*"""
    x, y = (json.load(open(os.path.join(ROOT, "theory", "bound", f), encoding="utf-8")) for f in ("low_noise.json", "low_noise_test.json"))
    v["rare.tests"], v["rare.compared"], v["rare.test.off"] = y["codes"], y["cases"], y["largest relative difference"]
    b = list(y["borders"].values())
    assert all(q["largest gain"] < q["z"] * q["smallest loss one step away"] and q["largest sum over the next fault / inside"] < 1 for q in b)
    v["rare.drift.row"], v["rare.drift.layer"] = (max(abs(q[k]) for q in b) for k in ("drift in rows, steps per fault", "drift in layers per fault"))
    v["rare.gain"] = max(q["largest gain"] for q in b)
    v["rare.loss"] = min(q["smallest loss one step away"] for q in b)
    lim = x["limits"]
    v["rare.inverse"], v["rare.inverse.flips"] = (1 / lim[k]["factor"] for k in ("circuit noise", "bit flips"))
    v["rare.var.circuit"], v["rare.var.flips"] = lim["circuit noise"]["variance of a gap"], lim["bit flips"]["variance of a gap"]
    for r in x["rows"]:
        k = "rare.%s.d%d." % ({"bit flips": "flips", "A": "A", "B": "B" + r["basis"]}[r["circuit"]], r["d"])
        s2 = v["rare.var.flips" if r["circuit"] == "bit flips" else "rare.var.circuit"]
        kap = 2.0 if r["circuit"] == "bit flips" else x["borders"][("A X" if r["circuit"] == "A" else "B " + r["basis"])]["kappa"] / 15              # inside a large code, per p
        f, a = kap / lim["bit flips" if r["circuit"] == "bit flips" else "circuit noise"]["factor"], r["m_(k-1) / m_k, m_k / m_(k+1)"]
        v[k + "liar"], v[k + "best"] = f * a[0], 1 / (f * a[1])                                                                                      # (p/rho) W/P and (rho/p) B/P, j = 1
        for j, q in enumerate(r["WB/P^2"], 1):
            v[k + "j%d" % j], v[k + "bell%d" % j] = q, math.exp(-8 * j * j / (s2 * r["d"]))
    for d, q in x["bit flips, infinitely wide"].items():
        v["rare.wide.d%s.j1" % d] = q[0]


def shapes(v):
    """the even part h of the law of the doubts, computed (processors/exact_shape.json) and counted (doubt_shape.json): keys shape.*, seen.*"""
    x = json.load(open(os.path.join(ROOT, "processors", "exact_shape.json"), encoding="utf-8"))
    ends = {}
    for r in x["points"]:
        h = r["h"]
        if r["code"] == "strip":
            k = "shape.strip.d%d." % r["d"]
            a = ends.setdefault(k, [])
            a += h
            continue
        k = "shape.%s.d%d.p%g.%s." % (r["code"], r["d"], 100 * r["p"], "equal" if r["equal rates"] else "rand")
        v[k + "draws"], v[k + "curve"], v[k + "curve3"] = r["draws"], r["curve off"], r["curve off, up to e^3"]
        if h[0] is not None:
            v[k + "min"], v[k + "max"], v[k + "last"], v[k + "max/min"] = min(h), max(h), h[-1], max(h) / max(min(h), 1e-9)
    for k, a in ends.items():
        v[k + "min"], v[k + "max"], v[k + "off"] = min(a), max(a), max(abs(q - 1) for q in a)
    for r in json.load(open(os.path.join(ROOT, "processors", "doubt_shape.json"), encoding="utf-8")):
        k = "seen.%s.d%d." % (r["record"].replace(" ", "_"), r["d"])
        v[k + "a"], v[k + "P"], v[k + "z"] = r["slope"], r["P of a place"], r["z"]
        v[k + "off"] = max(abs(b) for a, b in zip(r["x"], r["off the bell"]) if a <= 4)
        v[k + "half"] = next((a for a, b in zip(r["x"], r["h"]) if b < .5), 0.0)
        q = r["margin 3"]
        v[k + "liar"], v[k + "oracle"], v[k + "liar.form"], v[k + "oracle.form"], v[k + "odds"] = q["W/P"], q["P/B"], q["W/P, closed form"], q["P/B, closed form"], q["odds at the edge"]
        if r["d"] >= 5:
            e = "seen.liar.off.%s" % ("ibm" if r["record"] == "other maker" else "one")
            v[e] = max(v.get(e, 0), abs(q["W/P"] / q["W/P, closed form"] - 1))


def concave(v):
    """distance of ln F from a concave function (processors/concavity.json): keys conc.CODE.dD.pP.(rand|equal).(median|largest|all)[3], conc.strip.*, conc.dev.*"""
    x = json.load(open(os.path.join(ROOT, "processors", "concavity.json"), encoding="utf-8"))
    assert min(x["test"]["overlap / best path"], x["test"]["sum over paths / overlap"]) >= 1
    for r in x["kink"]:
        v["conc.kink.p%g" % (100 * r["p"])], v["conc.kink.p%g.best" % (100 * r["p"])], v["conc.kink.p%g.nu" % (100 * r["p"])] = r["delta at x/w"]["0.7"], r["delta"], r["nu"]
        v["conc.kink.p%g.x08" % (100 * r["p"])] = r["delta at x/w"]["0.8"]
    x = x["points"]
    dev = {}
    for r in x:
        if r["code"] == "processor":
            dev.setdefault(r["d"], []).append(r["eps"]["4"])
            continue
        if r["code"] == "strip":
            k = "conc.strip.d%d.max" % r["d"]
            v[k] = max(v.get(k, 0.0), r["eps"]["6"])
            continue
        k = "conc.%s.d%d.p%g.%s." % (r["code"], r["d"], 100 * r["p"], "equal" if r["equal rates"] else "rand")
        for t, s in (("6", ""), ("3", "3")):
            v[k + "median" + s], v[k + "largest" + s], v[k + "all" + s] = r["eps"][t]["median"], r["eps"][t]["largest"], r["eps"][t]["mean code"]
    for d, e in dev.items():
        v["conc.dev.d%d.sets" % d], v["conc.dev.d%d.eps" % d], v["conc.dev.d%d.noise" % d] = len(e), max(q["eps"] for q in e), max(q["noise"] for q in e)


def bargain(v):
    """what the margin buys and what it risks, in rows of distance; from which distance on the bound of Theorem 6 says something (T = d layers, g = 3): keys bargain.*, thr.first.*"""
    if "open.lambda.57.ref" not in v or "thr.stim.p0.25.r" not in v:
        return
    row = lambda a, b: 2 * math.log(a / b) / math.log(v["open.lambda.57.ref"])
    r13, r50 = v["open.d7.c13.ref"], v["open.d7.c50.ref"]
    gain = [row(r13, v["open.d7.c13.harmony_rl.g3"]), row(r50, v["open.d7.c50.libra_rl.g3"])]
    risk = [row(v["open.d7.c13.worst"], r13), row(v["open.d7.c50.worst"], r50)]
    v["bargain.gain.min"], v["bargain.gain.max"], v["bargain.risk.min"], v["bargain.risk.max"] = min(gain), max(gain), min(risk), max(risk)
    v["bargain.left.min"], v["bargain.left.max"] = sorted((r13 / v["open.d7.c13.best"], r50 / v["open.d7.c50.best"]))
    v["bargain.removed.max"] = 1 - v["open.d7.c50.best"] / r50
    v["bargain.today.max"] = max(1 - v["open.d7.c13.harmony_rl.g3"] / r13, 1 - v["open.d7.c50.libra_rl.g3"] / r50)
    y = [1 - v["open.d%d.c%d.best" % (d, c)] / v["open.d%d.c%d.ref" % (d, c)] for d in (5, 7) for c in (10, 13, 30, 50, 70) if "open.d%d.c%d.best" % (d, c) in v]
    v["bargain.removed.lo"], v["bargain.removed.hi"], v["bargain.removed.n"] = min(y), max(y), len(y)                                               # over all experiments with d = 5 and 7
    if "live.d9.r50.corr.bit" in v:                                               # the same in simulation, where the check uses one kind of detectors and the decoder both; per round
        e = lambda P: .5 * (1 - (1 - 2 * P) ** (1 / 50))                                                                                             # noqa: E731
        P7, P9 = (v["live.d%d.r50.reference" % d] / v["live.d%d.r50.runs" % d] for d in (7, 9))
        lam = e(P7) / e(P9)
        rows = lambda x: 2 * abs(math.log(e(x * P9) / e(P9))) / math.log(lam)                                                                        # noqa: E731
        v["bargain.sim.lambda"], v["bargain.sim.gain"], v["bargain.sim.alone"], v["bargain.sim.risk"] = lam, rows(v["live.d9.r50.corr.bit"]), rows(v["live.d9.r50.corr.alone"]), rows(v["live.d9.r50.liar.bit"])
    for p, r in (("0.25", v["thr.stim.p0.25.r"]), ("0.2", v["thr.ours.p0.2.r"]), ("0.15", v["thr.ours.p0.15.r"]), ("0.1", v["thr.ours.p0.1.r"])):
        for g in (0, 3):
            v["thr.first.p%s.g%d" % (p, g)] = next(d for d in range(3, 2001, 2) if .5 * math.exp(.4 * g) * d * (d + 1) / 2 * r ** (d - 2) < 1)
        v["thr.round.p%s.g3" % p] = next(d for d in range(3, 2001, 2) if .5 * math.exp(1.2) * (d + 1) / 2 * r ** (d - 2) < 1e-12)          # per round


def networks(v):
    """networks trained on data of the processors behind the check with margin 3 (processors/trained_behind.json): keys net.(2024|other|sim).KIND.dD.(cT)"""
    x = optional("processors", "trained_behind.json")
    if not x:
        return
    v["tr.published"], v["tr.exact"], v["tr.apart"] = (x["published"][k] for k in ("counts", "the same", "largest difference"))
    for k, r in x["groups"].items():
        rec, kind, d, T = k.split("|")
        q = r["g"]["3.0"]
        p = "net.%s.%s.d%s%s." % (rec, kind, d, "" if T == "all" else ".c" + T)
        v[p + "runs"], v[p + "nets"], v[p + "alone"], v[p + "ref"], v[p + "distinct"] = r["runs"], r["networks"], r["network"], r["reference"], r["distinct"]
        v[p + "behind"], v[p + "worst"], v[p + "best"], v[p + "u"], v[p + "u.ref"] = q["behind"], q["worst"], q["best"], q["u"], q["u.reference"]
        v[p + "alone/ref"], v[p + "alone/ref.pm"], v[p + "behind/ref"], v[p + "behind/ref.pm"], v[p + "behind/alone"], v[p + "behind/alone.pm"] = \
            r["network/reference"], r["network/reference.pm"], q["/reference"], q["/reference.pm"], q["/network"], q["/network.pm"]
        v[p + "gain"], v[p + "gain.alone"] = 1 - q["/reference"], 1 - q["/network"]
        v[p + "behind.extra"] = q["/reference"] - 1
        for g in ("1.5", "2.0"):
            v[p + "g%s" % g] = r["g"][g]["/reference"]


def like(v):
    """the law among runs with about the same number of faults (processors/like_runs.json): keys like.MACHINE.dD.(all|cT).nGROUPS.pP, measured over Eq. (probit) for the group's own error rate"""
    x = optional("processors", "like_runs.json")
    if not x:
        return
    for m, r in x["machines"].items():
        n, d = m.split("|")
        k = "like.%s.d%s." % (n.replace("other maker", "ibm").replace("simulation, 0.45", "uneven").replace("simulation, 0", "even"), d)
        for T, q in r["curve"].items():
            t = k + (T if T == "all" else "c" + T) + "."
            for g in ("1", "4", "8", "16"):
                if g in q:
                    v[t + "n%s.out" % g] = q[g]["left out"]
                    for p, y in zip(x["p"], q[g]["ratio"]):
                        v[t + "n%s.p%d" % (g, round(100 * p))] = y
        y = [q["all-knowing"] for T, q in (r.get("two numbers") or {}).items()]
        if y:
            v[k + "two.min"], v[k + "two.max"], v[k + "two.gain"], v[k + "two.less"] = min(y), max(y), 1 - min(y), 1 - max(y)
    v["like.even.raise"] = max(v["like.even.d5.all.n8.p%d" % p] / v["like.even.d5.all.n1.p%d" % p] - 1 for p in (40, 30, 20, 10))


def slanted(v):
    """what the ratio y / sqrt x would be if h fell as exp(-x/4), at the odds of the announced test: keys flat.quarter.gN, flat.quarter.left (h at the largest of these margins)"""
    for g in range(1, 6):
        if "p72.g%d.edge" % g in v:
            x = math.log(v["p72.g%d.edge" % g])
            v["flat.quarter.g%d" % g] = 3 * (math.exp(x / 4) - 1) / (1 - math.exp(-3 * x / 4)) / math.exp(x / 2)
            v["flat.quarter.left.g%d" % g] = math.exp(-x / 4)
            v["flat.root.g%d" % g] = math.exp(x / 2)


def one_sample(v):
    """the 35 samples in time one by one (processors/one_sample.json): keys sample.odd.* (the one that departs), sample.rest.* (the others)"""
    x = optional("processors", "one_sample.json")
    if not x:
        return
    i = x["p"].index(.1)
    S = sorted(x["samples"], key=lambda r: r["n1"]["over"][i])
    a, rest = S[0], S[1:]
    v["sample.n"], v["sample.corr"] = len(S), x["correlation of the scatter with the quotient at p = 0.1"]
    v["sample.odd.P"], v["sample.odd.scatter"], v["sample.odd.one"], v["sample.odd.off"], v["sample.odd.like"], v["sample.odd.like.se"] = a["n1"]["P"], a["scatter"], a["n1"]["over"][i], 1 - a["n1"]["over"][i], a["n8"]["over"][i], a["n8"]["se"][i]
    v["sample.rest.scatter"], v["sample.rest.one.min"], v["sample.rest.one.max"] = max(r["scatter"] for r in rest), min(r["n1"]["over"][i] for r in rest), max(r["n1"]["over"][i] for r in rest)
    v["sample.rest.off"] = max(abs(r["n1"]["over"][i] - 1) for r in rest)
    v["sample.like.min"], v["sample.like.max"] = min(r["n8"]["over"][i] for r in S), max(r["n8"]["over"][i] for r in S)
    v["sample.odd.largest"] = int(a["scatter"] == max(r["scatter"] for r in S))


def many_draws(v):
    """exact odds, many draws of the error rates (processors/exact_read.json): keys draws.CODE.dD.pP.(rand|equal).*"""
    p = os.path.join(ROOT, "processors", "exact_read.json")
    if not os.path.exists(p):
        return
    x = json.load(open(p, encoding="utf-8"))
    n = 0
    for r in x["points"]:
        k = "draws.%s.d%d.p%g.%s." % (r["code"], r["d"], 100 * r["p"], "rand" if r["spread"] else "equal")
        n += r["draws"] if r["spread"] else 0
        v[k + "n"], v[k + "P"] = r["draws"], r["P"]
        for i, g in enumerate(r["margins"]):
            for a in ("W", "B", "WB"):
                v[k + "%s.g%g" % (a, g)], v[k + "%s.g%g.max" % (a, g)] = r[a][i], r[a + ".max"][i]
                v[k + "%s.g%g.se" % (a, g)] = r[a + ".se"][i]
        for a in ("off", "off.W", "off.B"):
            v[k + a + ".median"], v[k + a + ".max"] = r[a + ".median"], r[a + ".max"]
    v["draws.n"] = n


def seven_tables(v):
    """the same runs checked with seven tables of fault probabilities (beliefs_read.json, half_circle_tables.json, tables_curve.json): keys tab.(d5|d7).TABLE.*"""
    p, q = (os.path.join(ROOT, "processors", f) for f in ("beliefs_read.json", "half_circle_tables.json"))
    if not (os.path.exists(p) and os.path.exists(q)):
        return
    x, c = json.load(open(p, encoding="utf-8")), json.load(open(q, encoding="utf-8"))
    for name, d in (("smaller d5", "d5"), ("larger d7", "d7")):
        if name not in x["sets"]:
            continue
        S, C = x["sets"][name], c["sets"][name]
        Q = j("processors", "tables_curve.json")["sets"][name]                  # places of d cycles, as everywhere
        k0 = "tab.%s." % d
        v[k0 + "groups"], v[k0 + "n"], v[k0 + "runs"] = S["groups"], len(S["tables"]), S["tables"]["rl"]["runs"]
        off = {i: [] for i in (1, 2, 3, 4)}
        prog = []
        for t, r in S["tables"].items():
            k = k0 + t + "."
            v[k + "errors"], v[k + "factor"] = r["errors"], r["errors over rl"]
            if t != "one":
                for y in ("4", "9"):
                    z = r["x=" + y]
                    v[k + "x%s.mean" % y], v[k + "x%s.mean.se" % y], v[k + "x%s.root" % y], v[k + "x%s.root.se" % y] = z["sqrt(WB)/P"], z["se"], z["y/sqrt(x)"], z["se y/sqrt(x)"]
                    v[k + "x%s.W" % y], v[k + "x%s.B" % y] = z["W/P"], z["B/P"]
                    prog.append(abs(z["sqrt(WB)/P"] / S["tables"]["rl"]["x=" + y]["sqrt(WB)/P"] - 1))
            else:
                for g in (1, 2):
                    v[k + "mean.g%d" % g], v[k + "odds.g%d" % g] = r["g=%d" % g]["sqrt(WB)/P"], r["g=%d" % g]["x"]
            if t in Q:
                for i, p0 in enumerate(c["p"]):
                    u = "p%g" % (100 * p0)
                    v[k + "circle." + u], v[k + "circle.%s.se" % u], v[k + "form." + u], v[k + "form.%s.se" % u] = Q[t]["ratio"][i], Q[t]["se"][i], Q[t]["over"][i], Q[t]["over.se"][i]
                    if i in off:
                        off[i].append((abs(Q[t]["over"][i] - 1), t))
            elif t == "one":
                for i, p0 in enumerate(c["p"]):
                    v[k + "circle.p%g" % (100 * p0)], v[k + "circle.p%g.se" % (100 * p0)] = C[t]["ratio"][i], C[t]["error"][i]
        for i, o in off.items():
            if o:
                v[k0 + "off.p%g" % (100 * c["p"][i])], v[k0 + "off.mild.p%g" % (100 * c["p"][i])] = max(a for a, _t in o), max(a for a, t in o if t != "x16")
        fac = [r["errors over rl"] for t, r in S["tables"].items() if t != "one"]
        v[k0 + "factor.max"], v[k0 + "factor.max.all"] = max(fac), max(r["errors over rl"] for r in S["tables"].values())
        v[k0 + "mean.off"] = max(prog)


def ladders(v):
    """whole square codes far below counting (ladder_read.json, half_circle_ladder.json): keys lad.(ours|stim).dD.pP.*"""
    p, q = (os.path.join(ROOT, "processors", f) for f in ("ladder_read.json", "half_circle_ladder.json"))
    if not (os.path.exists(p) and os.path.exists(q)):
        return
    x, c = json.load(open(p, encoding="utf-8")), json.load(open(q, encoding="utf-8"))
    P = x["points"]
    v["lad.n"], v["lad.P.min"] = len(P), min(r["P"] for r in P)
    v["lad.P.min.e"] = -math.floor(math.log10(v["lad.P.min"]))
    v["lad.P.min.m"] = v["lad.P.min"] * 10.0 ** v["lad.P.min.e"]
    for r in P:
        k = "lad.%s.d%d.p%g." % (r["code"], r["d"], 100 * r["p"])
        v[k + "P"], v[k + "P.se"], v[k + "a"], v[k + "a.se"], v[k + "var"] = r["P"], r["P"] * r["se"]["lnP"], r["a"], r["se"]["a"], r["var"]
        for i, g in enumerate(r["margins"]):
            for a in ("W", "B", "mean", "root"):
                v[k + "%s.g%g" % (a, g)], v[k + "%s.g%g.se" % (a, g)] = r[a][i], r["se"][a][i]
        for g, z in r.get("bound", {}).items():
            v[k + "sum.g" + g], v[k + "over.g" + g] = z
    for r in c["points"]:
        k = "lad.%s.d%d.p%g." % (r["code"], r["d"], 100 * r["p"])
        for i, p0 in enumerate(c["p"]):
            v[k + "circle.p%g" % (100 * p0)], v[k + "circle.p%g.se" % (100 * p0)], v[k + "form.p%g" % (100 * p0)] = r["ratio"][i], r["error"][i], r["ratio"][i] / r["form"][i]
    big = [r for r in P if r["d"] >= 9]
    for g in (1.0, 2.0, 3.0, 4.0) if big else ():
        for a in ("root", "mean"):
            y = [r[a][r["margins"].index(g)] for r in big]
            v["lad.%s.g%g.min" % (a, g)], v["lad.%s.g%g.max" % (a, g)] = min(y), max(y)
    over = {(r["d"], r["p"]): r["bound"]["3"][1] for r in P if "3" in r.get("bound", {})}
    if over:
        v["lad.over.min"], v["lad.over.max"], v["lad.over.n"] = min(over.values()), max(over.values()), len(over)
    # the closed form and the half circle, over the points of a kind
    pp = c["p"]
    for name, ok in (("low", lambda r: r["d"] >= 13 and r["p"] <= .0015), ("d13", lambda r: r["d"] >= 13), ("d9", lambda r: r["d"] >= 9)):
        R = [r for r in c["points"] if ok(r)]
        v["lad.%s.n" % name] = len(R)
        v["lad.%s.circle.off" % name] = max(abs(r["ratio"][i] - 1) for r in R for i in range(len(pp)))
        v["lad.%s.form.off" % name] = max(abs(r["ratio"][i] / r["form"][i] - 1) for r in R for i, p0 in enumerate(pp) if p0 >= .1)
        v["lad.%s.P.max" % name], v["lad.%s.P.min" % name] = max(r["P"] for r in R), min(r["P"] for r in R)
    R = [r for r in P if r["d"] >= 13]
    for g in (1.0, 2.0, 3.0, 4.0):
        y = [r["mean"][r["margins"].index(g)] for r in R]
        v["lad.d13.mean.g%g.off" % g] = max(abs(q - 1) for q in y)
    # the same errors, counted: circuit A, the same weights, T = d (bound_read.json)
    at, z = {(r["p"], r["d"]): r for r in P if r["code"] == "ours"}, []
    for r in j("processors", "bound_read.json")["points"]:
        q = at.get((r["p"], r["d"]))
        if q and r["basis"] == "X" and r["T"] == r["d"]:
            for g in ("1.0", "2.0", "3.0"):
                n, i = r["worst"][g], q["margins"].index(float(g))
                a = q["W.whole"][i] * q["P"]
                z.append((a - n / r["shots"]) / math.hypot(a * math.hypot(q["se"]["lnP"], q["se"]["W"][i] / q["W"][i]), math.sqrt(max(n, 1)) / r["shots"]))
    v["lad.check.n"], v["lad.check.max"], v["lad.check.square"] = len(z), max(map(abs, z)), sum(q * q for q in z) / len(z)
    # the worst decoder per round at the margin 3, circuit A
    for r in P:
        if r["code"] == "ours":
            y = r["W.whole"][r["margins"].index(3.0)] * r["P"] / r["T"]
            k = "lad.ours.d%d.p%g.worst" % (r["d"], 100 * r["p"])
            v[k] = y
            v[k + ".e"] = -math.floor(math.log10(y))
            v[k + ".m"] = y * 10.0 ** v[k + ".e"]
    # by what factor the worst decoder and the proven sum fall for each unit of distance, from d = 13 on
    for p in sorted({r["p"] for r in P if r["code"] == "ours"}):
        q = {r["d"]: r for r in P if r["code"] == "ours" and r["p"] == p and r["bound"].get("3", [None, None])[1]}
        a, b = 13, max(q, default=0)
        if a in q and b > a:
            w = lambda d: v["lad.ours.d%d.p%g.worst" % (d, 100 * p)]                                                     # noqa: E731
            v["lad.ours.p%g.pace.d" % (100 * p)] = b
            v["lad.ours.p%g.pace.worst" % (100 * p)] = (w(a) / w(b)) ** (1.0 / (b - a))
            v["lad.ours.p%g.pace.sum" % (100 * p)] = (w(a) * q[a]["bound"]["3"][1] / (w(b) * q[b]["bound"]["3"][1])) ** (1.0 / (b - a))
    # guess LD1 of the log, entry 294: the comparisons and those outside of their limits, first 46 experiments
    q = [r for r in P if r["d"] >= 9 and (r["code"], r["p"], r["d"]) not in {("ours", .001, 19), ("ours", .001, 23), ("ours", .0005, 15), ("ours", .0005, 17)}]
    z = [lo <= r["root"][r["margins"].index(g)] <= hi for r in q for g, lo, hi in ((1.0, .9, 1.1), (2.0, .9, 1.1), (3.0, .9, 1.1), (4.0, .88, 1.15))]
    v["lad.root.n"], v["lad.root.out"] = len(z), len(z) - sum(z)
    v["lad.sets.min"], v["lad.sets.max"] = min(r["sets"] for r in P) / 1e6, max(r["sets"] for r in P) / 1e6                 # sampled sets of faults of one experiment, millions
    v["lad.groups.min"], v["lad.groups.max"] = min(r["groups"] for r in P), max(r["groups"] for r in P)
    # the quotient y / sqrt(x) of the processor tables, circuit by circuit (d >= 9, g = 1 to 3): mean, how many below one, chi^2 per value against one
    for code in ("ours", "stim"):
        z = [(r["root"][r["margins"].index(g)], r["se"]["root"][r["margins"].index(g)]) for r in P if r["code"] == code and r["d"] >= 9 for g in (1.0, 2.0, 3.0)]
        if z:
            v["lad.root.%s.n" % code], v["lad.root.%s.mean" % code] = len(z), sum(a for a, _ in z) / len(z)
            v["lad.root.%s.below" % code], v["lad.root.%s.chi2" % code] = sum(a < 1 for a, _ in z), sum(((a - 1) / e) ** 2 for a, e in z) / len(z)
            v["lad.root.%s.mean.off" % code] = 1 - v["lad.root.%s.mean" % code]
            z = [r["root"][r["margins"].index(g)] for r in P if r["code"] == code and r["d"] >= 13 for g in (1.0, 2.0, 3.0)]
            v["lad.root.%s.d13.mean" % code] = sum(z) / len(z)
    f = os.path.join(ROOT, "processors", "ladder_window.json")
    if os.path.exists(f):
        w = json.load(open(f, encoding="utf-8"))
        for r in w["points"]:
            k = "win.%s.d%d.p%g." % (r["code"], r["d"], 100 * r["p"])
            v[k + "eps"], v[k + "half"], v[k + "delta"], v[k + "delta.se"] = r["eps"][1], r["eps.half"][1], r["fit"][3], r["fit.se"][3]
            for a, x, e in zip(("quarter", "half.d", "full"), r["odds"], r["odds.se"]):
                v[k + "odds." + a], v[k + "odds.%s.se" % a] = x, e
        for name, ok in (("d5", lambda r: r["d"] == 5), ("d17", lambda r: r["d"] == 17 and r["p"] >= .001), ("far", lambda r: r["d"] >= 17)):
            for code in ("ours", "stim"):
                q = [r for r in w["points"] if r["code"] == code and ok(r)]
                v["win.%s.%s.eps.min" % (code, name)], v["win.%s.%s.eps.max" % (code, name)] = min(r["eps"][1] for r in q), max(r["eps"][1] for r in q)
        q = [r for r in w["points"] if r["d"] >= 17]
        v["win.far.eps.se.min"], v["win.far.eps.se.max"] = min(r["eps.se"][1] for r in q), max(r["eps.se"][1] for r in q)
        v["win.far.eps.sigma"] = max(r["eps"][1] / r["eps.se"][1] for r in q)
        v["win.far.eps.min"], v["win.far.eps.max"] = min(r["eps"][1] for r in q), max(r["eps"][1] for r in q)
        v["win.far.n"], v["win.far.delta"] = len(q), max(abs(r["fit"][3]) for r in q)
        v["win.far.delta.se.min"], v["win.far.delta.se.max"] = min(r["fit.se"][3] for r in q), max(r["fit.se"][3] for r in q)
        v["win.far.odds.off"] = max(abs(r["odds"][i] / r["odds"][0] - 1) for r in q for i in (1, 2))
        v["win.far.odds.log10"] = max(r["odds"][2] * r["d"] for r in q) / math.log(10)
        v["win.far.a.min"], v["win.far.a.max"] = min(r["odds"][2] for r in q), max(r["odds"][2] for r in q)
        q = []                                                       # slope of ln F at equal t / d: largest difference between distances from 13 on
        for k in sorted({(r["code"], r["p"]) for r in w["points"]}):
            S = [r["slope"] for r in w["points"] if (r["code"], r["p"]) == k and r["d"] >= 13]
            q += [max(z) / min(z) - 1 for z in zip(*S)] if len(S) > 1 else []
        v["win.slope13.off"] = max(q)
        q = []
        for k in sorted({(r["code"], r["p"]) for r in w["points"]}):
            S = [r["slope"] for r in w["points"] if (r["code"], r["p"]) == k and r["d"] >= 13]
            q += [(k[1] >= .001, max(z) / min(z) - 1) for z in zip(*S)] if len(S) > 1 else []
        v["win.slope13.p0.1.off"], v["win.slope13.p0.05.off"] = max(b for a, b in q if a), max(b for a, b in q if not a)
        n = len(w["points"][0]["slope"])                                                                                       # differences of one circuit and one noise stand together
        q = [sorted(b for _a, b in q[i:i + n])[n // 2] for i in range(0, len(q), n) if q[i][0]]
        v["win.slope13.p0.1.mid.min"], v["win.slope13.p0.1.mid.max"] = min(q), max(q)
        q = []
        for k in sorted({(r["code"], r["p"]) for r in w["points"]}):
            S = [r["slope"] for r in w["points"] if (r["code"], r["p"]) == k and r["d"] >= 11]
            q += [max(z) / min(z) - 1 for z in zip(*S)] if len(S) > 1 else []
        v["win.slope11.off"] = max(q)
        q = [r for r in w["points"] if r["p"] == min(r["p"] for r in w["points"])]          # the lowest noise: its largest distance and the jump left there
        v["win.low.p"] = 100 * q[0]["p"]
        v["win.low.d"] = max(r["d"] for r in q)
        q = [r for r in q if r["d"] == v["win.low.d"]]
        v["win.low.delta.min"], v["win.low.delta.max"] = min(abs(r["fit"][3]) for r in q), max(abs(r["fit"][3]) for r in q)
        v["win.low.delta.se"] = max(r["fit.se"][3] for r in q)
        q = [r for r in w["points"] if r["d"] >= 17 and r["p"] >= .001]
        v["win.mid.n"], v["win.mid.eps.max"], v["win.mid.delta"] = len(q), max(r["eps"][1] for r in q), max(abs(r["fit"][3]) for r in q)
        v["win.mid.delta.se.max"] = max(r["fit.se"][3] for r in q)


def draw_checks(v):
    """the tests of the exact draws (draw_checks.json): keys chk.*"""
    f = os.path.join(ROOT, "processors", "draw_checks.json")
    if not os.path.exists(f):
        return
    j = {k: x["results"] for k, x in json.load(open(f, encoding="utf-8")).items()}
    for r in j["all"]:
        k = "chk.all.%s." % r["code"]
        for a in ("exact", "drawn", "deviation", "runs", "chi2", "dof", "sets", "G"):
            v[k + a] = r[a]
    f = os.path.join(ROOT, "processors", "draw_histograms.json")
    if os.path.exists(f):
        h = json.load(open(f, encoding="utf-8"))["results"]
        for c in ("ours", "stim"):
            v["chk.hist.%s.chi2" % c], v["chk.hist.%s.dof" % c] = [sum(r[a + " joined"] for r in h if r["code"] == c) for a in ("chi2", "dof")]
        v["chk.hist.times"], v["chk.hist.runs"] = len(h) // 2, sum(r["runs"] for r in h if r["code"] == "ours")
    q = [abs(r["deviation"]) for r in j["counting"]]
    v["chk.count.n"], v["chk.count.max"], v["chk.count.runs"] = len(q), max(q), sum({(r["code"], r["d"]): r["runs"] for r in j["counting"]}.values())
    v["chk.count.chi2"] = sum(x * x for x in q) / len(q)
    q = [r["deviation"][a] for r in j["completed"] for a in ("rates", "pairs", "bit")]
    v["chk.complete.min"], v["chk.complete.max"], v["chk.complete.runs"] = min(q), max(q), j["completed"][0]["runs"]
    R = j["decoders"] + j["networks"]
    q = [abs(x["deviation"]) for r in R for x in r["decoders"].values()]
    v["chk.dec.n"], v["chk.dec.max"] = len(q), max(q)
    x = j["networks"][0]["decoders"]["fast"]
    v["chk.net.drawn"], v["chk.net.counted"], v["chk.net.deviation"], v["chk.net.runs"], v["chk.net.shots"] = x["drawn"], x["counted"], abs(x["deviation"]), j["networks"][0]["runs"], j["networks"][0]["shots"]


def power(v, k, x):
    """x = m 10^-e"""
    e = math.floor(math.log10(x))
    v[k + ".m"], v[k + ".e"] = x / 10 ** e, -e


def typical(v):
    """how rare the records of ordinary runs are (typical_records.json): keys typ.*"""
    for r in j("processors", "typical_records.json")["points"]:
        k = "typ.d%d." % r["d"]
        v[k + "n"], v[k + "max.e"], v[k + "median.e"] = r["runs"], math.floor(-r["log10 largest"]), math.floor(-r["log10 median"])
        for m, x in r["T"].items():
            v[k + "T.%s" % m] = x


def spoiled_tables(v):
    """square codes with a check that believes in a wrong table (ladder_spoiled.json): keys spoil.*"""
    x = j("processors", "ladder_spoiled.json")
    P = x["points"]
    L = [r for r in P if r["d"] >= 13]
    q = [r[a]["mean"] for r in L for a in ("x=4", "x=9")]
    v["spoil.n"], v["spoil.worst.min"], v["spoil.worst.factor"] = len(P), min(r["worse"] for r in P), round(max(r["worse"] for r in P), -2)
    v["spoil.root.min"], v["spoil.root.max"] = min(q), max(q)
    v["spoil.form.off"] = max(abs(a / b - 1) for r in L for p, a, b in zip(x["p"], r["circle"], r["form"]) if p > .099)
    s = {k.split()[0]: y for k, y in x["scores"].items()}
    v["spoil.stated"], v["spoil.held"] = len([k for k in s if k.startswith("WT")]), len([k for k, y in s.items() if k.startswith("WT") and y[0]])


def drawn_runs(v):
    """critical runs drawn from the list (draw_read.json): keys draw.*"""
    x = j("processors", "draw_read.json")
    P = [r for r in x["points"] if r["spoil"] is None]
    i = lambda r, g: r["margins"].index(g)                                                                                     # noqa: E731
    power(v, "draw.P.min", min(r["P"] for r in P))
    v["draw.n"], v["draw.hours"] = len(P), sum(r["core_seconds"] for r in P) / 3600
    for r in P:
        k = "draw.%s.p%g.d%d." % (r["code"], 100 * r["p"], r["d"])
        power(v, k + "P", r["P"])
        v[k + "P.m.se"] = v[k + "P.m"] * r["se.lnP"]
        v[k + "kept"], v[k + "W"], v[k + "P/B"], v[k + "s"] = r["kept at 3"], r["W.open"][i(r, 3.0)], 1 / r["B.open"][i(r, 3.0)], r["core_seconds"] / r["kept at 3"]
        v[k + "hours.1e4"], v[k + "kept.r"] = 1e4 * v[k + "s"] / 3600, float("%.2g" % r["kept at 3"]) if r["kept at 3"] >= 1e5 else float("%.3g" % r["kept at 3"])
        if "proven sum at g = 3 over W" in r:
            v[k + "sum"] = r["proven sum at g = 3 over W"]
    for key, g in x["guesses"].items():
        if key.startswith("XD1"):
            v["draw.both.n"], v["draw.both.chi2"] = g["of"], g["chi2 per point"]
    A = [r for r in P if r["code"] == "ours"]
    L = {(r["code"], r["p"], r["d"], r["T"], r["basis"]): r for r in j("processors", "ladder_read.json")["points"]}
    q = [r["W"][i(r, 3.0)] / l["W"][l["margins"].index(3.0)] for r in A for l in [L.get((r["code"], r["p"], r["d"], r["T"], r["basis"]))] if l and r["d"] >= 13 and 3.0 in l.get("margins", [])]
    if q:
        v["draw.both.W"] = max(abs(a - 1) for a in q)
    s = [r["core_seconds"] / r["kept at 3"] for r in A]
    v["draw.ms.min"], v["draw.s.max"] = 1000 * min(s), max(s)
    far = [r for r in A if r["d"] >= 13]
    top = max(r["d"] for r in far)
    both = [r for r in P if r["d"] >= 13]                                              # both circuits
    v["draw.far.n"] = len(both)
    v["draw.mean.off"] = max(abs(r["mean.open"][i(r, g)] - 1) for r in far if r["d"] < top for g in (1.0, 2.0, 3.0))
    v["draw.mean.last"] = max(abs(r["mean.open"][i(r, g)] - 1) for r in far if r["d"] == top for g in (1.0, 2.0, 3.0))
    v["draw.mean.last.se"] = max(r["se"]["mean.open"][i(r, 3.0)] for r in both if r["d"] == top)
    v["draw.mean.max"] = max(r["mean.open"][i(r, g)] for r in far if r["d"] < top for g in (1.0, 2.0, 3.0))
    v["draw.mean.all.off"] = max(abs(r["mean.open"][i(r, g)] - 1) for r in both for g in (1.0, 2.0, 3.0))
    v["draw.mean.g1.off"] = max(abs(r["mean.open"][i(r, 1.0)] - 1) for r in both)
    b_ = [r for r in both if r["code"] == "stim"]
    if b_:
        ends(v, "draw.B.W", [r["W.open"][i(r, 3.0)] for r in b_])
        ends(v, "draw.B.PB", [1 / r["B.open"][i(r, 3.0)] for r in b_])
        v["draw.B.mean.off"] = max(abs(r["mean.open"][i(r, g)] - 1) for r in b_ for g in (1.0, 2.0, 3.0))
    low = [r for r in A if r["p"] == .0005 and r["d"] >= 9]
    v["draw.top.d"] = min(d for d in {r["d"] for r in low} if all(r["mean.open"][i(r, g)] < 1.005 for r in low if r["d"] >= d for g in (1.0, 2.0, 3.0)))
    v["draw.W.min"], v["draw.W.max"] = min(r["W.open"][i(r, 3.0)] for r in far), max(r["W.open"][i(r, 3.0)] for r in far)
    v["draw.PB.min"], v["draw.PB.max"] = min(1 / r["B.open"][i(r, 3.0)] for r in far), max(1 / r["B.open"][i(r, 3.0)] for r in far)
    q = sorted((r["d"], math.log(r["P"]), r["W.open"][i(r, 3.0)]) for r in far if r["p"] == .001 and r["d"] <= 25)
    v["rows.p0.1"] = sum(math.log(a[2]) for a in q) / len(q) / ((q[0][1] - q[-1][1]) / (q[-1][0] - q[0][0]))


def distances(v):
    """how the errors of matching fall with the distance (distance_law.json, free_law.json, free_directions.json): keys dist.*"""
    x, y = late("distance_law.json"), late("free_law.json")
    if x is None or y is None:
        return
    import importlib.util
    import numpy as np
    s = importlib.util.spec_from_file_location("free_directions", os.path.join(ROOT, "processors", "free_directions.py"))
    F = importlib.util.module_from_spec(s)
    s.loader.exec_module(F)
    A = x["all"]
    v["dist.n"], v["dist.dof"], v["dist.free"], v["dist.free.se"] = A["points"], A["dof"], A["exponent"], A["exponent.se"]
    for k, c in zip(("low", "mid", "high"), A["chi2 with 1, 3/2, 2"]):
        v["dist.chi2." + k] = c
    for k, c in zip(("low", "mid", "high"), A["places"]["chi2 with -1, -1/2, 0"]):
        v["dist.places.chi2." + k] = c
    v["dist.places.free"], v["dist.places.free.se"] = A["places"]["exponent"], A["places"]["exponent.se"]
    for code, c in CIRCUIT.items():                                                    # each circuit alone: the law was found on A, B was drawn afterwards
        z = [r for r in x["levels"] if r["code"] == code and r["law"] and r["law"]["dof"] > 0]
        if z:
            v["dist.%s.dof" % c] = sum(r["law"]["dof"] for r in z)
            for n, k in enumerate(("low", "mid", "high")):
                v["dist.%s.chi2.%s" % (c, k)] = sum(r["chi2 with 1, 3/2, 2"][n] for r in z)
            w = [(r["free"]["a"], r["free"]["a.se"]) for r in z if r["free"] and r["free"]["dof"] > 0]
            s_ = sum(1 / e ** 2 for _a, e in w)
            v["dist.%s.free" % c], v["dist.%s.free.se" % c] = sum(a / e ** 2 for a, e in w) / s_, s_ ** -.5
            v["dist.%s.far.off" % c] = max(abs(q["ratio"] - 1) for r in z for q in (r.get("law from 7 to 13") or {}).values())
    off, sums = [], []
    for r in x["levels"]:
        k = "dist.%s.p%g." % (CIRCUIT[r["code"]], 100 * r["p"])
        v[k + "end"], v[k + "end.se"] = r["factor in the end"], r["factor in the end.se"]
        for a, q in r["factor per two steps, error per round"].items():
            v[k + "step." + a] = q
        for name, key in (("two", "constant factor from 5, 7"), ("three", "constant factor from 5, 7, 9")):
            for d, q in r.get(key, {}).items():
                v[k + name + ".d" + d] = q
        for d, q in (r.get("law from 7 to 13") or {}).items():
            v[k + "d%s.ratio" % d], v[k + "d%s.ratio.se" % d] = q["ratio"], q["se"]
            off.append(abs(q["ratio"] - 1))
        if "sum over all lines" in r:
            sums.append(r["sum over all lines"]["largest difference from the law"])
    v["dist.far.off"], v["dist.far.n"], v["dist.sum.off"] = max(off), len(off), max(sums)
    L = [r for r in x["levels"] if r["p"] >= .001 - 1e-12 and r["code"] == "ours"]
    p, s2 = np.array([r["p"] for r in L]), np.array([2 * r["law"]["sigma"] for r in L])
    X = np.stack([np.ones(len(L)), -np.log(p)], 1) / np.array([2 * r["law"]["sigma.se"] for r in L])[:, None]
    C = np.linalg.inv(X.T @ X)
    b = C @ X.T @ (s2 / np.array([2 * r["law"]["sigma.se"] for r in L]))
    v["dist.slope"], v["dist.slope.se"] = b[1], C[1, 1] ** .5
    Q = json.load(open(os.path.join(ROOT, "processors", "free_directions.json"), encoding="utf-8"))
    v["dist.simple.n"] = len(Q)
    power(v, "dist.simple.P", math.exp(min(r["lnP"] for r in Q)))
    v["dist.simple.top"] = max(r["d"] for r in Q)
    for kind in ("sheet", "tilted", "block"):
        r = y["kinds"][kind]
        v["dist.%s.dof" % kind], v["dist.%s.free" % kind], v["dist.%s.free.se" % kind] = r["dof"], r["free"], r["free.se"]
        for name, c in (("", r["chi2"]), ("places.", r["places"]["chi2"])):
            for k, q in zip(("low", "mid", "high"), c):
                v["dist.%s.%schi2.%s" % (kind, name, k)] = q
    for d in (5, 15, 41):
        v["dist.lines.d%d" % d] = math.exp(F.places("tilted", d))


def limits_themselves():
    """the loss of matching in the limit p -> 0 from sets of (d + 1) / 2 faults (doubtful_sets.json), with its error: at p = 1e-6 the odds were summed up to |J| = 6 only, which makes the best decoder too weak"""
    f = os.path.join(ROOT, "theory", "doubtful_sets.json")
    best = {(r["circuit"], r["basis"], r["d"]): r["over matching, weights"]["best"] for r in (json.load(open(f, encoding="utf-8")) if os.path.exists(f) else []) if r["draws"]}
    return {k: (1 / x, e / x ** 2) for k, (x, e) in best.items()}


def near_zero(v, r, c):
    """the values zero.* of one distance from its runs at p = 1e-6; where the limit itself is known, the best possible decoder is taken from there"""
    n, y, s = "zero.%s.%s.d%d" % (c, r["basis"], r["d"]), r["value"], r["se"]
    P, e = limits_themselves().get((c, r["basis"], r["d"]), (y["P"], s["P"]))
    f = P / y["P"]
    if n not in v:                                                                    # at d = 3 and 4 all pairs of faults are known
        v[n], v[n + ".se"] = P, e
        v[n + ".runs"], v[n + ".runs.se"], v[n + ".low"] = y["P"], s["P"], f - 1
    for a, b in (("correlated", "correlated"), ("joint", "J")):
        v[n + "." + a] = y[b] * f
        v[n + "." + a + ".se"] = s[b] * f if f == 1 else y[b] * f * math.hypot(s[b] / y[b], e / P)
    v[n + ".n"] = r["runs"]
    return v[n], v[n + ".se"] if n + ".se" in v else 0.0


def exact_odds(v):
    """tests of the exact odds, the limit of zero noise and the law of the trace (limit_checks.json, limit_zero.json, trace_law.py): keys lim.*, zero.*, trace.*"""
    x = j("processors", "limit_checks.json")
    r = x["records"][0]
    v["lim.d3.records"], v["lim.d3.best"], v["lim.d3.noise"] = r["records"], r["best"], r["point"]["p"]
    for w in r["widths"]:
        v["lim.d3.rms.%g" % w["width"]] = w["rms"]
    A = lambda c: {"ours": "A", "stim": "B"}[c]                                                                                # noqa: E731
    exact, seen = {}, {}
    for r in x["pairs"]:
        k = (A(r["code"]), r["basis"], r["d"])
        n = "zero.%s.%s.d%d" % k
        v[n + ".matching"], v[n + ".best"], v[n + ".ratio"], v[n] = r["matching"], r["best"], r["ratio"], r["ratio"]
        exact[k] = r
    for r in j("processors", "limit_zero.json"):
        k = (A(r["code"]), r["basis"], r["d"])
        n = "zero.%s.%s.d%d" % k
        y, s = r["value"], r["se"]
        if k in exact:
            e = exact[k]["best"] * r["p"] ** 2
            v[n + ".off"], v[n + ".off.se"] = abs(y["best"] / e - 1), s["best"] / y["best"]
            v[n + ".sigma"] = max(v[n + ".off"] / v[n + ".off.se"], abs(y["P"] - exact[k]["ratio"]) / s["P"])
            v["zero.check.sigma"] = max(v.get("zero.check.sigma", 0), v[n + ".sigma"])
        seen[k], _e = near_zero(v, r, k[0])
        power(v, n + ".Pbest", y["best"] * y["P"] / v[n] if k not in exact else y["best"])
        power(v, n + ".P", y["best"] * y["P"])
    for k in exact:
        seen.setdefault(k, exact[k]["ratio"])
    seen.update({k: x[0] for k, x in limits_themselves().items()})                                                             # d = 11 and 13 as well
    q = [seen[(c, b, d)] / seen[(c, b, d - 2)] for c, b, d in seen if (c, b, d - 2) in seen]
    v["zero.min.step"], v["zero.max.step"], v["zero.steps"] = min(q), max(q), len(q)
    q = [r["per step"] for r in x["shortest"] if r["per step"]]
    for c, n in (("A", "ours X"), ("B", "stim")):
        q = [r["per step"] for r in x["shortest"] if r["per step"] and r["name"].startswith(n)]
        v["zero.long.%s.min" % c], v["zero.long.%s.max" % c] = min(q), max(q)
    import importlib.util
    s = importlib.util.spec_from_file_location("trace_law", os.path.join(ROOT, "processors", "trace_law.py"))
    T = importlib.util.module_from_spec(s)
    s.loader.exec_module(T)
    for p, row in T.PUBLISHED.items():
        f = [T.solve(d, 1 / q) for d, (_n, q) in row.items()]
        v["trace.%g.min" % (100 * p)], v["trace.%g.max" % (100 * p)] = min(f), max(f)


def late(name, *sub):
    """results that come last (None while they are missing); LAW_LIMIT_DIR: a folder with made-up files, for trials of the layout only"""
    t = os.environ.get("LAW_LIMIT_DIR")
    p = os.path.join(t, name) if t else os.path.join(ROOT, *((sub or ("processors",)) + (name,)))
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


CIRCUIT = {"ours": "A", "stim": "B"}
ends = lambda v, k, q: v.update({k + ".min": min(q), k + ".max": max(q)}) if q else None                                       # noqa: E731


def loss_lines(v):
    """what decoders lose against the best possible one as an exponential of the distance (loss_law.json): keys loss.<circuit>.p<noise in %>.<decoder>.kappa, .d0, loss.<decoder>.*, loss.share.p<noise>.*, loss.said.*"""
    y = late("loss_law.json")
    if not y:
        return
    short = {"matching": "matching", "joint": "J", "correlated": "correlated"}
    for r in y["rows"]:
        for n, s in short.items():
            k = "loss.%s.p%g.%s." % (CIRCUIT[r["code"]], 100 * r["p"], s)
            for a in ("kappa", "kappa.se", "d0", "d0.se", "chi2", "free"):
                v[k + a] = r[n][a]
    for n, s in short.items():
        q = y["all " + n]
        v["loss.%s.chi2" % s], v["loss.%s.free" % s] = q["chi2"], q["free"]
        ends(v, "loss.%s.kappa" % s, q["kappa"])
        ends(v, "loss.%s.two" % s, [math.exp(2 * x) for x in q["kappa"]])            # the factor for every step of two in the distance
        ends(v, "loss.%s.d0" % s, q["d0"])
    ends(v, "loss.traces.two", [math.exp(2 * (r["matching"]["kappa"] - r[n]["kappa"])) for r in y["rows"] for n in ("joint", "correlated")])                    # what reading the other kind of events wins back of it
    z = {(r["code"], r["p"]): r["kappa"] for r in (late("search_read.json") or {}).get("lines", [])}
    ends(v, "loss.search.two", [math.exp(2 * (r[n]["kappa"] - z[r["code"], r["p"]])) for r in y["rows"] for n in ("joint", "correlated") if (r["code"], r["p"]) in z])      # what the search wins back of the rest
    new = y.get("new row")
    if new and len(new["d"]) == 6:                                                     # circuit B at 0.05 %, read after the law was written down: loss.new.*; loss.six.*: all six rows
        for n, s in short.items():
            for a in ("kappa", "kappa.se", "d0", "d0.se", "chi2", "free"):
                v["loss.new.%s.%s" % (s, a)] = new[n][a]
            ends(v, "loss.six.%s.kappa" % s, [r[n]["kappa"] for r in y["rows"] + [new]])
            ends(v, "loss.six.%s.two" % s, [math.exp(2 * r[n]["kappa"]) for r in y["rows"] + [new]])
            ends(v, "loss.six.%s.d0" % s, [r[n]["d0"] for r in y["rows"] + [new]])
        ends(v, "loss.six.traces.two", [math.exp(2 * (r["matching"]["kappa"] - r[n]["kappa"])) for r in y["rows"] + [new] for n in ("joint", "correlated")])
        v["loss.new.matching.two"] = math.exp(2 * new["matching"]["kappa"])
        for a in ("mean", "se", "chi2"):
            v["loss.new.share." + a] = new["share of J"][a]
        v["loss.new.share.n"] = new["share of J"]["free"] + 1
        v["loss.new.matching.kappa.se.last"], v["loss.new.matching.d0.se.last"], v["loss.new.share.se.last"] = 1e4 * new["matching"]["kappa.se"], 100 * new["matching"]["d0.se"], 1000 * new["share of J"]["se"]
        said = {("stim", .0005, 5): 2.41, ("stim", .0005, 7): 4.86, ("stim", .0005, 9): 10.12, ("stim", .0005, 11): 21.2, ("stim", .0005, 13): 42.0, ("stim", .0005, 15): 86.0,
                ("ours", .001, 15): 92.0, ("stim", .002, 15): 41.6}                     # the law of the sites with the shares of the limit, written down (log 401) before a run was decoded
        W = {(r["code"], r["p"], r["d"]): r["matching"] for r in late("limit_worth.json") or []}
        off = [said[d] / W[d] - 1 for d in said if d in W]
        v["sites.later.n"], v["sites.later.rms"] = len(off), math.sqrt(sum(x * x for x in off) / len(off))
        ends(v, "sites.later.off", off)
    for p in (.0005, .001, .002):
        q = y["share of J at %g" % p]
        for a in ("mean", "se", "chi2", "free"):
            v["loss.share.p%g.%s" % (100 * p, a)] = q[a]
        v["loss.share.p%g.n" % (100 * p)] = q["free"] + 1
    for k in ("kappa", "d0", "rms"):
        ends(v, "loss.counts." + k, y["counts"][k])
    ends(v, "loss.trace.d0", y["trace"]["d0"])
    for r in y["later"]:
        for n, s in short.items():
            k = "loss.said.%s.p%g.d15.%s" % (CIRCUIT[r["code"]], 100 * r["p"], s)
            v[k], v[k + ".se"] = r[n + " predicted"]
            if n + " found" in r:
                v[k.replace("said", "found")], v[k.replace("said", "found") + ".se"] = r[n + " found"]
    for n in ("matching", "correlated"):
        v["loss.pub.d15." + n], v["loss.pub.d15.%s.se" % n] = y["published, d = 15"][n]
    for a, s, n in (("said", "matching", 1), ("said", "J", 2), ("said", "correlated", 2), ("found", "matching", 0), ("found", "J", 2), ("found", "correlated", 2)):      # d = 15 at 0.1 %, circuit A: what the lines said and what came
        k = "loss.%s.A.p0.1.d15.%s.se" % (a, s)
        if k in v:
            v[k + ".last"] = v[k] * 10 ** n
    for k, n in [("loss.share.p%g.se" % (100 * p), 3) for p in (.0005, .001, .002)] + [("loss.said.B.p0.2.d15.matching.se", 1), ("loss.said.B.p0.2.d15.correlated.se", 2), ("loss.pub.d15.correlated.se", 1)]:
        v[k + ".last"] = v[k] * 10 ** n                                                # standard error in units of the last printed figure
    for r in y.get("even", []):
        k = "loss.even.d%d" % r["d"]
        v[k + ".se.last"] = 1000 * r["found"][1]
        v[k + ".line"], v[k], v[k + ".se"] = r["line"], r["found"][0], r["found"][1]
    z = y.get("si1000", {})
    for k, name in (("all counted", "matching"), ("PyMatching with correlations", "correlated"), ("Libra", "Libra"), ("AlphaQubit 2", "AQ2")):
        if k in z:
            for a in ("kappa", "kappa.se", "d0", "d0.se", "chi2", "free"):
                v["loss.si1000.%s.%s" % (name, a)] = z[k][a]
            v["loss.si1000.%s.kappa.se.last" % name], v["loss.si1000.%s.d0.se.last" % name] = 1000 * z[k]["kappa.se"], 100 * z[k]["d0.se"]
    for d, r in z.get("said", {}).items():
        v["loss.si1000.said.d" + d], v["loss.si1000.said.d%s.se" % d], v["loss.si1000.found.d" + d], v["loss.si1000.found.d%s.se" % d], v["loss.si1000.sigma.d" + d] = r["line"][0], r["line"][1], r["found"][0], r["found"][1], abs(r["sigma"])


SEARCH_COUNTED = {5: (968, 130, 93), 7: (3482, 533, 332), 9: (1048, 185, 143), 11: (416, 99, 61), 13: (222, 73, 26)}      # arXiv:2612.06400, Table IX, circuit B, 0.2 %: errors of its near-exact decoder; runs in which only it is right; only Tesseract


def prices_add(v):
    """two checks, one inside the other: the errors behind both over  e^(g/2) P_J + e^(-G/2) P  and its like for the other decoders (two_read.json), and on recorded runs (two_recorded.json): keys add.*"""
    Z = late("two_read.json") or []
    if not Z:
        return
    over = lambda r, kind, s, G, g: r["value"]["G%d g%d %s" % (G, g, kind)] / (math.exp(s * g / 2) * r["value"]["J/P"] + math.exp(-G / 2))      # noqa: E731
    P = [r["value"]["P"] for r in Z]
    v["add.n"], v["add.decades"] = len(Z), math.log10(max(P) / min(P))
    for name, kind, s in (("worst", "worst", 1), ("all", "best", -1), ("sign", "sign", 0)):
        x = [over(r, kind, s, 9, 3) for r in Z]
        ends(v, "add." + name, x)
        v["add.%s.off" % name] = max(abs(a - 1) for a in x)
    ends(v, "add.end", [1 / r["value"]["G9 g3 best"] for r in Z if r["d"] == 25])                    # the most that any decoder can gain on matching behind both checks in the largest codes
    x = [over(r, "worst", 1, G, g) for r in Z if r["d"] >= 9 for G in (6, 8, 9) for g in (1, 2, 3, 4)]
    ends(v, "add.margins", x)
    v["add.margins.off"] = max(abs(a - 1) for a in x)
    ends(v, "add.recorded.high", [(math.exp(1.5) * r["alone"]["joint"] + math.exp(-4.5) * r["matching"]) / r["behind"]["G9 g3"]["worst"] - 1 for r in late("two_recorded.json") or [] if r["tag"] != "d5si"])


def count_controls(v):
    """errors of matching in every file of counted runs of the test of the published decoders against its published error rate (count_control.py): keys control.*"""
    Y = (late("count_control.json") or {}).get("rows", [])
    good = [r for r in Y if abs(r["sigma"]) <= 3]
    if not Y:
        return
    v["control.n"], v["control.sigma.max"] = len(good), max(abs(r["sigma"]) for r in good)
    far = [r for r in good if r["d"] == 15]
    v["control.d15.n"], v["control.d15.wrong"] = len(far), sum(r["wrong"] for r in far)
    for r in Y:
        k = "control.%s." % ("odd" if abs(r["sigma"]) > 3 else "%s.d%d" % (r["file"][4:], r["d"]))
        for a in ("runs", "wrong", "published", "over", "sigma"):
            v[k + a] = r[a]
    r = late("odd_set.json")
    if r:                                                                        # the set that is off by more than 3 standard errors once more, and new runs of the same test (odd_set.py)
        v["control.odd.again"], v["control.odd.new.runs.m"], v["control.odd.new.wrong"], v["control.odd.new.published"] = r["again"], r["new runs"] / 1e6, r["new wrong"], r["new published"]


def odds_inside(v):
    """Theorem 7: matching with the margin 9 outside and the exact odds with the margin 1 inside, at every point where the best possible decoder is known.  Over the errors of matching: the bound (i), Pr(D < -9) + (1 + e) times the
    error rate of the best possible decoder (two.bound.*); and what the drawn runs give, Pr(D < -9) + Pr(L <= 1) (two.odds.*).  Strips with perfect checks (two_checks_row.py perfect): strip.m<rows>.d<d>"""
    outer, q = {(r["code"], r["p"], r["d"]): r for r in late("outer_share.json") or []}, []
    for r in late("limit_read.json") or []:
        o = outer.get((r["code"], r["p"], r["d"]))
        if not o or "outer 9" not in o:
            continue
        k, P = "%s.p%g.d%d" % (CIRCUIT[r["code"]], 100 * r["p"], r["d"]), r["value"]["P"]
        b, w = o["outer 9"] + (1 + math.e) / P, o["outer 9"] + r["value"]["L worst 1"] / P
        v["two.bound." + k], v["two.odds." + k], v["two.odds.%s.gain" % k] = b, w, 1 / w
        q.append((r["d"], b, w))
    if q:
        v["two.bound.n"], v["two.bound.max"] = sum(d >= 9 for d, _b, _w in q), max(b for d, b, _w in q if d >= 9)
        ends(v, "two.odds.share", [w / b for _d, b, w in q])
        ends(v, "two.odds.d5", [w for d, _b, w in q if d == 5])
    J = {(r["code"], r["p"], r["d"]): r["value"]["J/P"] for r in late("two_read.json") or []}
    far = [(c, p, max(d for a, b, d in J if (a, b) == (c, p))) for c, p in {(c, p) for c, p, _d in J if p <= 0.001}]
    if far:
        ends(v, "two.J.step", [(J[c, p, 5] / J[c, p, d]) ** (2 / (d - 5)) for c, p, d in far])                                  # by what factor P_J/P falls for every step of two in the distance
    f = os.path.join(ROOT, "theory", "two_checks_perfect.json")
    z = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {"rows": []}
    for r in z["rows"]:
        k = "strip.m%d.d%d" % (r["m"], r["d"]) + ("" if r["p"] == .01 else ".p%g" % (100 * r["p"]))
        v[k], v[k + ".se"] = r["best/P"]
        v[k + ".B3"] = r["one kind"]["B/P"][z["margins"].index(3.0)]
        v[k + ".se.last"] = v[k + ".se"] * 10 ** (3 if v[k] > .03 else 4 if v[k] > .003 else 5)                                 # in units of the last printed figure
    f = os.path.join(ROOT, "theory", "two_checks_tables.json")
    for r in json.load(open(f, encoding="utf-8"))["rows"] if os.path.exists(f) else []:
        v["line.wrong%g.d%d" % (r["inner table wrong by"], r["d"])] = r["Pr(L<=g)/P"]
    f = os.path.join(ROOT, "theory", "two_checks_rows.json")
    for g in json.load(open(f, encoding="utf-8"))["growth"] if os.path.exists(f) else []:
        k = "strip.trace.p%g." % (100 * g["p"])
        v[k + "without"], v[k + "with"] = g["growth per period"]["nothing on kind 2"], g["growth per period"]["with a trace"]
    f, low = os.path.join(ROOT, "theory", "two_checks_low_noise.json"), {}                                                   # square codes at low noise, Theorem S3(iii)
    if os.path.exists(f):
        z = json.load(open(f, encoding="utf-8"))
        v["low.other"], v["low.d.max"] = min(r["other"] for r in z), max(r["d"] for r in z)
        assert max(r["far"] for r in z) == 1 and max(r["far, stay"] for r in z) == 1 and max(r["span"] for r in z) == 2
        assert not any(r["new"] for r in z if r["d"] > 7 or (r["d"], r["layers"]) == (7, 9))                                 # no new surroundings beyond distance 7
    f = os.path.join(ROOT, "theory", "doubtful_sets.json")                                                                    # the limits themselves, from sets of (d + 1) / 2 faults
    for r in json.load(open(f, encoding="utf-8")) if os.path.exists(f) else []:
        if (r["circuit"], r["basis"]) not in (("A", "X"), ("B", "Z")):                                                       # the other basis: only the loss of matching (limits_themselves)
            continue
        k, x = "low.%s.d%d." % (r["circuit"], r["d"]), r["over matching, weights"]
        for n, name in (("numbers", "count"), ("odds, g=1", "g1"), ("odds, g=3", "g3"), ("best", "best")):
            v[k + name], v[k + name + ".se"] = x[n]
            low.setdefault((r["circuit"], name), {})[r["d"]] = x[n][0]
        v[k + "loss"], v[k + "loss.se"] = 1 / x["best"][0], x["best"][1] / x["best"][0] ** 2
        if r["draws"]:
            v[k + "draws"], v["low.draws.min"], v["low.draws.max"] = r["draws"], min(r["draws"], v.get("low.draws.min", 1e9)), max(r["draws"], v.get("low.draws.max", 0))
    for name in ("count", "g3"):
        down = [s[d - 2] / s[d] for (_c, n), s in low.items() if n == name for d in s if d - 2 in s]
        if down:
            ends(v, "low.step." + name, down)
    f = os.path.join(ROOT, "theory", "two_checks_random.json")
    if os.path.exists(f):
        z = json.load(open(f, encoding="utf-8"))
        v["two.random.codes"], v["two.random.tests"], v["two.random.share"] = z["codes"], z["tests"], z["largest share of the bound that is reached"]


def count_before(v):
    """the counted decoder against the limit that the sets of failures give which were made before the count: key count.d11.before"""
    k = ("count.d11.best", "si.d11.share", "si.d11.count.share")
    if all(q in v and q + ".se" in v for q in k):
        a, b, c = (v[q] for q in k)
        r = [v[q + ".se"] / v[q] for q in k]
        v["count.d11.before"] = a * b / c
        v["count.d11.before.se"] = a * b / c * math.sqrt(r[0] ** 2 - r[1] ** 2 + r[2] ** 2)
        v["count.d11.before.se.last"] = round(100 * v["count.d11.before.se"])


def plain_count(v):
    """the test of the most accurate published decoders, errors of a decoder that uses the odds and answers every run, counted (count_read.py): keys count.d<d>.*"""
    for r in (late("count_si1000.json") or {}).get("rows", []):
        k = "count.d%d." % r["d"]
        v[k + "runs"], v[k + "runs.m"], v[k + "files"], v[k + "errors"], v[k + "matching"] = r["runs"], r["runs"] / 1e6, r["files"], r["decoder wrong"], r["matching wrong"]
        v[k + "rate"], v[k + "rate.se"] = r["decoder"]
        v[k + "odds"], v[k + "odds.share"], v[k + "J.share"] = r["with odds"], r["with odds"] / r["runs"], r["with J"] / r["runs"]
        v[k + "right"], v[k + "right.expected"], v[k + "right.se"] = r["prefers"], r["expected"], r["expected.se"]
        v[k + "right.sigma"] = abs(r["prefers"] - r["expected"]) / r["expected.se"]
        v[k + "shift"], v[k + "shift.se"] = r["shift"]
        for a, b in (("aq2", "over AlphaQubit 2"), ("libra", "over Libra"), ("best", "over the best"), ("scale", "scale")):
            if b in r:
                v[k + a], v[k + a + ".se"] = r[b]
                v[k + a + ".sigma"] = abs(r[b][0] - 1) / r[b][1]
                if a in ("aq2", "libra"):                                            # counting alone: the best possible decoder errs no more often than this one
                    v[k + a + ".loses"], v[k + a + ".loses.se"] = 1 / r[b][0], r[b][1] / r[b][0] ** 2
                    v[k + a + ".fewer"], v[k + a + ".fewer.se"] = 1 - r[b][0], r[b][1]
        for G, two in r.get("two checks", {}).items():                               # two checks with the margins G and g in the same runs: over matching, and over the law of the two prices
            for a, x in two.items():
                b = k + "two." + G + "." + a.replace("sign of J over matching", "J").replace("outer check alone leaves", "outer").replace(" over matching", "").replace(" over the law", ".law").replace(" all-knowing", ".knowing").replace(" ", ".")
                v[b], v[b + ".se"] = x
        x = r.get("two checks with the odds", {}).get("G13")                         # the odds as the inner judge, correlated matching at its published rate as the yardstick
        if x:
            v[k + "yard.known"], v[k + "yard.even"], v[k + "yard.even.odds"] = x["errors of the yardstick, expected"], x["margin of break-even"][0], math.exp(x["margin of break-even"][0])
            for a, n in (("g1", "g1"), ("g0", "break-even")):
                v[k + "yard.%s.worst" % a], (v[k + "yard.%s" % a], v[k + "yard.%s.se" % a]) = x[n]["worst"], x[n]["over the yardstick"]
            v[k + "yard.g1.matching"], v[k + "yard.g1.matching.se"] = x["g1"]["over matching"]
            for a in ("aq2", "libra"):                                               # the worst decoder at the margin 1 over the best published ones (rates so small that errors and rates are proportional)
                if k + a in v:
                    v[k + "yard.g1." + a] = x["g1"]["worst"] / r["decoder wrong"] * v[k + a]
        for a in [a for a in v if a.startswith(k) and a.endswith(".se") and not a.endswith("rate.se")]:                                                    # in units of the second decimal
            v[a + ".last"] = 100 * v[a]
    for r in (late("count_first.json") or {}).get("rows", []):                       # the first part of these runs, read on its own before the others were made
        k = "count.first."
        v[k + "runs.m"], v[k + "aq2"], v[k + "aq2.se.last"], v[k + "shift"], v[k + "shift.se.last"] = r["runs"] / 1e6, r["over AlphaQubit 2"][0], 100 * r["over AlphaQubit 2"][1], r["shift"][0], 100 * r["shift"][1]


def now_against_drawn(v):
    """the counted points at 0.2 % noise (law-now-1) against the drawn runs: error rates of matching, and the worst decoder at odds of r^2 over matching; largest deviations in standard errors (now.low.*).  The same for the small set
    of runs that was read first (now.small.*)"""
    X = late("now_read.json") or []
    M = {(r["code"], r["p"], r["d"]): r for r in late("rule_margin.json") or [] if r["from"] == "drawn" and r["G"] == 9}
    a, b = [], []
    for r in (r for r in X if r["p"] < .003):
        if r["code"] == "ours":
            k = "draw.ours.p%g.d%d.P" % (100 * r["p"], r["d"])
            P, e = v[k + ".m"] * 10. ** -v[k + ".e"], v[k + ".m.se"] * 10. ** -v[k + ".e"]
        else:
            k = "best.B.p%g.d%d." % (100 * r["p"], r["d"])
            P = v[k + "P.m"] * 10. ** -v[k + "P.e"] * v[k + "matching"]
            e = P * v[k + "P.rel"]
        n, q = r["matching"], M[r["code"], r["p"], r["d"]]
        a.append(abs(n / r["runs"] - P) / math.hypot(math.sqrt(n) / r["runs"], e))
        b.append(abs(r["rule"]["2"][0] - q["worst"]["2"]) / math.hypot(r["rule"]["2"][1], q["worst se"]["2"]))
    if a:
        v["now.low.n"], v["now.low.P.sigma"], v["now.low.rule.sigma"] = len(a), max(a), max(b)
    x, y = {(r["code"], r["p"], r["d"]): r for r in X}, late("now_read_small.json") or []
    if x and y:
        far = [r["rule"]["2"][0] for r in y if r["d"] >= 7]
        v["now.small.n"], v["now.small.n7"], v["now.small.rule7.min"], v["now.small.rule7.max"] = len(y), len(far), min(far), max(far)
        z = [(r["rule"]["2"], x[r["code"], r["p"], r["d"]]["rule"]["2"]) for r in y if (r["code"], r["p"], r["d"]) in x]
        v["now.small.shared"], v["now.small.sigma"] = len(z), max(abs(p[0] - q[0]) / math.hypot(p[1], q[1]) for p, q in z)


def yardstick_failures(v):
    """the harder yardstick on the test of the published decoders, from the failures of matching (rule_any_failures.py): yard.test.d<d>, the worst decoder over correlated matching at the margin of break-even, G = 9"""
    for r in (late("rule_any_failures.json") or {}).get("rows", []):
        k, x = "yard.test.d%d" % r["d"], r["G9"]
        v[k], v[k + ".se"] = x["worst over correlated"]
        v[k + ".odds"], v[k + ".failures"] = x["odds"], r["failures"]
        v[k + ".g1.matching"], v[k + ".g1.matching.se"] = r["G13"]["g1 over matching"]


def outcomes_and_limit(v):
    """by how much the limit would change if the odds were shifted as the outcomes allow (share_shift.py): judge.d<d>.limit.best, .limit.most, in parts of the limit"""
    for d, r in (late("share_shift.json") or {}).items():
        v["judge.d%s.limit.best" % d], v["judge.d%s.limit.most" % d], v["judge.d%s.shift.most" % d] = r["best fit"] - 1, r["largest"] - 1, r["most"]
        a = (late("share_shift_all.json") or {}).get(d)                              # the same with the odds of the runs of the plain count
        if a and a["tests"] > 1:
            k = "judge.all.d%s." % d
            v[k + "limit.best"], v[k + "limit.most"], v[k + "shift.most"], v[k + "judged"] = a["best fit"] - 1, a["largest"] - 1, a["most"], a["judged"]
            v[k + "shift"], v[k + "shift.se"], v[k + "shift.sigma"], v[k + "shift.se.last"] = a["shift"], a["shift.se"], a["shift"] / a["shift.se"], 100 * a["shift.se"]
            for z in ("aq2", "libra"):
                if "si.d%s.%s" % (d, z) in v:
                    v["si.d%s.%s.least" % (d, z)] = v["si.d%s.%s" % (d, z)] / a["largest"]
        for i, (a, b) in enumerate(r.get("files", [])):
            v["si.d%s.set%d" % (d, i + 1)], v["si.d%s.set%d.se" % (d, i + 1)] = a, b
    for k in ("A.p0.05", "A.p0.1", "A.p0.2", "B.p0.05", "B.p0.1", "B.p0.2"):
        if "loss.%s.matching.kappa" % k in v:
            v["loss.%s.matching.two" % k] = math.exp(2 * v["loss.%s.matching.kappa" % k])


def failures_drawn(v):
    """the loss of matching from its failures alone, drawn from their exact law (share_read.py on the jobs law-sh-*): keys sh.<circuit>.p<noise>.d<d>.loss, .sigma against the critical runs, .lost; and the test of the sums by chance
    against wide cuts (fair_test.py): fair.d<d>.*"""
    y = late("share_sh.json")
    dev = []
    for r in (y or {}).get("rows", []):
        k = "sh.%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])
        b, db = r["best over matching"]
        v[k + "loss"], v[k + "loss.se"] = 1 / b, db / b ** 2
        q = r["points"][0]
        v[k + "failures"], v[k + "odds"], v[k + "lost"] = q["looked at"], q["odds"], q["lost"] / q["odds"]
        a = "best.%s.p%g.d%d.matching" % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])
        if a in v:
            v[k + "sigma"] = abs(v[k + "loss"] - v[a]) / math.hypot(v[k + "loss.se"], v[a + ".se"])
            dev.append(v[k + "sigma"])
    if dev:
        v["sh.sigma.max"], v["sh.n"] = max(dev), len(dev)
        ends(v, "sh.A.p0.1.failures", [x for k, x in v.items() if k.startswith("sh.A.p0.1.d") and k.endswith(".failures")])
    y, both = late("share_ab.json"), []                                              # the same with sums by chance, new runs (law-sf-10): ab.<circuit>.p<noise>.d<d>.loss, .ratio (over the loss from cut sweeps)
    for r in (y or {}).get("rows", []):
        k, (b, db) = "%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"]), r["best over matching"]
        v["ab." + k + "loss"], v["ab." + k + "loss.se"], v["ab." + k + "odds"] = 1 / b, db / b ** 2, r["points"][0]["odds"]
        a = "best." + k + "matching"
        if a in v:
            q = 1 / b / v[a]
            v["ab." + k + "ratio"], v["ab." + k + "ratio.se"] = q, q * math.hypot(db / b, v[a + ".se"] / v[a])
            v["ab." + k + "ratio.se.last"] = 100 * v["ab." + k + "ratio.se"]
            both.append((math.log(q), v["ab." + k + "ratio.se"] / q))
    if both:
        w = [1 / e ** 2 for _, e in both]
        v["ab.change"], v["ab.change.se"], v["ab.n"] = sum(x * u for (x, _), u in zip(both, w)) / sum(w), sum(w) ** -0.5, len(both)
    y = late("fair_exact.json")                                                      # the whole way against the law of all records of a small code (fair_exact.py): fairx.*
    if y:
        v["fairx.records"], v["fairx.runs"], v["fairx.exact"] = y["records"], y["runs"], y["best over matching"]
        for a, r in y["ways"].items():
            v["fairx.%s.factor" % a], v["fairx.%s.rms" % a] = r["single sweep, rms of its factor"], r["rms of L"]
            for b in ("low", "value", "high"):
                v["fairx.%s.%s" % (a, b)], v["fairx.%s.%s.se" % (a, b)] = r[b][1], r[b][2]
    y = late("fair_region.json")                                                     # which part of the circuit has to take part: region.d<distance>.*
    for d, r in (y or {}).items():
        k = "region.d%s." % d
        v[k + "runs"], v[k + "change"], v[k + "change.se"], v[k + "L.rms"], v[k + "share"], v[k + "of"] = r["both sums"], abs(r["change"][0]), r["change"][1], r["L"][1], r["share"][1], r["of"]
    y = late("share_si1000.json")                                                    # the odds against what happened, for runs chosen by their record alone: judge.d<distance>.*, from ladders judge.ladder.d<distance>.*
    for r in (y or {}).get("tests", []):
        k = "judge.%sd%d." % ("ladder." if r["way"] == "ladder" else "", r["d"])
        for a in ("runs", "right", "expected", "error", "shift", "shift.se", "factor", "factor.se", "sampled"):
            v[k + a] = r[a]
        v[k + "sure"] = r.get("too sure", 0.0)
        v[k + "sigma"], v[k + "shift.sigma"] = abs(r["right"] - r["expected"]) / r["error"], abs(r["shift"]) / r["shift.se"]
    y = late("fair_test.json")
    for d, r in (y or {}).items():
        k = "fair.d%s." % d
        for a in ("failures", "settled", "mean", "mean.se", "rms", "largest"):
            v[k + a] = r[a]
        v[k + "lost"], v[k + "share.old"], v[k + "share.new"] = r["lost at width 7"], *r["share"]
        q = [min(1, math.exp(x[4])) - min(1, math.exp(x[0])) for x in r["rows"] if x[0] is not None and math.isfinite(x[0]) and abs(x[1]) <= .05]             # the runs in which the wide cut has settled
        assert len(q) == r["settled"] and abs(sum(q) / len(q) - r["share"][1] + r["share"][0]) < 2e-4
        a = sum(q) / len(q)
        v[k + "change"], v[k + "change.se"] = a, math.sqrt(sum((x - a) ** 2 for x in q) / (len(q) - 1) / len(q))


def published_decoders(v):
    """the most accurate published decoders over the best possible one (share_si1000.json) and the law of the counts for their circuit (si1000_counts.json): keys si.law.d<d>, si.d<d>.<decoder>, si.d<d>.<way>.*, si.runs, ..."""
    y = late("si1000_counts.json")
    if y:
        for r in y["rows"]:
            k = "si.law.d%d" % r["d"]
            v[k], v[k + ".phi"], v[k + ".S"], v[k + ".A"] = r["loss"], r["phi"], r["S"], r["A"]
        for a in ("phi", "S", "A"):
            ends(v, "si.law." + a, [r[a] for r in y["rows"] if r["d"] <= 11])
    y = late("share_si1000.json")
    if not y:
        return
    short = {"PyMatching": "matching", "PyMatching with correlations": "correlated", "Libra": "libra", "AlphaQubit 2": "aq2"}
    n, wide, rulers, gains = {"runs": 0, "failures": 0, "odds": 0, "fair": 0, "checked": 0, "empty": 0}, [], [], {}
    for r in y["rows"]:
        if r["code"] != "si1000" or r["p"] != 0.0015 or "best over matching" not in r:
            continue
        k, (b, db) = "si.d%d." % r["d"], r["best over matching"]
        v[k + "loss"], v[k + "loss.se"], v[k + "share"], v[k + "share.se"] = 1 / b, db / b ** 2, b, db
        for m, s in short.items():
            if m + " over the best" in r:
                v[k + s], v[k + s + ".se"] = r[m + " over the best"]
        for a in ("limit", "scale"):
            if a in r:
                v[k + a], v[k + a + ".se"] = r[a]
            if m + " over the best, by correlated matching" in r:                    # with correlated matching as the ruler
                v[k + s + ".corr"], v[k + s + ".corr.se"] = r[m + " over the best, by correlated matching"]
                rulers.append(v[k + s + ".corr"] / v[k + s])
        sides = [q["sides"] for q in sorted(r["points"], key=lambda q: q["way"] != "count") if q.get("sides")]          # the two estimates to either side, over the value; the counted point where there is one
        sides = next((x for x in sides if x[0] is not None), sides[0] if sides else [None, None])
        for a, x in zip(("low", "high"), sides):
            if x is not None:
                v[k + "side." + a] = x
        for s in ("libra", "aq2"):                                                    # how much a decoder can still gain at most (95 %): from the lower estimate of the best one and the error of the quotient
            if k + s in v and sides[0] is not None:
                low = next(q["low"] for q in r["points"] if q.get("sides") and q["sides"][0] is not None and "low" in q)
                theirs = math.sqrt(max(0.0, (v[k + s + ".se"] / v[k + s]) ** 2 - (db / b) ** 2))              # the lower estimate comes with its own error, the published quotient with its bars
                v[k + s + ".gain"] = 1 - sides[0] / v[k + s] * math.exp(-1.645 * math.hypot(theirs, low[1] / low[0]))
                gains.setdefault(r["d"], []).append(v[k + s + ".gain"])
        two = [next((q for q in r["points"] if q["way"] == a and q["cycles"] == 120 and q.get("safe", True)), None) for a in ("count", "judge")]           # the two sets of failures: how far apart
        if all(two):
            v[k + "sets.sigma"] = abs(two[0]["ratio"] - two[1]["ratio"]) / math.hypot(two[0]["ratio.se"], two[1]["ratio.se"])
        for q in r["points"]:
            w = k + q["way"] + "."
            if q.get("safe", True):
                v[w + "loss"], v[w + "loss.se"], v[w + "odds"], v[w + "looked"] = 1 / q["ratio"], q["ratio.se"] / q["ratio"] ** 2, q["odds"], q["looked at"]
                v[w + "cycles"] = q["cycles"]
            if q.get("narrow"):
                v[w + "narrow"], v[w + "narrow.se"] = q["narrow"][0] / q["ratio"], q["narrow"][1] / q["ratio"]
            n["empty"] += q.get("empty", 0)
            if q["way"] == "judge":                                                  # the failures of matching in the runs of the plain count
                v[w + "share"], v[w + "share.se"], v[w + "above"], v[w + "failures"], v[w + "runs"] = q["ratio"], q["ratio.se"], q["above"][0] / q["share"], q["wrong"], q["runs"]
                v[w + "above.off"] = v[w + "above"] - 1
            if q["way"] == "count" and q["safe"]:
                v[w + "share"], v[w + "share.se"], v[w + "failures"] = q["ratio"], q["ratio.se"], q["wrong"]
            if q["way"] == "count" and q["cycles"] == 120:
                n["runs"] += q["runs"]
                n["failures"] += q["wrong"]
                n["odds"] += q["odds"]
            if "high" in q:                                                          # sums by chance: the estimates to either side, over the value
                n["fair"] += q["fair"]
                v[w + "high"] = q["high"][0] / q["share"] if q["way"] == "count" else q["high"][0] / q["ratio"]
                wide.append(v[w + "high"] - 1)
                if "low" in q:
                    v[w + "low"] = q["low"][0] / (q["share"] if q["way"] == "count" else q["ratio"])
                    wide.append(1 - v[w + "low"])
                if q["check"]:
                    n["checked"] += q["check"][5]
                    v[w + "check"], v[w + "check.se"] = (q["check"][i] / (q["share"] if q["way"] == "count" else q["ratio"]) for i in (2, 6))        # what a longer calculation changes, over the value
                if q.get("old"):
                    v[k + "lost"] = q["old"]["lost of all"]
    if wide:
        v["si.bracket.max"] = max(wide)
    side = {d: max(v["si.d%d.side.high" % d] - 1, 1 - v["si.d%d.side.low" % d]) for d in (5, 7, 9, 11, 15, 19, 23) if "si.d%d.side.high" % d in v and "si.d%d.side.low" % d in v}
    for d, x in side.items():                                                        # how far the estimates to either side are from the value at most
        v["si.side.d%d" % d] = x
    if 5 in side and 7 in side:
        v["si.side.small"] = max(side[5], side[7])
    for d in (3, 5, 7, 9, 11, 15, 19, 23):                                           # standard errors in units of the last figure that is printed
        for s in ("libra", "aq2", "matching", "correlated"):
            x = v.get("si.d%d.%s.se" % (d, s))
            if x:
                v["si.d%d.%s.se.last" % (d, s)] = x * (1000 if x < .0295 else 100 if x < .295 else 10 if x < 2.95 else 1)
                v["si.d%d.%s.se.two" % (d, s)] = 100 * x                              # with two decimals
    if rulers:
        ends(v, "si.rulers", rulers)
    for a, D in (("small", (3, 5, 7)), ("middle", (3, 5, 7, 9, 11)), ("all", (3, 5, 7, 9, 11, 15))):
        q = [x for d in D for x in gains.get(d, [])]
        if q:
            v["si.gain.%s.max" % a] = max(q)
    for a, x in n.items():
        v["si." + a] = x
    for s in ("libra", "aq2"):
        for a, D in (("small", (3, 5, 7)), ("large", (11, 15, 19, 23))):
            q = [v["si.d%d.%s" % (d, s)] for d in D if "si.d%d.%s" % (d, s) in v]
            if q:
                ends(v, "si.%s.%s" % (a, s), q)
    q = [r[m] for r in y["rows"] for m in ("correlated scale",) if m in r]
    if q:
        ends(v, "si.correlated.scale", [x[0] for x in q])
        v["si.correlated.scale.n"] = len(q)
    q = [v["si.d%d.scale" % d] for d in (3, 5, 7, 11, 15) if "si.d%d.scale" % d in v]
    if q:
        ends(v, "si.scale", q)
    q = y.get("others") or {}
    if q.get("law of the counts"):
        ends(v, "si.law.ratio", q["law of the counts"])
    for d, x in zip(q.get("counting at", []), q.get("counting", [])):
        v["si.d%d.ways" % d] = abs(x)


def search(v):
    """a published search for the most likely faults, judged on critical runs with exact odds (search_read.json): keys tess.<circuit>.p<noise in %>.d<distance>.long, .short, .far, .control and tess.*"""
    y = late("search_read.json")
    if not y:
        return
    q, far, ones, strip, control, off, steps, full = {}, [], [], [], [], [], [], []
    for r in y["rows"]:
        k, z = "tess.%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"]), r["over the best"]
        for n, name in (("tesseract-long-beam", "long"), ("tesseract-short-beam", "short"), ("correlated", "control")):
            if n in z:
                v[k + name], v[k + name + ".se"] = z[n][0], z[n][1]
        q[CIRCUIT[r["code"]], r["p"], r["d"]] = z["tesseract-long-beam"]
        v[k + "best"] = r["best"] * z["tesseract-long-beam"][0]                         # its error rate
        if "far" in r:                                                               # at two small codes only the runs with |J| <= 4 were decoded
            far.append(z["tesseract-long-beam"][3])
            v[k + "far"] = z["tesseract-long-beam"][3]
            v[k + "one"] = r["one far error"]
            if r["d"] <= 11:
                ones.append(r["one far error"])
            if r["d"] >= 11:
                strip.append(r["strip"])
            if r.get("common", {}).get("runs"):                                      # new runs with the odds of all
                full.append(r)
                x = r["common"]
                v[k + "all"], v[k + "all.one"], v[k + "all.common"] = x["runs"], x["one"], x["seen"]["tesseract-long-beam"][1]
                v[k + "all.loss"], v[k + "all.loss.se"] = x["over the best"]["tesseract-long-beam"]
        if "control" in r:                                                           # correlated matching at |J| <= 4: its loss in the decoded runs against that in all stored runs
            a, b, whole = r["control"]["correlated"]
            v[k + "control.sigma"] = (a - whole) / b
            control.append(v[k + "control.sigma"])
        if r["code"] == "stim" and r["p"] == .002 and r["d"] in SEARCH_COUNTED:
            n, a, b = SEARCH_COUNTED[r["d"]]
            v["tess.pub.d%d" % r["d"]], v["tess.pub.d%d.se" % r["d"]] = 1 + (a - b) / n, math.sqrt(a + b) / n
            off.append(abs(z["tesseract-long-beam"][0] - 1 - (a - b) / n) / math.hypot(z["tesseract-long-beam"][1], math.sqrt(a + b) / n))
    ends(v, "tess.long", [z[0] for z in q.values()])
    ends(v, "tess.far", far)
    ends(v, "tess.one.near", ones)
    ends(v, "tess.A.one", [v[k] for k in v if re.fullmatch(r"tess\.A\.p[0-9.]+\.d\d+\.one", k)])                             # what one more error in a clear run would add, circuit A
    x = y.get("shared", {}).get("d >= 5")
    if x:                                                                            # errors common to all programs and the sign of J, over what the sign of J loses, where every L is known
        v["tess.shared"], v["tess.shared.se"] = x["whole"]
        ends(v, "tess.shared.part", x["share"])
        w = [r["common"]["sign of J"] for r in y["rows"] if "common" in r]
        ends(v, "tess.J.beyond4", [a["4 to 6"] + a["beyond 6"] for a in w])
        ends(v, "tess.J.beyond6", [a["beyond 6"] for a in w])
        v["tess.shared.add"] = v["tess.shared.part.max"] * v["tess.J.beyond4.max"]
    if full:
        v["tess.all.runs"], v["tess.all.common"] = sum(r["common"]["runs"] for r in full), sum(r["common"]["seen"]["tesseract-long-beam"][1] for r in full)
        v["tess.all.loss.max"], v["tess.all.n"] = max(r["common"]["over the best"]["tesseract-long-beam"][0] for r in full), len(full)
        ends(v, "tess.all.one", [r["common"]["one"] for r in full if r["d"] >= 13])
    if strip:                                                                        # 4 < |J| <= 6, distance 11 and more, all points together: what errors there add if their share depends neither on the distance nor on the noise
        n, w = sum(x["runs"] for x in strip), sum(x["wrong"] for x in strip)
        x, a = 0.0, 50.0                                                             # the 95 % limit of a count: Pr(count <= w) = 5 %
        for _ in range(60):
            m = (x + a) / 2
            if sum(math.exp(-m) * m ** i / math.factorial(i) for i in range(w + 1)) > .05:
                x = m
            else:
                a = m
        ends(v, "tess.strip.mass", [x["over the best"] for x in strip])
        v["tess.strip.runs"], v["tess.strip.wrong"], v["tess.strip.beyond"] = n, w, sum(x["wrong beyond"] for x in strip)
        v["tess.strip.add"], v["tess.strip.limit"] = w / n * v["tess.strip.mass.max"], a / n * v["tess.strip.mass.max"]
    ends(v, "tess.control.sigma", [abs(x) for x in control])
    v["tess.control.n"], v["tess.control.chi2"] = len(control), sum(x * x for x in control)
    ends(v, "tess.pub.sigma", off)
    for c, p in sorted({k[:2] for k in q}):
        D = sorted(d for a, b, d in q if (a, b) == (c, p))
        ends(v, "tess.%s.p%g" % (c, 100 * p), [q[c, p, d][0] for d in D])
        steps += [(q[c, p, b][0] / q[c, p, a][0]) ** (2 / (b - a)) for a, b in zip(D, D[1:])]
    ends(v, "tess.step", steps)
    for r in y.get("lines", []):                                                     # e^(kappa (d - d0)); .two: the factor for every step of two in the distance
        k = "tess.%s.p%g." % (CIRCUIT[r["code"]], 100 * r["p"])
        for a in ("kappa", "kappa.se", "d0", "chi2", "dof"):
            v[k + a] = r[a]
        v[k + "two"], v[k + "two.se"] = math.exp(2 * r["kappa"]), 2 * r["kappa.se"] * math.exp(2 * r["kappa"])
    if y.get("lines"):
        for a in ("kappa", "d0"):
            ends(v, "tess.line." + a, [r[a] for r in y["lines"]])
        ends(v, "tess.two", [math.exp(2 * r["kappa"]) for r in y["lines"]])
    v["tess.n"] = len(q)


def limits(v):
    """the best possible decoder on critical runs (limit_read.json, limit_worth.json, two_read.json): keys best.<circuit>.p<noise in %>.d<distance>.*, best.* and two.*"""
    X, Y, Z = late("limit_worth.json"), late("limit_read.json"), late("two_read.json")
    if not (X and Y):
        return
    name = lambda r: "best.%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])                                            # noqa: E731
    for r in X:
        k = name(r)
        power(v, k + "P", r["best"])
        v[k + "P.m.se"] = r["best.se"] * 10 ** v[k + "P.e"]
        v[k + "P.rel"], v[k + "runs"], v[k + "odds"] = r["best.se"] / r["best"], r["runs"], r["with the odds"]
        for q in ("matching", "correlated", "joint", "phi", "noise.best", "noise.correlated", "noise.joint", "share.correlated", "share.joint"):
            if r.get(q) is not None:
                v[k + q] = r[q]
                v[k + q + ".se"] = r.get(q + ".se") or 0
        if "published" in r:
            v[k + "published.sigma"] = abs(r["published.sigma"])
        v[k + "over.matching"], v[k + "over.matching.se"] = 1 / r["matching"], r["matching.se"] / r["matching"] ** 2
        if "correlated" in r:
            v[k + "correlated.over.matching"] = r["correlated"] / r["matching"]
            v[k + "correlated.over.matching.se"] = r["correlated"] / r["matching"] * math.hypot(r["correlated.se"] / r["correlated"], r["matching.se"] / r["matching"])
    for r in Y:
        k, y, e = name(r), r["value"], r["se"]
        for G in (6, 9):                                                              # behind two checks, over the errors of matching: the best possible decoder, and with the sign of J
            for g in (2, 3, 4):
                q = "two G%d g%d " % (G, g)
                if q + "sign of L" in y:
                    v[k + "two.G%d.g%d" % (G, g)], v[k + "two.G%d.g%d.se" % (G, g)] = y[q + "sign of L"] / y["P"], e[q + "sign of L"] / y["P"]
                    v[k + "two.G%d.g%d.over.best" % (G, g)], v[k + "two.G%d.g%d.over.best.se" % (G, g)] = y[q + "sign of L"], e[q + "sign of L"]
        for g in (1, 2, 3):
            for c in "LJ":
                v[k + "%s.root.g%d" % (c, g)], v[k + "%s.root.g%d.se" % (c, g)] = y["%s root %g" % (c, g)], e["%s root %g" % (c, g)]
                v[k + "%s.worst.g%d" % (c, g)], v[k + "%s.WP.g%d" % (c, g)] = y["%s worst %g" % (c, g)], y["%s W %g" % (c, g)]
        for G in (6, 9):
            if "best beyond D %g" % G in y:
                v[k + "beyond.D%d" % G] = y["best beyond D %g" % G]
        v[k + "beyond.J4"], v[k + "correlated.over.L1"] = y["best beyond J 4"], y["L worst 1"] / y["correlated"]
        if "J beyond J 4" in y:
            v[k + "loss.J4"] = y["J beyond J 4"] - y["best beyond J 4"]                          # what the sign of J loses where |J| > 4
    curve = {(r["code"], r["p"], r["d"]): dict(zip(r["t"], r["lnF"])) for r in j("processors", "law_curves.json")}
    first = {}
    for r in X:                                       # what matching loses where |D| > 13, in units of the errors of the best decoder; the stored law ends at -12, and ln F is concave, so a straight line is a limit
        f = curve.get((r["code"], r["p"], r["d"]))
        if f:
            v[name(r) + "loss.D13"] = first[r["code"], r["p"], r["d"]] = math.exp(2 * f[-12.0] - f[-11.0] - f[0.0]) * r["matching"]
    ends(v, "best.loss.D13", list(first.values()))
    P = {(r["code"], r["p"], r["d"]): r for r in X}
    odd = [r for r in X if r["d"] % 2]
    far = [r for r in odd if r["d"] >= 7]
    v["best.n"], v["best.runs"], v["best.d.max"] = len(X), sum(r["with the odds"] for r in X), max(r["d"] for r in X)
    v["best.rel.max"], v["best.truth.bins"] = max(r["best.se"] / r["best"] for r in X), sum(r["truth.bins"] for r in X)
    v["best.truth.chi2"], v["best.truth.per"] = sum(r["truth.chi2"] for r in X), sum(r["truth.chi2"] for r in X) / sum(r["truth.bins"] for r in X)
    q = [r["published.sigma"] for r in X if "published" in r]
    if q:
        v["best.published.n"], v["best.published.max"], v["best.published.per"], v["best.published.chi2"] = len(q), max(map(abs, q)), sum(x * x for x in q) / len(q), sum(x * x for x in q)
        for r in X:
            if "published" in r:
                power(v, name(r) + "published", r["published"])
                v[name(r) + "published.m.se"] = r["published.se"] * 10 ** v[name(r) + "published.e"]
    for c in CIRCUIT:
        for p in sorted({r["p"] for r in odd if r["code"] == c}):
            z, k = sorted((r for r in odd if (r["code"], r["p"]) == (c, p)), key=lambda r: r["d"]), "best.%s.p%g." % (CIRCUIT[c], 100 * p)
            v[k + "d.max"] = z[-1]["d"]
            ends(v, k + "step", [(b["matching"] / a["matching"]) ** (2 / (b["d"] - a["d"])) for a, b in zip(z, z[1:])])
            z = [r for r in z if r["d"] >= 7]
            for n in ("phi", "share.correlated", "share.joint", "noise.best", "matching", "correlated", "joint"):
                ends(v, k + n, [r[n] for r in z if n in r])
    for n in ("share.correlated", "share.joint", "noise.best", "phi"):
        ends(v, "best." + n, [r[n] for r in odd if r["d"] >= 9 and n in r])
    V = {(r["code"], r["p"], r["d"]): r["value"] for r in Y if r["d"] % 2}
    for c in "LJ":
        for g in (1, 2, 3):
            ends(v, "best.%s.root.g%d" % (c, g), [y["%s root %g" % (c, g)] for (_a, _p, d), y in V.items() if d >= 7])
    ends(v, "best.L1.over.correlated", [y["L worst 1"] / y["correlated"] for (_a, _p, d), y in V.items() if d >= 7])
    ends(v, "best.L1.worst", [y["L worst 1"] for (_a, _p, d), y in V.items() if d >= 7])
    ends(v, "best.L1.worst.all", [y["L worst 1"] for y in V.values()])
    ends(v, "best.L3.worst.all", [y["L worst 3"] for y in V.values()])
    v["best.beyond8.max"] = max(y["best beyond J 8"] for (_a, _p, d), y in V.items() if d >= 5)                               # runs without odds: the sign of J stands for that of L
    ends(v, "best.L1.over.joint", [y["L worst 1"] / y["J"] for (_a, _p, d), y in V.items() if d >= 9])
    ends(v, "best.beyond", [r["beyond"] for r in X if "beyond" in r])
    ends(v, "best.correlated.from7", [r["correlated"] for r in odd if r["d"] >= 7 and "correlated" in r])
    for d in sorted({r["d"] for r in odd}):                                           # what the fixed limits of the decoder in three steps lose, by distance
        for a in ("J4", "D13"):
            q = [v[name(r) + "loss." + a] for r in odd if r["d"] == d and name(r) + "loss." + a in v]
            if q:
                ends(v, "best.loss.%s.d%d" % (a, d), q)
    for q in ("worst", "correlated", "best"):                                         # two checks, over matching, by distance
        for d in sorted({r["d"] for r in Z or [] if r["d"] % 2}):
            ends(v, "two.d%d.%s" % (d, q), [r["value"]["G%g g3 %s" % (max(r["margins"]), q)] for r in Z if r["d"] == d])
    for r in Z or []:                                                                  # how many times fewer errors than matching
        k, G = "two.%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"]), max(r["margins"])
        v[k + "gain"], v[k + "gain.correlated"] = 1 / r["value"]["G%g g3 worst" % G], 1 / r["value"]["G%g g3 correlated" % G]
    ends(v, "best.beyond.J4", [y["best beyond J 4"] for (_a, _p, d), y in V.items() if d >= 7])
    ends(v, "best.loss.J4", [y["J beyond J 4"] - y["best beyond J 4"] for y in V.values() if "J beyond J 4" in y])
    for G in (6, 9):
        ends(v, "best.beyond.D%d" % G, [y["best beyond D %g" % G] for y in V.values() if "best beyond D %g" % G in y])
    for r in Z or []:
        k, G, y = "two.%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"]), max(r["margins"]), r["value"]
        v[k + "G"] = G
        for q in ("worst", "best", "sign", "correlated"):
            v[k + q] = y["G%g g3 %s" % (G, q)]
            v[k + q + ".se"] = r["se"].get("G%g g3 %s" % (G, q), 0)
        v[k + "sign.alone"], v[k + "sign.alone.se"] = y["J/P"], r["se"]["J/P"]
        v[k + "gain.se"] = v[k + "worst.se"] / v[k + "worst"] ** 2
        for g in (1, 2, 3):
            v[k + "odds.g%d" % g] = y["odds %d" % g]
    if Z:
        ends(v, "best.J.slope.all", [r["value"]["odds %d" % g] for r in Z for g in (1, 2, 3) if max(r["se"]["odds %d" % h] for h in (1, 2, 3)) < 0.05])      # not from the few runs of the networks beyond distance 13
        z = [r["value"] for r in Z if r["d"] >= 7 and r["d"] % 2]
        for g in (1, 2, 3):
            ends(v, "two.odds.g%d" % g, [y["odds %d" % g] for y in z])


def savings(v):
    """the room that is left for any decoder, in qubits: the distance at which the best possible decoder has the error rate that another one has at distance D (straight line of the logarithm between
    two odd distances that were measured, never beyond them), and the qubits 2 d^2 - 1 of a patch that this saves: keys save.<circuit>.p<noise in %>.D<distance>.<decoder>, ....d"""
    X = late("limit_worth.json")
    if not X:
        return
    far = {}
    for r in j("processors", "draw_read.json")["points"]:
        if r["spoil"] is None and r["basis"] == "X" and r["code"] == "ours" and r["T"] == r["d"]:
            far[r["p"], r["d"]] = r["P"]
    for c in CIRCUIT:
        for p in sorted({r["p"] for r in X if r["code"] == c}):
            z = sorted((r for r in X if (r["code"], r["p"]) == (c, p) and r["d"] % 2), key=lambda r: r["d"])
            if len(z) < 2:
                continue
            L = [(r["d"], math.log(r["best"])) for r in z]
            want = [(r["d"], n, r["best"] * r[n]) for r in z for n in ("matching", "correlated", "joint") if n in r]
            want += [(d, "matching", P) for (q, d), P in far.items() if c == "ours" and q == p and d > z[-1]["d"]]
            for D, n, P in want:
                for end, line, y in (("", L, math.log(P)), (".round", [(a, u - math.log(a)) for a, u in L], math.log(P / D))):     # experiments of d rounds, and errors per round
                    for (a, u), (b_, w) in zip(line, line[1:]):
                        if u >= y >= w:
                            d = a + (b_ - a) * (u - y) / (u - w)
                            k = "save.%s.p%g.D%d.%s" % (CIRCUIT[c], 100 * p, D, n)
                            v[k + end], v[k + ".d" + end] = 1 - (2 * d * d - 1) / (2 * D * D - 1), d
                            if not end:
                                v["save.%s.p%g.%s.top" % (CIRCUIT[c], 100 * p, n)], v["save.%s.p%g.%s.D" % (CIRCUIT[c], 100 * p, n)] = v[k], D
                            break


def qubits(v):
    """the distance and the qubits that a decoder needs for a wanted error rate (qubits.json): keys qubits.<circuit>.p<noise in %>.t<k: one error in 10^k rounds>.<decoder> and ....d, ....save; qubits.save.*"""
    X = {}
    for r in late("qubits.json") or []:
        k = "qubits.%s.p%g.t%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["target"])
        for n, d in r["distance"].items():
            s = {"one check": "one", "two checks": "two"}.get(n, n)                      # any decoder behind one check, behind both
            v[k + s], v[k + s + ".d"], v[k + s + ".d.se"], v[k + s + ".over"], v[k + s + ".fewer"] = r["qubits"][n], *d, r["over matching"][n], -r["over matching"][n]
            if n in r["saved by the best"]:
                v[k + n + ".save"] = r["saved by the best"][n][0]
                for a in ("", "p%g." % (100 * r["p"])):
                    X.setdefault("qubits.save.%s%s" % (a, n), []).append(v[k + n + ".save"])
        X.setdefault("qubits.d.se", []).extend(d[1] for d in r["distance"].values())
        if "one check" in r["distance"]:                                                  # what one check costs in units of distance
            X.setdefault("qubits.one.step.p%g" % (100 * r["p"]), []).append(r["distance"]["one check"][0] - r["distance"]["matching"][0])
    for r in (late("qubits_si1000.json") or {"rows": []})["rows"]:                      # the test on which the published decoders are compared: keys qubits.test.t<k>.<decoder>, ....d, ....save (and .se)
        for n, d in r["distance"].items():
            k = "qubits.test.t%d.%s" % (r["target"], n)
            v[k], v[k + ".d"], v[k + ".d.se"] = r["qubits"][n], *d
            if n in r["saved by the best"]:
                v[k + ".save"], v[k + ".save.se"] = r["saved by the best"][n]
                X.setdefault("qubits.test.save.%s" % n, []).append(v[k + ".save"])
    for k, x in X.items():
        ends(v, k, x)


def on_critical(v):
    """decoders tested on critical runs (drawn_read.json): keys crit.<circuit>.p<noise in %>.d<distance>.<decoder>.*"""
    y = late("drawn_read.json")
    if not y:
        return
    runs, S = 0, {}
    for r in y["points"]:
        i, k = r["g"].index(3.0), "crit.%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])
        runs += r["runs"]
        v[k + "runs"], v[k + "W"], v[k + "B"], v[k + "W.se"], v[k + "B.se"] = r["runs"], r["W"][i][0], r["B"][i][0], r["W"][i][1], r["B"][i][1]
        v[k + "reference.open"], v[k + "runs.r"] = r["open wrong, reference"][i][0], float("%.2g" % r["runs"])
        for a, x in r["decoders"].items():
            for q in ("behind", "v", "open"):
                v[k + a + "." + q], v[k + a + "." + q + ".se"] = x[q][i]
            v[k + a + ".alone"], v[k + a + ".alone.se"] = x["alone"][:2]
            v[k + a + ".over.B"] = x["behind"][i][0] / r["B"][i][0]
            S.setdefault((CIRCUIT[r["code"]], 100 * r["p"], a), []).append((r["d"], x["behind"][i][0], x["v"][i][0], x["alone"][0]))
    v["crit.runs"] = runs
    for (c, p, a), q in S.items():
        for n, what in ((1, "behind"), (2, "v"), (3, "alone")):
            ends(v, "crit.%s.p%g.%s.%s" % (c, p, a, what), [x[n] for x in q])


def networks_alone(v):
    """released networks without a check and behind two (net_law.json, two_nets.json): keys alone.<circuit>.p<noise in %>.d<distance>.<decoder>.*, nets.d<distance>.<decoder>.*"""
    for r in late("net_law.json") or []:
        k = "alone.%s.p%g.d%d.%s." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"], r["decoder"])
        v[k + "beta"], v[k + "beta.se"], v[k + "whole"], v[k + "q0"], v[k + "chi2"], v[k + "dof"], v[k + "at"] = (r[x] for x in ("beta", "beta.se", "whole", "q0", "chi2", "dof", "most at D"))
    for r in late("two_nets.json") or []:
        k, y, s = "nets.d%d." % r["d"], r["value"], r["se"]
        for n in ("fast", "accurate", "correlated", "sign", "worst", "best"):
            if "G9 g3 " + n not in y:                                                 # beyond distance 13 not every network was run
                continue
            v[k + n], v[k + n + ".se"], v[k + n + ".gain"] = y["G9 g3 " + n], s["G9 g3 " + n], 1 / y["G9 g3 " + n]
            v[k + n + ".se.last"] = 1000 * s["G9 g3 " + n]                              # standard error in units of the third decimal
        v[k + "runs"] = r["runs"]
        for n, x in r.get("runs of", {}).items():
            v[k + n + ".runs"] = x
    for r in (late("whole_read.json") or {}).get("rows", []):                         # all errors of a network, counted on ordinary runs, no list and no check
        for n, x in r["decoders"].items():
            k = "whole.%s.p%g.d%d.%s." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"], n)
            v[k + "wrong"], v[k + "ratio"], v[k + "ratio.se"], v[k + "runs"], v[k + "expected"], v[k + "G"] = x["wrong runs"], *x["ratio"], r["runs"], r["P"] * r["runs"], r["G"]
            v[k + "runs.m"], v[k + "share"] = r["runs"] / 1e8, math.exp(-.05 * (r["G"] - 28)) if r["d"] == 17 else 1.0            # the smallest share of the runs that were asked (whole_job in launch.py)
    y = [r for r in late("two_nets.json") or [] if r["d"] <= 13 and "G9 g1 accurate" in r["value"]]                     # with the inner margin 1
    for n in ("fast", "accurate"):
        ends(v, "nets.g1.%s.over.sign" % n, [r["value"]["G9 g1 " + n] / r["value"]["G9 g1 sign"] for r in y])
    for n in ("fast", "accurate"):
        ends(v, "nets.far.%s.runs" % n, [v[k] for k in v if re.fullmatch(r"nets\.d(15|17|21)\.%s\.runs" % n, k)])
    ends(v, "nets.runs", [v[k] for k in v if re.fullmatch(r"nets\.d(7|9|11|13)\.runs", k)])
    ends(v, "nets.far.runs", [v[k] for k in v if re.fullmatch(r"nets\.d(15|17|21)\.runs", k)])
    y = late("drawn_read.json")
    for r in y["points"] if y else []:
        k, i = "crit.%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"]), r["g"].index(3.0)
        for a, x in r["decoders"].items():
            if x["up to"] >= 20:
                v[k + a + ".tamed"] = x["alone"][0] / x["behind"][i][0]                 # what the check with g = 3 takes away
                for D, z in x["errors with D above"].items():
                    v[k + a + ".beyond" + D], v[k + a + ".beyond%s.se" % D] = z


def reaching(v):
    """the decoder in three steps on ordinary runs (law-reach-b): keys reached.p<noise in %>.d<distance>.*"""
    y = late("reach_read.json")
    if not y:
        return
    near = {5: (968, 2.0e6), 7: (3474, 4.8e7), 9: (1041, 1.0e8), 11: (1672, 1.34e9), 13: (214, 1.25e9)}                          # arXiv:2612.06400, Table VIII, p = 0.2 %
    dev, T = [], {}
    for r in y["points"]:
        k, n, e, sec = "reached.p%g.d%d." % (100 * r["p"], r["d"]), r["runs"], r["errors"], r["seconds"]
        v[k + "runs"], v[k + "matching"], v[k + "correlated"], v[k + "joint"], v[k + "this"] = n, *e
        if e[3]:
            power(v, k + "P", e[3] / n)
            v[k + "P.m.se"] = v[k + "P.m"] / math.sqrt(e[3])
            v[k + "over.matching"], v[k + "over.correlated"], v[k + "over.joint"] = e[0] / e[3], e[1] / e[3], e[2] / e[3]
        us = lambda *w: 1e6 * sum(sec[x] for x in w) / n / r["T"]                                                               # noqa: E731
        v[k + "us"], v[k + "us.correlated"], v[k + "us.matching"] = us("matching", "doubt", "asked again", "joint", "odds"), us("correlated"), us("matching")
        v[k + "time"] = T[r["p"], r["d"]] = v[k + "us"] / v[k + "us.correlated"]
        v[k + "asked.J"], v[k + "asked.L"] = r["steps"][0] / n, r["steps"][1] / n
        v[k + "gap.over"] = sec["doubt"] / sec["matching"]
        if r["p"] == .002 and r["d"] in near and e[3]:
            a, m = near[r["d"]]
            v[k + "published"], v[k + "sigma"] = a / m, abs(e[3] / n - a / m) / math.sqrt((a / m) * (1 / n + 1 / m))
            dev.append(v[k + "sigma"])
    ends(v, "reached.gap.over", [x for k, x in v.items() if k.startswith("reached.p") and k.endswith(".gap.over")])
    if dev:
        v["reached.sigma.max"], v["reached.published.n"] = max(dev), len(dev)
    for p in (.001, .002):
        q = [d for (a, d), x in T.items() if a == p and x <= 1]
        if q:
            v["reached.p%g.faster.from" % (100 * p)] = min(d for d in q if all(T[p, e] <= 1 for a, e in T if a == p and e >= d) or d == max(q))


def recorded_odds(v):
    """the exact odds of recorded runs (device_odds.json): keys recorded.d<distance>.<cycles>.<noise model>.*"""
    y = late("device_odds.json")
    if not y:
        return
    for name, g in y["groups"].items():
        w = name.split()
        if len(w) < 5 or w[-1] in "XZ":
            continue
        k = "recorded.d%s.%s.%s." % (w[0][2:], w[1], w[3])
        v[k + "runs"], v[k + "this"], v[k + "matching"], v[k + "joint"], v[k + "with"] = g["runs"], g["odds"], g["matching"], g["joint"], g["with L"] / max(1, g["chosen"])
        v[k + "whole"], v[k + "whole.se"], v[k + "without"] = *g["odds, whole"], (g["chosen"] - g["with L"]) / g["runs"]            # without: part of all runs whose sum did not end; there the sign of J is taken
        v[k + "chosen"], v[k + "whole.off"] = g["chosen"], g["odds, whole"][1]
        for (_a, _b, n, m), a in zip(g.get("chosen and with L, by |J|", []), ("near", "middle", "far")):
            v[k + "with." + a] = m / max(1, n)
        v[k + "alone"], v[k + "alone.J"] = g["one answer left"] / g["runs"], g["odds, J where one answer is left"]                    # one of the two answers had no explanation left within the width of the cut
        for a, n in g["deposited"].items():
            v[k + "deposited." + a.replace(" ", "_")] = n
        if g["deposited"]:
            v[k + "best.deposited"] = min(g["deposited"].values())
            v[k + "over.best.deposited"] = g["odds"] / v[k + "best.deposited"]
            v[k + "less"] = 1 - v[k + "over.best.deposited"]
            q = min(g["deposited"], key=g["deposited"].get)                              # only the runs count in which one of the two is wrong and the other is not
            v[k + "less.se"] = math.sqrt(sum(g["pairs (only this wrong, only the other)"][q])) / g["deposited"][q]
            for a, q in g["deposited"].items():
                v[k + "over." + a.replace(" ", "_")] = q / g["odds"]
        if "limit from failures" in g:
            v[k + "expected"], v[k + "count.over.expected"] = g["expected"], g["odds"] / g["expected"]
            ends(v, k + "limit", [x for x, _e in g["limit from failures"].values()])
            v[k + "limit.n"] = len(g["limit from failures"])
        if "libra_rl" in g["deposited"]:                                                # the count that is expected if every run in doubt had its odds, over the best deposited answers
            n = g["deposited"]["libra_rl"]
            v[k + "whole.less.harmony"] = 1 - g["odds, whole"][0] / g["deposited"]["harmony_rl"]
            v[k + "whole.less"], v[k + "whole.less.se"] = 1 - g["odds, whole"][0] / n, math.hypot(g["odds, whole"][1], math.sqrt(sum(g["pairs (only this wrong, only the other)"]["libra_rl"]))) / n
        if "slope 1-4" in g:
            v[k + "slope"], v[k + "slope.se"] = g["slope 1-4"]
        for m, z in g["law"].items():
            v[k + "root.g" + m], v[k + "root.g" + m + ".se"] = z["root"]
            v[k + "y.g" + m], v[k + "y.g" + m + ".se"] = z["y/sqrt x"]
            v[k + "worst.g" + m] = z["worst"]
    for name, g in (late("device_odds_second.json") or {"groups": {}})["groups"].items():                                       # the runs with 13 cycles at distance 7 once more, with wider sums
        if name.split()[-1] not in "XZ":
            v["recorded.second.this"], v["recorded.second.alone"], v["recorded.second.alone.n"] = g["odds"], g["one answer left"] / g["runs"], g["one answer left"]


def circuit_share(v):
    """the share without a trace from the shortest paths of the circuit (trace_circuit.json) and the largest distances near zero noise: keys paths.*, zero.*"""
    X = {(CIRCUIT[r["code"]], r["basis"], r["d"]): r for r in j("processors", "trace_circuit.json")}
    for (c, b, d), r in X.items():
        v["paths.%s.%s.d%d.phi" % (c, b, d)], v["paths.%s.%s.d%d.loss" % (c, b, d)] = r["phi"], r["loss"]
    import importlib.util
    s = importlib.util.spec_from_file_location("trace_law", os.path.join(ROOT, "processors", "trace_law.py"))
    T = importlib.util.module_from_spec(s)
    s.loader.exec_module(T)
    for r in j("processors", "limit_zero.json") + (late("limit_zero_far.json") or []):
        k = (CIRCUIT[r["code"]], r["basis"], r["d"])
        n = "zero.%s.%s.d%d" % k
        y, e = near_zero(v, r, k[0]) if n not in v else (v[n], v.get(n + ".se", 0.0))     # (the distances that come last)
        if r["d"] % 2 and k in X and r["d"] >= 5:
            v[n + ".phi"], v[n + ".phi.se"] = T.solve(r["d"], 1 / y), abs(T.solve(r["d"], 1 / (y + e)) - T.solve(r["d"], 1 / (y - e))) / 2
            v[n + ".below"] = (X[k]["phi"] - v[n + ".phi"]) * r["d"]                      # the distance to the count of the paths, times d
    ends(v, "zero.below", [v[k] for k in list(v) if k.startswith("zero.") and k.endswith(".below")])
    for k in [k for k in v if re.fullmatch(r"zero\.[AB]\.[XZ]\.d1[13]", k)]:
        v[k + ".se.last"] = v[k + ".se"] * (10 if k.endswith("d11") else 1)                                                        # in units of the last printed figure (30.4 and 53)
    v["zero.low.max"] = max(1 - 1 / (1 + v[k]) for k in list(v) if re.fullmatch(r"zero\.[AB]\.[XZ]\.d\d+\.low", k))         # how much less than the limit the runs at p = 1e-6 gave for the loss


def joint_measurement(v):
    """the outcome of a joint measurement of two logical qubits by lattice surgery, on critical runs (joint_read.json): keys joint.<outcome|patch|memory>.p<per cent>.d<d>.* and ranges"""
    J = late("joint_read.json")
    if not J:
        return
    for r in J:
        t = "joint.%s.p%g.d%d." % (r["what"], 100 * r["p"], r["d"])
        if "both" in r:
            b = r["both"]
            for k in ("worst", "best", "correlated"):
                for g, (x, e) in zip(b["margins"], b[k]):
                    v[t + "two.%s.g%g" % (k, g)], v[t + "two.%s.g%g.se" % (k, g)] = x, e
            v[t + "two.J"], v[t + "two.J.se"] = b["J"]
            continue
        v[t + "P"], v[t + "P.se"], v[t + "failures"] = r["P"], r["P.se"], r["failures of matching"]
        if "P over memory" in r:
            v[t + "over"], v[t + "over.se"] = r["P over memory"], r["P over memory.se"]
        for g in (1.0, 2.0, 3.0):
            i = r["margins"].index(g)
            for name, key in (("W", "W/P"), ("B", "P/B"), ("mean", "mean"), ("correlated", "correlated/P")):
                v[t + "%s.g%g" % (name, g)], v[t + "%s.g%g.se" % (name, g)] = r[key][i], r[key + ".se"][i]
            v[t + "list.g%g" % g] = r["list"][i]
    out = [r for r in J if r["what"] == "outcome" and "both" not in r]
    far = [r for r in out if r["d"] >= 5]
    g3 = lambda r, k: r[k][r["margins"].index(3.0)]                                                                          # noqa: E731
    v["joint.n"], v["joint.d.max"] = len(out), max(r["d"] for r in out)
    v["joint.failures.min"] = min(r["failures of matching"] for r in out)
    for d0, q in (("", far), (".d7", [r for r in out if r["d"] >= 7])):
        if q:
            v["joint.mean.off%s" % d0] = max(abs(r["mean"][r["margins"].index(g)] - 1) for r in q for g in (1.0, 2.0, 3.0))
            for k, name in (("W/P", "W"), ("P/B", "B"), ("correlated/P", "correlated")):
                v["joint.%s%s.min" % (name, d0)], v["joint.%s%s.max" % (name, d0)] = min(g3(r, k) for r in q), max(g3(r, k) for r in q)
    x = [r["P over memory"] for r in out if "P over memory" in r]
    if x:
        v["joint.over.min"], v["joint.over.max"] = min(x), max(x)
    x = [abs(r["counted"]["sigma"]) for r in J if "counted" in r]
    if x:
        v["joint.counted.n"], v["joint.counted.sigma"] = len(x), max(x)                                                      # drawn against counted, largest difference in standard errors
    memory = {(r["p"], r["d"]): r for r in J if r["what"] == "memory" and "both" not in r}
    y = [abs(r["mean"][r["margins"].index(g)] - memory[r["p"], r["d"]]["mean"][r["margins"].index(g)]) for r in far if (r["p"], r["d"]) in memory for g in (1.0, 2.0, 3.0)]
    if y:
        v["joint.mean.from memory"] = max(y)


def zero_lines(v):
    """the losses in the limit p -> 0 as an exponential of the distance, d = 5 to 13, least squares of the logarithms: keys zero.line.<circuit>.<decoder>.kappa, .d0, .chi2, .free"""
    for c, b in (("A", "X"), ("B", "Z")):
        for s, n in (("", "matching"), (".correlated", "correlated"), (".joint", "J")):
            q = [(d, v["zero.%s.%s.d%d%s" % (c, b, d, s)], v["zero.%s.%s.d%d%s.se" % (c, b, d, s)]) for d in (5, 7, 9, 11, 13)]
            w = [(y / e) ** 2 for _, y, e in q]
            m, h = sum(a * d for a, (d, _, _) in zip(w, q)) / sum(w), sum(a * math.log(y) for a, (_, y, _) in zip(w, q)) / sum(w)
            k = sum(a * (d - m) * (math.log(y) - h) for a, (d, y, _) in zip(w, q)) / sum(a * (d - m) ** 2 for a, (d, _, _) in zip(w, q))
            t = "zero.line.%s.%s." % (c, n)
            v[t + "kappa"], v[t + "d0"], v[t + "free"] = k, m - h / k, len(q) - 2
            v[t + "chi2"] = sum(a * (math.log(y) - h - k * (d - m)) ** 2 for a, (d, y, _) in zip(w, q))


def any_noise(v):
    """what matching loses at any noise, one constant m (noise_law.json), the exact sums at distance 3 (noise_exact.json) and the count on the circuit (trace_touch.json): keys noise.*"""
    L = j("processors", "noise_law.json")
    for k in ("m", "m.se", "chi2", "numbers", "parameters", "rms", "largest", "c"):
        v["noise." + k] = L[k]
    for p in (.0005, .001):                                                           # matching with correlations against c^t, circuit B
        off = [abs(r["off correlated"]) for r in L["found"] if r["code"] == "stim" and r["p"] == p and r.get("off correlated") is not None]
        if off:
            v["noise.correlated.p%g.off.min" % (100 * p)], v["noise.correlated.p%g.off.max" % (100 * p)] = min(off), max(off)
    import importlib.util
    s = importlib.util.spec_from_file_location("noise_law", os.path.join(ROOT, "processors", "noise_law.py"))
    N = importlib.util.module_from_spec(s)
    s.loader.exec_module(N)
    from scipy.optimize import brentq
    for r in L["known"]:
        k = "noise.%s.p%g.d%d" % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])
        v[k], v[k + ".law"], v[k + ".off"] = r["loss"], r["law"], r["loss"] / r["law"] - 1
        if r["d"] <= 9:                                                               # q of this point alone, with the share that was measured near zero noise
            phi = N.TL.solve(r["d"], 1 / v["zero.%s.%s.d%d.runs" % (CIRCUIT[r["code"]], N.BASIS[r["code"]], r["d"])])      # as in noise_law.json
            q = brentq(lambda q: N.left(r["d"], phi, q) - 1 / r["loss"], 1e-9, 1)
            v[k + ".q"], v[k + ".m"] = q, -math.log(1 - q) / r["p"]
    ends(v, "noise.B.m", [v[k] for k in list(v) if re.fullmatch(r"noise\.B\.p[\d.]+\.d\d+\.m", k)])
    for r in L["expected"]:
        k = "noise.%s.p%g.d%d" % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])
        v[k + ".law"] = r["law"]
    for r in L["step"]:
        v["noise.step.%s.p%g" % (CIRCUIT[r["code"]], 100 * r["p"])] = r["step"]
    for r in L.get("found", ()):
        k = "noise.new.%s.p%g.d%d" % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])
        v[k + ".off"] = r["off"]
    if "found" in L:
        for name, want in (("near", lambda d: d <= 9), ("far", lambda d: d >= 11)):
            v["noise.new.%s.off" % name] = max(abs(r["off"]) for r in L["found"] if want(r["d"]))
        for a, b in (("all", "all"), ("ours", "A"), ("stim", "B"), ("small", "small"), ("large", "large")):
            if "new fit " + a in L:
                for k in ("m", "m.se", "rms", "largest"):
                    v["noise.new.%s.%s" % (b, k)] = L["new fit " + a][k]
        for p, (c, e) in L.get("c of each noise", {}).items():
            v["noise.new.c.p%g" % (100 * float(p))], v["noise.new.c.p%g.se" % (100 * float(p))] = c, e
    X, G = [r for r in j("processors", "noise_exact.json") if "m" in r], {}
    for r in X:
        k = "%s.%s.T%d" % (CIRCUIT[r["code"]], r["basis"], r["T"])
        v["noise.d3.%s.p%g.m" % (k, 100 * r["p"])], v["noise.d3.%s.p%g.share" % (k, 100 * r["p"])] = r["m"], r["share"]
        G.setdefault(k, []).append(r["m"])
    for k, x in G.items():
        ends(v, "noise.d3.%s.m" % k, x)
        v["noise.d3.%s.drift" % k] = 1 - min(x) / max(x)
    ends(v, "noise.d3.drift", [v["noise.d3.%s.drift" % k] for k in G])
    ends(v, "noise.d3.m", [r["m"] for r in X])
    for r in j("processors", "trace_touch.json"):
        k = "noise.touch.%s.d%d" % (CIRCUIT[r["code"]], r["d"])
        v[k], v[k + ".accidental"], v[k + ".together"] = r["touch"], r["accidental"], r["together"]


def sites(v):
    """what matching loses at any noise from counts on the circuit, nothing fitted (trace_sites.json, trace_touch.json): keys sites.*"""
    L = j("processors", "trace_sites.json")
    v["sites.rms"], v["sites.largest"], v["sites.rms.counted"], v["sites.rms.touch"], v["sites.rms.accidental"] = L["rms"], L["largest"], L["rms, all counted"], L["rms, touch alone"], L["rms, accidental alone"]
    v["sites.factor.touch"], v["sites.factor.accidental"], v["sites.rms.free"] = L["factors"]
    for r in L["known"]:
        k = "sites.%s.p%g.d%d" % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])
        v[k], v[k + ".off"] = r["sites"], r["loss"] / r["sites"] - 1
    for r in L["expected"]:
        v["sites.%s.p%g.d%d" % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])] = r["sites"]
    for r in L["step"]:
        v["sites.step.%s.p%g" % (CIRCUIT[r["code"]], 100 * r["p"])] = r["step"]
    if L["found"]:
        v["sites.new.rms"], v["sites.new.n"] = L["rms, new"], len(L["found"])
        for name, want in (("near", lambda d: d <= 9), ("far", lambda d: d >= 11)):
            v["sites.new.%s.off" % name] = max(abs(r["off"]) for r in L["found"] if want(r["d"]))
        v["sites.new.max"], v["sites.new.loss.max"] = max(abs(r["off"]) for r in L["found"]), max(r["loss"] for r in L["found"])
        before = {(r["code"], round(r["p"], 7), r["d"]) for r in L["known"]}
        v["sites.new.unseen"] = sum((r["code"], round(r["p"], 7), r["d"]) not in before for r in L["found"])
        v["sites.new.factor.touch"], v["sites.new.factor.accidental"], v["sites.new.rms.free"] = L["factors, new"]
        if "rms, d >= 13" in L:
            v["sites.new.rms13"], v["sites.new.rms13.one"] = L["rms, d >= 13"]
        both = [r["off"] for r in L["found"]] + [r["loss"] / r["sites"] - 1 for r in L["known"] if r["code"] == "stim"]
        v["sites.all.n"], v["sites.all.rms"] = len(both), math.sqrt(sum(math.log(1 + x) ** 2 for x in both) / len(both))
    X = [r for r in j("processors", "trace_touch.json") if r["d"] >= 5 and r["d"] <= 15]
    for c in "AB":
        ends(v, "sites.S.%s" % c, [r["touch"] for r in X if CIRCUIT[r["code"]] == c])
        ends(v, "sites.A.%s" % c, [r["accidental"] for r in X if CIRCUIT[r["code"]] == c])
    ends(v, "sites.S", [r["touch"] for r in X])
    ends(v, "sites.A", [r["accidental"] for r in X])


def undecided(v):
    """what a decoder loses, from the runs in which its gap is a tie (tie_law.json and its kin, tie_device.json): keys ties.*"""
    X, W = late("tie_law.json"), late("limit_worth.json")
    if not (X and W):
        return
    rms = lambda q: math.sqrt(sum(x * x for x in q) / len(q))                                                                   # noqa: E731
    for key, name in (("", "tie_law.json"), ("even.", "tie_law_even.json"), ("wide.", "tie_law_wide.json"), ("zero.", "tie_law_zero.json"), ("late.", "tie_law_late.json")):
        Y = late(name)
        if not Y:
            continue
        if key == "zero.":                                                              # the losses counted at p = 1e-6, corrected to the limit (near_zero)
            for r in Y:
                f = 1 + v.get("zero.%s.%s.d%d.low" % (CIRCUIT[r["code"]], r["basis"], r["d"]), 0.0)
                r["joint"]["loss"], r["matching"]["loss"] = r["joint"]["loss"] * f, r["matching"]["loss"] * f
        J = [r["joint"]["tie"]["loss"] / r["joint"]["loss"] - 1 for r in Y]
        D = {r["d"]: [] for r in Y}
        for r in Y:
            if r["matching"]["tie"]:
                D[r["d"]].append(r["matching"]["tie"]["loss"] / r["matching"]["loss"] - 1)
        v["ties.%sn" % key], v["ties.%sJ.rms" % key], v["ties.%sJ.max" % key] = len(Y), rms(J), max(map(abs, J))
        if not key:                                                                     # the ties always say a little too little in large codes
            q = [x for x, r in zip(J, Y) if r["d"] >= 9]
            v["ties.J.far.n"], v["ties.J.far.low.n"], v["ties.J.far.mean"] = len(q), sum(x < 0 for x in q), -sum(q) / len(q)
            q = [-x for d, z in D.items() if d > 9 for x in z]
            v["ties.D.beyond.n"] = len(q)
            ends(v, "ties.D.beyond", q)
        for part, want in (("near", lambda d: d <= 9), ("far", lambda d: d >= 11)):
            q = [x for d, z in D.items() if want(d) for x in z]
            if q:
                v["ties.%sD.%s.rms" % (key, part)], v["ties.%sD.%s.max" % (key, part)], v["ties.%sD.%s.low" % (key, part)], v["ties.%sD.%s.high" % (key, part)] = rms(q), max(map(abs, q)), -min(q), max(q)
    G = {}
    for r in X:
        k = "ties.%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])
        for a, n in (("J", "joint"), ("D", "matching")):
            v[k + a], v[k + a + ".se"], v[k + a + ".runs"] = r[n]["tie"]["loss"], r[n]["tie"]["se"], r[n]["tie"]["runs"]
        v[k + "s2"], v[k + "s"] = r["joint"]["tie"]["s2"], math.sqrt(r["joint"]["tie"]["s2"])
        G.setdefault((r["code"], r["p"]), []).append((r["d"], r["joint"]["tie"]["s2"]))
    a = [y for r in X for y in r["joint"]["slope"] if r["d"] >= 5]
    ends(v, "ties.J.slope", a)
    ends(v, "ties.J.loss", [r["joint"]["loss"] for r in X])
    ends(v, "ties.D.loss", [r["matching"]["loss"] for r in X])
    slope = []
    for q in G.values():                                                                # variance of the noise per unit of distance: straight line
        n, x, y = len(q), sum(d for d, _ in q) / len(q), sum(s for _, s in q) / len(q)
        slope.append(sum((d - x) * (s - y) for d, s in q) / sum((d - x) ** 2 for d, _ in q))
    ends(v, "ties.s2.unit", slope)
    for n in ("joint", "correlated"):                                                   # factor per step of two in d: straight line of ln(loss), weighted
        step = []
        for c in CIRCUIT:
            for p in sorted({r["p"] for r in W if r["code"] == c}):
                q = [((r["d"] + 1) / 2, math.log(r[n]), (r[n] / r[n + ".se"]) ** 2) for r in W if (r["code"], r["p"]) == (c, p) and r["d"] % 2 and n in r]
                if len(q) >= 3:
                    w = sum(z for _, _, z in q)
                    x, y = sum(t * z for t, _, z in q) / w, sum(l * z for _, l, z in q) / w
                    step.append(math.exp(sum(z * (t - x) * (l - y) for t, l, z in q) / sum(z * (t - x) ** 2 for t, _, z in q)))
        ends(v, "ties.%s.step" % n, step)
    for part in (.02, .05, .1):                                                         # how well the odds must be known at a tie: exp(s^2/8) = 1 + part
        v["ties.need.%g" % (100 * part)] = math.sqrt(8 * math.log(1 + part))
    Y = late("tie_device.json")
    if Y:
        off = []
        for k, r in Y["sets"].items():
            k = "ties.dev." + k.replace(" ", ".") + "."
            for a in "JD":
                v[k + a], v[k + a + ".se"], v[k + a + ".runs"], v[k + a + ".counted"], v[k + a + ".counted.se"] = r[a]["loss"], r[a]["se"], r[a]["ties"], r[a]["counted"], r[a]["counted.se"]
                off.append(r[a]["loss"] / r[a]["counted"] - 1)
        v["ties.dev.max"] = max(map(abs, off))
        if "ties.D.far.high" in v:
            v["ties.D.far.least"] = -v["ties.D.far.high"]
        for r in Y["pairs"].values():
            v["ties.dev.pair.first"], v["ties.dev.pair.second"] = r["errors"]
            v["ties.dev.pair.mean"], v["ties.dev.pair.gain"], v["ties.dev.pair.gain.se"], v["ties.dev.pair.law"], v["ties.dev.pair.variance"] = r["mean"], r["gain"], r["gain.se"], r["law"], r["variance"]


def tried(v):
    """the limit told by simulated runs that very different decoders got wrong (failures_check.json): fail.*; sets that the exact sums keep at once (states_kept.json): states.*"""
    p = os.path.join(ROOT, "processors", "failures_check.json")
    if os.path.exists(p):
        F = json.load(open(p, encoding="utf-8"))
        v["fail.runs"], v["fail.counted"], v["fail.n"], v["fail.mean"], v["fail.chi2"] = F["runs"], F["counted"], len(F["rows"]), F["mean"], F["chi2"]
        q = [r["error rate"] / F["mean"] for r in F["rows"]]
        v["fail.loss.min"], v["fail.loss.max"] = min(q), max(q)
        ends(v, "fail.limit", [r["limit"] for r in F["rows"]])
    p = os.path.join(ROOT, "processors", "limit_again.json")
    if os.path.exists(p):                                                              # chk.layer.<upper end of |J|>.*, chk.prices.*
        q = json.load(open(p, encoding="utf-8"))
        for r in q["layers"]:
            k = "chk.layer.%g." % r["|J|"][1]
            v[k + "n"], v[k + "other"] = r["with L"], r["other sign"]
        if q.get("prices"):
            v["chk.prices.rms"], v["chk.prices.max"], v["chk.prices.runs"] = max(r["rms"] for r in q["prices"]), max(r["largest"] for r in q["prices"]), sum(r["runs"] for r in q["prices"])
            v["chk.prices.both"] = sum(r["both within 0.05"] for r in q["prices"]) / v["chk.prices.runs"]
            v["chk.prices.best"], v["chk.prices.points"] = max(abs(r["best, new over old"] - 1) for r in q["prices"]), len(q["prices"])
    p = os.path.join(ROOT, "processors", "states_kept.json")
    if os.path.exists(p):
        for r in json.load(open(p, encoding="utf-8")):
            k = "states.%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])
            v[k + "half"], v[k + "tenth"], v[k + "most"], v[k + "runs"], v[k + "faults"] = r["last"][0], r["last"][1], r["last"][2], r["runs"], r["faults"]


def quoted(v):
    """numbers of other papers that the text sets beside ours"""
    v["dev.outside.si"] = 6129                                                        # the same table, noise model "si"
    v["dev.outside.fitted"] = 5567                                                    # the same work, its noise model, fitted to the events of the even runs without their answers
    v["dev.outside.rl"] = 5797                                                        # arXiv:2602.19722, Table I: errors in 200,000 odd runs, noise model "rl"
    v["proof.chance"] = v["net.2024.own.d7.gain"] / (v["seen.2024.d7.liar"] - 1)      # chance of a defect up to which a network that errs less pays behind the check
    if "draw.W.min" in v:                                                             # the same in large codes: (1 - c)(1 - gain) + c W/P = 1
        v["proof.chance.large.min"], v["proof.chance.large.max"] = [v["net.2024.own.d7.gain"] / (v["draw.W." + m] - 1 + v["net.2024.own.d7.gain"]) for m in ("max", "min")]


def honest(v):
    """what limits the numbers of Sec. S5: sums that had not settled (settle.*), the law of the sites with three shares phi (sitest.*), the part of the outer check (outer.*), counts against critical runs (reached.check.*)"""
    y = late("limit_converged.json")
    if y:
        for name, R in (("low", [r for r in y if r["p"] < .0015]), ("high", [r for r in y if r["p"] > .0015])):
            ends(v, "settle.%s.open" % name, [r["above"]["0.05"] + r["share without a second width"] for r in R])
            ends(v, "settle.%s.step" % name, [r["one more step"] for r in R])
    y = late("sites_test.json")
    if y:
        for k, r in y["test"].items():
            way, name = k.split(", ", 1)
            k = "sitest.%s.%s." % (way, {"known": "known", "new": "new"}.get(name, "far"))
            v[k + "n"], v[k + "rms"], v[k + "min"], v[k + "max"], v[k + "low"] = r["n"], r["rms"], r["min"], r["max"], r["low"]
        ends(v, "sitest.shift.near", [x for k, x in y["shift"].items() if k[-2:] in ("d5", "d7", "d9")])                      # what was calibrated: the runs at p = 1e-6
        now = y["shift, limit"]
        ends(v, "sitest.shift.limit", list(now.values()))
        v["sitest.shift.limit.mean"] = y["shift, limit, mean"]
        for c in ("ours", "stim"):
            for d in (5, 7, 9, 11, 13):
                if "%s d%d" % (c, d) in now:
                    v["sitest.shift.%s.d%d" % (CIRCUIT[c], d)] = now["%s d%d" % (c, d)]
    v["sites.finite.B.p0.2.d15"] = v["sites.B.p0.2.d15"] / v["sites.B.p0.2.d13"]
    y = late("outer_share.json")
    if y:
        for G in (6, 9):
            ends(v, "outer.G%d.far" % G, [r["outer %d" % G] for r in y if r["d"] >= 11])
            for r in y:
                k = "outer.G%d.%s.p%g.d%d" % (G, CIRCUIT[r["code"]], 100 * r["p"], r["d"])
                v[k], v[k + ".se"] = r["outer %d" % G], r["outer %d.se" % G]
    Y = late("limit_read.json") or []
    for r in Y:
        v["outer.need.%s.p%g.d%d" % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])] = 2 * math.log(10 * r["value"]["P"])         # the margin at which the outer check costs the best decoder a tenth of its errors
    ends(v, "best.J.root.all", [r["value"]["J root %g" % g] for r in Y for g in (1, 2, 3)])
    v["best.J.slope.all.off"] = max(abs(v["best.J.slope.all.min"] - 1), abs(v["best.J.slope.all.max"] - 1))
    q = {}
    for k in list(v):
        m = re.fullmatch(r"ties\.([AB]\.p[\d.]+)\.d(\d+)\.s2", k)
        if m and "best.%s.d%s.joint" % m.groups() in v:
            q.setdefault(int(m.group(2)), []).append(math.exp(v[k] / 8) / v["best.%s.d%s.joint" % m.groups()] - 1)
    if q:
        v["ties.normal.near.max"], v["ties.normal.far.max"] = max(abs(x) for x in q[5]), max(-x for x in q[max(q)])
    y = late("reach_read.json")
    if y and Y:
        at, c2, n = {(r["code"], r["basis"], r["p"], r["d"]): r for r in Y}, 0.0, 0
        for r in y["points"]:
            z = at.get((r["code"], r["basis"], r["p"], r["d"]))
            if not z:
                continue
            k, e = "reached.p%g.d%d." % (100 * r["p"], r["d"]), r["runs"] * z["value"]["best"]
            v[k + "expected"], v[k + "expected.matching"] = e, e * z["value"]["P"]
            if e >= 5:
                c2, n = c2 + (r["errors"][3] - e) ** 2 / (e + (r["runs"] * z["se"]["best"]) ** 2), n + 1
            for i, s in enumerate(r.get("sets", []) if len(r.get("sets", [])) > 1 else []):                                    # the same point counted twice, with other runs
                for w, j, m in (("", 3, 1), (".matching", 0, z["value"]["P"])):
                    e = s["runs"] * z["value"]["best"] * m
                    q = k + "set%d" % (i + 1) + w
                    v[q], v[q + ".expected"], v[q + ".sigma"] = s["errors"][j], e, abs(s["errors"][j] - e) / math.sqrt(e)
        v["reached.check.chi2"], v["reached.check.n"] = c2, n
    for k in [k for k in v if re.fullmatch(r"recorded\.d\d+\.\d+\.\w+\.alone", k)]:
        k = k[:-6]
        v[k + ".alone.n"], v[k + ".gap"] = round(v[k + ".alone"] * v[k + ".runs"]), v[k + ".this"] - v[k + ".expected"]


def second_look(v):
    """how steep the bound is in the rates (rates_up.json), a liar behind the outer check alone, the sign of J as the ruler, two checks on recorded runs (two_recorded.json):
    keys steep.<circuit>.d<distance>.*, outer.worst.*, two.*.over.J, recorded2.d<distance>.<cycles>.<kind>.*"""
    y = late("rates_up.json")
    if y:
        for r in y:
            k = "steep.%s.d%d." % (CIRCUIT[r["code"]], r["d"])
            v[k + "faults"], v[k + "faults.sd"] = r["faults"], r["faults.sd"]
            for q, x in r["factor"].items():
                v[k + "r" + q], v[k + "r%s.se" % q] = x, r["factor.se"][q]
        for c in CIRCUIT:                                                              # a straight line through the numbers of faults, and what it says at distance 27
            z = [(r["d"], r["faults"]) for r in y if r["code"] == c and r["p"] == 0.001 and r["d"] >= 5]
            if len(z) >= 3:
                n, sx, sf = len(z), sum(x for x, _f in z), sum(f for _x, f in z)
                b = (n * sum(x * f for x, f in z) - sx * sf) / (n * sum(x * x for x, _f in z) - sx * sx)
                a, k = (sf - b * sx) / n, "steep.%s." % CIRCUIT[c]
                v[k + "slope"], v[k + "zero"], v[k + "line.off"], v[k + "at27"] = b, a, max(abs(f - a - b * x) for x, f in z), a + 27 * b
                if c == "ours" and "any.p0.1.d27.X.g3" in v:
                    room = 1e-12 / max(v["any.p0.1.d27.X.g3"], v["any.p0.1.d27.Z.g3"])                                      # what is left at distance 27 to one wrong answer in 10^12 rounds
                    v[k + "room"], v[k + "room.rates"] = room, room ** (1 / v[k + "at27"]) - 1
    P = lambda p, d: v["draw.ours.p%s.d%d.P.m" % (p, d)] * 10.0 ** -v["draw.ours.p%s.d%d.P.e" % (p, d)]                      # noqa: E731
    for d in (13, 17, 21):                                                             # and the errors of matching themselves, between 0.1 and 0.15 %
        if "draw.ours.p0.15.d%d.P.m" % d in v and "draw.ours.p0.1.d%d.P.m" % d in v:
            v["steep.matching.d%d" % d] = math.log(P("0.15", d) / P("0.1", d)) / math.log(1.5)
    y, Z, X = late("outer_share.json"), late("two_read.json") or [], {(r["code"], r["p"], r["d"]): r for r in late("limit_worth.json") or []}
    if y and "worst 9" in y[0]:
        for r in y:
            k = "%s.p%g.d%d" % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])
            v["outer.worst." + k], v["outer.worst.%s.se" % k] = r["worst 9"], r["worst 9.se"]
            w = X.get((r["code"], r["p"], r["d"]))
            if w:
                v["outer.one.in." + k] = r["worst 9"] * w["matching"]                # critical runs of the outer check for one error of the best possible decoder
                v["outer.one.in.%s.r" % k] = round(v["outer.one.in." + k], -2)
        ends(v, "outer.worst.far", [r["worst 9"] for r in y if r["d"] >= 9])
        one = {(r["code"], r["p"], r["d"]): r["value"]["one g3 worst"] for r in Z}
        ends(v, "outer.over.inner", [r["worst 9"] / one[r["code"], r["p"], r["d"]] for r in y if r["d"] >= 9 and (r["code"], r["p"], r["d"]) in one])      # critical runs of the margin 9 for one of the margin 3
    q = []
    for r in Z:
        G = max(r["margins"])
        if r["d"] <= 15 and r["d"] % 2 and r["p"] > 1e-5:
            k = "two.%s.p%g.d%d.over.J" % (CIRCUIT[r["code"]], 100 * r["p"], r["d"])
            v[k] = r["value"]["G%g g3 worst" % G] / r["value"]["J/P"]                # both from the same runs
            q.append(v[k])
    ends(v, "two.over.J", q)
    v["two.small.n"] = len(q)
    for r in Z:                                                                        # larger codes, from the same runs alone
        if (r["code"], r["p"], r["d"]) not in X and r["p"] > 1e-5:
            k, G, x, s = "two.%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"]), max(r["margins"]), r["value"], r["se"]
            v[k + "over.J"], v[k + "correlated.alone"], v[k + "correlated.alone.se"] = x["G%g g3 worst" % G] / x["J/P"], x["correlated/P"], s["correlated/P"]
            v[k + "over.J.se"] = v[k + "over.J"] * math.hypot(s["G%g g3 worst" % G] / x["G%g g3 worst" % G], s["J/P"] / x["J/P"])
    y = [r for r in Z if r["d"] <= 15 and r["d"] % 2 and r["p"] > 1e-5]                 # the same points: one check, and correlated matching without a check in the same runs
    ends(v, "two.one.all", [r["value"]["one g3 worst"] for r in y])
    ends(v, "two.one.far", [r["value"]["one g3 worst"] for r in y if r["d"] >= 13])
    for r in y:
        k, G, w = "two.%s.p%g.d%d." % (CIRCUIT[r["code"]], 100 * r["p"], r["d"]), max(r["margins"]), r["value"]
        v[k + "correlated.alone"], v[k + "correlated.alone.se"] = w["correlated/P"], r["se"]["correlated/P"]
        v[k + "over.correlated"] = w["G%g g3 worst" % G] / w["correlated/P"]
    for k in [k for k in v if re.fullmatch(r"best\.[AB]\.p[\d.]+\.d\d+\.joint", k)]:
        v[k + ".over.matching"] = v[k] / v[k[:-5] + "matching"]
        v[k + ".gain"] = v[k[:-5] + "matching"] / v[k]
    for c in (10, 30):                                                                 # the two best public decoders at distance 7, at the lengths at which both have answers
        a, b = "cyc.d7.c%d.pub_libra_rl" % c, "cyc.d7.c%d.pub_harmony_rl" % c
        if a in v and b in v:
            v["libra.d7.c%d.less" % c] = 1 - v[a] / v[b]
    if "recorded.d5.10.rl.over.best.deposited" in v:
        v["recorded.d5.10.rl.less"] = 1 - v["recorded.d5.10.rl.over.best.deposited"]
    z = [v[k] for k in v if re.fullmatch(r"tab\.d(5|7)\.\w+\.x9\.mean", k)]
    ends(v, "tab.x9.mean", z)
    for d in (5, 7):
        ends(v, "two.near.d%d" % d, [r["value"]["G%g g3 worst" % max(r["margins"])] for r in Z if r["d"] == d])
    for r in late("two_recorded.json") or []:
        k = "recorded2.d%d.%d.%s." % (r["d"], r["cycles"], r["tag"])
        v[k + "runs"], v[k + "matching"], v[k + "joint"], v[k + "odds"] = r["runs"], r["matching"], r["alone"]["joint"], r["alone"]["odds"]
        for m, z in r["behind"].items():
            m = m.replace(" ", ".")
            v[k + m + ".worst"], v[k + m + ".knowing"], v[k + m + ".open"] = z["worst"], z["all-knowing"], z["open"]
            v[k + m + ".worst.over.matching"], v[k + m + ".worst.over.J"] = z["worst"] / r["matching"], z["worst"] / r["alone"]["joint"]
            for a, x in z["decoders"].items():
                v[k + m + "." + a] = x
    a, b = "recorded2.d5.10.d5rl.", "recorded2.d5.10.d5ev."                            # both halves of the recorded runs at distance 5 together
    if a + "matching" in v and b + "matching" in v:
        for m in ("G9.g1", "G9.g3"):
            v["recorded2.d5.both.%s.worst" % m] = v[a + m + ".worst"] + v[b + m + ".worst"]
            v["recorded2.d5.both.%s.worst.over.matching" % m] = v["recorded2.d5.both.%s.worst" % m] / (v[a + "matching"] + v[b + "matching"])
    for a in ("G9.g3", "G9.g1"):                                                       # any decoder behind the two checks at distance 7, 10 and 13 cycles
        x = [v[k] for k in v if k.startswith("recorded2.d7.") and k.endswith("." + a + ".worst.over.matching")]
        if x:
            ends(v, "recorded2.d7." + a, x)
    for k in ("recorded.d7.13.rl", "recorded.d7.10.rl", "recorded.d7.30.rl"):
        if k + ".worst.g1" in v:
            v[k + ".worst.g1.over.this"] = v[k + ".worst.g1"] / v[k + ".this"]
    R = [r for r in j("processors", "draw_read.json")["points"] if r["spoil"] is None and r["code"] == "ours" and r["T"] == r["d"] and r["basis"] == "X"]
    q = {}                                                                             # the drawn errors of matching, both kinds of logical errors, per round, over the rule 0.1 (100 p)^((d + 1) / 2) of the estimates of cost
    for r in R:
        q[r["p"], r["d"]] = v["rule.A.p%g.d%d" % (100 * r["p"], r["d"])] = 2 * r["P"] / r["T"] / (0.1 * (100 * r["p"]) ** ((r["d"] + 1) / 2))
    low = {k: x for k, x in q.items() if k[0] <= 0.001}
    ends(v, "rule.low", list(low.values()))
    ends(v, "rule.all", list(q.values()))
    z = [2 * r["P"] / r["T"] for r in R if (r["p"], r["d"]) in low]
    v["rule.low.n"], v["rule.all.n"], v["rule.low.orders"] = len(low), len(q), math.log10(max(z) / min(z))
    power(v, "rule.low.least", min(z))
    qb = {}                                                                            # the same for circuit B, where T counts one layer more than there are rounds
    for r in j("processors", "limit_read.json"):
        if r["code"] == "stim" and r["basis"] == "Z" and r["d"] % 2:
            qb[r["p"], r["d"]] = r["value"]["best"] * r["value"]["P"]
    for r in late("two_read.json") or []:                                               # larger codes
        if r["code"] == "stim" and r["basis"] == "Z" and r["d"] % 2 and (r["p"], r["d"]) not in qb:
            qb[r["p"], r["d"]] = r["value"]["P"]
    for r in j("processors", "draw_read.json")["points"]:
        if r["spoil"] is None and r["code"] == "stim" and r["basis"] == "Z" and r["T"] == r["d"] + 1 and r["p"] >= 0.0005 and r["d"] >= 5:
            qb[r["p"], r["d"]] = r["P"]
    qb = {(p, d): 2 * x / d / (0.1 * (100 * p) ** ((d + 1) / 2)) for (p, d), x in qb.items()}
    qx = {(r["p"], r["d"]): 2 * r["P"] / (r["T"] - 1) / (0.1 * (100 * r["p"]) ** ((r["d"] + 1) / 2)) for r in j("processors", "draw_read.json")["points"]
          if r["spoil"] is None and r["code"] == "stim" and r["basis"] == "X" and r["T"] == r["d"] and r["p"] >= 0.0005 and r["d"] >= 5}      # the other kind of logical errors, from the exact draws
    for (p, d), x in qx.items():
        v["rule.BX.p%g.d%d" % (100 * p, d)] = x
    q2 = {k: (qb[k] + qx[k]) / 2 for k in qb if k in qx}                               # both kinds measured
    if q2:
        for (p, d), x in q2.items():
            v["rule.B2.p%g.d%d" % (100 * p, d)], v["rule.B2.less.p%g.d%d" % (100 * p, d)], v["rule.B2.X.over.Z.p%g.d%d" % (100 * p, d)] = x, 1 / x, qx[p, d] / qb[p, d]
        v["rule.B2.n"] = len(q2)
        ends(v, "rule.B2", list(q2.values()))
        ends(v, "rule.B2.p0.1.d", [d for p, d in q2 if p == 0.001])
        v["rule.B2.X.over.Z.max"], v["rule.BX.less.max"] = max(qx[k] / qb[k] for k in q2), 1 / min(qx.values())
    for (p, d), x in qb.items():
        v["rule.B.p%g.d%d" % (100 * p, d)] = x
    ends(v, "rule.B", list(qb.values()))
    v["rule.B.n"], v["rule.B.less.min"], v["rule.B.less.max"] = len(qb), 1 / max(qb.values()), 1 / min(qb.values())
    ends(v, "rule.B.d", [d for _p, d in qb])
    v["rule.any.max"] = max(v["rule.all.max"], 1 / v["rule.all.min"], v["rule.B.max"], 1 / v["rule.B.min"])                      # both circuits, all points: how far the rule is off at most, in either direction
    z = sorted((r for r in R if r["p"] == 0.001 and r["d"] >= 7), key=lambda r: r["d"])                                      # the price of distrust in rows of qubits, 2 ln(W/P) over ln Lambda, from one distance to the next
    ends(v, "rows.p0.1.step", [(math.log(a["W.open"][a["margins"].index(3.0)]) + math.log(b["W.open"][b["margins"].index(3.0)])) / (math.log(a["P"] / b["P"]) * 2 / (b["d"] - a["d"])) for a, b in zip(z, z[1:])])
    a = [v["win.far.a.min"], v["win.far.a.max"]] if "win.far.a.min" in v else []
    if a:                                                                              # gaps in steps of one half: the runs with a gap equal to the margin are open, so that a margin of 3 acts like 3.25
        v["margin.acts.min"], v["margin.acts.max"] = math.exp(a[0] * 3.25 / 2), math.exp(a[1] * 3.25 / 2)


def third_look(v):
    """what the critical reading of 2026-12-27 asked for: errors in 10^19 rounds side by side (rounds.*), the geometric mean on processors (seen.*.root), where matching and the worst decoder reach 10^-12 per round (reach.*),
    the inner margin from two counts (margin.*), the guarantee when the machine is noisier than the check believes and with a wide margin (sure.*)"""
    k = "draw.ours.p0.05.d25."
    if k + "P.m" in v:
        P = v[k + "P.m"] * 10.0 ** -v[k + "P.e"] / 25 * 1e19
        c = "crit.A.p0.05.d25."
        for n, x in (("matching", 1.0), ("worst", v[c + "W"]), ("fast", v[c + "fast.behind"]), ("accurate", v[c + "accurate.behind"]), ("knowing", v[c + "B"]), ("networks", (v[c + "fast.behind"] + v[c + "accurate.behind"]) / 2)):
            v["rounds.d25." + n] = P * x
    for n in ("2024.d7", "2024.d5", "2024_test.d5", "2022.d5", "other_maker.d5"):
        k = "seen.%s." % n
        if k + "liar" in v:
            v[k + "root"] = math.sqrt(v[k + "liar"] / v[k + "oracle"])
    for p in ("0.05", "0.1"):
        for n in ("matching", "worst"):
            q = []
            for d in range(5, 41, 2):
                k = "draw.ours.p%s.d%d." % (p, d)
                if k + "P.m" in v:
                    q.append((d, v[k + "P.m"] * 10.0 ** -v[k + "P.e"] / d * (v[k + "W"] if n == "worst" else 1.0)))
            v["reach.%s.p%s" % (n, p)] = min(d for d, x in q if x < 1e-12)
            v["reach.both.%s.p%s" % (n, p)] = min(d for d, x in q if 2 * x < 1e-12)      # errors of both kinds added up; the two kinds are equally frequent within a few per cent
    x = optional("processors", "rule_margin.json")
    if x:
        for kind in ("drawn", "recorded", "counted"):
            for G in (9, 6):
                q = [r for r in x if r["from"] == kind and r["G"] == G]
                if q:
                    k = "margin.%s.G%d." % (kind, G)
                    w = [r["worst"]["2"] for r in q]
                    v[k + "n"], v[k + "min"], v[k + "max"], v[k + "less.min"], v[k + "less.max"], v[k + "more.max"] = len(q), min(w), max(w), 1 - max(w), 1 - min(w), max(w) - 1
                    v[k + "lead.min"], v[k + "lead.max"] = min(r["lead"] for r in q), max(r["lead"] for r in q)
        for r in x:
            if r["from"] == "drawn" and r["G"] == 9:
                k = "margin.%s.p%g.d%d." % ({"ours": "A", "stim": "B"}[r["code"]], 100 * r["p"], r["d"])
                v[k + "lead"], v[k + "g0"], v[k + "odds"], v[k + "worst"], v[k + "worst.se"] = r["lead"], r["g0"], r["lead"] ** 2, r["worst"]["2"], r["worst se"]["2"]
                for n, y in r["decoders"].items():
                    v[k + n] = y
            if r["from"] == "recorded" and r["G"] == 9:
                k = "margin.%s%s." % (r["tag"], "30" if r["cycles"] == 30 else "")                                                              # the runs with 30 cycles have names of their own
                v[k + "g0"], v[k + "lead"], v[k + "odds"], v[k + "worst"], v[k + "worst.se"], v[k + "P"], v[k + "PJ"] = r["g0"], r["lead"], r["lead"] ** 2, r["worst"]["2"], r["worst se"]["2"], r["matching"], r["joint"]
                v[k + "half"], v[k + "half.off"] = r["worst, margin from the other half"], abs(r["worst, margin from the other half"] - r["worst"]["2"])
                for n, y in r["decoders"].items():
                    v[k + n + ".behind"], v[k + n] = y, r["alone"][n]
        y = [v[k] for k in v if k.startswith("margin.") and k.endswith(".half.off")]
        v["margin.half.off"] = max(y)
        x = optional("processors", "rule_any.json")                                                                            # the rule with correlated matching as the yardstick (rule_any.py)
        if x:
            q = [r for r in x if r["from"] == "drawn"]
            w = [r["worst over correlated"][0] for r in q]
            v["yard.n"], v["yard.min"], v["yard.max"], v["yard.less.min"], v["yard.less.max"] = len(q), min(w), max(w), 1 - max(w), 1 - min(w)
            v["yard.odds.min"], v["yard.odds.max"], v["yard.d.max"] = min(r["odds"] for r in q), max(r["odds"] for r in q), max(r["d"] for r in q)
            for r in q:                                                                                                          # one experiment in so many is left to the inner judge
                if r["code"] == "ours" and r["p"] == .001:
                    k = "yard.open.d%d" % r["d"]
                    v[k], v[k + ".r"], v[k + ".e"] = 1 / r["open"], float("%.2g" % (1 / r["open"])), 1 / r["open"] / 10 ** math.floor(math.log10(1 / r["open"]))
            q = [r for r in x if r["from"] == "recorded"]
            for where, z in (("", [r for r in x if r["from"] == "drawn"]), ("rec.", q)):                                         # the odds only where |J| <= 4
                w = [r["quick"]["worst over correlated"][0] for r in z]
                v["yard.%squick.min" % where], v["yard.%squick.max" % where] = min(w), max(w)
            v["yard.quick.over"] = max(r["quick"]["worst over correlated"][0] - r["worst over correlated"][0] for r in x if r["from"] == "drawn")
            for r in x:
                if r["from"] == "drawn" and r["code"] == "ours" and r["p"] == .001:
                    n = 1 / r["quick"]["sums needed"]
                    v["yard.sums.d%d" % r["d"]], v["yard.sums.d%d.e" % r["d"]] = n, n / 10 ** math.floor(math.log10(n))
            z = [1 / r["quick"]["sums needed"] for r in q if r["d"] == 7]
            v["yard.rec.sums.d7.min"], v["yard.rec.sums.d7.max"] = min(z), max(z)
            z = [1 / r["quick"]["sums needed"] for r in q if r["d"] == 5]
            v["yard.rec.sums.d5.min"], v["yard.rec.sums.d5.max"] = min(z), max(z)
            for r in optional("processors", "rule_any_time.json") or []:
                k = "yard.time.%s.d%d." % (r["code"], r["d"])
                v[k + "sums"], v[k + "joint.ms"], v[k + "mean.us"] = r["sums, s"], 1e3 * r["joint gap, s"], 1e6 * r["mean per round, s"]
            v["yard.rec.open.d7.min"], v["yard.rec.open.d7.max"] = min(r["open"] for r in q if r["d"] == 7), max(r["open"] for r in q if r["d"] == 7)
            v["yard.rec.open.d5.min"], v["yard.rec.open.d5.max"] = min(r["open"] for r in q if r["d"] == 5), max(r["open"] for r in q if r["d"] == 5)
            w = [r["worst over correlated"][0] for r in q]
            v["yard.rec.n"], v["yard.rec.min"], v["yard.rec.max"], v["yard.rec.less.min"], v["yard.rec.less.max"] = len(q), min(w), max(w), 1 - max(w), 1 - min(w)
            five = [r["worst over correlated"][0] for r in q if r["d"] == 5]
            v["yard.rec.d5.min"], v["yard.rec.d5.max"] = min(five), max(five)
            v["yard.rec.odds.max"], v["yard.rec.half.off"] = max(r["odds"] for r in q), max(abs(r["margin from the other half"] - r["worst over correlated"][0]) for r in q)
            v["yard.rec.half.off.up"] = math.ceil(1000 * v["yard.rec.half.off"]) / 1000
            w = [r["all-knowing over judge"][0] for r in q]
            v["yard.rec.known.min"], v["yard.rec.known.max"] = min(w), max(w)
            for r in q:
                k = "yard.rec.%s%s." % (r["tag"], "30" if r["cycles"] == 30 else "")
                v[k + "worst"], v[k + "worst.se"] = r["worst over correlated"]
                v[k + "margin"], v[k + "odds"], v[k + "matching"], v[k + "corr"], v[k + "judge"] = r["margin"], r["odds"], r["worst over matching"], r["correlated"] / r["matching"], r["judge"] / r["correlated"]
                for n, y in r["decoders"].items():
                    v[k + n], v[k + n + ".behind"] = y
            y = optional("processors", "rule_any_check.json")
            if y:                                                                                                                # the second program: no odds as weights
                w, z = [r["worst over correlated"] for r in y], [r["over rule_any.json"] - 1 for r in y]
                v["yard.check.n"], v["yard.check.min"], v["yard.check.max"], v["yard.check.up.mean"], v["yard.check.up.max"] = len(y), min(w), max(w), sum(z) / len(z), max(z)
            q = [r for r in x if r["from"] == "counted"]
            v["yard.now.lead.max"], v["yard.now.odds.max"] = max(r["lead"] for r in q), max(r["odds"] for r in q)
        for r in (optional("processors", "share_d15.json") or {"rows": []})["rows"]:                                       # the test of the published decoders at d = 15: five sets that do not meet the conditions; nothing is claimed
            if r["d"] == 15 and "best over matching" in r:
                for n, w in (("matching", "PyMatching"), ("correlated", "PyMatching with correlations"), ("libra", "Libra"), ("aq2", "AlphaQubit 2")):
                    v["far15." + n], v["far15." + n + ".se"] = r[w + " over the best"]
                v["far15.odds"], v["far15.runs"], v["far15.sets"] = r["points"][0]["odds"], r["points"][0]["runs"], len(r["points"][0]["parts"])
        x = optional("processors", "now_read.json")                                                                                                # ordinary runs at the noise of present machines (now_count.py, now_read.py)
        if x:
            for r in x:
                k = "now.%s.p%g.d%d." % ({"ours": "A", "stim": "B", "si1000": "S"}[r["code"]], 100 * r["p"], r["d"])
                v[k + "lead"], v[k + "g0"], v[k + "matching"], v[k + "runs"] = r["lead"], r["g0"], r["matching"], r["runs"]
                v[k + "rule"], v[k + "rule.se"] = r["rule"]["2"]
                for n, w in (("root", "root"), ("two3", "two 3"), ("two1", "two 1"), ("sum3", "sum over two 3")):
                    v[k + n], v[k + n + ".se"] = r[w]
            v["now.all"], x = len(x), [r for r in x if r["p"] >= .003]                    # the points at 0.2 % are there for the comparison with drawn runs (now_against_drawn)
            far = [r for r in x if r["d"] >= 7]
            v["now.n"], v["now.n7"], v["now.d.max"] = len(x), len(far), max(r["d"] for r in x)
            v["now.rule7.min"], v["now.rule7.max"] = min(r["rule"]["2"][0] for r in far), max(r["rule"]["2"][0] for r in far)
            v["now.rule.min"], v["now.rule.max"] = min(r["rule"]["2"][0] for r in x), max(r["rule"]["2"][0] for r in x)
            v["now.two1.min7"], v["now.two1.max7"] = min(r["two 1"][0] for r in far), max(r["two 1"][0] for r in far)
            for n, q in (("AB", [r for r in x if r["code"] != "si1000"]), ("S", [r for r in x if r["code"] == "si1000"])):
                if any(r["d"] >= 7 for r in q):
                    v["now.%s.two1.min7" % n], v["now.%s.two1.max7" % n] = min(r["two 1"][0] for r in q if r["d"] >= 7), max(r["two 1"][0] for r in q if r["d"] >= 7)
                    v["now.%s.root.min" % n], v["now.%s.root.max" % n], v["now.%s.sum.max" % n] = min(r["root"][0] for r in q), max(r["root"][0] for r in q), max(r["sum over two 3"][0] for r in q)
                    v["now.%s.sum.min" % n] = min(r["sum over two 3"][0] for r in q)
            half = [r["two 3"][0] for r in x if r["p"] == .005 and r["d"] <= 11]
            v["now.two3.half.min"], v["now.two3.half.max"] = min(half), max(half)
            v["now.root.min"], v["now.root.max"] = min(r["root"][0] for r in x), max(r["root"][0] for r in x)
            nine = [r["sum over two 3"][0] for r in x if r["d"] >= 9 and r["code"] != "si1000"]
            v["now.sum9.min"], v["now.sum9.max"] = min(nine), max(nine)
            v["now.matching.min"], v["now.matching.max"] = min(r["matching"] for r in x), max(r["matching"] for r in x)
            v["now.runs"] = sum(r["runs"] for r in x)
        y = [v[k] for k in v if k.startswith("margin.") and k.endswith(".half.off")]
        y = [v["margin.%s.worst" % t] / v["margin.%s.corr_rl" % t] for t in ("d5ev", "d5rl", "d5si", "dq", "d7", "dq30") if "margin.%s.worst" % t in v]                    # the worst decoder at g0 against correlated matching in the same recorded runs
        v["margin.recorded.over.corr.min"], v["margin.recorded.over.corr.max"] = min(y), max(y)
        if "two.bound.max" in v:
            v["two.bound.max.up"] = math.ceil(100 * v["two.bound.max"]) / 100
        v["margin.drawn.G9.lead.max.r"], v["margin.A.p0.1.d13.odds.r"] = float("%.1g" % v["margin.drawn.G9.lead.max"]), float("%.1g" % v["margin.A.p0.1.d13.odds"])
    for p, r in (("0.05", (21, 23)), ("0.1", (29, 31, 33, 35))):                         # the outer margin of two checks: sums with the margin 10
        z = {d: [v[k] for k in ("any.p%s.d%d.%s.g10" % (p, d, b) for b in "XZ") if k in v] for d in range(17, 41, 2)}
        ok = [d for d, y in z.items() if len(y) == 2 and max(y) < 1e-12]
        if ok:
            v["any.wide.p" + p] = min(ok)
    f = os.path.join(ROOT, "theory", "bound", "other_rates.jsonl")
    if os.path.exists(f):
        sure = {}
        for r in map(json.loads, open(f, encoding="utf-8")):
            if r["correlated"]:
                for g in ("3.0", "9.0", "10.0"):
                    sure.setdefault(("%g" % (100 * r["p"]), "%g" % r["f"], g), {}).setdefault(r["d"], {})[r["basis"]] = r["correlated"][g]["paths"] + r["correlated"][g]["rest"]
        for (p, f, g), q in sure.items():
            for d, z in q.items():
                v["sure.p%s.f%s.g%g.d%d" % (p, f, float(g), d)] = max(z.values())
            both = [d for d, z in q.items() if max(z.values()) < 1e-12]
            if both:
                v["sure.p%s.f%s.g%g.from" % (p, f, float(g))] = min(both)


def values():
    v = {}
    for f in (qubits, device, cycles, twice, frames, price, bound, open_shots, ensemble, by_place, color_law, processor72, three, circle, layers, strips, counted, expected_short, edge, live, known, rare, shapes, concave, bargain, many_draws, seven_tables, networks, like, one_sample, slanted, ladders, draw_checks, typical, spoiled_tables, drawn_runs, distances, exact_odds, limits, loss_lines, failures_drawn, published_decoders, search, savings, on_critical, networks_alone, reaching, recorded_odds, circuit_share, any_noise, zero_lines, joint_measurement, sites, undecided, quoted, tried, honest, second_look, outcomes_and_limit, yardstick_failures, prices_add, count_controls, plain_count, odds_inside, third_look, now_against_drawn, count_before):
        f(v)
    return v


def number(s):
    t = re.sub(r"\\[,;: ]|\\thinspace|~|,|\$|\\%", "", s).replace(" ", "")
    m = re.fullmatch(r"-?\d+(\.\d+)?", t)
    if not m:
        raise ValueError(s)
    return float(t), len(m.group(1)) - 1 if m.group(1) else 0


def check(tex, v):
    text = re.sub(r"(?<!\\)%.*", "", open(tex, encoding="utf-8").read())          # comments out
    text = text.replace(r"\newcommand{\val}[2]{#2}", "")
    bad = n = 0
    for m in re.finditer(r"\\val\{([^{}]+)\}\{([^{}]+)\}", text):
        key, shown = m.group(1), m.group(2)
        n += 1
        k, f = (key[:-1], 100.0) if key.endswith("%") else (key, 1.0)
        k = k.replace("\\", "")
        line = text.count("\n", 0, m.start()) + 1
        if k not in v:
            print("line %d: unknown key %s" % (line, key)); bad += 1
            continue
        try:
            x, dec = number(shown)
        except ValueError:
            print("line %d: %s is no number: %s" % (line, key, shown)); bad += 1
            continue
        if abs(round(v[k] * f, dec) - x) > 0.5 * 10 ** (-dec) * 1e-6 + 1e-9:
            print("line %d: %s printed %s, value %s" % (line, key, shown, v[k] * f)); bad += 1
        e = re.match(r"\((\d+)\)", text[m.end():])
        if e and k + ".se" in v:
            n += 1
            if int(e.group(1)) not in (round(v[k + ".se"] * f * 10 ** dec), math.floor(v[k + ".se"] * f * 10 ** dec + .5)):
                print("line %d: %s standard error printed %s, value %s" % (line, key, e.group(1), v[k + ".se"] * f * 10 ** dec)); bad += 1
    print("%d numbers checked, %d errors" % (n, bad))
    return bad


if __name__ == "__main__":
    val = values()
    if "--check" in sys.argv:
        sys.exit(1 if check(sys.argv[sys.argv.index("--check") + 1], val) else 0)
    out = {k: x for k, x in sorted(val.items()) if not k.startswith("_")}
    json.dump(out, open(os.path.join(HERE, "values.json"), "w", encoding="utf-8"), indent=0)
    print(len(out), "values")
    if len(sys.argv) > 1:
        for k in out:
            if k.startswith(sys.argv[1]):
                print("%-52s %s" % (k, out[k]))
