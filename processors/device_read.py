#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
device_read.py -- read the runs of device_proof.py (a released pre-decoder and the published answers on the data of a real
processor, each with the proof between neighbours): controls first, then the tables, then the guesses G1 to G9 as they were written
in the log on 2026-12-23 at 21:29 UTC.  Written before any run was opened.

usage: python -I -X utf8 -B device_read.py <results folder> [more folders] [--json out.json]

Everything is computed again from the stored numbers of every shot and compared with the tables of the run.
"""
import glob
import json
import math
import os
import sys

import numpy as np


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, m - h), min(1.0, m + h)


def sign_p(a, b):
    """two-sided sign test; exact below 2,000 discordant shots, normal beyond"""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    if n > 2000:
        return math.erfc(max(0.0, (abs(a - b) - 1)) / math.sqrt(2.0 * n))
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pct(k, n, w=7, f=3):
    lo, hi = wilson(k, n)
    return ("%%%d.%df %%%% [%%.%df, %%.%df]" % (w, f, f, f)) % (100.0 * k / max(1, n), 100 * lo, 100 * hi)


def per_cycle(k, n, c):
    p = k / n
    return float("nan") if p >= 0.5 else 0.5 * (1 - (1 - 2 * p) ** (1.0 / c))


def ratio_interval(x, y, z=1.959964):
    """ratio of two numbers of errors on the SAME shots from the paired counts: x wrong of a, y wrong of b (delta method, log)"""
    a, b = int(x.sum()), int(y.sum())
    if a == 0 or b == 0:
        return (float("nan"),) * 3
    both = int((x & y).sum())
    v = 1.0 / a + 1.0 / b - 2.0 * both / (a * b)
    r = a / b
    return r, r * math.exp(-z * math.sqrt(max(v, 0))), r * math.exp(z * math.sqrt(max(v, 0)))


KEEP = ("released", "list", "plain", "fewest", "their_corr_rl", "their_corr_si", "their_harmony_rl", "their_harmony_si", "their_libra_rl")


def main(argv):
    folders, js, i = [], None, 0
    while i < len(argv):
        if argv[i] == "--json":
            js, i = argv[i + 1], i + 1
        else:
            folders.append(argv[i])
        i += 1
    bad, G, out = [], {}, {"controls": {}, "experiments": [], "groups": [], "guesses": {}}

    def control(name, ok, detail="", quiet=False):
        out["controls"][name] = bool(ok)
        if not ok or not quiet:
            print("  %-7s %s %s" % ("ok" if ok else "FAILED", name, detail))
        if not ok:
            bad.append(name)

    print("CONTROLS (one line per kind; every experiment that fails is named)")
    n_exp = 0
    for f in folders:
        for q in sorted(glob.glob(os.path.join(f, "**", "*_device.json"), recursive=True)):
            j = json.load(open(q, encoding="utf-8"))
            if j.get("not_done"):
                print("  NOT DONE in %s: %r" % (os.path.basename(q), j["not_done"]))
            for e in j["experiments"]:
                n_exp += 1
                name = e["source"].replace(":", "_").replace(".", "")
                z = np.load(os.path.join(os.path.dirname(q), "%s_%s.npz" % (j["tag"], name)), allow_pickle=False)
                a, d = {k: z[k] for k in z.files}, int(e["d"])
                ob, n = a["obs"], len(a["obs"])
                strange = a["no_edge"].astype(bool) if "no_edge" in a else np.zeros(n, dtype=bool)
                head = e["source"].split(":")[0]
                kind = head if head in ("uniform", "model_rl", "model_si") else "device"
                key = (kind, d, int(e["T"]), e["source"].split(":")[4] if kind == "uniform" else "", j["model"] or "none")
                rec = {"source": e["source"], "key": list(key), "shots": n, "decoders": {}}
                same = e["table"]["shots"] == n
                for k in [x for x in KEEP if "ans_" + x in a]:
                    w = a["ans_" + k] != ob
                    own = 2 * a["other_" + k].astype(int) >= d
                    if k in ("released", "list"):
                        own = own & ~strange
                    t = e["table"]["decoders"][k]
                    same &= t["errors"] == int(w.sum()) and t["proven"] == int(own.sum()) and t["errors_proven"] == int((w & own).sum())
                    x = {"wrong": w, "own": own}
                    if "witness_" + k in a:
                        c = a["witness_" + k] < 9
                        plain_ok = 2 * a["other_plain"].astype(int) >= d
                        g = np.where(c, a["ans_" + k], np.where(plain_ok, a["ans_plain"], a["ans_fewest"]))
                        same &= t["certified"] == int(c.sum()) and t["guarded_errors"] == int((g != ob).sum())
                        # answers are one bit: without a witness the guarded decoder must give the other answer, the one of the fewest faults
                        x.update(cert=c, guarded=g != ob, flips_only=bool((g[~c] == 1 - a["ans_" + k][~c]).all()), fewest_ok=bool((c | (a["ans_" + k] != a["ans_fewest"])).all()))
                    if "rounds_" + k in a:
                        x["rounds"] = a["rounds_" + k]
                    rec["decoders"][k] = {"errors": int(w.sum()), "own": int(own.sum())}
                    G.setdefault(key, {}).setdefault(k, []).append((e["source"], x))
                G.setdefault(key, {}).setdefault("_exp", []).append((e, a))
                control("%s: tables of the run = computed here" % e["source"], same, quiet=True)
                control("%s: the fewest faults always have a proof" % e["source"], bool((2 * a["other_fewest"].astype(int) >= d).all()), quiet=True)
                control("%s: no proof found where none exists" % e["source"], not any(((a["rounds_" + k] < 99) & (2 * a["other_" + k].astype(int) < d)).any() for k in ("released", "list", "plain") if "rounds_" + k in a), quiet=True)
                control("%s: an answer without a witness is never the one of the fewest faults, and the guard gives the other one" % e["source"],
                        all(x.get("flips_only", True) and x.get("fewest_ok", True) for k in rec["decoders"] for s, x in G[key][k] if s == e["source"]), quiet=True)
                if e.get("standard") and kind != "uniform" and "edges_in_common" in e["standard"]:
                    s = e["standard"]
                    # every edge of the device is an edge of the training; the training has 112, 50, 12 more, all of the other kind and in its last
                    # layer, which the device does not have and the network does not see (device_graph_check.py, 32 of 32 experiments)
                    control("%s: the decoding graph is the one of the training" % e["source"], s["edges_in_common"] == s["edges_of_the_device"] == s["edges_of_the_standard"] - {7: 112, 5: 50, 3: 12}[d],
                            "%s: %d of %d (standard %d)" % (s["symmetry"], s["edges_in_common"], s["edges_of_the_device"], s["edges_of_the_standard"]), quiet=True)
                m = e["mechanisms"]
                control("%s: every mechanism is at most one edge with its observable" % e["source"], not m["not_one_edge_with_its_observable"] and not m["two_edges_or_more"], quiet=True)
                out["experiments"].append(rec)
    print("  %d experiments read; controls that failed: %d of %d" % (n_exp, len(bad), len(out["controls"])))
    graphs = {tuple(sorted((e["standard"]["symmetry"], e["standard"]["edges_in_common"]) for e, _a in v["_exp"] if e.get("standard") and "edges_in_common" in e["standard"])) for v in G.values()}
    print("  symmetry and edges in common: %r" % sorted(set(x for g in graphs for x in g)))

    def pool(key, k, field):
        return np.concatenate([x[field] for _s, x in G[key][k]])

    print("\nTABLES (all patches and both bases of a size together; error per cycle from 1 - 2P = (1 - 2e)^c; the paired p is an exact sign test)")
    R = {}
    for key in sorted(G, key=lambda k: (k[0], k[4], k[1], k[2], k[3])):
        kind, d, T, p, model = key
        exps = G[key]["_exp"]
        ev = np.concatenate([a["events"] for _e, a in exps]).mean()
        print("\n  %s d=%d, %d cycles%s, network %s: %d experiments, %.1f events per shot%s" % (kind, d, T, " p=" + p if p else "", model, len(exps), ev,
              "" if "left" not in exps[0][1] else "; listed %.2f, left %.2f" % (np.concatenate([a["listed"] for _e, a in exps]).mean(), np.concatenate([a["left"] for _e, a in exps]).mean())))
        ref = pool(key, "plain", "wrong")
        base = set(s for s, _x in G[key]["plain"])
        R[key] = {}
        for k in [x for x in KEEP if x in G[key]]:
            w, own = pool(key, k, "wrong"), pool(key, k, "own")
            n = len(w)
            cyc = T if kind != "uniform" else T - 1
            r = {"shots": n, "errors": int(w.sum()), "per_cycle": per_cycle(int(w.sum()), n, cyc), "own": int(own.sum()), "errors_own": int((w & own).sum())}
            line = "    %-17s errors %6d %s per cycle %.3e; own proof %s" % (k, r["errors"], pct(r["errors"], n), r["per_cycle"], pct(r["own"], n))
            if set(s for s, _x in G[key][k]) == base and k != "plain":      # the same shots as plain matching
                q = ratio_interval(w, ref)
                r["ratio_to_plain"], r["ratio_low"], r["ratio_high"] = q
                r["better"], r["worse"] = int((~w & ref).sum()), int((w & ~ref).sum())
                r["p"] = sign_p(r["better"], r["worse"])
                line += "; / plain %.3f [%.3f, %.3f] p %.2g" % (q + (r["p"],))
            print(line)
            if "cert" in G[key][k][0][1]:
                c, g = pool(key, k, "cert"), pool(key, k, "guarded")
                r.update(certified=int(c.sum()), errors_certified=int((c & w).sum()), guarded=int(g.sum()), repairs=int((w & ~g).sum()), spoils=int((~w & g).sum()))
                r["guard_ratio"], r["guard_low"], r["guard_high"] = ratio_interval(g, w)
                print("    %-17s certified %s; of its %d errors %d are certified (%s): the device had at least %d faults on one path; guarded errors %d (repairs %d, spoils %d), / unguarded %.3f [%.3f, %.3f]"
                      % ("", pct(r["certified"], n), r["errors"], r["errors_certified"], pct(r["errors_certified"], max(1, r["errors"]), 6, 2), (d + 1) // 2, r["guarded"], r["repairs"], r["spoils"], r["guard_ratio"], r["guard_low"], r["guard_high"]))
            if "rounds" in G[key][k][0][1]:
                ro = pool(key, k, "rounds")
                has = own
                r["found_by"] = {str(q): int((ro <= q).sum()) for q in (0, 1, 2, 3, 4, 5, 6, 8, 12)}
                r["proofs"] = int(has.sum())
                print("    %-17s rounds needed: %s of %d proofs" % ("", ", ".join("%s: %.3f %%" % (q, 100.0 * v / max(1, r["proofs"])) for q, v in r["found_by"].items() if q in ("1", "2", "3", "5", "8")), r["proofs"]))
            R[key][k] = r
        out["groups"].append({"key": list(key), "events": float(ev), "decoders": R[key]})

    # ---------- the guesses
    print("\nGUESSES of 21:29 UTC (d = 7 unless said; 13 cycles; both bases together)")
    V = out["guesses"]

    def first(kind, d, T, p="", k="released"):
        for key in R:
            if key[:4] == (kind, d, T, p) and k in R[key]:
                return R[key][k]
        return None

    def say(name, tests):
        seen = [t for t in tests if t[1] is not None]
        V[name] = None if not seen else all(t[2] for t in seen)
        print("  %s: %s   %s" % (name, "nothing to judge yet" if not seen else "HOLDS" if V[name] else "FAILS", "; ".join("%s %.4g%s" % (t[0], t[1], "" if t[2] else " (no)") for t in seen)))

    say("G1 (forced) fewest faults always proven, graphs identical", [("controls failed", float(len(bad)), not bad)] if n_exp else [])
    say("G2 errors released / plain", [("d=%d" % d, (first("device", d, 13) or {}).get("ratio_to_plain"), lo <= ((first("device", d, 13) or {}).get("ratio_to_plain") or -1) <= hi) for d, lo, hi in ((7, 0.65, 0.95), (5, 0.60, 0.90), (3, 0.80, 0.95))])
    x = first("device", 7, 13)
    say("G3 certified 98.5 to 99.8 %, own correction 92 to 95 %", [] if x is None else [("certified", x["certified"] / x["shots"], 0.985 <= x["certified"] / x["shots"] <= 0.998), ("own", x["own"] / x["shots"], 0.92 <= x["own"] / x["shots"] <= 0.95)])
    say("G4 guarded / released errors", [("d=%d" % d, (first("device", d, 13) or {}).get("guard_ratio"), (abs(((first("device", d, 13) or {}).get("guard_ratio") or 9) - 1) <= 0.05) if d == 7 else ((first("device", d, 13) or {}).get("guard_ratio") or 9) <= 1.12) for d in (7, 5, 3)])
    y = first("device", 7, 13, k="plain")
    say("G5 errors of plain matching that are proven", [] if y is None else [("share", y["errors_own"] / y["errors"], y["errors_own"] / y["errors"] >= 0.98)])
    mm, dv = first("model_rl", 7, 13), first("device", 7, 13)
    if mm and dv:
        q = dv["ratio_to_plain"] / mm["ratio_to_plain"]
        say("G6 ratio released / plain, device against its own error model", [("device %.3f, model %.3f, quotient" % (dv["ratio_to_plain"], mm["ratio_to_plain"]), q, abs(q - 1) <= 0.10)])
    say("G7 certified under the noise of the training", [("p=%s" % p, None if first("uniform", 7, 14, p) is None else first("uniform", 7, 14, p)["certified"] / first("uniform", 7, 14, p)["shots"],
                                                       first("uniform", 7, 14, p) is not None and first("uniform", 7, 14, p)["certified"] / first("uniform", 7, 14, p)["shots"] >= lo) for p, lo in (("0.005", 0.99), ("0.003", 0.997))])
    say("G8 proofs of plain matching found with r at most 5", [] if y is None else [("share", y["found_by"]["5"] / y["proofs"], y["found_by"]["5"] / y["proofs"] >= 0.99)])
    ser = {}
    for key in R:
        if key[0] == "device" and key[1] == 7:
            for k in R[key]:
                if k.startswith("their_") and "certified" in R[key][k]:
                    ser.setdefault(k, {})[key[2]] = R[key][k]
    if any(len(v) > 2 for v in ser.values()):
        print("  G9 share not certified of the published answers against the cycles (d = 7), and guarded / unguarded errors:")
        for k, v in sorted(ser.items()):
            print("     %-17s %s" % (k, "; ".join("%d: %.2f %% (%.4f %% per cycle), %.3f" % (c, 100 * (1 - x["certified"] / x["shots"]), 100 * (1 - x["certified"] / x["shots"]) / c, x["guard_ratio"]) for c, x in sorted(v.items()))))
        last = [(k, 1 - v[250]["certified"] / v[250]["shots"]) for k, v in ser.items() if 250 in v]
        say("G9a not certified at 250 cycles 5 to 10 %", [(k, q, 0.05 <= q <= 0.10) for k, q in last])
        c13 = [(k, v[13]["guard_ratio"]) for k, v in ser.items() if 13 in v]
        say("G9b the guard costs their best decoders 3 to 12 % more errors (13 cycles)", [(k, q, 1.03 <= q <= 1.12) for k, q in c13])
    if x is not None and y is not None:
        g = np.concatenate([q["guarded"] for _s, q in G[[k for k in R if k[:3] == ("device", 7, 13) and "released" in R[k]][0]]["released"]])
        w = np.concatenate([q["wrong"] for _s, q in G[[k for k in R if k[:3] == ("device", 7, 13) and "released" in R[k]][0]]["plain"]])
        a, b = int((~g & w).sum()), int((g & ~w).sum())
        print("  AGAINST ITS USEFULNESS: certified below 97 %%: %s; guarded errors above plain matching beyond noise: %s (guarded %d, plain %d, p %.2g)"
              % ("YES" if x["certified"] / x["shots"] < 0.97 else "no", "YES" if b > a and sign_p(a, b) < 0.05 else "no", int(g.sum()), int(w.sum()), sign_p(a, b)))
    print("\n%s" % ("ALL CONTROLS OK" if not bad else "CONTROLS THAT FAILED: %r" % bad[:20]))
    if js:
        with open(js, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
