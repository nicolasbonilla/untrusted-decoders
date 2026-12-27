#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ensemble_read.py -- what is one pass of a released network worth in matchings, and does it add anything to an ensemble of matchings whose
confidence is known?  Plan, three tests (exact two-sided sign tests, level 0.01 each) and guesses N1 to N6: log, 2026-12-24, entry 245;
written before the run law-ens was sent.

  members   matchings with the weights of the shot under randomly multiplied probabilities (ensemble.py); sigma and the way of combining
            them (majority or mean of the signed differences) were chosen by the run from sampled shots only
  e(k)      errors of an ensemble of k members, mean over 200 random subsets of the 65
  worth     the smallest odd k with e(k) at most the errors of "matching + network, margin 1" (entry 235) on the same shots
  T1, T2    ensemble of all members, with the network where both answers have a proof and |mean signed difference| <= 1 (Accurate, d = 7; d = 5)
  T3        answer by the sign of a x (mean signed difference) + b x (vote of Accurate), a and b fitted on the d = 5 shots, applied to d = 7

usage: python -I -X utf8 -B ensemble_read.py OUT.json FOLDER [--trial]
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import second_opinion as SO                                                   # noqa: E402

RES, SIZES = SO.RES, (1, 3, 5, 7, 9, 13, 17, 25, 33, 49, 65)


def pack(ob, a, b):
    """answers a (before) against b (after) on the same shots"""
    r, s, e = int(((a != ob) & (b == ob)).sum()), int(((a == ob) & (b != ob)).sum()), int((a != ob).sum())
    h = 1.96 * np.sqrt(r + s) / max(e, 1)
    x = (e - r + s) / max(e, 1)
    return {"before": e, "after": e - r + s, "ratio": [round(float(q), 4) for q in (x, x - h, x + h)], "repaired": r, "spoiled": s, "p": SO.sign_test(r, s)}


def fit(X, y):
    """logistic regression without a constant: (coefficients, standard errors, mean log-loss)"""
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -40, 40)))
        H = (X * (p * (1 - p))[:, None]).T @ X
        d = np.linalg.solve(H, X.T @ (y - p))
        b += d
        if np.abs(d).max() < 1e-10:
            break
    p = np.clip(1 / (1 + np.exp(-np.clip(X @ b, -40, 40))), 1e-12, 1 - 1e-12)
    return b, np.sqrt(np.diag(np.linalg.inv(H))), float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def main(argv):
    out, folder, trial = argv[0], argv[1], "--trial" in argv
    js = [json.load(open(p, encoding="utf-8")) for p in glob.glob(os.path.join(folder, "*_ensemble.json"))]
    choice = [j for j in js if j["part"] == "real"][0]
    sigma, how = choice["sigma"], choice["combination"]
    rng, bad, G = np.random.default_rng(7), [], {}
    print("sigma %g, combination %s, chosen from sampled shots: %s" % (sigma, how, json.dumps(choice["choice"])))
    for f in sorted(glob.glob(os.path.join(folder, "*_d[57]_at_*.npz"))):
        tag, name = os.path.basename(f)[:-4].split("_", 1)
        z = np.load(f, allow_pickle=False)
        if "m%g" % sigma not in z.files or not any(j["part"] == "real" and j["tag"] == tag for j in js):
            continue
        d, cyc = int(name[1]), int(name.split("_")[-1])
        w = SO.weights("law-device-w", name, ["devw"]) if cyc == 13 else SO.weights("law-margin-dev", name, ["mdev7", "mdev5"])
        fast = [p for p in glob.glob(os.path.join(RES, "law-device-[abc]", "dev[abc]*_%s.npz" % name)) if "model_rl" not in p]
        acc = glob.glob(os.path.join(RES, "law-device-acc", "devacc*_%s.npz" % name))
        if w is None or len(fast) != 1:
            bad.append(name + ": no weights or no answers")
            continue
        F, A, M = SO.load(fast[0]), SO.load(acc[0]) if acc else None, z["m%g" % sigma].astype(np.float32)
        n = min(len(z["obs"]), len(w["obs"]), len(F["obs"]))
        ob, base = z["obs"][:n].astype(np.int64), z["base"][:n].astype(np.float64)
        if (w["obs"][:n] != ob).any() or (F["obs"][:n] != ob).any() or (A is not None and (A["obs"][:n] != ob[:len(A["obs"])]).any()):
            bad.append(name + ": other shots")
            continue
        differ = (base < 0) != (w["a0_conditional"][:n] == 1)
        if (differ & (w["gap_conditional"][:n] > .02)).any():
            bad.append("%s: %d answers of matching differ beyond ties" % (name, int((differ & (w["gap_conditional"][:n] > .02)).sum())))
        K = len(M)
        acca = np.full(n, 2, np.int64)
        if A is not None:
            m = min(n, len(A["obs"]))
            acca[:m] = A["ans_released"][:m]
        row = {"ob": ob, "match": w["a0_conditional"][:n].astype(np.int64), "gap": w["gap_conditional"][:n].astype(np.float64), "both": w["both_conditional"][:n] == 1, "fast": F["ans_released"][:n].astype(np.int64), "acc": acca,
               "s": M[:, :n].mean(axis=0).astype(np.float64), "base": base, "harmony": F["ans_their_harmony_rl"][:n].astype(np.int64) if "ans_their_harmony_rl" in F else np.full(n, 2), "K": np.full(n, K)}
        V = np.sign(M[:, :n]) if how == "majority" else M[:, :n]
        row["ens"] = ((V.sum(axis=0) + 1e-6 * M[:, :n].mean(axis=0)) < 0).astype(np.int64)
        for k in SIZES:                                                      # answers of 200 random subsets of k members, as errors per shot
            if k <= K:
                P = np.zeros((200, K), np.float32)
                for i in range(200):
                    P[i, rng.choice(K, k, replace=False)] = 1
                row["e%d" % k] = (((P @ (V + 1e-6 * M[:, :n])) < 0) != (ob == 1)).mean(axis=0).astype(np.float32)
                row["x%d" % k] = ((P[0] @ (V + 1e-6 * M[:, :n])) < 0).astype(np.int64)
        G.setdefault("d%d_c%d" % (d, cyc), []).append(row)
    rec = {"sigma": sigma, "combination": how, "choice": choice["choice"], "controls": bad, "sets": {}, "tests": {}}
    print("CONTROLS: %s" % ("same shots, same answers of matching up to ties" if not bad else "LOOK %r" % bad[:5]))
    R = {}
    for g, rows in sorted(G.items()):
        keys = set.intersection(*[set(r) for r in rows])
        x = R[g] = {k: np.concatenate([r[k] for r in rows]) for k in keys}
        ob, q = x["ob"], {"shots": len(x["ob"]), "members": int(x["K"].min())}
        q["errors"] = {"matching": int((x["match"] != ob).sum()), "ensemble": int((x["ens"] != ob).sum()), "harmony": int((x["harmony"] != ob).sum()), "fast": int((x["fast"] != ob).sum())}
        q["e"] = {str(k): float(x["e%d" % k].sum()) for k in SIZES if "e%d" % k in x}
        for net in ("fast", "acc"):
            u = x[net] < 2
            if not u.any():
                continue
            o, s, v = ob[u], x["s"][u], x[net][u]
            open1 = x["both"][u] & (x["gap"][u] <= 1)
            second = np.where(open1, v, x["match"][u])
            openE = x["both"][u] & (np.abs(s) <= 1)
            t = {"shots": int(u.sum()), "alone": int((v != o).sum()), "matching": int((x["match"][u] != o).sum()), "ensemble": int((x["ens"][u] != o).sum()), "harmony": int((x["harmony"][u] != o).sum()),
                 "second opinion of matching": pack(o, x["match"][u], second), "second opinion of the ensemble": pack(o, x["ens"][u], np.where(openE, v, x["ens"][u])),
                 "control: matching in place of the network": pack(o, x["ens"][u], np.where(openE, x["match"][u], x["ens"][u])), "e": {}, "worth": None}
            for k in SIZES:
                if "e%d" % k in x:
                    e, y = float(x["e%d" % k][u].sum()), x["x%d" % k][u]
                    se = float(np.sqrt(((y != o) != (second != o)).sum()))
                    t["e"][str(k)] = [e, (e - t["second opinion of matching"]["after"]) / max(se, 1)]
            better = [k for k in SIZES if str(k) in t["e"] and t["e"][str(k)][0] <= t["second opinion of matching"]["after"]]
            t["worth"] = min(better) if better else "> %d" % max(int(k) for k in t["e"])
            t["worth, within two standard errors"] = [k for k in SIZES if str(k) in t["e"] and abs(t["e"][str(k)][1]) <= 1.96]
            for a, base in (("matching", x["base"][u]), ("ensemble", s)):
                X = np.stack([-base, 2.0 * v - 1], axis=1)
                try:
                    b, se, loss = fit(X, o.astype(float))
                    _b, _s, loss0 = fit(X[:, :1], o.astype(float))
                    t["fit with " + a] = {"gap": [float(b[0]), float(se[0])], "vote": [float(b[1]), float(se[1])], "log-loss": [loss0, loss]}
                except np.linalg.LinAlgError:
                    t["fit with " + a] = None
            q[net] = t
        rec["sets"][g] = q
        print("\n%s: %d shots, %d members; matching %d, ensemble %d, harmony %d; e(k) %s" % (g, q["shots"], q["members"], q["errors"]["matching"], q["errors"]["ensemble"], q["errors"]["harmony"], "  ".join("%s: %.0f" % z for z in q["e"].items())))
        for net in ("fast", "acc"):
            if net in q:
                t = q[net]
                print("   %-4s %d shots: alone %d; matching %d, + network %d (%.3f), worth k = %s %r; ensemble %d, + network %d (%.4f [%.4f, %.4f], p %.2g), control %.4f; fits %s" % (
                    net, t["shots"], t["alone"], t["matching"], t["second opinion of matching"]["after"], t["second opinion of matching"]["ratio"][0], t["worth"], t["worth, within two standard errors"], t["ensemble"],
                    t["second opinion of the ensemble"]["after"], *t["second opinion of the ensemble"]["ratio"], t["second opinion of the ensemble"]["p"], t["control: matching in place of the network"]["ratio"][0],
                    "; ".join("%s: gap %.3f, vote %.3f +- %.3f" % (a, t["fit with " + a]["gap"][0], *t["fit with " + a]["vote"]) for a in ("matching", "ensemble") if t["fit with " + a])))
    S = rec["sets"]
    if all(g in S and "acc" in S[g] for g in ("d5_c13", "d7_c13")):
        rec["tests"]["T1"], rec["tests"]["T2"] = S["d7_c13"]["acc"]["second opinion of the ensemble"], S["d5_c13"]["acc"]["second opinion of the ensemble"]
        c, x = S["d5_c13"]["acc"]["fit with ensemble"], R["d7_c13"]
        u = x["acc"] < 2
        new = ((-c["gap"][0] * x["s"][u] + c["vote"][0] * (2.0 * x["acc"][u] - 1)) > 0).astype(np.int64)
        rec["tests"]["T3"] = pack(x["ob"][u], (x["s"][u] < 0).astype(np.int64), new)
        rec["guesses"] = {}

        def say(t, ok, x):
            rec["guesses"][t] = {"holds": bool(ok), "numbers": str(x)}
            print("  %-150s %s   %s" % (t, "HOLDS" if ok else "FAILS", x))
        print("\nTESTS (level 0.01): " + "; ".join("%s %d -> %d, %.4f, p %.2g" % (k, v["before"], v["after"], v["ratio"][0], v["p"]) for k, v in rec["tests"].items()) + "\nGUESSES")
        r = {g: S[g]["errors"]["ensemble"] / S[g]["errors"]["matching"] for g in ("d5_c13", "d7_c13")}
        h = {g: S[g]["errors"]["ensemble"] / S[g]["errors"]["harmony"] for g in ("d5_c13", "d7_c13")}
        say("N1 ensemble / matching 0.86 to 0.95 (d = 7), 0.91 to 0.97 (d = 5); / harmony, rl 0.98 to 1.08", .86 <= r["d7_c13"] <= .95 and .91 <= r["d5_c13"] <= .97 and all(.98 <= y <= 1.08 for y in h.values()), (r, h))
        y = {g: S[g]["acc"]["worth"] for g in ("d5_c13", "d7_c13")}
        num = {g: (999 if isinstance(k, str) else k) for g, k in y.items()}
        say("N2 one pass of Accurate is worth 5 to 33 matchings at d = 7 and at d = 5; Fast 3 to 9 at d = 7", all(5 <= k <= 33 for k in num.values()) and S["d7_c13"]["fast"]["worth"] in (3, 5, 7, 9), (y, S["d7_c13"]["fast"]["worth"]))
        say("AGAINST 'worth several matchings': Accurate worth fewer than 5 at one of the distances (HOLDS = met)", min(num.values()) < 5, y)
        T = rec["tests"]
        say("N3 T1 ratio 0.97 to 1.01, not significant; T2 0.975 to 1.00", .97 <= T["T1"]["ratio"][0] <= 1.01 and T["T1"]["p"] >= .01 and .975 <= T["T2"]["ratio"][0] <= 1, (T["T1"]["ratio"][0], T["T1"]["p"], T["T2"]["ratio"][0], T["T2"]["p"]))
        b = {g: S[g]["acc"]["fit with ensemble"]["vote"] for g in ("d5_c13", "d7_c13")}
        b0 = {g: S[g]["acc"]["fit with matching"]["vote"][0] for g in b}
        say("N4 beyond the ensemble the vote of Accurate is worth 0.3 to 0.7 units of log-odds at d = 5 (z > 4), z > 2 at d = 7, a third to two thirds of its value beyond matching", .3 <= b["d5_c13"][0] <= .7 and b["d5_c13"][0] > 4 * b["d5_c13"][1] and b["d7_c13"][0] > 2 * b["d7_c13"][1] and 1 / 3. <= b["d5_c13"][0] / b0["d5_c13"] <= 2 / 3., (b, b0))
        say("AGAINST 'the network knows something that an ensemble of matchings does not': z below 2 at d = 5 (HOLDS = met)", b["d5_c13"][0] < 2 * b["d5_c13"][1], b["d5_c13"])
        say("N5 T3 ratio 0.96 to 1.00", .96 <= T["T3"]["ratio"][0] <= 1, T["T3"]["ratio"])
        k = [S[g]["e"][q] / S[g]["errors"]["matching"] for g in ("d5_c13", "d7_c13") for q in ("1",)]
        say("N6 a single perturbed member makes 1.00 to 1.10 times the errors of matching", all(1 <= y <= 1.1 for y in k), [round(y, 4) for y in k])
    json.dump(rec, open(out, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
