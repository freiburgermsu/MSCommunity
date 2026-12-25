#!/usr/bin/env python
"""POST HOC (not in PREDECLARE.md), descriptive, added after review of the declared scores:
  1. Where the union's false positives sit: P = 0 (no member grows; a combination effect of the
     merge) vs 0 < P < 1 (some member grows: inherited), and how close the union's growth set is to
     the 'any member grows' set.
  2. Fair probability baselines: the constant at the pooled prevalence, and the union recalibrated
     in sample at its two levels (P(truth | union call)); Brier vs the ensemble, paired per unit.
  3. Hard calls: MCC per unit (paired CI) and pooled, balanced accuracy, sensitivity and
     specificity; the 'never grows' Hamming baseline.
  4. Error flagging of the consensus's OWN errors by the ensemble disagreement.
  5. Stage 2 only: share of each arm's co-growth set inside the OR of its members' solo sets, and
     the leave-one-organism-out range of the post-hoc Hamming difference (pairs share organisms).
Units: organisms (stage 1, strata n = 1 and n >= 2) and pairs (stage 2).
Output: data/posthoc_baselines.json"""
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import members as M  # noqa: E402
from score_pilot import auroc, cluster_auroc  # noqa: E402

SC = M._score()


def mcc(t, p):
    tp = sum(1 for a, b in zip(t, p) if a and b)
    tn = sum(1 for a, b in zip(t, p) if not a and not b)
    fp = sum(1 for a, b in zip(t, p) if not a and b)
    fn = sum(1 for a, b in zip(t, p) if a and not b)
    return SC.mcc(tp, fp, fn, tn), tp, fp, fn, tn


def units_stage1(S, org, media):
    out = []
    for g, o in org.items():
        T = M.biolog_calls(o["truth"]["rec"])
        U = M.biolog_calls(o["union"]["rec"])
        P = {m: 0.0 for m in media}
        for e in o["members"]:
            for m, c in M.biolog_calls(e["rec"]).items():
                P[m] += e["w"] * c
        out.append({"id": g, "orgs": [g], "group": "n1" if o["stratum"] == "1" else "n2plus",
                    "T": [T[m] for m in media], "U": [U[m] for m in media],
                    "P": [round(P[m], 9) for m in media]})
    return out


def units_stage2(S, org, media, solo):
    import power_check as PC
    out = []
    for a, b in PC.ranked_pairs(sorted(S))[:PC.N_PAIRS]:
        d = os.path.join(HERE, "data", "comms", f"{a}__{b}")
        rd = lambda arm: json.load(open(os.path.join(d, f"{arm}.json")))  # noqa: E731
        T = set(rd("truth")["cogrow"])
        U = set(rd("union")["cogrow"])
        P = {m: 0.0 for m in media}
        inside = {"ens_w": 0.0}
        for i, ea in enumerate(org[a]["members"]):
            for k, eb in enumerate(org[b]["members"]):
                cg = set(rd(f"ens_{i}_{k}")["cogrow"])
                w = ea["w"] * eb["w"]
                for m in cg:
                    P[m] += w
                orset = {m for m in media if solo[(a, i)][m] or solo[(b, k)][m]}
                inside["ens_w"] += w * (len(cg & orset) / len(cg) if cg else 1.0)
        or_t = {m for m in media if solo[(a, "truth")][m] or solo[(b, "truth")][m]}
        or_u = {m for m in media if solo[(a, "union")][m] or solo[(b, "union")][m]}
        kind = "both_n1" if S[a]["stratum"] == "1" and S[b]["stratum"] == "1" else "any_n2plus"
        out.append({"id": f"{a}__{b}", "orgs": [a, b], "group": kind,
                    "T": [int(m in T) for m in media], "U": [int(m in U) for m in media],
                    "P": [round(P[m], 9) for m in media],
                    "in_or": {"truth": len(T & or_t) / len(T) if T else None,
                              "union": len(U & or_u) / len(U) if U else None,
                              "ens_weighted": inside["ens_w"]}})
    return out


def analyse(units, label):
    res = {}
    allT = [t for u in units for t in u["T"]]
    allU = [x for u in units for x in u["U"]]
    prev = sum(allT) / len(allT)
    pu1 = sum(t for t, x in zip(allT, allU) if x) / max(sum(allU), 1)
    pu0 = sum(t for t, x in zip(allT, allU) if not x) / max(len(allU) - sum(allU), 1)
    res["prevalence"] = prev
    res["union_recal_levels"] = {"P(truth|union grows)": pu1, "P(truth|union no growth)": pu0}
    per = []
    for u in units:
        T, U, P = u["T"], u["U"], u["P"]
        C = [int(p >= 0.5) for p in P]
        A = [int(p > 0) for p in P]
        n = len(T)
        rec = [pu1 if x else pu0 for x in U]
        r = {"id": u["id"], "group": u["group"], "orgs": u["orgs"],
             "brier_ens": sum((p - t) ** 2 for p, t in zip(P, T)) / n,
             "brier_union01": sum((x - t) ** 2 for x, t in zip(U, T)) / n,
             "brier_union_recal": sum((q - t) ** 2 for q, t in zip(rec, T)) / n,
             "brier_const": sum((prev - t) ** 2 for t in T) / n,
             "ham_union": sum(x != t for x, t in zip(U, T)) / n,
             "ham_cons": sum(c != t for c, t in zip(C, T)) / n,
             "ham_never": sum(T) / n,
             "mcc_union": mcc(T, U)[0], "mcc_cons": mcc(T, C)[0],
             "j_union_any": SC.jaccard({i for i, x in enumerate(U) if x},
                                       {i for i, x in enumerate(A) if x}),
             "fp_union_p0": sum(1 for x, t, p in zip(U, T, P) if x and not t and p == 0),
             "fp_union_pmid": sum(1 for x, t, p in zip(U, T, P) if x and not t and 0 < p < 1 - 1e-12),
             "fp_union_p1": sum(1 for x, t, p in zip(U, T, P) if x and not t and p >= 1 - 1e-12),
             "union_grows_p0": sum(1 for x, p in zip(U, P) if x and p == 0),
             "union_grows": sum(U)}
        per.append(r)
    res["units"] = per

    def block(rs, cells_units):
        b = {"n": len(rs)}
        for k in ("brier_ens", "brier_union01", "brier_union_recal", "brier_const", "ham_union",
                  "ham_cons", "ham_never", "j_union_any"):
            vals = [r[k] for r in rs if r[k] is not None]
            b[k] = st.mean(vals) if vals else None
        d = [r["brier_union_recal"] - r["brier_ens"] for r in rs]
        b["brier_recal_minus_ens"] = {"mean": st.mean(d), "ci": SC.boot_ci(d, st.mean),
                                      "frac_ens_better": sum(x > 0 for x in d) / len(d)}
        dm = [r["mcc_cons"] - r["mcc_union"] for r in rs
              if r["mcc_cons"] is not None and r["mcc_union"] is not None]
        b["mcc_cons_minus_union"] = {"n": len(dm), "mean": st.mean(dm) if dm else None,
                                     "ci": SC.boot_ci(dm, st.mean)}
        T = [t for u in cells_units for t in u["T"]]
        U = [x for u in cells_units for x in u["U"]]
        C = [int(p >= 0.5) for u in cells_units for p in u["P"]]
        for nm, pred in (("union", U), ("cons", C)):
            m, tp, fp, fn, tn = mcc(T, pred)
            sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
            b[f"pooled_{nm}"] = {"mcc": m, "sens": sens, "spec": spec, "bal_acc": (sens + spec) / 2,
                                 "tp": tp, "fp": fp, "fn": fn, "tn": tn}
        b["fp_union_split"] = {k: sum(r[k] for r in rs) for k in
                               ("fp_union_p0", "fp_union_pmid", "fp_union_p1", "union_grows_p0",
                                "union_grows")}
        cells = [{"cluster": u["id"], "d": min(p, 1 - p), "err_cons": int((p >= 0.5) != t),
                  "err_union": int(x != t)}
                 for u in cells_units for p, t, x in zip(u["P"], u["T"], u["U"])]
        b["flag_union_errors"] = cluster_auroc(cells, "d", "err_union")
        b["flag_cons_errors"] = cluster_auroc(cells, "d", "err_cons")
        return b

    groups = {"all": per} | {g: [r for r in per if r["group"] == g]
                             for g in sorted({r["group"] for r in per})}
    res["summary"] = {}
    for g, rs in groups.items():
        cu = [u for u in units if g == "all" or u["group"] == g]
        res["summary"][g] = s = block(rs, cu)
        print(f"\n== {label} / {g} (n = {s['n']})")
        print(f"  Brier: ensemble {s['brier_ens']:.4f} | union 0/1 {s['brier_union01']:.4f} | union recalibrated "
              f"{s['brier_union_recal']:.4f} | constant {s['brier_const']:.4f}; recal - ens "
              f"{s['brier_recal_minus_ens']['mean']:+.4f} {s['brier_recal_minus_ens']['ci']}")
        print(f"  Hamming: union {s['ham_union']:.4f} | consensus {s['ham_cons']:.4f} | never grows {s['ham_never']:.4f}")
        mm = s["mcc_cons_minus_union"]
        print(f"  MCC per unit cons - union {mm['mean']} {mm['ci']} (n {mm['n']})")
        for nm in ("union", "cons"):
            p = s[f"pooled_{nm}"]
            print(f"  pooled {nm}: MCC {p['mcc']:.3f} sens {p['sens']:.3f} spec {p['spec']:.3f} bal.acc {p['bal_acc']:.3f}")
        print(f"  union FP split {s['fp_union_split']}; J(union, any-member) {s['j_union_any']:.3f}")
        print(f"  flag union errors {s['flag_union_errors']['auroc']:.3f} {s['flag_union_errors']['ci']}; "
              f"flag consensus errors {s['flag_cons_errors']['auroc']:.3f} {s['flag_cons_errors']['ci']}")
    return res


def main():
    import comm_eval as CE
    S = json.load(open(os.path.join(HERE, "data", "sample.json")))["organisms"]
    I = json.load(open(os.path.join(HERE, "data", "member_index.json")))
    media = sorted(k for k in CE.load_media() if k != "glucose")
    org = {g: M.organism(g, S, I) for g in S}
    out = {"stage1": analyse(units_stage1(S, org, media), "stage 1")}
    solo = {}
    for g, o in org.items():
        solo[(g, "truth")] = M.biolog_calls(o["truth"]["rec"])
        solo[(g, "union")] = M.biolog_calls(o["union"]["rec"])
        for i, e in enumerate(o["members"]):
            solo[(g, i)] = M.biolog_calls(e["rec"])
    u2 = units_stage2(S, org, media, solo)
    out["stage2"] = analyse(u2, "stage 2")
    inor = {k: st.mean(u["in_or"][k] for u in u2 if u["in_or"][k] is not None)
            for k in ("truth", "union", "ens_weighted")}
    out["stage2"]["cogrow_inside_member_or"] = inor
    print(f"\n  stage 2 co-growth inside the OR of member solo sets (mean share): {inor}")
    per = out["stage2"]["units"]
    loo = []
    for g in sorted(S):
        d = [r["ham_union"] - r["ham_cons"] for r in per if g not in r["orgs"]]
        if d:
            loo.append(st.mean(d))
    out["stage2"]["loo_hamming_diff_range"] = [min(loo), max(loo)]
    print(f"  stage 2 Hamming union - cons, leave-one-organism-out range {[round(x, 4) for x in out['stage2']['loo_hamming_diff_range']]}")
    json.dump(out, open(os.path.join(HERE, "data", "posthoc_baselines.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
