#!/usr/bin/env python
"""POST HOC (not in PREDECLARE.md), descriptive only, written after the stage-1 scores were seen:
  * hard call vs hard call: Hamming error rate of the ensemble consensus (P >= 0.5) and of the
    union model, against truth, per organism (Brier favours any hedged predictor over 0/1 calls);
  * direction of the errors: false positives (model grows, truth does not) and false negatives;
  * where the union's errors sit: error rate among cells with 0 < P < 1 vs P in {0, 1}.
Output: data/posthoc_stage1.json"""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import members as M  # noqa: E402

SC = M._score()


def main():
    S = json.load(open(os.path.join(HERE, "data", "sample.json")))["organisms"]
    I = json.load(open(os.path.join(HERE, "data", "member_index.json")))
    rows = []
    agg = {k: {"cells": 0, "fp_u": 0, "fn_u": 0, "fp_c": 0, "fn_c": 0, "unc": 0, "unc_err": 0,
               "cert_err": 0, "truth_pos": 0} for k in ("all", "n1", "n2plus")}
    for g in sorted(S):
        o = M.organism(g, S, I)
        T = M.biolog_calls(o["truth"]["rec"])
        U = M.biolog_calls(o["union"]["rec"])
        P = {m: 0.0 for m in T}
        for e in o["members"]:
            for m, c in M.biolog_calls(e["rec"]).items():
                P[m] += e["w"] * c
        P = {m: round(v, 9) for m, v in P.items()}  # round off float-sum noise: a vote of 1 can sum to 0.9999999999999999
        C = {m: int(P[m] >= 0.5) for m in T}
        ham_u = st.mean(int(U[m] != T[m]) for m in T)
        ham_c = st.mean(int(C[m] != T[m]) for m in T)
        rows.append({"genome_id": g, "stratum": o["stratum"], "ham_union": ham_u,
                     "ham_cons": ham_c, "n_truth": sum(T.values()), "n_union": sum(U.values()),
                     "n_cons": sum(C.values())})
        for k in ("all", "n1" if o["stratum"] == "1" else "n2plus"):
            a = agg[k]
            for m in T:
                a["cells"] += 1
                a["truth_pos"] += T[m]
                a["fp_u"] += int(U[m] and not T[m])
                a["fn_u"] += int(T[m] and not U[m])
                a["fp_c"] += int(C[m] and not T[m])
                a["fn_c"] += int(T[m] and not C[m])
                err = int(U[m] != T[m])
                if 0 < P[m] < 1:
                    a["unc"] += 1
                    a["unc_err"] += err
                else:
                    a["cert_err"] += err
    out = {"rows": rows, "agg": agg, "hamming": {}}
    for k, sel in (("all", lambda r: True), ("n1", lambda r: r["stratum"] == "1"),
                   ("n2plus", lambda r: r["stratum"] != "1")):
        d = [r["ham_union"] - r["ham_cons"] for r in rows if sel(r)]
        out["hamming"][k] = {"n": len(d), "union_minus_cons_mean": st.mean(d),
                             "ci": SC.boot_ci(d, st.mean),
                             "union_mean": st.mean(r["ham_union"] for r in rows if sel(r)),
                             "cons_mean": st.mean(r["ham_cons"] for r in rows if sel(r)),
                             "frac_cons_better": sum(x > 0 for x in d) / len(d),
                             "frac_tie": sum(x == 0 for x in d) / len(d),
                             "median_n_truth": st.median(r["n_truth"] for r in rows if sel(r)),
                             "median_n_union": st.median(r["n_union"] for r in rows if sel(r)),
                             "median_n_cons": st.median(r["n_cons"] for r in rows if sel(r))}
        a = agg[k]
        cert = a["cells"] - a["unc"]
        print(f"== {k}: Hamming union {out['hamming'][k]['union_mean']:.4f}, consensus "
              f"{out['hamming'][k]['cons_mean']:.4f}, union - cons {out['hamming'][k]['union_minus_cons_mean']:+.4f} "
              f"CI {out['hamming'][k]['ci']}; cons better {out['hamming'][k]['frac_cons_better']:.2f}, "
              f"tie {out['hamming'][k]['frac_tie']:.2f}")
        print(f"   growth-set sizes (median): truth {out['hamming'][k]['median_n_truth']}, union "
              f"{out['hamming'][k]['median_n_union']}, consensus {out['hamming'][k]['median_n_cons']}")
        print(f"   union FP {a['fp_u']} FN {a['fn_u']} | consensus FP {a['fp_c']} FN {a['fn_c']} | "
              f"truth positives {a['truth_pos']} of {a['cells']} cells")
        print(f"   cells with 0<P<1: {a['unc']} ({a['unc'] / a['cells']:.1%}); union error rate there "
              f"{a['unc_err'] / max(a['unc'], 1):.3f} vs {a['cert_err'] / max(cert, 1):.3f} where P is 0 or 1; "
              f"share of union errors inside: {a['unc_err'] / max(a['unc_err'] + a['cert_err'], 1):.2f}")
    json.dump(out, open(os.path.join(HERE, "data", "posthoc_stage1.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
