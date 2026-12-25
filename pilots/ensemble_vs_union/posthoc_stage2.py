#!/usr/bin/env python
"""POST HOC (not in PREDECLARE.md), descriptive only, written after the stage-2 scores were seen:
the stage-1 post-hoc breakdown for the pair communities (hard-call Hamming of the consensus vs the
union community, error direction, where the union's errors sit), split by pair type
(both organisms n = 1 | at least one n >= 2). Output: data/posthoc_stage2.json"""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import members as M  # noqa: E402

SC = M._score()


def main():
    import comm_eval as CE
    import power_check as PC
    S = json.load(open(os.path.join(HERE, "data", "sample.json")))["organisms"]
    I = json.load(open(os.path.join(HERE, "data", "member_index.json")))
    media = sorted(k for k in CE.load_media() if k != "glucose")
    org = {g: M.organism(g, S, I) for g in S}
    rows = []
    for a, b in PC.ranked_pairs(sorted(S))[:PC.N_PAIRS]:
        d = os.path.join(HERE, "data", "comms", f"{a}__{b}")
        rd = lambda arm: json.load(open(os.path.join(d, f"{arm}.json")))  # noqa: E731
        T = set(rd("truth")["cogrow"])
        U = set(rd("union")["cogrow"])
        P = {m: 0.0 for m in media}
        for i, ea in enumerate(org[a]["members"]):
            for k, eb in enumerate(org[b]["members"]):
                for m in rd(f"ens_{i}_{k}")["cogrow"]:
                    P[m] += ea["w"] * eb["w"]
        P = {m: round(v, 9) for m, v in P.items()}  # round off float-sum noise: a vote of 1 can sum to 0.9999999999999999
        C = {m for m in media if P[m] >= 0.5}
        unc = [m for m in media if 0 < P[m] < 1 - 1e-12]
        err_u = {m for m in media if (m in U) != (m in T)}
        kind = "both_n1" if S[a]["stratum"] == "1" and S[b]["stratum"] == "1" else "any_n2plus"
        rows.append({"pair": [a, b], "kind": kind,
                     "ham_union": len(err_u) / len(media),
                     "ham_cons": len({m for m in media if (m in C) != (m in T)}) / len(media),
                     "n_truth": len(T), "n_union": len(U), "n_cons": len(C),
                     "fp_u": len(U - T), "fn_u": len(T - U), "fp_c": len(C - T), "fn_c": len(T - C),
                     "unc": len(unc), "unc_err": len(err_u & set(unc)), "err_u": len(err_u)})
    out = {"rows": rows, "summary": {}}
    for k, sel in (("all", lambda r: True), ("both_n1", lambda r: r["kind"] == "both_n1"),
                   ("any_n2plus", lambda r: r["kind"] == "any_n2plus")):
        rs = [r for r in rows if sel(r)]
        if not rs:
            continue
        dd = [r["ham_union"] - r["ham_cons"] for r in rs]
        s = {"n": len(rs), "ham_union": st.mean(r["ham_union"] for r in rs),
             "ham_cons": st.mean(r["ham_cons"] for r in rs),
             "union_minus_cons": st.mean(dd), "ci": SC.boot_ci(dd, st.mean),
             "frac_cons_better": sum(x > 0 for x in dd) / len(dd),
             "median_sizes": {x: st.median(r[x] for r in rs) for x in ("n_truth", "n_union", "n_cons")},
             "fp_fn": {x: sum(r[x] for r in rs) for x in ("fp_u", "fn_u", "fp_c", "fn_c")},
             "uncertain_cells": sum(r["unc"] for r in rs), "cells": len(rs) * len(media),
             "union_err_in_uncertain": sum(r["unc_err"] for r in rs),
             "union_err_total": sum(r["err_u"] for r in rs)}
        out["summary"][k] = s
        ci = ", ".join(f"{x:+.4f}" for x in s["ci"]) if s["ci"] else "n/a"
        print(f"== {k} (n = {s['n']}): Hamming union {s['ham_union']:.4f}, consensus {s['ham_cons']:.4f}, "
              f"union - cons {s['union_minus_cons']:+.4f} [{ci}], cons better {s['frac_cons_better']:.2f}")
        print(f"   sizes {s['median_sizes']}; {s['fp_fn']}")
        print(f"   uncertain cells {s['uncertain_cells']} of {s['cells']} "
              f"({s['uncertain_cells'] / s['cells']:.1%}); union errors inside "
              f"{s['union_err_in_uncertain']} of {s['union_err_total']}")
    json.dump(out, open(os.path.join(HERE, "data", "posthoc_stage2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
