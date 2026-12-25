#!/usr/bin/env python
"""Score both stages exactly as PREDECLARE.md declares. Output: data/results.json."""
import json
import os
import random
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import members as M  # noqa: E402

SC = M._score()
SESOI = 0.02


def auroc(scores, labels):
    """Mann-Whitney AUROC (ties count 1/2); None without both classes."""
    from scipy.stats import rankdata
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return None
    r = rankdata(scores)
    return float((sum(x for x, y in zip(r, labels) if y) - pos * (pos + 1) / 2) / (pos * neg))


def cluster_auroc(cells, key_s, key_l, n=SC.BOOT, seed=SC.SEED):
    """Pooled AUROC over cells, with a cluster-bootstrap CI (resampling clusters)."""
    by = {}
    for c in cells:
        by.setdefault(c["cluster"], []).append(c)
    ks = sorted(by)
    est = auroc([c[key_s] for c in cells], [c[key_l] for c in cells])
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        pick = [c for k in (ks[rng.randrange(len(ks))] for _ in ks) for c in by[k]]
        v = auroc([c[key_s] for c in pick], [c[key_l] for c in pick])
        if v is not None:
            vals.append(v)
    vals.sort()
    ci = [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]] if len(vals) > 40 else None
    return {"auroc": est, "ci": ci, "n_cells": len(cells),
            "n_pos": sum(c[key_l] for c in cells), "n_clusters": len(ks)}


def paired_summary(diffs):
    from scipy.stats import wilcoxon
    d = [x for x in diffs if x is not None]
    if len(d) < 2:
        return {"n": len(d)}
    try:
        p = float(wilcoxon(d, zero_method="wilcox").pvalue) if any(d) else 1.0
    except ValueError:
        p = 1.0
    ci = SC.boot_ci(d, st.mean)
    verdict = "not resolved"
    if ci and ci[0] > 0 and st.mean(d) >= SESOI:
        verdict = "ensemble better"
    elif ci and ci[1] < 0 and st.mean(d) <= -SESOI:
        verdict = "ensemble worse"
    return {"n": len(d), "mean": st.mean(d), "median": st.median(d), "mean_ci": ci,
            "wilcoxon_p": p, "frac_pos": sum(x > 0 for x in d) / len(d),
            "frac_zero": sum(x == 0 for x in d) / len(d), "verdict": verdict}


def vote_metrics(P, T, U, media):
    C = {m for m in media if P.get(m, 0.0) >= 0.5}
    Tset = {m for m in media if T[m]}
    Uset = {m for m in media if U[m]}
    j_e, j_u = SC.jaccard(C, Tset), SC.jaccard(Uset, Tset)
    return {
        "j_ens": j_e, "j_union": j_u,
        "dj": (j_e - j_u) if (j_e is not None and j_u is not None) else None,
        "brier_ens": st.mean((P.get(m, 0.0) - T[m]) ** 2 for m in media),
        "brier_union": st.mean((U[m] - T[m]) ** 2 for m in media),
        "j_any": SC.jaccard({m for m in media if P.get(m, 0.0) > 0}, Tset),
        "j_all": SC.jaccard({m for m in media if P.get(m, 0.0) >= 1 - 1e-9}, Tset),
        "n_truth": len(Tset), "n_union": len(Uset), "n_cons": len(C),
        "n_uncertain": sum(1 for m in media if 0 < P.get(m, 0.0) < 1),
    }


def cells_of(cluster, P, T, U, media):
    return [{"cluster": cluster, "d": min(P.get(m, 0.0), 1 - P.get(m, 0.0)),
             "err": int(U[m] != T[m]), "p": P.get(m, 0.0), "t": T[m], "u": U[m]}
            for m in media]


def summarize(rows, cells, label):
    out = {"n": len(rows),
           "primary_dj": paired_summary([r["dj"] for r in rows]),
           "j_ens": SC.describe([r["j_ens"] for r in rows]),
           "j_union": SC.describe([r["j_union"] for r in rows]),
           "brier_diff_union_minus_ens": paired_summary(
               [r["brier_union"] - r["brier_ens"] for r in rows]),
           "brier_ens": SC.describe([r["brier_ens"] for r in rows]),
           "brier_union": SC.describe([r["brier_union"] for r in rows]),
           "j_any": SC.describe([r["j_any"] for r in rows]),
           "j_all": SC.describe([r["j_all"] for r in rows]),
           "error_flag_auroc": cluster_auroc(cells, "d", "err"),
           "truth_auroc_ens": cluster_auroc(cells, "p", "t"),
           "truth_auroc_union": cluster_auroc(cells, "u", "t")}
    print(f"\n== {label}: n = {len(rows)}")
    pd = out["primary_dj"]
    if pd.get("mean_ci"):
        print(f"  dJ (ens - union): mean {pd['mean']:+.4f} {['%.4f' % x for x in pd['mean_ci']]}, "
              f"median {pd['median']:+.4f}, p {pd['wilcoxon_p']:.3g}, ens>union {pd['frac_pos']:.2f}, "
              f"ties {pd['frac_zero']:.2f} -> {pd['verdict']}")
    print(f"  J ens median {out['j_ens'].get('median')}, J union median {out['j_union'].get('median')}")
    b = out["brier_diff_union_minus_ens"]
    if b.get("mean_ci"):
        print(f"  Brier union - ens: mean {b['mean']:+.4f} {['%.4f' % x for x in b['mean_ci']]}")
    for k in ("error_flag_auroc", "truth_auroc_ens", "truth_auroc_union"):
        v = out[k]
        print(f"  {k}: {v['auroc']} CI {v['ci']} (cells {v['n_cells']}, pos {v['n_pos']})")
    return out


def stage1(S, I, media):
    rows, cells, gate_counts = [], [], {"dropped": 0, "kept": 0, "orgs_out": 0}
    org = {}
    for g in sorted(S):
        o = M.organism(g, S, I)
        org[g] = o
        gate_counts["dropped"] += len(o["dropped"])
        gate_counts["kept"] += len(o["members"])
        if not o["members"]:
            gate_counts["orgs_out"] += 1
            continue
        T = M.biolog_calls(o["truth"]["rec"])
        U = M.biolog_calls(o["union"]["rec"])
        assert set(T) == set(media) == set(U), "scored media differ"
        P = {}
        for e in o["members"]:
            for m, c in M.biolog_calls(e["rec"]).items():
                P[m] = P.get(m, 0.0) + e["w"] * c
        P = {m: round(v, 9) for m, v in P.items()}  # DEVIATION (2026-12-17 ~9:30 PM CST, after scoring): round off float-sum noise, so a vote
        # of 1 is not 0.9999999999999999 and one of 0.5 meets P >= 0.5. The frozen scorer's output is
        # data/results_frozen_scorer.json.
        r = vote_metrics(P, T, U, media)
        r.update(genome_id=g, stratum=o["stratum"], n_members=len(o["members"]),
                 n_dropped=len(o["dropped"]))
        rows.append(r)
        cells += cells_of(g, P, T, U, media)
    res = {"gates": gate_counts, "rows": rows,
           "all": summarize(rows, cells, "stage 1, all"),
           "n1": summarize([r for r in rows if r["stratum"] == "1"],
                           [c for c in cells if S[c["cluster"]]["stratum"] == "1"], "stage 1, n = 1"),
           "n2plus": summarize([r for r in rows if r["stratum"] != "1"],
                               [c for c in cells if S[c["cluster"]]["stratum"] != "1"],
                               "stage 1, n >= 2")}
    return res, org


def stage2(S, org, media):
    import power_check as PC
    pairs = PC.ranked_pairs(sorted(S))[:PC.N_PAIRS]
    rows, cells, notes = [], [], {"missing": 0, "error": 0}
    solo = {}
    for g, o in org.items():
        solo[(g, "truth")] = M.biolog_calls(o["truth"]["rec"])
        solo[(g, "union")] = M.biolog_calls(o["union"]["rec"])
        for i, e in enumerate(o["members"]):
            solo[(g, i)] = M.biolog_calls(e["rec"])

    def emergent_fail(cog, sa, sb):
        em = {m for m in media if m in cog and not sa[m] and not sb[m]}
        ff = {m for m in media if (sa[m] or sb[m]) and m not in cog}
        return em, ff

    for a, b in pairs:
        if not org[a]["members"] or not org[b]["members"]:
            continue
        d = os.path.join(HERE, "data", "comms", f"{a}__{b}")

        def rd(arm):
            p = os.path.join(d, f"{arm}.json")
            if not os.path.exists(p):
                notes["missing"] += 1
                return None
            x = json.load(open(p))
            if x.get("status") != "ok":
                notes["error"] += 1
                return None
            return x
        tr, un = rd("truth"), rd("union")
        if tr is None or un is None:
            continue
        T = {m: int(m in set(tr["cogrow"])) for m in media}
        U = {m: int(m in set(un["cogrow"])) for m in media}
        P, Pem, Pff, rate, wsum = {}, {}, {}, 0.0, 0.0
        for i, ea in enumerate(org[a]["members"]):
            for k, eb in enumerate(org[b]["members"]):
                x = rd(f"ens_{i}_{k}")
                if x is None:
                    continue
                w = ea["w"] * eb["w"]
                wsum += w
                cog = set(x["cogrow"])
                for m in cog:
                    P[m] = P.get(m, 0.0) + w
                em, ff = emergent_fail(cog, solo[(a, i)], solo[(b, k)])
                for m in em:
                    Pem[m] = Pem.get(m, 0.0) + w
                for m in ff:
                    Pff[m] = Pff.get(m, 0.0) + w
                rate += w * x["glucose"]
        if wsum <= 0:
            continue
        P = {m: v / wsum for m, v in P.items()}
        Pem = {m: v / wsum for m, v in Pem.items()}
        Pff = {m: v / wsum for m, v in Pff.items()}
        P, Pem, Pff = ({m: round(v, 9) for m, v in X.items()} for X in (P, Pem, Pff))  # DEVIATION (2026-12-17 ~9:30 PM CST, after scoring): round off float-sum noise, so a vote
        # of 1 is not 0.9999999999999999 and one of 0.5 meets P >= 0.5. The frozen scorer's output is
        # data/results_frozen_scorer.json.
        r = vote_metrics(P, T, U, media)
        em_t, ff_t = emergent_fail(set(tr["cogrow"]), solo[(a, "truth")], solo[(b, "truth")])
        em_u, ff_u = emergent_fail(set(un["cogrow"]), solo[(a, "union")], solo[(b, "union")])
        em_e = {m for m, v in Pem.items() if v >= 0.5}
        ff_e = {m for m, v in Pff.items() if v >= 0.5}
        rt, ru, re_ = tr["glucose"], un["glucose"], rate / wsum
        import math

        def l2(x):
            return abs(math.log2(x / rt)) if (x > 0 and rt > 0) else None
        r.update(pair=[a, b], weight_covered=wsum,
                 emergent={"truth": len(em_t), "union": len(em_u), "ens": len(em_e),
                           "union_tp": len(em_u & em_t), "ens_tp": len(em_e & em_t)},
                 feedfail={"truth": len(ff_t), "union": len(ff_u), "ens": len(ff_e),
                           "union_tp": len(ff_u & ff_t), "ens_tp": len(ff_e & ff_t)},
                 glucose={"truth": rt, "union": ru, "ens_mean": re_,
                          "abs_log2_union": l2(ru), "abs_log2_ens": l2(re_)})
        rows.append(r)
        cells += [dict(c, cluster=f"{a}__{b}") for c in cells_of(None, P, T, U, media)]
    res = {"notes": notes, "rows": rows, "all": summarize(rows, cells, "stage 2, pairs")}
    # leave-one-organism-out range of the mean dJ (pairs share organisms)
    loo = []
    for g in sorted(S):
        d = [r["dj"] for r in rows if g not in r["pair"] and r["dj"] is not None]
        if len(d) >= 2:
            loo.append(st.mean(d))
    res["loo_mean_dj_range"] = [min(loo), max(loo)] if loo else None
    gl = [r["glucose"] for r in rows if r["glucose"]["abs_log2_union"] is not None
          and r["glucose"]["abs_log2_ens"] is not None]
    res["glucose_rate"] = {
        "n": len(gl),
        "abs_log2_union": SC.describe([x["abs_log2_union"] for x in gl]),
        "abs_log2_ens": SC.describe([x["abs_log2_ens"] for x in gl]),
        "union_minus_ens": paired_summary([x["abs_log2_union"] - x["abs_log2_ens"] for x in gl])}
    tot = lambda k, f: sum(r[k][f] for r in rows)  # noqa: E731
    res["interaction_totals"] = {k: {f: tot(k, f) for f in ("truth", "union", "ens", "union_tp",
                                                            "ens_tp")}
                                 for k in ("emergent", "feedfail")}
    print("  LOO mean dJ range", res["loo_mean_dj_range"])
    print("  glucose |log2| union vs ens:", res["glucose_rate"]["union_minus_ens"])
    print("  interaction totals", res["interaction_totals"])
    return res


def main():
    import comm_eval as CE
    S = json.load(open(os.path.join(HERE, "data", "sample.json")))["organisms"]
    I = json.load(open(os.path.join(HERE, "data", "member_index.json")))
    media = sorted(k for k in CE.load_media() if k != "glucose")
    s1, org = stage1(S, I, media)
    out = {"stage1": s1}
    if "--stage1-only" not in sys.argv:
        out["stage2"] = stage2(S, org, media)
    json.dump(out, open(os.path.join(HERE, "data", "results.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
