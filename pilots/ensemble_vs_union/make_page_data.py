#!/usr/bin/env python
"""Reshape the pilot's scores into the data files of its results page (data/page/*.json).

Only reshapes: every number comes from data/results.json (declared, score_pilot.py) or
data/posthoc_*.json (post hoc, posthoc_*.py). Each file is {rows, meta}; meta carries this
script's text and the text of the scripts that computed its numbers.

One derived pair of values: the scorers keep per-unit MCC only as the paired difference, so the two
arms' means (union_value, ensemble_value of the mcc_* rows) are averaged here over the same units the
difference used. Every effects row's two values are checked against its estimate below.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
OUT = os.path.join(D, "page")


def load(name):
    return json.load(open(os.path.join(D, name)))


def code(name):
    return {"label": name, "value": open(os.path.join(HERE, name)).read(), "type": "code",
            "lang": "python"}


def write(name, rows, inputs, scripts):
    meta = [code("make_page_data.py"), {"label": "Input", "value": ", ".join(inputs)}]
    meta += [code(s) for s in scripts]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump({"rows": rows, "meta": meta}, f, indent=1, allow_nan=False)
    print(f"{name}: {len(rows)} rows")


R = load("results.json")
P1 = load("posthoc_stage1.json")
P2 = load("posthoc_stage2.json")
PB = load("posthoc_baselines.json")
PC = load("posthoc_calibration.json")
S = load("sample.json")["organisms"]

ORG = "Organisms"
PAIR = "Pairs"
SUB1 = {"all": "all", "n1": "n = 1", "n2plus": "n ≥ 2"}
SUB2 = {"all": "all", "both_n1": "both n = 1", "any_n2plus": "an n ≥ 2 member"}
SID = {ORG: "s1", PAIR: "s2"}


def eff(id_, stage, subset, measure, contrast, kind, est, ci, n, p=None, verdict=None, u=None, e=None):
    """One paired comparison. u and e are the two absolute readings it subtracts (union, ensemble)."""
    return {"id": id_, "stage": stage, "subset": subset, "reading": "comparison",
            "measure": measure, "contrast": contrast, "kind": kind, "estimate": est, "lo": ci[0], "hi": ci[1], "units": n, "p": p,
            "verdict": verdict, "union_value": u, "ensemble_value": e}


def unit_means(stage, group, a, b):
    """Means of two per-unit values over the units where both exist (as the paired difference used)."""
    us = [x for x in PB[stage]["units"] if group == "all" or x["group"] == group]
    us = [x for x in us if x[a] is not None and x[b] is not None]
    return sum(x[a] for x in us) / len(us), sum(x[b] for x in us) / len(us), len(us)


# 1. Paired differences, signed so that a positive value favours the ensemble.
effects = []
for g, lab in SUB1.items():
    a = R["stage1"][g]
    b = PB["stage1"]["summary"][g]
    h = P1["hamming"][g]
    t = f"{SID[ORG]}_{g}"
    mu, mc, mn = unit_means("stage1", g, "mcc_union", "mcc_cons")
    assert mn == b["mcc_cons_minus_union"]["n"], (t, mn)
    effects += [
        eff(f"jaccard_{t}", ORG, lab, "Jaccard with truth (primary)", "ensemble consensus − union",
            "declared", a["primary_dj"]["mean"], a["primary_dj"]["mean_ci"], a["primary_dj"]["n"],
            a["primary_dj"]["wilcoxon_p"], a["primary_dj"]["verdict"],
            u=a["j_union"]["mean"], e=a["j_ens"]["mean"]),
        eff(f"brier01_{t}", ORG, lab, "Brier score", "union (0/1 calls) − ensemble (vote P)", "declared",
            a["brier_diff_union_minus_ens"]["mean"], a["brier_diff_union_minus_ens"]["mean_ci"],
            a["brier_diff_union_minus_ens"]["n"], a["brier_diff_union_minus_ens"]["wilcoxon_p"],
            a["brier_diff_union_minus_ens"]["verdict"],
            u=a["brier_union"]["mean"], e=a["brier_ens"]["mean"]),
        eff(f"brierrecal_{t}", ORG, lab, "Brier score", "union (recalibrated) − ensemble (vote P)",
            "post hoc", b["brier_recal_minus_ens"]["mean"], b["brier_recal_minus_ens"]["ci"], b["n"],
            u=b["brier_union_recal"], e=b["brier_ens"]),
        eff(f"error_{t}", ORG, lab, "Per-medium error rate", "union − ensemble consensus", "post hoc",
            h["union_minus_cons_mean"], h["ci"], h["n"], u=h["union_mean"], e=h["cons_mean"]),
        eff(f"mcc_{t}", ORG, lab, "MCC per unit", "ensemble consensus − union", "post hoc",
            b["mcc_cons_minus_union"]["mean"], b["mcc_cons_minus_union"]["ci"],
            b["mcc_cons_minus_union"]["n"], u=mu, e=mc),
    ]
a = R["stage2"]["all"]
effects += [
    eff("jaccard_s2_all", PAIR, "all", "Jaccard with truth (primary)", "ensemble consensus − union",
        "declared", a["primary_dj"]["mean"], a["primary_dj"]["mean_ci"], a["primary_dj"]["n"],
        a["primary_dj"]["wilcoxon_p"], a["primary_dj"]["verdict"],
        u=a["j_union"]["mean"], e=a["j_ens"]["mean"]),
    eff("brier01_s2_all", PAIR, "all", "Brier score", "union (0/1 calls) − ensemble (vote P)", "declared",
        a["brier_diff_union_minus_ens"]["mean"], a["brier_diff_union_minus_ens"]["mean_ci"],
        a["brier_diff_union_minus_ens"]["n"], a["brier_diff_union_minus_ens"]["wilcoxon_p"],
        a["brier_diff_union_minus_ens"]["verdict"],
        u=a["brier_union"]["mean"], e=a["brier_ens"]["mean"]),
]
G = R["stage2"]["glucose_rate"]
gl = G["union_minus_ens"]
effects.append(eff("glucose_s2_all", PAIR, "all", "Glucose growth rate, |log₂(pred/truth)|",
                   "union − ensemble (weighted mean)", "declared", gl["mean"], gl["mean_ci"], gl["n"],
                   gl["wilcoxon_p"], gl["verdict"],
                   u=G["abs_log2_union"]["mean"], e=G["abs_log2_ens"]["mean"]))
for g, lab in SUB2.items():
    b = PB["stage2"]["summary"][g]
    h = P2["summary"][g]
    t = f"s2_{g}"
    mu, mc, mn = unit_means("stage2", g, "mcc_union", "mcc_cons")
    assert mn == b["mcc_cons_minus_union"]["n"], (t, mn)
    effects += [
        eff(f"brierrecal_{t}", PAIR, lab, "Brier score", "union (recalibrated) − ensemble (vote P)",
            "post hoc", b["brier_recal_minus_ens"]["mean"], b["brier_recal_minus_ens"]["ci"], b["n"],
            u=b["brier_union_recal"], e=b["brier_ens"]),
        eff(f"error_{t}", PAIR, lab, "Per-medium error rate", "union − ensemble consensus", "post hoc",
            h["union_minus_cons"], h["ci"], h["n"], u=h["ham_union"], e=h["ham_cons"]),
        eff(f"mcc_{t}", PAIR, lab, "MCC per unit", "ensemble consensus − union", "post hoc",
            b["mcc_cons_minus_union"]["mean"], b["mcc_cons_minus_union"]["ci"],
            b["mcc_cons_minus_union"]["n"], u=mu, e=mc),
    ]
effects.append({"id": "jaccard_s2_loo", "stage": PAIR, "subset": "leave one organism out",
                "reading": "comparison",
                "measure": "Jaccard with truth (primary)", "contrast": "ensemble consensus − union",
                "kind": "declared", "estimate": None, "lo": R["stage2"]["loo_mean_dj_range"][0],
                "hi": R["stage2"]["loo_mean_dj_range"][1], "units": None, "p": None,
                "verdict": None, "union_value": None, "ensemble_value": None})
# each comparison is its two absolute readings subtracted in the stated order
for r in effects:
    if r["union_value"] is None:
        continue
    d = (r["ensemble_value"] - r["union_value"] if r["contrast"].startswith("ensemble")
         else r["union_value"] - r["ensemble_value"])
    assert abs(d - r["estimate"]) < 1e-9, (r["id"], d, r["estimate"])
write("effects.json", effects, ["data/results.json", "data/posthoc_baselines.json",
                                "data/posthoc_stage1.json", "data/posthoc_stage2.json"],
      ["score_pilot.py", "posthoc_baselines.py", "posthoc_stage1.py", "posthoc_stage2.py"])

# 2. AUROCs: does disagreement flag wrong calls, and does each prediction rank truth growth?
aurocs = []


def au(id_, stage, subset, what, kind, d):
    aurocs.append({"id": id_, "stage": stage, "subset": subset, "reading": "absolute",
                   "what": what, "kind": kind,
                   "auroc": d["auroc"], "lo": d["ci"][0], "hi": d["ci"][1],
                   "cells": d["n_cells"], "positives": d["n_pos"]})


for g, lab in SUB1.items():
    a, b = R["stage1"][g], PB["stage1"]["summary"][g]
    au(f"flag_union_s1_{g}", ORG, lab, "Union's wrong calls, ranked by the ensemble's disagreement", "declared",
       a["error_flag_auroc"])
    au(f"flag_cons_s1_{g}", ORG, lab, "Ensemble consensus's wrong calls, ranked by the ensemble's disagreement",
       "post hoc", b["flag_cons_errors"])
    au(f"truth_ens_s1_{g}", ORG, lab, "Truth growth, ranked by ensemble (vote P)", "declared",
       a["truth_auroc_ens"])
    au(f"truth_union_s1_{g}", ORG, lab, "Truth growth, ranked by union (0/1 calls)", "declared",
       a["truth_auroc_union"])
a, b = R["stage2"]["all"], PB["stage2"]["summary"]["all"]
au("flag_union_s2_all", PAIR, "all", "Union's wrong calls, ranked by the ensemble's disagreement", "declared",
   a["error_flag_auroc"])
au("flag_cons_s2_all", PAIR, "all", "Ensemble consensus's wrong calls, ranked by the ensemble's disagreement", "post hoc",
   b["flag_cons_errors"])
au("truth_ens_s2_all", PAIR, "all", "Truth growth, ranked by ensemble (vote P)", "declared",
   a["truth_auroc_ens"])
au("truth_union_s2_all", PAIR, "all", "Truth growth, ranked by union (0/1 calls)", "declared",
   a["truth_auroc_union"])
write("aurocs.json", aurocs, ["data/results.json", "data/posthoc_baselines.json"],
      ["score_pilot.py", "posthoc_baselines.py"])

# 3. Hard calls: pooled confusion counts, per-medium error and growth-set size per model.
hard = []
for stage, groups, sizes in ((ORG, SUB1, None), (PAIR, SUB2, None)):
    key = "stage1" if stage == ORG else "stage2"
    for g, lab in groups.items():
        b = PB[key]["summary"][g]
        if stage == ORG:
            h = P1["hamming"][g]
            med = {"truth": h["median_n_truth"], "union": h["median_n_union"],
                   "cons": h["median_n_cons"]}
        else:
            ms = P2["summary"][g]["median_sizes"]
            med = {"truth": ms["n_truth"], "union": ms["n_union"], "cons": ms["n_cons"]}
        t = f"{SID[stage]}_{g}"
        for mkey, model, pooled, err, size in (
                ("union", "Union (0/1 calls)", b["pooled_union"], b["ham_union"], med["union"]),
                ("consensus", "Ensemble consensus (P ≥ 0.5)", b["pooled_cons"], b["ham_cons"],
                 med["cons"])):
            hard.append({"id": f"{t}_{mkey}", "stage": stage, "subset": lab, "reading": "absolute",
                         "model": model, "sensitivity": pooled["sens"],
                         "specificity": pooled["spec"], "mcc_pooled": pooled["mcc"],
                         "error_rate": err, "growth_set_median": size, "tp": pooled["tp"],
                         "fp": pooled["fp"], "fn": pooled["fn"], "tn": pooled["tn"]})
        hard.append({"id": f"{t}_never", "stage": stage, "subset": lab, "reading": "absolute",
                     "model": "Baseline: never grows",
                     "sensitivity": 0.0, "specificity": 1.0, "mcc_pooled": None,
                     "error_rate": b["ham_never"], "growth_set_median": 0, "tp": None,
                     "fp": None, "fn": None, "tn": None})
        hard.append({"id": f"{t}_truth", "stage": stage, "subset": lab, "reading": "absolute",
                     "model": "Truth (reference)",
                     "sensitivity": None, "specificity": None, "mcc_pooled": None,
                     "error_rate": None, "growth_set_median": med["truth"], "tp": None,
                     "fp": None, "fn": None, "tn": None})
write("hard_calls.json", hard, ["data/posthoc_baselines.json", "data/posthoc_stage1.json",
                                "data/posthoc_stage2.json"],
      ["posthoc_baselines.py", "posthoc_stage1.py", "posthoc_stage2.py"])

# 4. Brier score of each probabilistic prediction (lower is better), one row per prediction.
brier = []
for stage, groups in ((ORG, SUB1), (PAIR, SUB2)):
    key = "stage1" if stage == ORG else "stage2"
    lv = PB[key]["union_recal_levels"]
    for g, lab in groups.items():
        b = PB[key]["summary"][g]
        for k, pred in (("brier_ens", "Ensemble: vote P"),
                        ("brier_union_recal", "Union: 0/1 calls, recalibrated"),
                        ("brier_const", "Baseline: constant (growth prevalence)"),
                        ("brier_union01", "Union: 0/1 calls")):
            row = {"id": f"{SID[stage]}_{g}_{k.split('_', 1)[1]}", "stage": stage, "subset": lab,
                   "reading": "absolute", "prediction": pred, "brier": b[k], "p_if_union_grows": None,
                   "p_if_union_no_growth": None}
            if k == "brier_union_recal":
                row["p_if_union_grows"] = lv["P(truth|union grows)"]
                row["p_if_union_no_growth"] = lv["P(truth|union no growth)"]
            brier.append(row)
write("brier.json", brier, ["data/posthoc_baselines.json"], ["posthoc_baselines.py"])

# 5. Calibration of the vote: share of cells where truth grows, by bin of P.
EDGES = [(0, 0), (0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1), (1, 1)]
cal = []
for stage, key in ((ORG, "stage1"), (PAIR, "stage2")):
    for i, (r, (lo, hi)) in enumerate(zip(PC[key], EDGES)):
        cal.append({"id": f"{SID[stage]}_b{i}", "stage": stage, "bin": r["bin"], "order": i,
                    "p_lo": lo, "p_hi": hi, "cells": r["n"],
                    "truth_grows_pct": 100 * r["truth_rate"]})
write("calibration.json", cal, ["data/posthoc_calibration.json"], ["posthoc_calibration.py"])

# 6. Where the union's wrong calls sit: media where relatives disagree (0 < P < 1) or agree.
dis = []
a = P1["agg"]["all"]
s2 = P2["summary"]["all"]
for stage, cells, unc, err_unc, err_all in (
        (ORG, a["cells"], a["unc"], a["unc_err"], a["unc_err"] + a["cert_err"]),
        (PAIR, s2["cells"], s2["uncertain_cells"], s2["union_err_in_uncertain"],
         s2["union_err_total"])):
    dis.append({"id": SID[stage], "stage": stage, "cells": cells, "disagree_cells": unc,
                "disagree_pct": 100 * unc / cells, "union_errors": err_all,
                "union_errors_in_disagree": err_unc,
                "union_errors_in_disagree_pct": 100 * err_unc / err_all,
                "union_error_rate_disagree_pct": 100 * err_unc / unc,
                "union_error_rate_agree_pct": 100 * (err_all - err_unc) / (cells - unc)})
write("disagreement.json", dis, ["data/posthoc_stage1.json", "data/posthoc_stage2.json"],
      ["posthoc_stage1.py", "posthoc_stage2.py"])

# 7. The union's false positives, by how many relatives grow on that medium.
fp = []
for stage, groups in ((ORG, SUB1), (PAIR, SUB2)):
    key = "stage1" if stage == ORG else "stage2"
    for g, lab in groups.items():
        s = PB[key]["summary"][g]["fp_union_split"]
        tot = s["fp_union_p0"] + s["fp_union_pmid"] + s["fp_union_p1"]
        for k, where in (("fp_union_p0", "No relative grows (P = 0)"),
                         ("fp_union_pmid", "Some relatives grow (0 < P < 1)"),
                         ("fp_union_p1", "Every relative grows (P = 1)")):
            fp.append({"id": f"{SID[stage]}_{g}_{k.split('_')[-1]}", "stage": stage,
                       "subset": lab, "where": where, "false_positives": s[k],
                       "pct": 100 * s[k] / tot if tot else None})
write("union_fp.json", fp, ["data/posthoc_baselines.json"], ["posthoc_baselines.py"])

# 8. Organisms (stage 1), one row each.
units1 = {u["id"]: u for u in PB["stage1"]["units"]}
ham1 = {r["genome_id"]: r for r in P1["rows"]}
STRAT = {"1": "1", "2": "2", ">=3": "3–8"}
orgs = []
for r in R["stage1"]["rows"]:
    g = r["genome_id"]
    s, u, h = S[g], units1[g], ham1[g]
    orgs.append({"genome_id": g, "species": s["lineage"]["species"],
                 "phylum": s["lineage"]["phylum"], "union_genomes": s["union"]["n"],
                 "stratum": STRAT.get(s["stratum"], s["stratum"]),
                 "relatives_used": r["n_members"], "relatives_dropped": r["n_dropped"],
                 "truth_growth": r["n_truth"], "union_growth": r["n_union"],
                 "consensus_growth": r["n_cons"], "disagree_media": r["n_uncertain"],
                 "jaccard_union": r["j_union"], "jaccard_consensus": r["j_ens"],
                 "brier_union": r["brier_union"], "brier_ensemble": r["brier_ens"],
                 "brier_union_recal": u["brier_union_recal"], "error_union": h["ham_union"],
                 "error_consensus": h["ham_cons"], "mcc_union": u["mcc_union"],
                 "mcc_consensus": u["mcc_cons"]})
write("organisms.json", orgs, ["data/results.json", "data/posthoc_baselines.json",
                               "data/posthoc_stage1.json", "data/sample.json"],
      ["score_pilot.py", "posthoc_baselines.py", "posthoc_stage1.py"])

# 9. Pair communities (stage 2), one row each.
units2 = {u["id"]: u for u in PB["stage2"]["units"]}
ham2 = {"__".join(r["pair"]): r for r in P2["rows"]}
pairs = []
for r in R["stage2"]["rows"]:
    pid = "__".join(r["pair"])
    u, h = units2[pid], ham2[pid]
    a_, b_ = r["pair"]
    pairs.append({"pair": pid, "organism_a": S[a_]["lineage"]["species"],
                  "organism_b": S[b_]["lineage"]["species"],
                  "kind": SUB2[h["kind"]], "truth_cogrowth": r["n_truth"],
                  "union_cogrowth": r["n_union"], "consensus_cogrowth": r["n_cons"],
                  "jaccard_union": r["j_union"], "jaccard_consensus": r["j_ens"],
                  "brier_union": r["brier_union"], "brier_ensemble": r["brier_ens"],
                  "error_union": h["ham_union"], "error_consensus": h["ham_cons"],
                  "glucose_truth": r["glucose"]["truth"], "glucose_union": r["glucose"]["union"],
                  "glucose_ensemble": r["glucose"]["ens_mean"],
                  "emergent_truth": r["emergent"]["truth"],
                  "feeding_failures_truth": r["feedfail"]["truth"]})
write("pairs.json", pairs, ["data/results.json", "data/posthoc_baselines.json",
                            "data/posthoc_stage2.json", "data/sample.json"],
      ["score_pilot.py", "posthoc_baselines.py", "posthoc_stage2.py"])

# 10. Interactions the community model adds beyond its members' solo growth.
it = R["stage2"]["interaction_totals"]
inter = []
for k, lab, desc in (("emergent", "Emergent media", "the pair grows, neither member alone"),
                     ("feedfail", "Feeding failures", "a member grows alone, the pair does not")):
    x = it[k]
    inter.append({"id": k, "kind": lab, "meaning": desc, "truth": x["truth"], "union": x["union"],
                  "ensemble": x["ens"], "union_correct": x["union_tp"],
                  "ensemble_correct": x["ens_tp"]})
write("interactions.json", inter, ["data/results.json"], ["score_pilot.py"])

# 11. Share of each arm's co-growth that lies inside what a member grows on alone.
io = PB["stage2"]["cogrow_inside_member_or"]
write("inside_or.json", [{"id": k, "arm": lab, "pct": 100 * io[k]} for k, lab in
                         (("truth", "Truth"), ("union", "Union"), ("ens_weighted", "Ensemble"))],
      ["data/posthoc_baselines.json"], ["posthoc_baselines.py"])

# 12. Declared scores before and after the float-noise correction (score_pilot.py DEVIATION).
F = load("results_frozen_scorer.json")
corr = []
for id_, lab, get in (
        ("flag_union_s1_all", "Organisms: AUROC, the ensemble's disagreement flags the union's wrong calls",
         lambda r: r["stage1"]["all"]["error_flag_auroc"]["auroc"]),
        ("flag_union_s1_n1", "Organisms, n = 1: same AUROC",
         lambda r: r["stage1"]["n1"]["error_flag_auroc"]["auroc"]),
        ("flag_union_s1_n2plus", "Organisms, n ≥ 2: same AUROC",
         lambda r: r["stage1"]["n2plus"]["error_flag_auroc"]["auroc"]),
        ("jaccard_s2_all", "Pairs: Jaccard with truth, ensemble consensus − union, mean",
         lambda r: r["stage2"]["all"]["primary_dj"]["mean"]),
        ("jaccard_s2_p", "Pairs: the same difference, Wilcoxon p",
         lambda r: r["stage2"]["all"]["primary_dj"]["wilcoxon_p"])):
    reading = "comparison" if id_.startswith("jaccard") else "absolute"
    corr.append({"id": id_, "metric": lab, "reading": reading, "frozen_scorer": get(F),
                 "corrected": get(R)})
write("correction.json", corr, ["data/results_frozen_scorer.json", "data/results.json"],
      ["score_pilot.py"])
