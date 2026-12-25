"""Write RESULTS.md (and RESULTS.pdf) from the results page's data files in data/page/.

RESULTS.md mirrors REPORT.pdf: an executive summary first, then supporting sections S1-S8 with the
same numbering and titles as the report. Every number that the page data holds is formatted here from
the full-precision JSON, with the formats the page uses, so the two documents agree to the digit. The
few figures the page data does not hold (gate counts, leave-one-out ranges, medians of other decision
rules) are written as text below; they come from data/results.json and data/posthoc_*.json.

Edit this script, not RESULTS.md, which it overwrites.

    ~/Documents/py_venv/bin/python make_results_md.py
"""
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = HERE / "data" / "page"
MD_TO_PDF = Path.home() / "Documents" / "repo_reports" / "md_to_pdf.py"
MINUS = "−"


def rows(name):
    return json.loads((PAGE / f"{name}.json").read_text(encoding="utf-8"))["rows"]


def by_id(name):
    return {r["id"]: r for r in rows(name)}


E, A, H, B = by_id("effects"), by_id("aurocs"), by_id("hard_calls"), by_id("brier")
DIS, FP, IN, INT, COR = by_id("disagreement"), by_id("union_fp"), by_id("inside_or"), by_id("interactions"), by_id("correction")
CAL, ORG, PAIRS = rows("calibration"), rows("organisms"), rows("pairs")


def f(v, spec):
    """One number as the page formats it (d3-style minus sign); a dash when there is none."""
    if v is None:
        return "—"
    if spec.endswith("~f"):          # d3's ~ trims trailing zeros
        s = format(v, spec.replace("~", ""))
        s = s.rstrip("0").rstrip(".") if "." in s else s
    else:
        s = format(v, spec)
    return s.replace("-", MINUS)


def pval(p):
    return "—" if p is None else ("< 0.01" if p < 0.005 else f(p, ".2f"))


NB = "\u00a0"   # no-break space: a number and its interval stay on one line in the PDF's tables


def ci(row, spec="+.3f"):
    return f"{f(row['estimate'], spec)}{NB}[{f(row['lo'], spec)},{NB}{f(row['hi'], spec)}]"


def auc(row):
    return f"{f(row['auroc'], '.2f')}{NB}[{f(row['lo'], '.2f')},{NB}{f(row['hi'], '.2f')}]"


def pct(v):
    return f(v, ".0f") + "%"


def table(header, body):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(out)


# --- executive summary tables ---------------------------------------------------------------------

def summary_rows(s):
    """Rows of the side-by-side table for one stage (s = 1 organisms, 2 pairs)."""
    unit = "organism" if s == 1 else "pair"
    e = lambda key: E[f"{key}_s{s}_all"]
    hu, hc = H[f"s{s}_all_union"], H[f"s{s}_all_consensus"]
    sl = lambda h: f"{f(h['sensitivity'], '.2f')}{NB}/{NB}{f(h['specificity'], '.3f')}"
    out = [
        ["Jaccard with truth, mean ↑", "declared · primary",
         f(e("jaccard")["union_value"], ".2f"), f(e("jaccard")["ensemble_value"], ".2f"), ci(e("jaccard")), "S1, S7"],
        ["Brier score vs 0/1 calls ↓", "declared",
         f(e("brier01")["union_value"], ".3f"), f(e("brier01")["ensemble_value"], ".3f"), ci(e("brier01")), "S1, S3"],
        ["Brier score vs recalibrated union ↓ ¹", "post hoc",
         f(e("brierrecal")["union_value"], ".3f"), f(e("brierrecal")["ensemble_value"], ".3f"), ci(e("brierrecal")), "S1, S3"],
        ["Truth growth ranked, AUROC ↑", "declared",
         f(A[f"truth_union_s{s}_all"]["auroc"], ".2f"), f(A[f"truth_ens_s{s}_all"]["auroc"], ".2f"), "— ²", "S3"],
        ["Error rate per medium ↓ ³", "post hoc",
         f(e("error")["union_value"], ".3f"), f(e("error")["ensemble_value"], ".3f"), ci(e("error")), "S1, S4"],
        ["Sensitivity / specificity", "post hoc", sl(hu), sl(hc), "—", "S4"],
        [f"MCC, mean per {unit} ↑", "post hoc",
         f(e("mcc")["union_value"], ".2f"), f(e("mcc")["ensemble_value"], ".2f"), ci(e("mcc")), "S1, S4"],
        ["MCC, pooled over all cells ↑", "post hoc",
         f(hu["mcc_pooled"], ".2f"), f(hc["mcc_pooled"], ".2f"), "— ²", "S4"],
    ]
    if s == 2:
        g, em = E["glucose_s2_all"], INT["emergent"]
        out += [
            ["Glucose growth rate, mean \\|log₂(pred / truth)\\| ↓ ⁴", "declared",
             f(g["union_value"], ".2f"), f(g["ensemble_value"], ".2f"), ci(g), "S6"],
            ["Co-growth inside the members' solo growth ⁵", "post hoc",
             pct(IN["union"]["pct"]), pct(IN["ens_weighted"]["pct"]), "—", "S6"],
            ["Emergent media, correct of called ⁶", "declared · descriptive",
             f"{em['union_correct']}{NB}of{NB}{em['union']}", f"{em['ensemble_correct']}{NB}of{NB}{em['ensemble']}", "—", "S6"],
        ]
    for r in out:
        r[-1] = r[-1].replace(", ", "," + NB)
    return out


def summary_notes(s):
    never = f(H[f"s{s}_all_never"]["error_rate"], ".3f")
    notes = ["Ensemble: the consensus (P ≥ 0.5) for Jaccard, error rate, sensitivity, specificity and MCC; "
             "the vote P for the Brier scores and the AUROC.",
             "¹ The union refitted on the scored cells, which favours it.",
             "² One value per model, so no paired interval.",
             f"³ Predicting “never grows” everywhere errs at {never}."]
    if s == 2:
        g, em = E["glucose_s2_all"], INT["emergent"]
        notes += [f"⁴ Ensemble: the weighted mean; paired Wilcoxon p = {f(g['p'], '.2f')}.",
                  f"⁵ Truth: {pct(IN['truth']['pct'])}.",
                  f"⁶ Media where the pair grows and neither member does alone; truth has {em['truth']}, "
                  "summed over the 40 pairs."]
    return "\n".join(f"- {n}" for n in notes)


SUMMARY_HEAD = ["Measure", "Kind", "Union", "Ensemble", "Δ [95% CI]", "See"]

DISAGREE = table(
    ["Measure", "Kind", "Organisms (n = 30)", "Pairs (n = 40)", "See"],
    [["Disagreement flags the union's wrong calls, AUROC ⁷", "declared",
      f"{auc(A['flag_union_s1_all'])}; n = 1: {auc(A['flag_union_s1_n1'])}", auc(A["flag_union_s2_all"]), "S2"],
     ["… and the ensemble consensus's own wrong calls, AUROC", "post hoc",
      auc(A["flag_cons_s1_all"]), auc(A["flag_cons_s2_all"]), "S2"],
     ["Union's wrong calls where relatives disagree (0 < P < 1)", "post hoc",
      f"{pct(DIS['s1']['union_errors_in_disagree_pct'])} of them, in {pct(DIS['s1']['disagree_pct'])} of cells",
      f"{pct(DIS['s2']['union_errors_in_disagree_pct'])} of them, in {pct(DIS['s2']['disagree_pct'])} of cells", "S2"],
     ["Union's false positives: some relatives grow / none grow ⁸", "post hoc",
      f"{pct(FP['s1_n2plus_pmid']['pct'])} / {pct(FP['s1_n2plus_p0']['pct'])}",
      f"{pct(FP['s2_all_pmid']['pct'])} / {pct(FP['s2_all_p0']['pct'])}", "S5"]])

# --- supporting tables ----------------------------------------------------------------------------

SUBSET_ORDER = ["all", "n = 1", "n ≥ 2", "both n = 1", "an n ≥ 2 member"]
MEASURE_ORDER = ["Jaccard with truth (primary)", "Brier score", "Per-medium error rate", "MCC per unit",
                 "Glucose growth rate, |log₂(pred/truth)|"]
ARROW = {"Jaccard with truth (primary)": "↑", "MCC per unit": "↑"}


def effects_table(stage):
    body = []
    rs = [r for r in E.values() if r["stage"] == stage and r["estimate"] is not None]
    rs.sort(key=lambda r: (MEASURE_ORDER.index(r["measure"]), "recal" in r["id"], SUBSET_ORDER.index(r["subset"])))
    for r in rs:
        body.append([f"{r['measure'].replace('|', chr(92) + '|')} {ARROW.get(r['measure'], '↓')}: {r['contrast']}",
                     f"{r['subset']} ({r['units']})", r["kind"], f(r["union_value"], ".3f"),
                     f(r["ensemble_value"], ".3f"), ci(r), pval(r["p"])])
    return table(["Measure ↑/↓: Δ is", "Subset (units)", "Kind", "Union", "Ensemble", "Δ [95% CI]", "p"], body)


def stage_subsets(stage):
    return [s for s in SUBSET_ORDER if any(r["stage"] == stage and r["subset"] == s for r in H.values())]


def hard_table(stage):
    pre = "s1" if stage == "Organisms" else "s2"
    body = []
    for sub in stage_subsets(stage):
        for r in (r for r in H.values() if r["stage"] == stage and r["subset"] == sub):
            body.append([sub, r["model"], f(r["sensitivity"], ".2f") if r["sensitivity"] is not None else "—",
                         f(r["specificity"], ".3f") if r["specificity"] is not None else "—",
                         f(r["mcc_pooled"], ".2f"), f(r["error_rate"], ".3f"), f(r["growth_set_median"], ".1~f")])
    return table(["Subset", "Model", "Sensitivity", "Specificity", "Pooled MCC", "Error rate per medium",
                  "Median growth set"], body)


def brier_table():
    body = []
    for stage in ("Organisms", "Pairs"):
        for sub in stage_subsets(stage):
            get = {r["prediction"]: r for r in B.values() if r["stage"] == stage and r["subset"] == sub}
            body.append([stage, sub] + [f(get[k]["brier"], ".3f") for k in
                        ("Ensemble: vote P", "Union: 0/1 calls", "Union: 0/1 calls, recalibrated",
                         "Baseline: constant (growth prevalence)")])
    return table(["Stage", "Subset", "Ensemble: vote P", "Union: 0/1 calls", "Union: recalibrated",
                  "Constant (prevalence)"], body)


def auroc_table():
    body = []
    for stage, s in (("Organisms", "s1"), ("Pairs", "s2")):
        for key, sub in (("all", "all"), ("n1", "n = 1"), ("n2plus", "n ≥ 2")):
            if f"flag_union_{s}_{key}" not in A:
                continue
            fu, fc = A[f"flag_union_{s}_{key}"], A[f"flag_cons_{s}_{key}"]
            body.append([stage, sub, auc(fu), auc(fc), f"{fu['cells']:,}", f"{fu['positives']:,} / {fc['positives']:,}"])
    return table(["Stage", "Subset", "Union's wrong calls (declared)", "Consensus's wrong calls (post hoc)",
                  "Cells", "Wrong calls, union / consensus"], body)


def truth_auroc_table():
    body = []
    for stage, s in (("Organisms", "s1"), ("Pairs", "s2")):
        for key, sub in (("all", "all"), ("n1", "n = 1"), ("n2plus", "n ≥ 2")):
            if f"truth_ens_{s}_{key}" in A:
                body.append([stage, sub, auc(A[f"truth_union_{s}_{key}"]), auc(A[f"truth_ens_{s}_{key}"])])
    return table(["Stage", "Subset", "Union: 0/1 calls", "Ensemble: vote P"], body)


def calib_table():
    s1 = [r for r in CAL if r["stage"] == "Organisms"]
    s2 = {r["order"]: r for r in CAL if r["stage"] == "Pairs"}
    body = [[r["bin"].replace("<=", "≤"), f"{f(r['truth_grows_pct'] / 100, '.3f')} ({r['cells']:,})",
             f"{f(s2[r['order']]['truth_grows_pct'] / 100, '.3f')} ({s2[r['order']]['cells']:,})"]
            for r in sorted(s1, key=lambda r: r["order"])]
    return table(["Ensemble's vote P", "Organisms: share where truth grows (cells)", "Pairs: same (cells)"], body)


def disagree_table():
    body = [[r["stage"], f"{r['cells']:,}", f"{r['disagree_cells']:,} ({pct(r['disagree_pct'])})",
             f"{r['union_errors']:,}", f"{r['union_errors_in_disagree']:,} ({pct(r['union_errors_in_disagree_pct'])})",
             f"{pct(r['union_error_rate_disagree_pct'])} / {f(r['union_error_rate_agree_pct'], '.1f')}%"]
            for r in (DIS["s1"], DIS["s2"])]
    return table(["Stage", "Cells", "Relatives disagree (0 < P < 1)", "Union's wrong calls",
                  "… in disagreeing cells", "Union wrong where they disagree / agree"], body)


def fp_table():
    body = []
    for stage, s in (("Organisms", "s1"), ("Pairs", "s2")):
        for sub in stage_subsets(stage):
            get = {r["where"]: r for r in FP.values() if r["stage"] == stage and r["subset"] == sub}
            cells = [f"{get[k]['false_positives']:,} ({pct(get[k]['pct'])})" for k in
                     ("No relative grows (P = 0)", "Some relatives grow (0 < P < 1)", "Every relative grows (P = 1)")]
            body.append([stage, sub, f"{sum(r['false_positives'] for r in get.values()):,}"] + cells)
    return table(["Stage", "Subset", "Union's false positives", "No relative grows (P = 0)",
                  "Some grow (0 < P < 1)", "Every relative grows (P = 1)"], body)


def interactions_table():
    body = [[r["kind"], r["truth"], r["union"], r["ensemble"], r["union_correct"], r["ensemble_correct"]]
            for r in INT.values()]
    return table(["Interaction", "Truth", "Union", "Ensemble", "Union correct", "Ensemble correct"], body)


def correction_table():
    body = []
    for r in COR.values():
        spec = ".2f" if r["id"].endswith("_p") else ("+.3f" if r["reading"] == "comparison" else ".3f")
        body.append([r["metric"], r["reading"], f(r["frozen_scorer"], spec), f(r["corrected"], spec)])
    return table(["Measure", "Reading", "Frozen scorer", "Corrected"], body)


def unit_jaccard(rs, unit):
    u = [r["jaccard_union"] for r in rs]
    c = [r["jaccard_consensus"] for r in rs]
    return [unit, f"{len(rs)}", f(statistics.mean(u), ".3f"), f(statistics.mean(c), ".3f"),
            f(statistics.median(u), ".2f"), f(statistics.median(c), ".2f")]


# --- the document ---------------------------------------------------------------------------------

def build():
    e1, e2 = E["jaccard_s1_all"], E["jaccard_s2_all"]
    loo = E["jaccard_s2_loo"]
    recal = B["s1_all_union_recal"]
    return f"""# Ensemble of relatives vs prFBA's union model: pilot results

30 bacteria and 40 MSCommunity pair communities from the prFBA GEM flux harness, scored on growth in 323
Biolog media against a model of each organism's own genome (truth). Run 2026-12-17; the design was frozen
before any ensemble model was built. Sections S1–S8 below support the summary and match the sections of
`REPORT.pdf`.

## Executive summary

**Bottom line.** On the declared primary metric the ensemble was no better than prFBA's union model, in
organisms or in pairs, and the test was underpowered. Its value is a reliability map: the media where the
relatives disagree hold most of the union model's wrong calls, and they flag the consensus's own wrong
calls too. As a probability its vote beats the union's 0/1 calls; as hard calls it trades sensitivity for
specificity.

**How to read the numbers.**

- **Union**: prFBA's single union model, one 0/1 growth call per medium. "Recalibrated" turns those calls
  into two probabilities, fitted on the scored cells.
- **Ensemble**: one model per nearest relative (up to 8). Its **vote P** is the weighted share of
  relatives whose model grows, a probability; its **consensus** calls growth where P ≥ 0.5; its
  **disagreement** is min(P, 1 − P).
- **Truth**: the model of the organism's own genome, the reference every reading is scored against. It is
  not measured growth.
- **Absolute readings**: the Union and Ensemble columns, each model's own score against truth.
- **Comparison readings**: the Δ column, a paired difference over the same organisms or pairs, with a
  bootstrap 95% interval. A positive Δ favours the ensemble: for a score where higher is better (↑),
  Δ = ensemble − union; where lower is better (↓), Δ = union − ensemble.

### Organisms (n = 30), side by side

{table(SUMMARY_HEAD, summary_rows(1))}

{summary_notes(1)}

### Pairs (n = 40), side by side

{table(SUMMARY_HEAD, summary_rows(2))}

{summary_notes(2)}

### The ensemble's disagreement map: one absolute reading each, nothing subtracted

{DISAGREE}

- ⁷ 0.5 is chance. The cleanest test is n = 1, where the union is one relative's model.
- ⁸ Organisms: unions of 2–8 genomes.

### Take-aways

1. **No better point model.** The primary comparison is not resolved in either stage. With truth growing
   on about {f(H['s1_all_truth']['growth_set_median'], '.1~f')} media per organism and
   {f(H['s2_all_truth']['growth_set_median'], '.1~f')} per pair, the test was underpowered, so it does not
   show the two are equal. (S1, S7)
2. **The ensemble's value is its uncertainty signal.** Disagreement among relatives locates unreliable
   calls, for the union and the consensus alike. In a community model, carry the vote P and the
   disagreement map alongside one network rather than replacing the network with a majority vote. (S2)
3. **Use the vote P as the probability of growth.** Most of its Brier advantage over the union's 0/1 calls
   is calibration; against a union recalibrated on the scored cells the margin is small but clears zero.
   (S3)
4. **As hard calls, a tradeoff.** The consensus is more specific and less sensitive; the union errs on more
   media than predicting no growth anywhere would. At n = 1, where the union is one real genome, the
   ensemble gains nothing. (S4)
5. **The union's excess growth is mostly inherited, and pairs add little.** Most of its false positives are
   substrates a minority relative uses; pair co-growth is almost all the members' solo growth, and neither
   approach found an emergent medium. (S5, S6)
6. **Next pre-declaration:** a prevalence-robust primary (per-unit MCC, or Brier against a recalibrated
   union) and more organisms and pairs. (S8)

**Caveats.** Truth is a model of each organism's own genome, not measured growth. No arm used prFBA's
reaction probabilities: every growth call is plain FBA (S8). Rows marked post hoc were chosen after the
declared scores were seen. One floating-point correction after scoring lowered the declared
error-flagging AUROC (organisms, {f(COR['flag_union_s1_all']['frozen_scorer'], '.3f')} to
{f(COR['flag_union_s1_all']['corrected'], '.3f')}). (S8)

## Supporting information

Run 2026-12-17, 4:40 PM to 9:14 PM CST, on FM (CPU, Gurobi). The design was frozen beforehand in
`PREDECLARE.md` (hashes in `data/freeze.log`). Rows marked **post hoc** were added after the declared
scores were seen, some of them after a review of those scores; they are descriptive. The values include
one correction made after scoring, at about 9:30 PM CST (S8).

This document is written by `make_results_md.py` from `data/page/`, the files behind the results page,
and is also saved as `RESULTS.pdf`. The page itself, with its charts and the full organism and pair
tables, is `REPORT.pdf` (page 1 the same executive summary, then S1–S8) and `REPORT.html`, one file that
opens offline; `make_report_html.py` builds both.

## S1. Paired differences, with 95% intervals

*Comparison · ensemble vs union.* Every row subtracts one model's value from the other's over the same
organisms or pairs; the Union and Ensemble columns are the two absolute means it subtracts (per-unit
means; MCC is undefined for a unit whose truth or call set is empty, hence 29 organisms and 39 pairs).
Positive favours the ensemble.

**Organisms**

{effects_table("Organisms")}

**Pairs**

{effects_table("Pairs")}

- Pairs, primary ΔJaccard: median +0.023; leave one organism out, the mean ranges from
  {f(loo['lo'], '+.3f')} to {f(loo['hi'], '+.3f')}. The per-medium error difference ranges from +0.036 to
  +0.053 leaving one organism out.
- The Brier rows are differences between the Brier scores in S3; the error-rate rows between the error
  rates in S4. The MCC rows are per-unit differences, which is why they are not the difference of the two
  pooled MCCs in S4.
- For the primary Jaccard the smallest effect of interest was 0.02. The Brier and error-rate differences
  are small in absolute terms because truth grows on few media.

## S2. Where the relatives disagree, single-model calls go wrong

*Absolute · ensemble disagreement and union errors; nothing is subtracted.*

{disagree_table()}

How well the ensemble's disagreement ranks the cells where a call is wrong above those where it is right
(AUROC; 0.5 is chance, 1 is perfect):

{auroc_table()}

The cleanest test is n = 1, where the union is one relative's model. At n ≥ 2 the union's growth set is
close to the relatives' "any grows" set, so part of the flagging there holds by construction.

## S3. As a probability, the ensemble's vote is close to calibrated

*Absolute · each prediction.* Brier score of each prediction against truth, lower is better (post hoc
except the two declared comparisons in S1):

{brier_table()}

The recalibrated union predicts growth with probability {f(recal['p_if_union_grows'], '.2f')} where the
union model grows and {f(recal['p_if_union_no_growth'], '.3f')} where it does not (organisms; pairs
{f(B['s2_all_union_recal']['p_if_union_grows'], '.2f')} and
{f(B['s2_all_union_recal']['p_if_union_no_growth'], '.3f')}), fitted on the same cells it is scored on.
That is generous to the union. Most of the gap between the union's raw 0/1 calls and the vote is
calibration.

*Absolute · ensemble.* The share of cells in which truth grows, by the ensemble's vote P (post hoc):

{calib_table()}

The vote is close to calibrated, and somewhat overconfident above 0.5 (most in pairs at 0.75 ≤ P < 1). Many
true growth calls sit at P < 0.5, which is why the consensus loses sensitivity.

*Absolute · each prediction.* Ranking the media where truth grows (declared); a 0/1 call can rank media
in two groups only, and no paired interval was computed:

{truth_auroc_table()}

## S4. On hard calls, a tradeoff

*Absolute · each model* (post hoc). Pooled over every organism–medium or pair–medium cell; the growth set
is the media a unit grows on.

**Organisms**

{hard_table("Organisms")}

**Pairs**

{hard_table("Pairs")}

- The consensus is more specific and less sensitive than the union. The union errs on more media than
  "never grows"; the consensus on fewer.
- At n = 1 the union is one real genome and the consensus gains nothing; the 4 pairs of two n = 1
  organisms were descriptively worse with the consensus.
- EnsembleFBA's other decision rules do worse than the majority: "any member grows" has a median Jaccard
  of 0.28, "all members grow" 0.0 (organisms).

## S5. Why the union over-predicts: mostly inherited, partly the merge

*Absolute · union.* The ensemble enters only to sort the union's false positives by its vote P on the same
medium (post hoc):

{fp_table()}

- A union of 2–8 genomes grows on a median of {f(H['s1_n2plus_union']['growth_set_median'], '.1~f')}
  media, where truth grows on {f(H['s1_n2plus_truth']['growth_set_median'], '.1~f')}.
- Where some relatives grow and others do not, the merged genome inherits a minority relative's
  substrate. Where no relative grows, the combination exists only in the merged genome.
- The union's growth set overlaps the "any relative grows" set at Jaccard 0.51 (n = 1: 0.42; n ≥ 2: 0.55).

## S6. Communities add little beyond their members

*Absolute · each model.* In the MSCommunity pair models (equal abundances, member drains closed),
{pct(IN['truth']['pct'])} of truth's co-growth, {pct(IN['union']['pct'])} of the union's and
{pct(IN['ens_weighted']['pct'])} of the ensemble's lies on media where at least one member grows alone. The
pair stage therefore largely carries the organism stage forward.

Interactions (declared; descriptive), as media summed over the 40 pairs; "correct" counts the media where
truth shows the same interaction. The ensemble calls an interaction when relatives holding at least half
the weight show it:

{interactions_table()}

Neither approach recovers any medium where only the truth pair grows. Interaction-level predictions from
either should be treated as hypotheses.

*Comparison · ensemble vs union.* Glucose community growth rate: the ensemble's weighted mean is closer to
truth than the union's, by {f(E['glucose_s2_all']['estimate'], '.3f')} in mean |log₂(predicted / truth)|
(union − ensemble) [{f(E['glucose_s2_all']['lo'], '.3f')}, {f(E['glucose_s2_all']['hi'], '.3f')}], median
0.015, but the paired Wilcoxon test gives p = {f(E['glucose_s2_all']['p'], '.2f')}.

## S7. Organism by organism, neither growth set is consistently closer to truth

*Absolute · both, side by side.* Each unit's Jaccard with truth, union and ensemble consensus. The primary
Δ is the difference of the two means; the medians are shown because the distributions are skewed.

{table(["Units", "n", "Union, mean", "Ensemble, mean", "Union, median", "Ensemble, median"],
       [unit_jaccard(ORG, "Organisms"), unit_jaccard(PAIRS, "Pairs")])}

The scatter of every organism and the full tables of all 30 organisms and 40 pairs are in `REPORT.pdf`,
S7, and in `data/page/organisms.json` and `data/page/pairs.json`.

## S8. How the pilot was run, its limits, and one correction

### Design

- **Population:** 30 bacteria from the prFBA GEM flux harness, 10 per V4 selection-size stratum (1 | 2 |
  3–8 genomes), drawn by hash.
- **Truth:** the harness's GEM of each organism's own genome.
- **Union:** the harness's GEM of the V4 self-excluded exact-tie union, the model the production pipeline
  builds.
- **Ensemble:** one GEM per nearest relative (up to 8; E3 identity kernel; the union's genomes included),
  with weights renormalised over members that pass the harness gates. All are built by the same procedure
  with the source organism's template.
  - Identity check: one harness truth model rebuilt through this path reproduced its reactions, gapfill
    solution, Biolog vector and glucose growth exactly.
  - Gates kept 209 members and dropped 28; every organism kept at least 3.
- **Communities:** 40 hash-ranked pairs as MSCommunity models: equal abundances, member drains closed,
  kinetic rows non-binding.
  - Every combination of the two organisms' members was solved (1,918 communities), plus 40 truth and 40
    union. No solve errored.
- **Readout:** growth (above 1e-5) on the harness's 323 scored Biolog media. Truth grows in 3.5% of
  organism cells and 4.9% of pair cells.
- **Probabilities:** no arm used reaction probabilities. The union, truth and member models carry none
  (prFBA's probabilities stay in the genome objects), and every growth and co-growth call is plain FBA
  (glucose exchanges: plain pFBA). That follows the production pipeline, which writes the probabilities
  into `rxn.notes` and then runs plain FBA or pFBA. prFBA's probability weighting could not have changed
  a growth call anyway: it holds biomass at 95% of the plain maximum and only re-weights the fluxes that
  carry it. The union's probabilistic baseline here is the in-sample recalibration of its 0/1 calls, not
  a probability derived from its genes.
- **Statistics:** paired differences with bootstrap 95% intervals over organisms or pairs; AUROCs with
  intervals from resampling whole organisms or pairs.

### Correction after scoring

After the declared scores were read, a floating-point fault was found in how the vote P was summed.

- A vote that every relative supports could sum to 0.9999999999999999, so 31 organism cells counted as
  "relatives disagree" (0 < P < 1) and ranked above the cells where they agree.
- In pairs, one vote that half the weight supports summed to just under 0.5, so the consensus missed a
  call that the declared rule (P ≥ 0.5) makes. The calibration table also dropped 15 pair cells that
  fell just below a bin edge.

Every script now rounds P to 9 decimals (`score_pilot.py` marks the change as a DEVIATION, so its hash no
longer matches `data/freeze.log`). The frozen scorer's output is kept as `data/results_frozen_scorer.json`.
Declared values that moved:

{correction_table()}

Post-hoc values that moved by more than rounding: the consensus-error AUROC for organisms (0.875 to
0.861), the share of union errors where relatives disagree (76% to 74%), the pairs' per-unit MCC
difference (+0.002 to +0.007) and the pair calibration bins. No conclusion changed.

### Limits

- The truth is a model of the source genome built by the same pipeline, not measured growth.
- The pilot uses V4 only, 30 organisms and 40 pairs (organisms recur across pairs), and the ensemble is
  truncated to 8 relatives (covering 19–100% of the kernel weight).
- Whether the n ≥ 2 unions span genera or phyla was not checked here.
- Kinetic rows are off and abundances equal, so the community readout is stoichiometric feasibility, not
  composition.
- The post-hoc analyses were chosen after the declared scores were seen, some after a review of them.
- Compute stayed on CPU:
  - gapfilling is a MILP with no GPU path;
  - the batched GPU LP solver mis-calls growth on these models;
  - FM was used because TF lacks the pinned templates and poplar is reserved for the Bakta run.
- The member builds ran with 4 workers, not the declared 5, to keep FM's 20 GB memory floor; this has no
  effect on results.

### Files

| file | what it holds |
|---|---|
| `PREDECLARE.md`, `data/freeze.log` | the design, and hashes taken before the builds |
| `data/sample.json`, `data/member_index.json` | organisms and ensemble members; members' model sources |
| `data/members/`, `models/` | 202 new member model records and models |
| `data/comms/<a>__<b>/` | 1,998 community solves |
| `data/results.json` | declared scores (`score_pilot.py`, with the correction) |
| `data/results_frozen_scorer.json` | declared scores from the frozen scorer, before the correction |
| `data/posthoc_*.json` (`posthoc_*.py`) | post-hoc descriptives: hard-call breakdowns, calibration, baselines |
| `data/power_check.json` | truth-only power check, run before the freeze |
| `make_page_data.py`, `data/page/` | the results page's data files, reshaped from the files above |
| `make_report_html.py`, `REPORT.html`, `REPORT.pdf` | the results page as one offline file and its PDF (executive summary, S1–S8) |
| `make_results_md.py`, `RESULTS.md`, `RESULTS.pdf` | this document, written from `data/page/`, and its PDF |
"""


def main():
    out = HERE / "RESULTS.md"
    out.write_text(build(), encoding="utf-8")
    print(out, out.stat().st_size, "bytes")
    pdf = HERE / "RESULTS.pdf"
    subprocess.run([sys.executable, str(MD_TO_PDF), str(out), str(pdf)], check=True)
    print(pdf)


if __name__ == "__main__":
    main()
