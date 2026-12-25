# Ensemble of relatives vs prFBA's union model: pilot results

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

| Measure | Kind | Union | Ensemble | Δ [95% CI] | See |
|---|---|---|---|---|---|
| Jaccard with truth, mean ↑ | declared · primary | 0.39 | 0.41 | +0.016 [−0.104, +0.127] | S1, S7 |
| Brier score vs 0/1 calls ↓ | declared | 0.053 | 0.019 | +0.034 [+0.019, +0.050] | S1, S3 |
| Brier score vs recalibrated union ↓ ¹ | post hoc | 0.026 | 0.019 | +0.007 [+0.001, +0.013] | S1, S3 |
| Truth growth ranked, AUROC ↑ | declared | 0.81 | 0.91 | — ² | S3 |
| Error rate per medium ↓ ³ | post hoc | 0.053 | 0.025 | +0.028 [+0.011, +0.044] | S1, S4 |
| Sensitivity / specificity | post hoc | 0.67 / 0.957 | 0.56 / 0.990 | — | S4 |
| MCC, mean per organism ↑ | post hoc | 0.54 | 0.54 | −0.005 [−0.123, +0.104] | S1, S4 |
| MCC, pooled over all cells ↑ | post hoc | 0.47 | 0.60 | — ² | S4 |

- Ensemble: the consensus (P ≥ 0.5) for Jaccard, error rate, sensitivity, specificity and MCC; the vote P for the Brier scores and the AUROC.
- ¹ The union refitted on the scored cells, which favours it.
- ² One value per model, so no paired interval.
- ³ Predicting “never grows” everywhere errs at 0.035.

### Pairs (n = 40), side by side

| Measure | Kind | Union | Ensemble | Δ [95% CI] | See |
|---|---|---|---|---|---|
| Jaccard with truth, mean ↑ | declared · primary | 0.36 | 0.37 | +0.014 [−0.064, +0.099] | S1, S7 |
| Brier score vs 0/1 calls ↓ | declared | 0.087 | 0.029 | +0.057 [+0.040, +0.076] | S1, S3 |
| Brier score vs recalibrated union ↓ ¹ | post hoc | 0.036 | 0.029 | +0.007 [+0.002, +0.012] | S1, S3 |
| Truth growth ranked, AUROC ↑ | declared | 0.85 | 0.93 | — ² | S3 |
| Error rate per medium ↓ ³ | post hoc | 0.087 | 0.040 | +0.046 [+0.028, +0.066] | S1, S4 |
| Sensitivity / specificity | post hoc | 0.78 / 0.920 | 0.50 / 0.984 | — | S4 |
| MCC, mean per pair ↑ | post hoc | 0.52 | 0.53 | +0.007 [−0.070, +0.085] | S1, S4 |
| MCC, pooled over all cells ↑ | post hoc | 0.47 | 0.53 | — ² | S4 |
| Glucose growth rate, mean \|log₂(pred / truth)\| ↓ ⁴ | declared | 0.31 | 0.22 | +0.094 [+0.012, +0.189] | S6 |
| Co-growth inside the members' solo growth ⁵ | post hoc | 98% | 97% | — | S6 |
| Emergent media, correct of called ⁶ | declared · descriptive | 0 of 34 | 0 of 9 | — | S6 |

- Ensemble: the consensus (P ≥ 0.5) for Jaccard, error rate, sensitivity, specificity and MCC; the vote P for the Brier scores and the AUROC.
- ¹ The union refitted on the scored cells, which favours it.
- ² One value per model, so no paired interval.
- ³ Predicting “never grows” everywhere errs at 0.049.
- ⁴ Ensemble: the weighted mean; paired Wilcoxon p = 0.09.
- ⁵ Truth: 98%.
- ⁶ Media where the pair grows and neither member does alone; truth has 18, summed over the 40 pairs.

### The ensemble's disagreement map: one absolute reading each, nothing subtracted

| Measure | Kind | Organisms (n = 30) | Pairs (n = 40) | See |
|---|---|---|---|---|
| Disagreement flags the union's wrong calls, AUROC ⁷ | declared | 0.85 [0.80, 0.88]; n = 1: 0.89 [0.78, 0.96] | 0.88 [0.86, 0.90] | S2 |
| … and the ensemble consensus's own wrong calls, AUROC | post hoc | 0.86 [0.80, 0.92] | 0.91 [0.88, 0.93] | S2 |
| Union's wrong calls where relatives disagree (0 < P < 1) | post hoc | 74% of them, in 9% of cells | 85% of them, in 17% of cells | S2 |
| Union's false positives: some relatives grow / none grow ⁸ | post hoc | 77% / 22% | 86% / 14% | S5 |

- ⁷ 0.5 is chance. The cleanest test is n = 1, where the union is one relative's model.
- ⁸ Organisms: unions of 2–8 genomes.

### Take-aways

1. **No better point model.** The primary comparison is not resolved in either stage. With truth growing
   on about 9 media per organism and
   17 per pair, the test was underpowered, so it does not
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
error-flagging AUROC (organisms, 0.852 to
0.846). (S8)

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

| Measure ↑/↓: Δ is | Subset (units) | Kind | Union | Ensemble | Δ [95% CI] | p |
|---|---|---|---|---|---|---|
| Jaccard with truth (primary) ↑: ensemble consensus − union | all (30) | declared | 0.393 | 0.409 | +0.016 [−0.104, +0.127] | 0.65 |
| Jaccard with truth (primary) ↑: ensemble consensus − union | n = 1 (10) | declared | 0.427 | 0.389 | −0.038 [−0.324, +0.200] | 1.00 |
| Jaccard with truth (primary) ↑: ensemble consensus − union | n ≥ 2 (20) | declared | 0.376 | 0.419 | +0.043 [−0.070, +0.152] | 0.56 |
| Brier score ↓: union (0/1 calls) − ensemble (vote P) | all (30) | declared | 0.053 | 0.019 | +0.034 [+0.019, +0.050] | < 0.01 |
| Brier score ↓: union (0/1 calls) − ensemble (vote P) | n = 1 (10) | declared | 0.027 | 0.018 | +0.010 [−0.005, +0.026] | 0.38 |
| Brier score ↓: union (0/1 calls) − ensemble (vote P) | n ≥ 2 (20) | declared | 0.066 | 0.020 | +0.046 [+0.027, +0.067] | < 0.01 |
| Brier score ↓: union (recalibrated) − ensemble (vote P) | all (30) | post hoc | 0.026 | 0.019 | +0.007 [+0.001, +0.013] | — |
| Brier score ↓: union (recalibrated) − ensemble (vote P) | n = 1 (10) | post hoc | 0.022 | 0.018 | +0.004 [−0.010, +0.017] | — |
| Brier score ↓: union (recalibrated) − ensemble (vote P) | n ≥ 2 (20) | post hoc | 0.029 | 0.020 | +0.009 [+0.005, +0.014] | — |
| Per-medium error rate ↓: union − ensemble consensus | all (30) | post hoc | 0.053 | 0.025 | +0.028 [+0.011, +0.044] | — |
| Per-medium error rate ↓: union − ensemble consensus | n = 1 (10) | post hoc | 0.027 | 0.025 | +0.002 [−0.022, +0.022] | — |
| Per-medium error rate ↓: union − ensemble consensus | n ≥ 2 (20) | post hoc | 0.066 | 0.025 | +0.041 [+0.023, +0.062] | — |
| MCC per unit ↑: ensemble consensus − union | all (29) | post hoc | 0.543 | 0.539 | −0.005 [−0.123, +0.104] | — |
| MCC per unit ↑: ensemble consensus − union | n = 1 (9) | post hoc | 0.604 | 0.532 | −0.072 [−0.361, +0.184] | — |
| MCC per unit ↑: ensemble consensus − union | n ≥ 2 (20) | post hoc | 0.516 | 0.542 | +0.025 [−0.064, +0.118] | — |

**Pairs**

| Measure ↑/↓: Δ is | Subset (units) | Kind | Union | Ensemble | Δ [95% CI] | p |
|---|---|---|---|---|---|---|
| Jaccard with truth (primary) ↑: ensemble consensus − union | all (40) | declared | 0.357 | 0.371 | +0.014 [−0.064, +0.099] | 0.72 |
| Brier score ↓: union (0/1 calls) − ensemble (vote P) | all (40) | declared | 0.087 | 0.029 | +0.057 [+0.040, +0.076] | < 0.01 |
| Brier score ↓: union (recalibrated) − ensemble (vote P) | all (40) | post hoc | 0.036 | 0.029 | +0.007 [+0.002, +0.012] | — |
| Brier score ↓: union (recalibrated) − ensemble (vote P) | both n = 1 (4) | post hoc | 0.040 | 0.035 | +0.005 [−0.021, +0.030] | — |
| Brier score ↓: union (recalibrated) − ensemble (vote P) | an n ≥ 2 member (36) | post hoc | 0.036 | 0.029 | +0.007 [+0.002, +0.012] | — |
| Per-medium error rate ↓: union − ensemble consensus | all (40) | post hoc | 0.087 | 0.040 | +0.046 [+0.028, +0.066] | — |
| Per-medium error rate ↓: union − ensemble consensus | both n = 1 (4) | post hoc | 0.034 | 0.057 | −0.022 [−0.070, +0.007] | — |
| Per-medium error rate ↓: union − ensemble consensus | an n ≥ 2 member (36) | post hoc | 0.093 | 0.039 | +0.054 [+0.036, +0.073] | — |
| MCC per unit ↑: ensemble consensus − union | all (39) | post hoc | 0.521 | 0.528 | +0.007 [−0.070, +0.085] | — |
| MCC per unit ↑: ensemble consensus − union | both n = 1 (4) | post hoc | 0.651 | 0.596 | −0.055 [−0.211, +0.085] | — |
| MCC per unit ↑: ensemble consensus − union | an n ≥ 2 member (35) | post hoc | 0.506 | 0.520 | +0.014 [−0.068, +0.095] | — |
| Glucose growth rate, \|log₂(pred/truth)\| ↓: union − ensemble (weighted mean) | all (40) | declared | 0.314 | 0.220 | +0.094 [+0.012, +0.189] | 0.09 |

- Pairs, primary ΔJaccard: median +0.023; leave one organism out, the mean ranges from
  −0.010 to +0.051. The per-medium error difference ranges from +0.036 to
  +0.053 leaving one organism out.
- The Brier rows are differences between the Brier scores in S3; the error-rate rows between the error
  rates in S4. The MCC rows are per-unit differences, which is why they are not the difference of the two
  pooled MCCs in S4.
- For the primary Jaccard the smallest effect of interest was 0.02. The Brier and error-rate differences
  are small in absolute terms because truth grows on few media.

## S2. Where the relatives disagree, single-model calls go wrong

*Absolute · ensemble disagreement and union errors; nothing is subtracted.*

| Stage | Cells | Relatives disagree (0 < P < 1) | Union's wrong calls | … in disagreeing cells | Union wrong where they disagree / agree |
|---|---|---|---|---|---|
| Organisms | 9,690 | 907 (9%) | 513 | 382 (74%) | 42% / 1.5% |
| Pairs | 12,920 | 2,204 (17%) | 1,121 | 955 (85%) | 43% / 1.5% |

How well the ensemble's disagreement ranks the cells where a call is wrong above those where it is right
(AUROC; 0.5 is chance, 1 is perfect):

| Stage | Subset | Union's wrong calls (declared) | Consensus's wrong calls (post hoc) | Cells | Wrong calls, union / consensus |
|---|---|---|---|---|---|
| Organisms | all | 0.85 [0.80, 0.88] | 0.86 [0.80, 0.92] | 9,690 | 513 / 243 |
| Organisms | n = 1 | 0.89 [0.78, 0.96] | 0.89 [0.76, 0.96] | 3,230 | 88 / 82 |
| Organisms | n ≥ 2 | 0.84 [0.79, 0.88] | 0.85 [0.78, 0.93] | 6,460 | 425 / 161 |
| Pairs | all | 0.88 [0.86, 0.90] | 0.91 [0.88, 0.93] | 12,920 | 1,121 / 521 |

The cleanest test is n = 1, where the union is one relative's model. At n ≥ 2 the union's growth set is
close to the relatives' "any grows" set, so part of the flagging there holds by construction.

## S3. As a probability, the ensemble's vote is close to calibrated

*Absolute · each prediction.* Brier score of each prediction against truth, lower is better (post hoc
except the two declared comparisons in S1):

| Stage | Subset | Ensemble: vote P | Union: 0/1 calls | Union: recalibrated | Constant (prevalence) |
|---|---|---|---|---|---|
| Organisms | all | 0.019 | 0.053 | 0.026 | 0.034 |
| Organisms | n = 1 | 0.018 | 0.027 | 0.022 | 0.030 |
| Organisms | n ≥ 2 | 0.020 | 0.066 | 0.029 | 0.036 |
| Pairs | all | 0.029 | 0.087 | 0.036 | 0.047 |
| Pairs | both n = 1 | 0.035 | 0.034 | 0.040 | 0.057 |
| Pairs | an n ≥ 2 member | 0.029 | 0.093 | 0.036 | 0.046 |

The recalibrated union predicts growth with probability 0.36 where the
union model grows and 0.012 where it does not (organisms; pairs
0.34 and
0.012), fitted on the same cells it is scored on.
That is generous to the union. Most of the gap between the union's raw 0/1 calls and the vote is
calibration.

*Absolute · ensemble.* The share of cells in which truth grows, by the ensemble's vote P (post hoc):

| Ensemble's vote P | Organisms: share where truth grows (cells) | Pairs: same (cells) |
|---|---|---|
| P = 0 | 0.006 (8,731) | 0.005 (10,672) |
| 0 < P < 0.25 | 0.086 (502) | 0.094 (1,304) |
| 0.25 ≤ P < 0.5 | 0.339 (174) | 0.344 (424) |
| 0.5 ≤ P < 0.75 | 0.510 (145) | 0.485 (305) |
| 0.75 ≤ P < 1 | 0.837 (86) | 0.749 (171) |
| P = 1 | 0.865 (52) | 0.955 (44) |

The vote is close to calibrated, and somewhat overconfident above 0.5 (most in pairs at 0.75 ≤ P < 1). Many
true growth calls sit at P < 0.5, which is why the consensus loses sensitivity.

*Absolute · each prediction.* Ranking the media where truth grows (declared); a 0/1 call can rank media
in two groups only, and no paired interval was computed:

| Stage | Subset | Union: 0/1 calls | Ensemble: vote P |
|---|---|---|---|
| Organisms | all | 0.81 [0.76, 0.88] | 0.91 [0.87, 0.95] |
| Organisms | n = 1 | 0.80 [0.72, 0.88] | 0.93 [0.85, 0.98] |
| Organisms | n ≥ 2 | 0.82 [0.74, 0.91] | 0.91 [0.86, 0.96] |
| Pairs | all | 0.85 [0.81, 0.89] | 0.93 [0.91, 0.95] |

## S4. On hard calls, a tradeoff

*Absolute · each model* (post hoc). Pooled over every organism–medium or pair–medium cell; the growth set
is the media a unit grows on.

**Organisms**

| Subset | Model | Sensitivity | Specificity | Pooled MCC | Error rate per medium | Median growth set |
|---|---|---|---|---|---|---|
| all | Union (0/1 calls) | 0.67 | 0.957 | 0.47 | 0.053 | 15 |
| all | Ensemble consensus (P ≥ 0.5) | 0.56 | 0.990 | 0.60 | 0.025 | 8 |
| all | Baseline: never grows | 0.00 | 1.000 | — | 0.035 | 0 |
| all | Truth (reference) | — | — | — | — | 9 |
| n = 1 | Union (0/1 calls) | 0.62 | 0.984 | 0.58 | 0.027 | 10 |
| n = 1 | Ensemble consensus (P ≥ 0.5) | 0.65 | 0.985 | 0.60 | 0.025 | 9 |
| n = 1 | Baseline: never grows | 0.00 | 1.000 | — | 0.031 | 0 |
| n = 1 | Truth (reference) | — | — | — | — | 11 |
| n ≥ 2 | Union (0/1 calls) | 0.69 | 0.944 | 0.44 | 0.066 | 16.5 |
| n ≥ 2 | Ensemble consensus (P ≥ 0.5) | 0.52 | 0.993 | 0.61 | 0.025 | 7 |
| n ≥ 2 | Baseline: never grows | 0.00 | 1.000 | — | 0.037 | 0 |
| n ≥ 2 | Truth (reference) | — | — | — | — | 9 |

**Pairs**

| Subset | Model | Sensitivity | Specificity | Pooled MCC | Error rate per medium | Median growth set |
|---|---|---|---|---|---|---|
| all | Union (0/1 calls) | 0.78 | 0.920 | 0.47 | 0.087 | 35 |
| all | Ensemble consensus (P ≥ 0.5) | 0.50 | 0.984 | 0.53 | 0.040 | 9 |
| all | Baseline: never grows | 0.00 | 1.000 | — | 0.049 | 0 |
| all | Truth (reference) | — | — | — | — | 17 |
| both n = 1 | Union (0/1 calls) | 0.64 | 0.987 | 0.68 | 0.034 | 17.5 |
| both n = 1 | Ensemble consensus (P ≥ 0.5) | 0.81 | 0.952 | 0.62 | 0.057 | 28.5 |
| both n = 1 | Baseline: never grows | 0.00 | 1.000 | — | 0.060 | 0 |
| both n = 1 | Truth (reference) | — | — | — | — | 17 |
| an n ≥ 2 member | Union (0/1 calls) | 0.80 | 0.913 | 0.46 | 0.093 | 36.5 |
| an n ≥ 2 member | Ensemble consensus (P ≥ 0.5) | 0.46 | 0.987 | 0.52 | 0.039 | 8.5 |
| an n ≥ 2 member | Baseline: never grows | 0.00 | 1.000 | — | 0.048 | 0 |
| an n ≥ 2 member | Truth (reference) | — | — | — | — | 17 |

- The consensus is more specific and less sensitive than the union. The union errs on more media than
  "never grows"; the consensus on fewer.
- At n = 1 the union is one real genome and the consensus gains nothing; the 4 pairs of two n = 1
  organisms were descriptively worse with the consensus.
- EnsembleFBA's other decision rules do worse than the majority: "any member grows" has a median Jaccard
  of 0.28, "all members grow" 0.0 (organisms).

## S5. Why the union over-predicts: mostly inherited, partly the merge

*Absolute · union.* The ensemble enters only to sort the union's false positives by its vote P on the same
medium (post hoc):

| Stage | Subset | Union's false positives | No relative grows (P = 0) | Some grow (0 < P < 1) | Every relative grows (P = 1) |
|---|---|---|---|---|---|
| Organisms | all | 401 | 77 (19%) | 317 (79%) | 7 (2%) |
| Organisms | n = 1 | 50 | 0 (0%) | 47 (94%) | 3 (6%) |
| Organisms | n ≥ 2 | 351 | 77 (22%) | 270 (77%) | 4 (1%) |
| Pairs | all | 979 | 133 (14%) | 844 (86%) | 2 (0%) |
| Pairs | both n = 1 | 16 | 0 (0%) | 15 (94%) | 1 (6%) |
| Pairs | an n ≥ 2 member | 963 | 133 (14%) | 829 (86%) | 1 (0%) |

- A union of 2–8 genomes grows on a median of 16.5
  media, where truth grows on 9.
- Where some relatives grow and others do not, the merged genome inherits a minority relative's
  substrate. Where no relative grows, the combination exists only in the merged genome.
- The union's growth set overlaps the "any relative grows" set at Jaccard 0.51 (n = 1: 0.42; n ≥ 2: 0.55).

## S6. Communities add little beyond their members

*Absolute · each model.* In the MSCommunity pair models (equal abundances, member drains closed),
98% of truth's co-growth, 98% of the union's and
97% of the ensemble's lies on media where at least one member grows alone. The
pair stage therefore largely carries the organism stage forward.

Interactions (declared; descriptive), as media summed over the 40 pairs; "correct" counts the media where
truth shows the same interaction. The ensemble calls an interaction when relatives holding at least half
the weight show it:

| Interaction | Truth | Union | Ensemble | Union correct | Ensemble correct |
|---|---|---|---|---|---|
| Emergent media | 18 | 34 | 9 | 0 | 0 |
| Feeding failures | 176 | 210 | 71 | 61 | 39 |

Neither approach recovers any medium where only the truth pair grows. Interaction-level predictions from
either should be treated as hypotheses.

*Comparison · ensemble vs union.* Glucose community growth rate: the ensemble's weighted mean is closer to
truth than the union's, by 0.094 in mean |log₂(predicted / truth)|
(union − ensemble) [0.012, 0.189], median
0.015, but the paired Wilcoxon test gives p = 0.09.

## S7. Organism by organism, neither growth set is consistently closer to truth

*Absolute · both, side by side.* Each unit's Jaccard with truth, union and ensemble consensus. The primary
Δ is the difference of the two means; the medians are shown because the distributions are skewed.

| Units | n | Union, mean | Ensemble, mean | Union, median | Ensemble, median |
|---|---|---|---|---|---|
| Organisms | 30 | 0.393 | 0.409 | 0.32 | 0.44 |
| Pairs | 40 | 0.357 | 0.371 | 0.33 | 0.33 |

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

| Measure | Reading | Frozen scorer | Corrected |
|---|---|---|---|
| Organisms: AUROC, the ensemble's disagreement flags the union's wrong calls | absolute | 0.852 | 0.846 |
| Organisms, n = 1: same AUROC | absolute | 0.908 | 0.892 |
| Organisms, n ≥ 2: same AUROC | absolute | 0.842 | 0.838 |
| Pairs: Jaccard with truth, ensemble consensus − union, mean | comparison | +0.012 | +0.014 |
| Pairs: the same difference, Wilcoxon p | comparison | 0.76 | 0.72 |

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
