# Ensemble of relatives vs prFBA's union model: pilot pre-declaration

Written 2026-12-17, about 4:40 PM CST, before any ensemble member model was built. The sha256 of this file
is logged in `data/freeze.log` before the builds start. Changes after that are listed under
"Amendments" with their reason.

## Question

prFBA turns a 16S amplicon into one synthetic genome: the union of the selected reference genomes'
functions. Its per-gene probabilities reach no community result: the codiffusion pipeline writes them into
`rxn.notes` and then runs plain FBA or pFBA on MSCommunity models. The alternative tested here is an
**ensemble**: one GEM per near relative (each a whole BV-BRC genome), weighted by E3's identity kernel. A
prediction is then the weighted vote of the ensemble's models.

1. **Stage 1 (single organism):** does the ensemble vote reproduce the truth model's Biolog growth set better
   than the union model, and does disagreement inside the ensemble flag the media where the union model is
   wrong?
2. **Stage 2 (pair communities):** the same questions for MSCommunity pair communities. Truth is the
   community of the two truth models.

"Truth" is the GEM of the organism's own genome built by the same procedure (the GEM flux harness's
reference), so this is model-level truth, not measured biology.

## What is held fixed

- **Model building:** the prFBA GEM flux harness procedure, unchanged
  (`prFBA/gem_flux_validation/scripts/run_models.build_model`: production draft, ATP correction, gapfill on
  KBase Carbon-D-Glucose, gates, Biolog panel). Pins: ModelSEEDpy c2e31a0, ModelSEEDTemplates 21a8084,
  ModelSEEDDatabase e8446e3e, Gurobi with one thread per worker.
  - Every member of an organism uses the **source organism's template**, as every harness arm does, so only
    gene content varies.
  - A member whose function set equals a model the harness already built is reused, not rebuilt.
- **Identity check:** one harness truth model (2151.16) is rebuilt through this pilot's path. The reaction
  set, gapfill solution, sinks, Biolog vector and glucose growth must equal the harness record before any
  new model is trusted.
- **Scored media:** the harness's 323 Biolog media (329 less Amendment 2's six non-test media). Glucose is
  the gapfill medium and is not scored. Growth call: > 1e-5.

## Sample (`select_sample.py` → `data/sample.json`, frozen)

- **Eligible:** 132 bacteria of the harness's 200, with these conditions:
  - the truth model and the V4 self-excluded union model (arm `s16_v4_excl`) both pass the harness gates;
  - the truth model grows on at least 1 scored Biolog medium;
  - the union has at most 8 genomes, so that every union genome is an ensemble member.
- **Drawn:** 10 per V4 selection-size stratum (1 | 2 | ≥3), ranked by sha256("ensvu-v1|" + genome_id): 30
  organisms.
- **Ensemble members:** taken from the E3 neighbour list of the self-excluded V4 hit record (the record the
  union was selected from).
  - The list is `pfunc_estimator.neighbours_from_hits(..., dedup="species", reps_first=True)`: K = 100,
    w = exp(−(id₁ − id)/0.02).
  - Members are the fewest neighbours, in descending weight, whose weight reaches 95% of the list's total,
    capped at 8. Weights are renormalised over the members.
  - **This is the 8 nearest relatives, not the whole weight distribution.** V4 neighbour identities are
    tightly bunched, so the 8 cover 19–100% of the kernel's weight (median about 60%). Where identities tie,
    the 8 are an align-score slice of a larger tie cloud.
  - The union's genomes lead the list at w = 1, so at n ≥ 2 the comparison is mostly the same genomes
    **merged versus kept apart**. At n = 1 it is **one genome versus that genome plus up to 7 relatives**.
    The two strata are reported separately.
- **Gated members:** a member model that fails the harness gates (`score.model_gates`) or errors is dropped,
  and the weights are renormalised over the members that pass. An organism with no passing member leaves
  both stages. Counts are reported.

## Stage 1 metrics (one cell = organism; truth and union records from the harness rows)

- **Ensemble vote:** P_m = Σ_j w_j · 1[member j grows on m]. Consensus set C = {m : P_m ≥ 0.5}.
- **Primary:** ΔJ = Jaccard(C, truth set) − Jaccard(union set, truth set).
  - Reported: mean and median, a 95% bootstrap CI of the mean over organisms (2,000 resamples, seed 1729),
    and a Wilcoxon signed-rank test.
  - SESOI 0.02. "Ensemble better" means the CI lies above 0 and the mean is ≥ 0.02; "worse" is the mirror
    image; anything else is "not resolved". No equivalence is claimed from a null at n = 30.
- **Secondary:**
  - per-organism Brier, mean over media of (P_m − t_m)², against the union model's (u_m − t_m)² (its Hamming
    rate), paired as above;
  - **error flagging:** pooled over (organism, medium) cells, the AUROC of the disagreement
    d_m = min(P_m, 1 − P_m) for the label "union call ≠ truth call", with a cluster-bootstrap CI over
    organisms (null 0.5);
  - pooled AUROC of P_m for truth growth, against the union's 0/1 calls;
  - descriptive: Jaccard at the "any" (P > 0) and "all" (P = 1) thresholds (EnsembleFBA's decision rules).
- **Strata:** n = 1 (10 organisms) and n ≥ 2 (20) are reported separately, descriptively.

## Stage 2: pair communities (`comm_eval.py`)

- **Pairs:** all pairs of the 30 organisms ranked by sha256("ensvu-v1|pair|a|b"); the first 40.
  - These 40 were already solved with truth models alone as a power check (`power_check.py`): a median of
    17 co-growth media per pair, none with 0. Only those counts were seen before this file was frozen.
- **Community settings, identical for every arm:**
  - MSCommunity from `build_from_species_models`, equal declared abundances, `close_member_drains=True`
    (v_bio,m = a_m · v_bio1, so the community grows only if both members grow);
  - `kinetic_coeff=1e6`: the rows are installed but do not bind (the default 750 is below some members'
    saturation κ);
  - the harness's medium rule: every exchange at (0, 100), then the medium's own bounds.
- **Arms:**
  - truth: the two truth models;
  - union: the two union models;
  - ensemble: every combination of the two organisms' passing members (at most 64), with joint weight
    w_a · w_b. Each combination is solved as its own community.
- **Readouts:** the co-growth set on the 323 scored media, and the ensemble vote P_m = Σ joint weight ·
  1[co-growth].
- **Primary:** ΔJ as in stage 1, over pairs. The bootstrap resamples pairs. Pairs share organisms (each
  organism is in about 2.7 pairs), so the leave-one-organism-out range of the mean ΔJ is reported beside the
  CI.
- **Secondary:**
  - Brier, and the error-flagging AUROC, as in stage 1;
  - interaction-specific sets, descriptive because counts are small:
    - emergent: media where the community grows and neither member grows alone, each arm judged against
      its own solo models;
    - feeding failures: media where a member grows alone but the community does not;
  - community growth rate on glucose: |log₂(pred/truth)|, for the union and for the ensemble's weighted mean.
- **Exploratory only:** cross-feeding. Community `EX_` fluxes cannot show it, and member net exchange would
  need determinization. It is not scored.

## Known limits, stated now

- V4 only. The ensemble is truncated to 8 members per organism (above).
- Each member is gapfilled on glucose by itself. Gapfilling can re-add content the member lacks, as it does
  for the union and truth models.
- Kinetic rows off and equal abundances: the community readout is stoichiometric feasibility, not
  composition. Composition (SteadyCom) is out of scope for this pilot.
- Weights are E3's identity kernel without its clade prior. The prior prices functions, not genomes.

## Compute

- FM, CPU, Gurobi; 5 worker processes under `nice -n 10`, recycled after every job; about 2.8 GB per worker,
  measured in the harness.
- Systemd user units `ensvu-members` and `ensvu-comms`.
- TF lacks the pinned templates, database and prFBA tree, and poplar takes no other CPU jobs under the Bakta
  exception.
- **No GPU path:**
  - gapfilling is a MILP;
  - the batched PDHG solver mis-called growth on 83–322 of 329 media of these models (harness DESIGN,
    "Compute");
  - community LPs take about 4 s for the 324 media.

## Amendments

(none yet)
