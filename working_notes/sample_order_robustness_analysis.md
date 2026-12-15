# Sample order robustness: analysis of the pass rates (2026-12-14)

Exploratory investigation of the sample order robustness results (`results/sample_order_robustness_eval/`, both
margins). Script: `scratchpad/plot_sample_order_robustness_drivers.py` (figures in
`scratchpad/figures/sample_order_robustness_drivers/`, tables `cells.csv` / `spearman.csv` in
`scratchpad/results/sample_order_robustness_drivers/`). Random scheme unless noted; correlations are Spearman over the
method × dataset cells (39 at δ = 0.02, SOM Flowcyt not run; 40 at δ = 0.04), descriptive only (cells are not
independent).

## Observation

In `figures/sample_order_robustness/ci_low_strips*.pdf` the median single-trial lower CI bound lies below −δ in almost
every cell: median −0.022 (δ = 0.02) and −0.044 (δ = 0.04). Pass rates (non-inferior trials out of 100): 39 % / 43 % of
the complete trials overall, range 0–93 % per cell. Yet 85 % / 79 % of the trials have a *mean* d above −δ.

## What step 8 and step 9 quantify

- **Step 8 (pooled scope):** per test sample, the score averaged over the 3 trials' models (score level, no ensemble;
  `training_data_requirements_eval.sample_scores`, `trial_mean`), d = trial mean − step-7 seed-mean score, mean over the
  test samples, patient cluster bootstrap. The minimal cell is the smallest cell (greedy, stability rule) whose lower
  bound clears −δ: the amount of training data at which the *average model over training draws* is shown to be
  non-inferior. The draw noise is averaged out per sample before the bootstrap and does not enter the CI. The cell is
  borderline by construction: median slack (step-8 ci_low + δ) 0.0015 / 0.0028.
- **Step 9:** the same cell, 100 fresh draws (sample order, events, model seed), each one model per fold with its own
  CI. Pass rate = probability that *one* model trained at n_min is shown non-inferior on this test set; it mixes
  draw-to-draw variation, test-patient uncertainty and the borderline position of the cell.

## Why the median lies below −δ

1. **Single-trial CI is wider** (main cause): median half-width 0.0094 vs 0.0065 in step 8 (δ = 0.02), 0.0156 vs
   0.0096 (δ = 0.04); per cell ratio median 1.5 (quartiles 1.3–1.8), close to √3 from averaging 3 trials.
2. **Selection (winner's curse):** the cell was picked partly because its 3 step-8 draws were good; fresh draws are on
   average worse by 0.0018 / 0.0040 (median shift).

Together: median single-trial ci_low ≈ −δ − (0.5 × step-8 half-width + shift) ≈ −0.024 / −0.047, observed −0.022 /
−0.044. Not a contradiction of step 8: step 9 applies a stricter test (one CI per model) than the one that selected the
cell. More step-8 trials would sharpen the estimate of the average-model cell, but would not raise the single-model
pass rate (the averaged CI gets narrower still, so the median falls further below −δ).

Considered and rejected: a per-trial step-8 criterion (all 3 trials pass: median 1.7× / 1.5× the training events of the
pooled cell, up to "all"; per-trial cells jump 2–4× between trials; would require rerunning step 9), evaluating the
0.02 models at the 0.04 margin (post-hoc goalpost moving), and triplets of fresh trials (user: averaging across fresh
triplets is not meaningful).

## What drives the pass rate across cells (`spearman.csv`)

| Variable | r_S (δ = 0.02) | r_S (δ = 0.04) |
|---|---|---|
| Training samples of the minimal cell | +0.07 | +0.37 |
| Total training events | −0.01 | +0.13 |
| Step-8 slack | −0.17 | +0.17 |
| **Shift** (fresh mean d − step-8 mean d) | **+0.76** | **+0.82** |
| SD of the per-trial mean d | −0.37 | −0.60 |
| Median single-trial CI half-width | −0.48 | −0.71 |

- **Size of the cell is not the driver** (`pass_rate_scatter.pdf`, `pass_rate_samples.pdf`). Within comparable data it
  shows up: BLAST110 P2 at δ = 0.04 got the smallest cells (6–8 samples vs 12–20 in P1), fresh draws there are much
  worse than step 8 (shift −0.017 to −0.019 for HGB / MLP / RF vs +0.004 to +0.006 in P1) and twice as variable; pass
  rates 0.06–0.09 vs 0.68–0.74. At δ = 0.02 the tube cells are similar and P4 (smallest cells) is weakest.
- **Shift is the main driver** (`pass_rate_shift.pdf`): where step 8's 3 draws were lucky, the cell is too small and
  the pass rate low. Partly built in (all step-8 lower bounds sit just above −δ), but it shows that the variation comes
  from the mean, not from a wider CI.
- Refined reading: a cell is vulnerable when the step-8 trials happened to select it on the steep part of the learning
  curve, where the draw matters most. Not checked yet: slope of the step-8 curve at the minimal cell vs pass rate.

## Sample heterogeneity and training composition

**Step 7 (per-sample F1, seed mean; RF / HGB / MLP / SOM):** a stratum effect exists only on BLAST110 (AML_Dx > AML_FU >
NBM, e.g. RF ≈ 0.92 / 0.90 / 0.85, SOM ≈ 0.88 / 0.79 / 0.74, same gradient in all tubes); Imstat (lysis) and Lt1 / Lt1b
(subtype) practically none; Lt2 / Lt2b small (DLBCL / HCL lower). Spread between samples (SD) 0.04–0.16, largest on Lt2b
and BLAST110, driven by a few very hard samples. Round robin (balanced strata) is worse on BLAST110 and equal or
slightly better on LT.

**Training composition vs trial outcome** (`train_score_<δ>.pdf`): proxy of informativeness = step-7 score of a
sample (same method), averaged over all training samples of a trial's 5 folds, against the trial's lower CI bound.
- r_S positive in 36 / 39 cells (δ = 0.02; median 0.21, range −0.10 to 0.64) and 40 / 40 cells (δ = 0.04; median 0.27,
  0.07 to 0.64): draws of *easier* (typical) samples give better models; atypical, hard samples in a small training
  set hurt. The opposite of "hard samples are informative".
- Strongest on Lt2 / Lt1 / Imstat with RF / HGB (up to 0.64), weakest on BLAST110 / Flowcyt (median 0.16–0.21), i.e.
  weakest where the stratum effect is largest: what matters is individual atypical samples, not a difficult stratum.
- Explains a modest share of the draw-to-draw spread (r_S² ≈ 5–35 %).
- The step-8 trials (diamonds) lie mostly in the middle of the x distribution, also for BLAST110 P2 at δ = 0.04: step 8
  did not draw especially easy training sets; its luck there is not explained by sample difficulty.
- The cell-level r_S does not predict the pass rate (r_S −0.11 / +0.21).
- Caveat: the step-7 score of a training sample comes from a model trained partly on the current test samples (weak
  coupling).

## Story for the paper (figures and placement decided 2026-12-15; text recommendation)

- Step-8 curves are the main result; the minimal cell summarizes them at δ as the smallest amount of training data at
  which the *average* model over training draws is non-inferior: a borderline value, a lower limit, stated explicitly.
- Step 9 quantifies openly what this means for one model: a single model at n_min passes the strict single-model test
  in about 40 % of draws, while most draws are close to full data (mean d above −δ in about 80 %); the distribution of
  the single-model loss (median / 5 % quantile of mean d, `pass_rates.csv`) gives the buffer a single model needs.
- Pass rate varies mainly with how lucky the 3 step-8 draws were and how noisy single models of a method × dataset are,
  not with the size of the cell; training sets of atypical samples are a contributing factor.
- Placement: all step-9 (sample order robustness) content goes into the supplement.
- Figures:
  - Main step-9 figure: `figures/sample_order_robustness/ci_caterpillar_0.02.pdf` / `ci_caterpillar_0.04.pdf`
    (per-trial CIs sorted by ci_low, decision colors, step-8 CI, count bars).
  - Additional figure 1: pass rate over the shift, `scratchpad/figures/sample_order_robustness_drivers/
    pass_rate_shift.pdf` (`scratchpad/plot_sample_order_robustness_drivers.py`).
  - Additional figure 2: sampling schemes, `figures/sample_order_robustness/scheme_delta.pdf` (caption draft below).
  - Not planned for the paper (kept as alternatives): `ci_low_strips*.pdf`, `decision_bars*.pdf`, the other driver
    figures.

## Sampling scheme comparison: caption draft (2026-12-15)

Figure `figures/sample_order_robustness/scheme_delta.pdf` (`plot_sample_order_robustness.py`):

> **Effect of stratified (round-robin) versus random sample order at the minimal training cell.** Each point is one
> method (marker) at one margin (color: δ = 0.02 blue, δ = 0.04 red) on one dataset. Flowcyt has no strata and is not
> shown. Left: difference in the fraction of 100 trials shown to be non-inferior (round robin − random). Right:
> difference in mean ΔF1 (round robin − random). ΔF1 is the per-trial mean over test samples of the F1 difference to
> the full-data model, averaged over all complete trials; the full-data baseline cancels. Negative values favour
> random sampling.

## Why round robin is worse on BLAST110 and better on LT (2026-12-15)

Script `scratchpad/sample_order_scheme_strata.py` → `scratchpad/results/sample_order_robustness_drivers/scheme_strata.csv`:
per margin × dataset × method × stratum of the *test* sample, mean score over all predicted test samples and trials
of a scheme (macro F1, BLAST110 F1 of label 1), round robin − random. Descriptive, no CI. Values below: mean over the
4 methods, range over both margins.

Round robin is balanced, not proportional (`sample_order_robustness.round_robin_order`): equal counts per stratum
while a stratum has samples left.

- **BLAST110: round robin moves the training mix away from the test mix.** Strata unbalanced (P1: AML_Dx 30, AML_FU
  57, NBM 20 samples, i.e. 28 / 53 / 19 %; other tubes similar). Round robin gives about one third each, so NBM
  nearly doubles and AML_FU drops from about half to a third. Per test stratum: NBM **+0.005 to +0.008** in every tube
  and at both margins, AML_Dx −0.003 to −0.015, AML_FU −0.004 to −0.011. The AML strata are about 80 % of the test
  samples, so the net effect is negative. At a fixed small training size, emphasizing one stratum costs the others;
  random sampling matches the test mix on average.
- **LT: strata already balanced, round robin guarantees coverage.** 11 subtypes with about 10 samples each, except
  BL (2) and DLBCL (7). Composition hardly changes, but every subtype is in the training set once the cell has at
  least about 11 samples (12–32 at the minimal cells), while random draws often miss rare subtypes. Largest gains
  exactly there: BL +0.003 to +0.010 (Lt1, Lt2, Lt1b), DLBCL +0.004 to +0.010 (all four LT datasets); Lt2 also gains
  slightly across most subtypes. Lymphoma subtypes differ in phenotype, so covering all of them helps new patients of
  a rare subtype.
- **Imstat:** 5 lysis protocols × 25 samples, lysis hardly affects the scores; all differences ≤ 0.001.
- Summary: round robin helps when strata are balanced but differ in phenotype (coverage, LT) and hurts when strata are
  unbalanced (forced balance shifts the training mix away from the test mix, BLAST110).
- Open / caveats: BL has 2 samples (noisy); unexplained why Lt1b / Lt2b gain less than Lt1 / Lt2 (mixed signs per
  subtype, probably noise around 0). Consistent with the training composition finding above (atypical samples in
  small training sets hurt).
