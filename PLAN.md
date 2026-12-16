# Benchmark plan

Status: steps 0–6 done (2026-11-11); step 7: final run done (1373 / 1400 atoms ok, 2026-11-27), eval tables and figures on the final results (2026-11-27); step 8 (training data requirements): `training_data_requirements.py` implemented and smoke-tested (2026-11-17), run done (2026-11-30 to 2026-12-04, grid and SOM epochs of 2026-11-30), eval on the final results (2026-12-04), stability rule = primary variant and figures reworked on the final results (2026-12-04); step 9: sample order robustness run at both margins (δ = 0.02 / 0.04), eval on the final results and figures (2026-12-14), exploratory analysis of the pass-rate drivers (2026-12-14, `working_notes/sample_order_robustness_analysis.md`). Built from `NOTES.md`.

This file holds the rules, the open todos and a one-line summary of each decision. What was done, with outputs, checks, findings and the reasoning behind each decision, is logged in `DONE.md` (append only). Small decisions (k, seeds, grids, ...) are made when we reach the step.

---

## 1. General rules

**Reproducibility**
- All randomness is seeded. Seeds are derived deterministically from one global seed plus the task identity (dataset, fold, method, repetition), so any single task can be rerun in isolation with identical results.
- Splits are generated once, saved, and are the single source of truth. Every later step (tuning, benchmark, follow-up experiments) reads them; no step creates its own splits.
- Downsampling happens on the fly inside a task, with the task's seed. Downsampled data is never stored.
- Every task records the software versions of its env, the git commit, and the wall-clock time and peak memory (CPU, and GPU where used) of training and of the inference on each test sample next to its outputs (step 5).

**No leakage**
- Test samples are never used for tuning, fitting, or for fitting any data-dependent preprocessing (scalers, cutoffs, channel selection). Fixed transformations with constant parameters (e.g. arcsinh with a fixed cofactor) are allowed.
- Tuning uses only the inner (train/val) splits of the outer training folds.

**Structure**
- One script per step. Parameters are constants at the top of the script, and the docstring names the env to run it in.
- Steps communicate only via files on disk. Each step reads the outputs of the previous one and writes into its own directory. Intermediate results are always saved.
- Every step that runs many tasks enumerates them as a list (e.g. method × dataset × fold). A task is addressed by its index, so the same script runs sequentially (loop over all indices) or as a SLURM array job (`SLURM_ARRAY_TASK_ID`).
- Tasks are idempotent and resumable: a task skips if its finished outputs exist, and writes atomically (temp file → rename) so a killed job leaves no half-written results.
- Prediction and scoring are separate. Each task stores, per test sample, the raw evaluation counts (confusion matrix incl. abstentions, per-class TP/FP/FN/TN, class counts) and, where feasible, the predicted labels and probabilities (step 5). Metrics and aggregation are computed afterwards from these (eval script of each step).

**Environments**
- One isolated conda env per method (or method group) and per analysis step (data curation, evaluation, plotting). Env files live in `envs/`, each with a header comment stating its purpose and tested versions.
- R-based methods install `r-base` and all R packages in their own env. The system R is never used.
- The shared helpers (`validation/core/`, step 5: small modular functions for data and split loading, downsampling, joining samples, preprocessing, seeding, evaluation counts, resource tracking; no orchestration) depend only on numpy (+ the standard library) and must run in every method env, including the Python 3.5 envs (`fx_deepcytof`, `fx_acdc`): no f-strings, no `typing.Self`, no walrus operator, etc.

**Methods**
- Every method is used through its wrapper in `validation/gating/` with the common sklearn-like interface (see `CLAUDE.md`). Methods are not reimplemented; copied code is cited with URL, commit and line numbers.
- Method-specific details stay in the wrapper and in a small per-method runner. The shared helpers know nothing about individual methods.

**Extensibility**
- Adding a dataset = adding one `curate_<dataset>` function (raw path, channel and label maps as constants above it) plus its entries in `config.DATASETS` and `config.CHANNELS`. Everything downstream picks it up from the curated files.
- Adding a method = adding a wrapper, an env file, and a runner (`validation/runners/<method>.py`) that builds the wrapper with its hyperparameters, plus its grid / array entry in the experiment scripts. Nothing else changes.

---

## 2. Steps (chronological)

### Steps 0–3 -- DONE
Scaffolding, data curation (10 datasets), splits (`data/splits/`, K_OUTER = 5, K_INNER = 3), shared preprocessing (`Preprocessor`). Details: `DONE.md`.

### Step 4: Method integration -- DONE
Wrappers, envs and runners (`validation/runners/`) for FLAG-X SOM / MLP, DGCyTOF, GateMeClass, LDA-Abdelaal, DeepCyTOF and the tabular baselines (RF, HGB, LogReg, kNN, LDA-sklearn, GMM-Mocking); smoke-tested on Imstat; all envs created and checked on Woody / TinyGPU. Details: `DONE.md`.

### Step 5: Shared helpers (`validation/core/`) -- DONE
Done: data loading, downsampling, joining, seeding, evaluation counts, resource tracking, output / run helpers, scores (`DONE.md`). Rules: each helper does one thing, is stateless (seeds are passed in), numpy + stdlib only, Python 3.5-compatible, and knows nothing about individual methods. **No orchestration:** experiment scripts compose the helpers and write their own code where none fits. Helpers are added when a second script needs them.
- [x] Score helpers (D8 rule): `validation/core/scores.py` (2026-11-10).

**What every experiment stores** (convention, using the helpers above):
- per test sample: the evaluation counts. Any metric (abstention-aware or not, per class or averaged) is computed later from them, without the per-cell predictions (eval scripts);
- optional per-cell outputs (flag per experiment): predicted labels and, where the method has `predict_proba`, predicted probabilities. On where feasible (main benchmark); off where storage would blow up (e.g. training-data requirements) and in the tuning;
- wall-clock time and peak CPU / GPU memory for training (`fit`, incl. the preprocessing fit) and for the inference on each test sample separately (`predict` / `predict_proba` + preprocessing transform);
- run metadata: parameters, seed, env versions, git commit, hardware.
- Downsampling is applied to the training samples; test samples are predicted in full unless an experiment states otherwise.

### Step 6: Hyperparameter tuning (Imstat) -- DONE
Done: `tune_hyperparameters.py`, atom format, smoke test, grid review (295 configs, 4425 atoms), frozen manifests (committed), SLURM scripts and resources (Woody 4 cores, TinyGPU 1 GPU: RTX 2080 Ti / RTX 3080 / V100; `DONE.md`, `working_notes/tuning_plan.md`, `slurm_scripts/README.md`); envs and Imstat data on the cluster; all 4425 atoms run (4157 ok, 268 failed; 2026-11-10).
- [x] `tune_hyperparameters_eval.py` (2026-11-10): aggregation chain sample → donor → inner → outer → overall, mean / SD / n per level, NaN for failed atoms propagates (`working_notes/tuning_plan.md` section 8, `DONE.md`).
- [x] Best configs (D6, 2026-11-10): argmax mean at the outer level (per outer split, Imstat) and the overall level (consensus); incomplete configs excluded; ties → default, then lowest config_id → `results/tune_hyperparameters_eval/best_configs/params_{outer,overall}_<method>.json` (read by step 7).
- [x] Effect of tuning (2026-11-11): best vs. default per method, Δ per unit one level below the selection level (overall: per outer split; outer: per inner fold), partial results used; grid flatness; box plots (`plot_effect_of_tuning.py`; `DONE.md`).

### Step 7: Main benchmark -- DONE
- [x] `benchmark.py` (2026-11-11): atoms = method × dataset × outer split × model seed (1400 in 6 arrays, `slurm_scripts/bench_<array>.sh`), counts + predicted labels per test sample, optional training downsampling per (method, dataset) (`TRAIN_DOWNSAMPLING`, off) for a second run after OOM / timeout (`working_notes/benchmark_plan.md`, `DONE.md`).
- [x] Run setup (2026-11-11): Woody arrays with 32 cores (248 GB); per-atom progress (`phase`, fit resources and counts written after the fit and after each test sample); commands `pilot` and `cap` (`DONE.md`).
- [x] Pilot (2026-11-12): 116 / 120 ok; SOM × BLAST110 OOM in flagx's unit annotation (full events × units distance matrix), fixed in the runner by a chunk-wise BMU computation with identical results; SOM training is not deterministic (already 3 seeds) (`DONE.md`).
- [x] Caps (2026-11-12): none needed; with the SOM fix every method fits on every dataset at full size, `TRAIN_DOWNSAMPLING` stays off.
- [x] Final run (2026-11-16 to 2026-11-27): 1373 / 1400 atoms ok; 27 failures (15 DGCyTOF in the prediction: 13 OOM, 2 Python errors; 12 GateMeClass BLAST110 OOM in the fit), all reported as results, no caps / reruns; no time-outs (`DONE.md`).
- [x] `benchmark_eval.py` tables (2026-11-11): fit table `atoms.csv` (status, failure type and phase, fit resources), wide per-dataset score tables `scores/<dataset>.csv` (one row per atom × test sample, per-class n / prec / rec / F1, prediction time / memory, n_cells), `failures.csv` (`DONE.md`).
- [x] Aggregation (2026-11-27, as implemented in `benchmark_eval.py` / `plot_benchmark.py`): sample score = macro F1 (multi-class) or F1 of label 1 (binary), averaged over the seeds that predicted the sample; per dataset over all test samples (folds pooled); fold × seed means and fold / seed SD; paired per-sample differences between methods with bootstrap CI and equivalence / non-inferiority at `config.DELTA`; no aggregation over datasets. Run on the final results (`DONE.md`).
- [x] `plot_benchmark.py` (2026-11-13): box plot per dataset × method of the sample-wise scores (seed mean; macro F1, binary datasets F1 of label 1), marker = test fold; global plot order, names and colors of datasets / methods in `config.py` (section Plotting) (`DONE.md`).
- Tasks: method × dataset × outer fold × model seed. Each task trains on the training samples and predicts every test sample.
- Model seeds (R4.4, R4.m3 seed variability): 3 seeds per fold for stochastic methods (FLAG-X MLP/SOM, DGCyTOF, DeepCyTOF, GateMeClass, RF, HGB, GMM-Mocking; initialization, internal sampling / validation splits, training order and on-the-fly downsampling), 1 for deterministic ones (LogReg, kNN, LDA-sklearn, LDA-Abdelaal; 2026-11-11). Seeds are derived from `config.SEED` + task identity. Report the mean and SD over seeds. If BLAST110 is too expensive, reduce its seeds or downsample harder and state this. The splits stay unchanged (1 CV repetition); tuning uses a single seed (stated as a limitation).
- **[D8, decided] Abstention:** the task is full assignment of every cell.
  - Where abstention is only an option of a method, it is switched off: LDA `rejection_threshold=0` (default), GateMeClass `reject_option=False` (default), DeepCyTOF `rejection_threshold=0` (the 0.4 rejection exists only in the code, not in the paper; it also filters the cells used for the MMD calibration). The FLAG-X MLP never abstains.
  - Where it is built into the method (DGCyTOF's calibration step; FLAG-X SOM: cells whose best-matching unit has no labelled training events), the method is run as published and its abstentions are scored as below.
- Hyperparameters (D6): Imstat tasks use the per-fold parameters of their outer split (`best_configs/params_outer_<method>.json`, `['splits'][str(split)]['params']`); all other datasets use the consensus parameters (`params_overall_<method>.json`, `['params']`).
- Run sequentially or as a SLURM array job; GPU only where it helps (FLAG-X MLP, DGCyTOF).

### Step 8: Training data requirements -- DONE
How the score, fit / predict time and memory depend on the number of training samples × events per sample, under a fixed small budget (4 CPUs or 1 GPU, 1 h per atom). Determines the reduced / minimal training sets used in step 9. Design: `working_notes/training_data_requirements_plan.md`.
- Script `training_data_requirements.py` (all Py3.5-compatible like `benchmark.py`); methods constant at the top: RF, HGB, MLP, SOM (decided 2026-11-24, `DONE.md`).
- Atom = method × dataset × outer split × trial × n_samples × n_events. Trial = training sample order + downsampling seed (model seed tied to the trial); the first n samples of a per-trial permutation of the outer training samples (nested, same for all methods); events downsampled per sample on the fly (first n of a fixed stratified per-sample event order, so nested over n_events); test samples predicted in full; counts + resources per atom, no predictions; params as in step 7 (D6), except SOM with n_epochs = 100 instead of the tuned 2000 (`PARAM_OVERRIDES`, also used by step 9; the step-7 baseline keeps 2000 epochs, accepted discrepancy; 2026-11-30, `DONE.md`).
- Execution: one SLURM array task per *lane* (method × dataset × fold × trial; arrays `sklearn_cpu`, `flagx_cpu`, `flagx_gpu`, order fold first). The lane worker runs its atoms small → large, each as a child process with a 1 h timeout; a timeout / OOM is the method's cutoff: every atom with at least as many total training events (`n_train_events`) of the same method × dataset, in any fold / trial, is skipped without running (re-applied post hoc in the eval). An atom is only started if it can finish within the lane's job time minus a buffer; unfinished lanes are resubmitted and resume.
- [x] Design (working note) and implementation: `training_data_requirements.py`, `slurm_scripts/tdr_<array>.sh`, helpers `outer_splits` / `best_config` moved to `validation/core/` (2026-11-17, `DONE.md`). Grid without duplicates of `'all'` and without (`'all'`, `'all'`) (= main benchmark): 600 lanes, 48,124 atoms (grid of 2026-11-30: n_samples default 1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, all, Flowcyt 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, all; n_events 3k, 10k, 30k, 100k, 300k, all; replaces the grid of 2026-11-18 with 59,524 atoms, `DONE.md`).
- [x] Run (2026-11-30 to 2026-12-04, `DONE.md`): 600 / 600 lanes finished, restart from scratch with the grid and SOM epochs of 2026-11-30. The first run (2026-11-27 to 2026-11-30, old grid, SOM at 2000 epochs) and all preliminary evals are deleted. Raw results (`atoms/`, `counts/`, `cutoffs/`, `logs/`) untracked (copy kept locally); `manifests/` and the eval tracked.
- [x] Method selection (2026-11-24): RF, HGB, MLP (top performers of step 7) + SOM (needed for Workflow 1; `DONE.md`).
- [x] Cutoff rule and hardware (2026-11-24): cutoff by total training events (online and re-checked post hoc in the eval); no calibration run, no slowdown factors (`DONE.md`).
- [x] Eval (2026-11-25, `DONE.md`): `training_data_requirements_eval.py` (post-hoc budget, per-sample trial means paired with step 7, bootstrap curves per scope, minimal cells, cross-fitting, `minimal_configs.json`; training class counts per sample for the minority count figure); primary criterion paired non-inferiority δ = 0.02, greedy order; plan `working_notes/training_data_requirements_eval_plan.md`. Tested on a synthetic fixture only.
- [x] Figures (2026-11-25, `DONE.md`): `plot_training_data_requirements.py` (Δ figures as the focus, minority count figures, legacy-style score figures kept), developed on dummy results; formatting in one final pass.
- [x] Eval on the final results (2026-12-04, `results/training_data_requirements_eval/`, `DONE.md`). Step-9 config = pooled (user, 2026-12-02; cross-fitting only quantifies the selection bias).
- [x] Stability rule = primary variant (user, 2026-12-04, `DONE.md`); figures on the final results reworked (2026-12-04, `DONE.md`): `delta_main`, `delta_per_events`, `delta_sensitivity`, `minority_scatter`.
- [x] Effect of the stability rule checked (2026-12-05, `DONE.md`): 6 of 40 minimal cells change at δ = 0.02; kept as primary.
- [x] Exact δ thresholds (2026-12-09, `DONE.md`): `delta_crit` / `delta_crit_stable` in `curves.csv`, `delta_steps.csv` (exact minimal cell over δ), `delta_sensitivity.pdf` drawn from it; the δ grid stays for the tables.
- [x] Secondary margin δ = 0.04 (`config.DELTA_LENIENT`, user, 2026-12-09, `DONE.md`): second, more lenient minimal cell; `delta_sensitivity.pdf` reworked (lines at 0.02 / 0.04, summary box panels K / L, panel letters, legend beneath, `config.DATASET_COLORS`). The step-9 follow-ups on the minimal cell also run at 0.04 (open todos there).
- [x] `STABLE = True` set in all step-9 scripts, inline TODOs in `benchmark_local.py` and `preprocessing_ablation.py` resolved (2026-12-07).

### Step 9: Follow-up experiments
Reuse the same splits, curated data and runners; only the task list changes. Candidates from the legacy results (`legacy/results/`), to be confirmed (the reduced/minimal training sets come from step 8):
- local training: `benchmark_local.py` (implemented 2026-12-01, `DONE.md`). RF, HGB, MLP on CPU and on GPU (`mlp_cpu` / `mlp_gpu`) and SOM trained on the pooled step-8 minimal cell of each method × dataset (`minimal_configs.json`; no minimal cell → all data, `cell_source` = `fallback_all`), on the local laptop, sequential. Mirrors step 7 (outer splits, one seed = step-7 seed 0 (2026-12-07), all test samples in full, same output layout; run order dataset → method, BLAST110 last) for pairing per test sample; fresh training sample / event draw (own seed key `benchmark_local`, not the step-8 trials); params as step 8 (SOM 100 epochs); labels and probabilities stored.
  - [x] `fx_flagx_gpu` created locally, `mlp_gpu` smoke-tested (2026-12-07, `DONE.md`).
  - [ ] Run: `manifest`, then one dataset group per night with `run ... --datasets` (sequential, nothing else running).
  - [x] Minimal cell at `config.DELTA_LENIENT` (0.04) instead of 0.02 (`MINIMAL_DELTA`, 2026-12-09, `DONE.md`).
  - [x] Eval `benchmark_local_eval.py` (2026-12-01, `DONE.md`): the tables of `benchmark_eval.py` on the local atoms (thin wrapper), nothing else; comparisons with full data are covered by steps 8 / 9 (sample order), everything else is derived from these tables when needed.
- robustness to sample order: `sample_order_robustness.py` (redesigned 2026-12-07, `DONE.md`; plan `working_notes/sample_order_robustness_plan.md`). Only the pooled step-8 minimal cell (`STABLE = True`), 100 new trials per scheme and fold (new sample order, new stratified event draw, new model seed; paired across methods); schemes `random` and `round_robin` (balanced over strata: LT subtype, Imstat lysis, BLAST110 sample_type; Flowcyt only in `random`); RF, HGB, MLP, SOM with the step-8 params; 37,500 atoms in 3,750 tasks of 10 trials (`slurm_scripts/sor_<array>.sh`, `--time` 8 / 12 / 12 h); step-7 output layout (`method` = `<runner>__<scheme>`, `seed` = trial). Replaces the legacy sample-order figure.
  - [x] Run script and SLURM scripts, smoke test (SLURM job, 2026-12-07, `DONE.md`).
  - [x] Eval `sample_order_robustness_eval.py` (2026-12-07, `DONE.md`): `benchmark_eval.py` tables + `trial_scores.csv` (per trial: mean d vs step 7, patient bootstrap CI, noninferior / inconclusive / inferior at `config.DELTA`) + `pass_rates.csv` (fraction of non-inferior trials per runner × dataset × scheme). Tested on the smoke output.
  - [x] Run at both margins (δ = 0.02: 37,500 / 37,500 atoms ok; δ = 0.04: 37,983 / 38,000, 17 failed: Imstat HGB / MLP, a class with one training event), eval on the final results, results tracked gzip-compressed (2026-12-14, `DONE.md`).
  - [x] Figure script `plot_sample_order_robustness.py` (2026-12-14, `DONE.md`): `ci_low_strips.pdf` (per-trial lower CI bound, δ × scheme, pass counts, step-8 value), `ci_low_strips_random.pdf` (random scheme only; intended main figure).
  - [x] Exploratory: what drives the pass rate (2026-12-14, `DONE.md`; `scratchpad/plot_sample_order_robustness_drivers.py`, `working_notes/sample_order_robustness_analysis.md`).
  - [ ] Framing in the paper (open; figures and placement decided 2026-12-15: all in the supplement, caterpillar figures main, pass_rate_shift / scheme_delta additional; recommendation in `working_notes/sample_order_robustness_analysis.md`): minimal cell = borderline amount for the average model over training draws; step 9 = single-model robustness (pass rate about 40 %, distribution of the single-model loss); figure captions.
  - [x] Second run at the minimal cell of `config.DELTA_LENIENT` (0.04) implemented (2026-12-09, `DONE.md`): one run per margin in `results/sample_order_robustness/delta_<δ>/`, scripts `sor_<array>_delta<δ>.sh`, eval over all margins on disk; smoke-tested locally.
  - [x] Cluster: 0.02 run moved into `delta_0.02/` and completed, 0.04 run submitted and completed (2026-12-14).
- NK refinement (reviewer comment on the label refinement): `nk_refinement.py` (implemented 2026-11-30, `DONE.md`). RF / HGB / MLP / SOM trained on the old and on the re-gated NK labels of `imstat_nk`, each evaluated against both (4 train × eval combinations), Imstat outer splits, 3 seeds, overall best config (SOM 100 epochs), local CPU server, env `fx_flagx_cpu`.
  - [x] Run (2026-11-30, 120 / 120 atoms ok), eval and figure `plot_nk_refinement.py` on the full results (2026-12-01, `DONE.md`); comparisons, findings and caveats in `working_notes/nk_refinement.md`.
  - [ ] Final figure formatting (y-range / cap, switches), Holm check of the CIs if significance is claimed, confirm with the gating operator whether the re-gating was model-guided and whether donor 23's original gate differed; text for the reply (R1.3, R3.3, R4.8).
- preprocessing ablation (D3): `preprocessing_ablation.py` (implemented 2026-12-03, `DONE.md`; plan `working_notes/preprocessing_ablation_plan.md`). RF, HGB, MLP, SOM on the pooled step-8 minimal cell, grid transformation (log10 channel-wise where available; log10 uniform cut-offs and arcsinh cofactors 50, 100, 150, 300, 700, 1500 (same grid for both); untransformed, re-added 2026-12-15) × scaling (none, zscore, minmax), all arms incl. the default; mirrors step 7 (atom = method × arm × dataset × outer split × seed, 3 seeds with the step-7 model seeds, test samples in full, counts only); fresh training draw (seed key `preproc_ablation`), identical for all arms; SLURM arrays as step 8, but the MLP on Woody CPU (`mlp_cpu`, 2026-12-11) (`slurm_scripts/ppa_<array>.sh`), one task = runner × dataset × split × transformation (9 atoms); 24,300 atoms in 2,700 tasks (~1,800 task-hours on the δ = 0.04 cells).
  - Grid values and `STABLE` (True, stability rule) set 2026-12-07.
  - [x] Eval `preprocessing_ablation_eval.py` (2026-12-04, `DONE.md`): the `benchmark_eval.py` tables (without pairwise deltas) + every arm vs the default (paired Δ per test sample, patient cluster bootstrap, decisions at `config.DELTA`, no multiplicity correction) + summary per runner × dataset × metric. Tested on dummy results.
  - [x] Run (24,300 / 24,300 atoms ok), eval incl. relevant superiority (ci_low > δ) (2026-12-16, `DONE.md`); results tracked gzip-compressed.
  - [x] Supplementary figures `plot_preprocessing_ablation.py` (2026-12-16, `DONE.md`): `heatmap.pdf`, `som_heatmap.pdf`, `box.pdf`.
  - [ ] Choose the figures for the supplement; text for the reply (D3).
  - [x] Minimal cell at `config.DELTA_LENIENT` (0.04) instead of 0.02 (`MINIMAL_DELTA`, 2026-12-09, `DONE.md`); no manifests had been written yet.
- δ confirmation / motivation: `self_inferiority.py` + `plot_self_inferiority.py` (2026-12-08, `DONE.md`). The prespecified δ = 0.02 checked against the retraining noise of step 7 (each seed pair of a method vs itself, paired patient-bootstrap CI): 118 / 120 seed pairs of RF / HGB / MLP / SOM non-inferior in both orders (exceptions: MLP Flowcyt, min ci_low −0.023); supplementary figure `figures/self_inferiority/ci_pairs.pdf`.
  - [x] Script, summary tables and figure (2026-12-08, `DONE.md`).
  - [ ] Methods sentence and figure caption in the manuscript.
- probabilistic predictions / abstention behaviour: the probabilities are saved by the local run (`benchmark_local.py`, `predictions/` npz with `proba`), no extra training run needed,
- class imbalance ablation (reviewer comments R1.4, R4.m4): `class_imbalance_ablation.py` (implemented 2026-12-11, `DONE.md`; plan `working_notes/class_imbalance_ablation_plan.md`). RF, HGB, MLP, SOM on the pooled step-8 minimal cell at `config.DELTA_LENIENT` (0.04); arms `none` (default), `prior` (threshold adjustment on the `none` model), `balanced` (resampling to the target class shares), `weighted` (class weights; not for the SOM), each at α = 0 (full balancing) and 0.5 (partial); LogReg / LDA-sklearn dropped (no minimal cell). Mirrors the preprocessing ablation (atom = method × arm × dataset × outer split × seed, 3 seeds with the step-7 model seeds, fresh training draw with seed key `class_imbalance_ablation`, identical for all arms); one task = runner × dataset × split (21 atoms, SOM 15); 3,900 atoms in 200 tasks (`slurm_scripts/cia_<array>.sh`, all Woody CPU).
  - [x] Script, SLURM scripts, smoke test (2026-12-11); α = 0.5 added, no pilot (user, 2026-12-15).
  - [x] Eval `class_imbalance_ablation_eval.py` (2026-12-15, `DONE.md`): the tables of the preprocessing ablation eval (benchmark tables, every arm vs `none` per test sample, summary); no per-class deltas. Tested on smoke atoms.
  - [x] Run (3,900 / 3,900 atoms ok), eval incl. relevant superiority (2026-12-16, `DONE.md`); results tracked gzip-compressed.
  - [x] Candidate figures `plot_class_imbalance_ablation.py` (2026-12-16, `DONE.md`): `heatmap.pdf`, `ci.pdf`, `box.pdf`, `box_heatmap_f1.pdf`.
  - [ ] Choose the figure format; text for the reply (R1.4, R4.m4).

---

## 3. Decisions

One line per decision; reasoning and sources in `DONE.md`.

| ID | Decision | Status |
|---|---|---|
| D1 | Datasets | **decided:** Imstat (also used for tuning), Lt1, Lt2, Lt1b, Lt2b, Flowcyt, BLAST110 (p1–p4) |
| D2 | Storage of curated data | **decided:** per-sample `.npy` (X, y) + `meta_samples.csv`, `meta_labels.csv` |
| D3 | Preprocessing ownership | **decided:** the same shared input for all; native input only as a tuning arm for DeepCyTOF (LDA-Abdelaal: shared input only, its internal transformations are not flow-appropriate; no sklearn baseline has internal preprocessing), or for stability (none so far); post hoc ablation |
| D3a | Shared transformation | **decided:** log10 with cut-offs as in the paper (per-channel for Imstat/LT, 100 for Flowcyt/BLAST110); alternatives in the ablation |
| D3b | Shared normalization | **decided:** none; z-score / min-max in the ablation |
| D4 | Prior-knowledge methods (ACDC, Bayesian trees) | **decided:** dropped; both need an expert marker table and cannot derive it from labelled data |
| D5 | Config format | **decided:** small shared `config.py` at root, per-script constants otherwise, no registries |
| D6 | Use of tuned parameters | **decided:** both. Per-fold best for Imstat (nested CV); one consensus set (best mean inner score over all outer splits) for all other datasets. Exception steps 8 / 9: SOM n_epochs = 100 (2026-11-30) |
| D7 | Compensation | **decided:** with flagx if the FCS file has a spillover matrix (only BLAST110) |
| D8 | Abstention | **decided:** switched off where it is an option (LDA, GateMeClass, DeepCyTOF); built-in abstention (DGCyTOF, FLAG-X SOM) kept; abstained cells count as FN for their true class, abstention rate reported (eval scripts) |
