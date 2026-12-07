# Sample order robustness (PLAN.md step 9)

Scripts: `sample_order_robustness.py` (rewritten 2026-12-07), `sample_order_robustness_eval.py` (rewritten 2026-12-07). SLURM: `slurm_scripts/sor_<array>.sh`. The first design (2026-11-25: curves 1 … n_min per trial, lanes as in step 8, 30 trials) is in the git history before commit `78f61262` and in `DONE.md`.

## Question
Step 8 gives one minimal cell (n_min training samples × ne_min events per sample) per method × dataset, selected on the pooled mean over 3 trials. How reliable is that cell when the training samples are drawn anew? For every trial (new sample order, new event subsets, new model seed) the paired non-inferiority to the full-data model (step 7) is tested; the result is the fraction of non-inferior trials (pass rate), per order scheme. Fresh trials also check the selection of the cell on the step-8 trials (winner's curse).

Reviewer context: R4.5 asks for multiple random orderings with variance. The full Δ curves over the sample grid with the spread of 3 trials are in the step-8 figures; this experiment replaces the legacy sample-order figure (legacy `fig4s_sample_order`: score curves 1–10 samples, ordered vs random, LT only) with the stability of the selected cell over many trials (user, 2026-12-07).

## Design (user, 2026-12-07)
- **Cells:** only the pooled step-8 minimal cell of each method × dataset (`minimal_configs.json`, primary criterion: noninf, δ = 0.02, greedy, `STABLE = True`); SOM Flowcyt has none (n_min = all) and is skipped.
- **Methods / params:** RF, HGB, MLP, SOM; step-8 params (`tdr.frozen_params`: best config, SOM 100 epochs).
- **Schemes:** `random` (permutation of the outer training samples, first n_min) and `round_robin` (strata `STRATA`: LT `subtype`, Imstat `lysis`, BLAST110 `sample_type`; samples shuffled within a stratum, each round the next sample of every stratum with samples left, stratum order drawn anew per round). Round robin is balanced (equal counts per stratum while a stratum has samples left), not proportional to the stratum sizes; hence the name (was `stratified`). Flowcyt has no strata: `random` only.
- **Trials:** `N_TRIALS = 100` per scheme, numbered from 0, own seeds (step-8 trials not reused).
- **Events:** per training sample the first ne_min events of the class-stratified event order of step 8 (`tdr.event_order`, stratified), drawn anew per trial; test samples in full.
- **Seeds** (`derive_seed('sor', scheme, ...)`): order (dataset, split, trial), events (dataset, split, trial, sample), join (dataset, split, trial, 'join'), model (method, dataset, split, trial). Order and events do not depend on the method: the methods of a trial are paired.
- **Atoms:** 37,500 (random 39 method × dataset × 5 folds × 100 = 19,500; round_robin 36 × 500 = 18,000).

## Execution
- **Task** (one SLURM array index) = method × dataset × scheme × outer split × block of `TRIALS_PER_TASK = 10` trials, numbered block first (block → dataset → method → scheme → split; user, 2026-12-07): SLURM starts array tasks roughly in index order, so the run can be stopped after any block with the same number of trials everywhere. The worker runs its atoms one after the other in one process. Finished atoms (ok / failed) are skipped; an atom still `started` after `MAX_ATTEMPTS = 2` runs (job killed: OOM, node failure, time limit) is recorded as failed; a Python error fails only the atom. No per-atom time limit, no time-left logic: a task killed by the job limit continues at its open atom when resubmitted (`missing`).
- **Arrays:** `sklearn_cpu` (RF, HGB) 1,900 tasks, `flagx_cpu` (SOM) 900, `flagx_gpu` (MLP, TinyGPU) 950; `--array` defaults in the scripts (`sbatch slurm_scripts/sor_<array>.sh` submits the whole array; `--array` on the command line overrides it for resubmissions).
- **`--time`:** worst-case task = 10 × the slowest step-8 atom at the minimal cell (15 atoms per method × dataset): sklearn 5.8 h (HGB P1) → 8 h; SOM 9.4 h (P3) → 12 h; MLP 8.9 h (P2) → 12 h.
- **Why blocks of 10:** one job per atom is not possible (`MaxJobCount` = 50,000 cluster-wide, `MaxArraySize` = 10,000, `bf_max_job_user` = 20, startup overhead larger than many atoms); whole lanes of 100 trials would take up to ~90 h (SOM P3) in a row; blocks of 20 would make the tail ~18 h. Over-requested time is not penalized (fairshare counts used time; the time limit is no priority factor), it only reduces backfill chances.
- **Output layout:** as step 7 (`benchmark.atom_paths`), so `benchmark_eval.py` works unchanged: manifest `method` = `<runner>__<scheme>`, `seed` = trial, `train_downsampling` = null, extra columns `runner`, `scheme`, `n_samples`, `n_events`, `stable`; one JSON + one counts CSV per atom.

## Eval (`sample_order_robustness_eval.py`, user, 2026-12-07)
- **Part A:** `benchmark_eval.main` (all standard tables; `seed` = trial).
- **Part B `trial_scores.csv`:** per trial, pooled over the 5 folds (one atom per fold, every test sample once): d = trial score − step-7 score (seed mean) per test sample, F1 (macro / binary); mean d with a 95 % patient cluster bootstrap CI (one resample matrix per dataset); decision at δ = `config.DELTA`: `noninferior` (ci_low > −δ), `inferior` (ci_high < −δ), `inconclusive` (−δ within the CI), empty if the trial is incomplete; step-8 context (pooled mean d / CI of the cell).
- **Part C `pass_rates.csv`:** per runner × dataset × scheme: counts of the decisions, `pass_rate` = fraction of non-inferior trials (incomplete trials count as not passing), median and 2.5 / 97.5 % quantiles of mean d over the trials, step-8 context.
- **Not included (user):** statistical tests between the schemes (the pass rates are reported side by side), a CI for the pass rate (post hoc from `n_noninferior` / `n_trials` if needed, e.g. Clopper–Pearson), δ sweep, precision / recall.
- **Interpretation:** the CI of a trial covers the test-sample variance; the pass rate covers the training draw. The pass rate is conditional on the test data (all trials share the folds).

Next: run; figure (pass rates per scheme, distribution of mean d per trial).
