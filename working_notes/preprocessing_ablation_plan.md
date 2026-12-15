# Preprocessing ablation (PLAN.md step 9, D3)

Script: `preprocessing_ablation.py` (run only; eval later). SLURM: `slurm_scripts/ppa_<array>.sh`, see
`slurm_scripts/README.md`.

## Question
How much does the shared input of the benchmark (D3a: log10 with channel-wise cut-offs for Imstat / LT, 100 for
Flowcyt / BLAST110; D3b: no scaling) matter compared with other common transformations and scalings? Reviewer point
R4.m1 (uniform cut-off 100), arcsinh as the standard alternative, z-score / min-max scaling.

## Design (decided 2026-12-03 with the user)
- **Methods:** RF, HGB, FLAG-X MLP, FLAG-X SOM (the step-8 methods; only they have minimal cells).
- **Training data:** the pooled step-8 minimal cell of each method × dataset (`minimal_configs.json`, block δ = 0.04 =
  `config.DELTA_LENIENT` since 2026-12-09 (user; was 0.02), `STABLE`; manifest column `delta`), as
  all step-9 ablations (full data infeasible). No cell → all data (`fallback_all`).
- **Grid** (constants at the top of the script; values set 2026-12-07):
  - transformations: `log10-ch` (channel-wise `config.LOG10_CUTOFFS`, only Imstat, LT1 / LT2, LT1b / LT2b),
    `log10-c<c>` and `asinh-cf<c>` for c in 50, 100, 150, 300, 700, 1500 (same grid for both: 100 = default,
    recomputed in this run; 50 below it; 150 = common arcsinh default; ~×2 steps up to 1500 = top of the channel-wise
    fluorescence cut-offs), and `none` (untransformed; removed 2026-12-07: never used for flow data, the reviewer asked
    about the cut-offs; re-added 2026-12-15 (user) as a reference for completeness, feasible on the δ = 0.04 minimal
    cells: +200 tasks / +1,800 atoms, ~+8 % compute; for RF / HGB it is the reference for the clipping of the log10
    cut-off, all other arms being monotone per channel);
  - scalings: `none`, `zscore`, `minmax` (0, 1);
  - all arms are run, including the main-benchmark input (manifest column `is_default`: `log10-ch__none`, or
    `log10-c100__none` for Flowcyt / BLAST110), so the reference comes from the same run.
  - 42 arms per dataset with channel-wise cut-offs, 39 without.
- **Atom** = method × arm × dataset × outer split × seed (3 seeds), as step 7: fit (preprocessing fitted on the
  atom's training data only + model), predict every test sample in full, counts per test sample + resources. No
  predicted labels (counts suffice for the `benchmark_eval.py` tables).
- **Pairing:** training data and model seed do not depend on the arm. Data seeds `derive_seed('preproc_ablation',
  dataset, split, seed[, sample | ns, ne, 'join'])` (sample order → first n_min samples; step-8 stratified event order
  → first ne_min events; join shuffle), a fresh draw, not the step-8 trials that selected the cell; model seed
  `derive_seed('benchmark', runner, dataset, split, seed)` = step 7. The draws are reproducible across processes, envs
  and task grouping (sha256 seeds, numpy `RandomState`). Methods with the same cell see the same data, nested otherwise.
  Model fits are not bit-identical on rerun for SOM (non-deterministic training).
- **Hyperparameters:** as step 8 (`tdr.frozen_params`: Imstat per outer split, others consensus, SOM 100 epochs),
  tuned on the default input and fixed for all arms. **Limitation:** an arm may be disadvantaged by parameters tuned
  for another input (e.g. MLP learning rate on unscaled / untransformed data); state with the results.
- **Execution:** arrays as step 8 (sklearn_cpu: rf, hgb in `fx_sklearn`; flagx_cpu: som), but the MLP on CPU
  (mlp_cpu in `fx_flagx_cpu`; 2026-12-11, user: the GPU was barely used, small model and batches, and the admin
  flagged the TinyGPU jobs). All on Woody 4 cores `icx`; times compare with step 8 except the MLP (step 8: GPU). One array task =
  runner × dataset × split × transformation, running 3 seeds × 3 scalings = 9 atoms (seeds are replicates of a
  condition and belong into one task; the scalings of a seed share the training data, loaded once per task and seed).
  Considered and rejected: one atom per task (27,900 tasks; sklearn_cpu 13,950 > MaxArraySize 10,000; per-task
  overhead larger than many fits); one task per runner × dataset × split × seed with all 48 arms (shares the
  training data across all arms, but up to 48 atoms per task can exceed 24 h, needs the step-8 time-left / resubmit
  logic, and one crash costs many atoms).
  22,500 atoms in 2,500 tasks (sklearn_cpu 1,250, flagx_cpu 625, mlp_cpu 625).
- **Eval compatibility:** manifest `method` = variant `<runner>__<pp_id>` (e.g. `rf__asinh-cf150__zscore`), `runner`
  separate, `train_downsampling` = null → `benchmark.atom_paths` and `benchmark_eval.py` work unchanged (checked on
  the smoke run). For the later eval: `eval_helpers.cap_hit` keys on the method name (variants get None, map to
  `runner`); `pairwise_deltas.csv` over all variants is large (only within-runner comparisons to the default arm are
  of interest); the arm columns (`pp_id`, `trafo_id`, `trafo_param`, `scaling`, `is_default`) are in the manifest.

## Open
- Grid values and `STABLE` (True: minimal cell with the stability rule, the step-8 primary variant) set 2026-12-07.
- No pilot (user, 2026-12-15): the full run is started directly; the `pilot` command was removed.

## Eval (`preprocessing_ablation_eval.py`, decided 2026-12-04 with the user)
- **Part A:** the tables of `benchmark_eval.py` via `benchmark_eval.main(..., pairwise=False)` (method = variant
  `<runner>__<pp_id>`; arm columns passed through to `atoms.csv`; `cap_hit` by `runner`). `pairwise_deltas.csv` is
  skipped (~160 variants per dataset, ~13k pairs).
- **Part B, `arm_deltas.csv`:** every arm vs the default arm (`is_default`) per runner × dataset × metric (F1 /
  precision / recall; macro, binary = label 1). Paired Δ per test sample (seed means, samples predicted by both arms);
  95 % percentile CI from a **cluster bootstrap over patients** (donors for Imstat; as the step-8 eval), 10,000
  resamples, one resample matrix per dataset shared by all runners, arms and metrics; decisions superior /
  non-inferior / equivalent / inferior (CI entirely below −δ) at `config.DELTA` with one-sided bootstrap p-values;
  **no multiplicity correction** (38–41 arms per runner × dataset; Holm from the stored p-values if significance is
  claimed). Incomplete arms (failed / missing atoms) use the available pairs; `complete` flags them.
- **Part C, `arm_summary.csv`:** per runner × dataset × metric: default score, best arm by mean Δ (optimistic: selected
  on the same data), worst arm, counts of the decisions.
- Considered: arm vs default + factor effects (scaling within transformation, transformation within scaling), arm vs
  best arm; test-sample bootstrap (too narrow with several samples per patient).
