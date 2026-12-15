# Class imbalance ablation (PLAN.md step 9; reviewer comments R1.4, R4.m4)

Script: `class_imbalance_ablation.py` (run only; eval later, `class_imbalance_ablation_eval.py`). SLURM:
`slurm_scripts/cia_<array>.sh`. Mirrors `preprocessing_ablation.py`. Status: implemented (2026-12-11), smoke-tested; not run.

## Question
R1.4 (SOM underperforms on extremely imbalanced, hard-to-gate minority classes; were class-weighted training,
oversampling (SMOTE) or decision threshold adjustment considered?) and R4.m4 (class imbalance is the main failure
mode; no mitigation (class weights, resampling, focal loss) tested; a short ablation would strengthen the work). A minor
comment: keep the ablation simple.

## Arms (decided 2026-12-11 with the user)
Notation per atom (training set of the atom): π_k = n_k / n (training class share), target share
q_k(α) = π_k^α / Σ_j π_j^α (α = 0: uniform 1/K = full balancing; α = 1: q = π, no change).

| arm | what | RF | HGB | MLP | SOM | fit |
|---|---|---|---|---|---|---|
| `none` | default (as steps 7 / 8) | ✓ | ✓ | ✓ | ✓ | own |
| `prior` | threshold adjustment: argmax of p_k · q_k / π_k on the `none` model | ✓ | ✓ | ✓ | ✓ | the `none` fit |
| `balanced` | resampling to t_k = n · q_k events per class, same total n | ✓ | ✓ | ✓ | ✓ | own |
| `weighted` | class weights w_k = q_k / π_k | ✓ | ✓ | ✓ | – | own |

- **α:** `ALPHAS = [0.0, 0.5]` (full balancing, user 2026-12-11; partial balancing α = 0.5 added, user 2026-12-15). α is a parameter of `prior`, `balanced` and `weighted`, not of `none`.
- **`weighted`, α = 0:** w_k = n / (K · n_k) = sklearn `class_weight='balanced'` (equal total weight n / K per class,
  weights sum to n; importance weights from the training prior to the uniform prior; in expectation the same as
  `balanced`). RF / HGB get `class_weight={label: w_k}` (native); the MLP runner (`validation/runners/mlp.py`) is
  extended to accept such a dict besides `'balanced'` (→ `loss_params={'weight': tensor}` of flagx's
  `CrossEntropyLoss`, class order = sorted labels). SOM: no weighting option in flagx (majority vote per unit);
  `prior` is exactly a class-weighted vote per unit for the SOM.
- **`balanced`:** per class t_k = n · q_k, rounded so that Σ t_k = n (largest remainder). t_k > n_k: drawn uniformly
  at random **with** replacement; t_k ≤ n_k: uniformly at random **without** replacement (user: simple, no tiling).
  The resampled set is shuffled (resampling seed). `sample_ids` follow the events.
- **`prior`:** p from `predict_proba` (SOM: class distribution of the BMU; abstentions (-1) stay -1); columns =
  the model's classes. No extra fit: the task fits the `none` model once per seed and writes `none` and every missing
  `prior_*` atom from it.
- **Not run (discussed in the text only):** SMOTE (synthetic events between minority events can fall between
  populations; neighbour search on millions of events), focal loss (MLP only).
- **Duplication at α = 0** (0.04 minimal cells, medians over splits × trials, from `train_class_counts/`): binary
  datasets (BLAST110, LT1b / LT2b) rarest class ×3–8; Imstat ×13 (worst ×250, SOM up to ×3,750); LT1 / LT2 ×25–45
  (SOM ×85–95); Flowcyt ×850–1,600 (up to ×5,000). Weighting has the same strength (weights of the same size). Recorded
  per atom (below) for the eval.

## Design
- **Methods:** RF, HGB, FLAG-X MLP, FLAG-X SOM (the step-8 methods with minimal cells). LogReg / LDA-sklearn (listed in
  PLAN.md) dropped: no step-8 minimal cell, full data infeasible (user, 2026-12-11; as the preprocessing ablation).
- **Training data:** pooled step-8 minimal cell at δ = 0.04 (`MINIMAL_DELTA = config.DELTA_LENIENT`,
  `minimal_configs.json`, `STABLE`; manifest column `delta`); no cell → all data (`fallback_all`). Fresh draw, own seed
  key `class_imbalance_ablation`: sample order `derive_seed(KEY, dataset, split, seed)`, per sample the step-8
  stratified event order, join `derive_seed(KEY, dataset, split, seed, ns, ne, 'join')`. Identical for all arms of a
  dataset × split × seed (and across methods with the same cell). Resampling of `balanced`:
  `derive_seed(KEY, dataset, split, seed, ns, ne, 'resample', alpha)`.
- **Model seed:** `derive_seed('benchmark', runner, dataset, split, seed)` = step 7, the same for all arms.
- **Hyperparameters:** as step 8 (`tdr.frozen_params`: Imstat per outer split, others consensus, SOM 100 epochs), tuned
  without class weighting; the arm only adds `class_weight` (weighted) or changes the training data (balanced).
- **Atom** = runner × arm × dataset × outer split × seed (3 seeds, the step-7 model seeds). Test samples in full,
  counts per test sample + resources; no predictions (counts suffice for the `benchmark_eval.py` tables).
- **Atom JSON extras:** `arm`, `alpha`, per class: n_k, π_k, q_k, w_k (weighted), t_k, duplication factor t_k / n_k
  and number of distinct events drawn (balanced).
- **Manifest:** `method` = variant `<runner>__<arm>`: `none`, `prior_alpha<α>`, `balanced_alpha<α>`,
  `weighted_alpha<α>` (α as `repr(float(α))`: `0.0`, `0.5`), e.g. `rf__balanced_alpha0.0`; columns `runner`, `arm`,
  `alpha`, `is_default` (`none`), `train_downsampling` = null → `benchmark.atom_paths` and `benchmark_eval.py` work
  unchanged; results in `atoms/<variant>/<dataset>/split_<i>_seed_<r>.json` etc.
- **Tasks:** one SLURM task = runner × dataset × split (all seeds and arms; the arms of a seed share the training
  data, loaded once). α = 0 and 0.5: 21 atoms / 15 fits per task (RF, HGB, MLP), 15 atoms / 9 fits (SOM); 200 tasks,
  3,900 atoms, 2,700 fits (α = 0 alone: 2,250 / 1,650). Arrays (all Woody 4 cores `icx`, 24 h): `sklearn_cpu` (rf, hgb; `fx_sklearn`) 100 tasks,
  `flagx_cpu` (som) 50, `mlp_cpu` (mlp; `fx_flagx_cpu`) 50.
- **Commands:** `manifest` / `run <array> [task|all] [--smoke]` / `missing` / `status`, as the
  preprocessing ablation (no `atom`: atoms of one fit group are written together); outputs
  `results/class_imbalance_ablation/`.
- **Code:** helpers imported from `preprocessing_ablation.py` where they fit (sample order, training data, task
  grouping); own grid, manifest, `run_atom` / task loop, status.

## Rerun with another α
Add the value to `ALPHAS` and rewrite the manifest: the task index stays runner × dataset × split (new arms only add
rows to existing tasks), the variant names carry α (`…_alpha0.5`), so nothing clashes; `none` is shared by all α
(not rerun). Resubmit all tasks: finished atoms are skipped; a task refits `none` (same seed and data, its atom is not
rewritten) only if a `prior_*` atom of that seed is missing. `manifest` checks that the rows of existing variants are
unchanged.

## Limitations (to state with the results)
- Parameters tuned without class weighting / resampling.
- The minimal cell was selected because the `none` arm reaches the full-data baseline there (favours `none` slightly;
  `working_notes/statistics.md`, 4b).
- Early stopping (all tuned MLP configs and HGB use an internal 10 % validation split): in `balanced` the split is
  drawn after resampling, so duplicates of minority training events also appear in the validation set (optimistic
  validation loss for these classes, possibly later stopping). In `weighted` the validation loss is weighted. Accepted.
- At α = 0 duplication is extreme for the rarest classes (Flowcyt, LT, Imstat); this is a property of full balancing
  on these data, not of the implementation.

## Eval (`class_imbalance_ablation_eval.py`, implemented 2026-12-15)
- Part A: `benchmark_eval.main(..., pairwise=False)` (arm columns in `atoms.csv`).
- Part B: every arm vs `none` per runner × dataset × metric (F1 / precision / recall; macro, binary = label 1): paired
  Δ per test sample (seed means), 95 % patient cluster bootstrap CI (10,000), decisions at `config.DELTA`; reuse
  `preprocessing_ablation_eval.arm_delta_table` (arm vs `is_default`) → `arm_deltas.csv`.
- Part C: `arm_summary.csv` (default score, best / worst arm, decision counts), as the preprocessing ablation.
- No per-class Δ (user, 2026-12-15).

## Open
- No pilot (user, 2026-12-15): the full run is started directly.
