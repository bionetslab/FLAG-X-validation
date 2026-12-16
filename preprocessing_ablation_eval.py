"""
Evaluation of the preprocessing ablation (PLAN.md step 9, D3; preprocessing_ablation.py,
working_notes/preprocessing_ablation_plan.md, section "Eval"): the tables of the main benchmark eval on the ablation
atoms, plus the paired comparison of every preprocessing arm with the default input (main benchmark) per method x
dataset.

Env: fx_plot (pandas).

Usage:
    python preprocessing_ablation_eval.py [--in DIR] [--out DIR]
        --in: preprocessing_ablation.py output root (default results/preprocessing_ablation)
        --out: output directory (default results/preprocessing_ablation_eval)

Part A (benchmark_eval.main, pairwise=False): atoms.csv, scores/<dataset>.csv, failures.csv, populations/<dataset>.csv,
population_agreement.csv, fold_seed_scores.csv, fold_seed_variability.csv, resources.csv, all columns as in
benchmark_eval.py. method = the variant <runner>__<pp_id> (e.g. rf__asinh-cf150__zscore); atoms.csv also has the
manifest columns runner, n_samples, n_events, cell_source, stable, pp_id, trafo_id, trafo, trafo_param, scaling,
is_default.
pairwise_deltas.csv is not written (all pairs of ~160 variants per dataset; Part B compares each arm with the default).

Part B: arm_deltas.csv, one row per runner x dataset x metric x arm (all arms except the default; runners in the order
of config.PLOT_METHODS, arms in manifest order):
    runner, dataset, metric (f1 / prec / rec), average ('macro': NaN-mean over the classes; 'binary': label 1, as
    benchmark_eval.sample_metric), pp_id, trafo_id, trafo, trafo_param, scaling, default_pp_id,
    n_test (test samples predicted by the arm and the default), n_test_total (test samples of the dataset),
    n_patients (patients with at least one such sample), complete (all atoms of both arms ok),
    mean_score / mean_default (mean sample score of the arm / the default over the paired samples),
    mean_d (mean of the per-sample deltas d = arm - default; sample score = mean over the seeds that predicted the
    sample, as plot_benchmark.py / benchmark_eval.pairwise_table), sd_d (ddof 1), median_d, q1_d, q3_d,
    ci_low / ci_high (95 % percentile CI of mean_d from a cluster bootstrap over patients, donors for Imstat: N_BOOT
    resamples of the patients with replacement, mean_d of a resample = sum of d over the drawn patients' samples /
    their number; one resample matrix per dataset, shared by all runners, arms and metrics, seed
    derive_seed('ppa_eval', dataset)),
    margin (config.DELTA), superior (strict superiority: ci_low > 0), p_superior (H0: mean d <= 0), superior_delta
    (relevant superiority: ci_low > margin, better than the default by more than the margin), p_superior_delta
    (H0: mean d <= margin), noninferior (ci_low > -margin),
    p_noninferior (H0: mean d <= -margin), equivalent (TOST: -margin < ci_low and ci_high < margin), p_equivalent
    (the larger of the two one-sided p-values), inferior (ci_high < -margin: worse than the default by more than the
    margin), p_inferior (H0: mean d >= -margin). One-sided bootstrap p-values as benchmark_eval.boot_p; each decision
    corresponds to p < 0.025. No multiplicity correction (38-41 arms per runner x dataset x metric; apply Holm to the
    p-values if significance is claimed). Decisions are empty where the CI is NaN (fewer than 2 paired samples).

Part C: arm_summary.csv, one row per runner x dataset x metric (descriptive):
    runner, dataset, metric, average, default_pp_id, default_score (mean sample score of the default over all test
    samples it predicted), default_complete, n_arms (arms compared), n_complete (of them complete),
    best_pp_id / best_d / best_ci_low / best_ci_high (arm with the largest mean_d; the default itself if no arm has
    mean_d > 0, then best_d = 0 and no CI; selected on the same data, so best_d is optimistic), worst_pp_id / worst_d,
    n_superior, n_superior_delta, n_equivalent, n_noninferior, n_inferior (counts of the decisions of Part B).

Each part is skipped if its outputs exist (OVERWRITE; Part A: benchmark_eval.OVERWRITE).
"""

import argparse
import os

import numpy as np
import pandas as pd

import benchmark_eval
import config
from validation.core.seeding import derive_seed
from validation.eval_helpers import write_csv

IN_DIR = os.path.join(config.RESULTS, 'preprocessing_ablation')
OUT_DIR = os.path.join(config.RESULTS, 'preprocessing_ablation_eval')
OVERWRITE = False

N_BOOT = 10000
CI_LEVEL = 0.95
METRICS = benchmark_eval.METRICS  # f1, prec, rec
ARM_COLS = ['pp_id', 'trafo_id', 'trafo', 'trafo_param', 'scaling']
ID_COL = 'pp_id'  # Arm id of the default / best / worst columns (default_<ID_COL>, ...)
SEED_KEY = 'ppa_eval'  # Prefix of the bootstrap seed (derive_seed(SEED_KEY, dataset))
# ARM_COLS, ID_COL and SEED_KEY are the defaults of the functions below; class_imbalance_ablation_eval.py passes its own.


def done(*paths):
    return not OVERWRITE and all(os.path.exists(p) for p in paths)


# ---------------------------------------------------------------------------------------------------------------
# Part B: every arm vs the default
# ---------------------------------------------------------------------------------------------------------------

def variant_table(manifest, arm_cols=ARM_COLS):
    """One row per method variant x dataset: runner, arm columns, is_default (from the manifest)."""
    v = pd.DataFrame(manifest)[['method', 'dataset', 'runner', 'is_default'] + arm_cols].drop_duplicates()
    v['is_default'] = v['is_default'] == 'True'
    if v.duplicated(['method', 'dataset']).any():
        raise ValueError('a method variant has several arms')
    # Runner order of the figures (config.PLOT_METHODS), arms in manifest order
    order = dict((m, i) for i, m in enumerate(config.PLOT_METHODS))
    v['_order'] = v['runner'].map(lambda r: order.get(r, len(order)))
    return v.sort_values('_order', kind='mergesort').drop(columns='_order')


def boot_counts(dataset, groups, seed_key=SEED_KEY):
    """N_BOOT x G matrix: how often each patient is drawn in each resample (G draws with replacement)."""
    rng = np.random.default_rng(derive_seed(seed_key, dataset))
    g = len(groups)
    idx = rng.integers(0, g, size=(N_BOOT, g))
    counts = np.zeros((N_BOOT, g))
    np.add.at(counts, (np.repeat(np.arange(N_BOOT), g), idx.ravel()), 1)
    return counts


def arm_delta_table(dataset, scores, variants, atoms, arm_cols=ARM_COLS, id_col=ID_COL, seed_key=SEED_KEY):
    """
    Paired deltas arm - default per runner x metric x arm for one dataset (columns: module docstring).

    Args:
        dataset (str): Dataset name.
        scores (pd.DataFrame): Score table of the dataset (Part A, scores/<dataset>.csv).
        variants (pd.DataFrame): variant_table rows of the dataset.
        atoms (pd.DataFrame): atoms.csv (Part A).
        arm_cols, id_col, seed_key: arm columns, arm id column, bootstrap seed key (module constants by default).
    """
    split_csv = pd.read_csv(os.path.join(config.DATA_SPLITS, dataset + '.csv'), dtype={'patient_id': str})
    patient = split_csv.set_index('sample')['patient_id']
    ok = atoms[atoms['dataset'] == dataset].groupby('method')['atom_status'].apply(lambda s: bool((s == 'ok').all()))
    q = [100 * (1 - CI_LEVEL) / 2, 100 * (1 + CI_LEVEL) / 2]
    margin = config.DELTA
    rows = []
    for metric in METRICS:
        sample, average = benchmark_eval.sample_metric(scores, metric)
        # Seed mean per variant x test sample (over the seeds that predicted it); rows: test samples, columns: variants
        wide = sample.groupby([scores['method'], scores['sample']]).mean().unstack('method')
        groups = sorted(patient.loc[wide.index].unique())
        counts = boot_counts(dataset, groups, seed_key)  # Same resamples for every runner, arm and metric
        onehot = np.zeros((len(groups), len(wide)))  # patients x samples
        onehot[[groups.index(p) for p in patient.loc[wide.index]], np.arange(len(wide))] = 1
        for runner, vr in variants.groupby('runner', sort=False):
            default = vr.loc[vr['is_default'], 'method']
            if len(default) != 1:
                raise ValueError('{} x {}: {} default arms'.format(runner, dataset, len(default)))
            default = default.iloc[0]
            arms = vr[~vr['is_default']]
            dcol = wide[default].to_numpy() if default in wide else np.full(len(wide), np.nan)
            a = np.column_stack([wide[m].to_numpy() if m in wide else np.full(len(wide), np.nan)
                                 for m in arms['method']])  # samples x arms
            d = a - dcol[:, None]
            valid = ~np.isnan(d)
            d0 = np.where(valid, d, 0.0)
            with np.errstate(invalid='ignore', divide='ignore'):
                boot_n = counts @ (onehot @ valid.astype(float))  # N_BOOT x arms
                boot = np.where(boot_n > 0, counts @ (onehot @ d0) / boot_n, np.nan)
            for j, (_, arm) in enumerate(arms.iterrows()):
                dj = d[valid[:, j], j]
                n = len(dj)
                row = dict(runner=runner, dataset=dataset, metric=metric, average=average,
                           n_test=n, n_test_total=len(wide),
                           n_patients=int(np.unique(patient.loc[wide.index[valid[:, j]]]).size),
                           complete=bool(ok.get(arm['method'], False) and ok.get(default, False)))
                row['default_' + id_col] = vr.loc[vr['is_default'], id_col].iloc[0]
                row.update(dict((c, arm[c]) for c in arm_cols))
                if n >= 2:
                    b = boot[:, j]
                    b = b[~np.isnan(b)]
                    lo, hi = np.percentile(b, q)
                    q1, med, q3 = np.percentile(dj, [25, 50, 75])
                    row.update(mean_score=float(a[valid[:, j], j].mean()), mean_default=float(dcol[valid[:, j]].mean()),
                               mean_d=float(dj.mean()), sd_d=float(dj.std(ddof=1)), median_d=float(med),
                               q1_d=float(q1), q3_d=float(q3), ci_low=float(lo), ci_high=float(hi),
                               p_superior=benchmark_eval.boot_p(b, 0, 'le'),
                               p_superior_delta=benchmark_eval.boot_p(b, margin, 'le'),
                               p_noninferior=benchmark_eval.boot_p(b, -margin, 'le'),
                               p_equivalent=max(benchmark_eval.boot_p(b, -margin, 'le'),
                                                benchmark_eval.boot_p(b, margin, 'ge')),
                               p_inferior=benchmark_eval.boot_p(b, -margin, 'ge'))
                rows.append(row)
    cols = (['runner', 'dataset', 'metric', 'average'] + arm_cols
            + ['default_' + id_col, 'n_test', 'n_test_total', 'n_patients', 'complete', 'mean_score', 'mean_default',
               'mean_d', 'sd_d', 'median_d', 'q1_d', 'q3_d', 'ci_low', 'ci_high'])
    t = pd.DataFrame(rows)
    p_cols = ['p_superior', 'p_superior_delta', 'p_noninferior', 'p_equivalent', 'p_inferior']
    for c in cols + p_cols:
        if c not in t:
            t[c] = np.nan
    t = t[cols].join(t[p_cols])
    valid = t['ci_low'].notna()
    t['margin'] = margin
    decisions = [('superior', t['ci_low'] > 0), ('superior_delta', t['ci_low'] > margin),
                 ('noninferior', t['ci_low'] > -margin),
                 ('equivalent', (t['ci_low'] > -margin) & (t['ci_high'] < margin)),
                 ('inferior', t['ci_high'] < -margin)]
    out = t[cols + ['margin']].copy()
    for name, dec in decisions:  # Each decision followed by its p-value
        out[name] = dec.where(valid)
        out['p_' + name] = t['p_' + name]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Part C: summary per runner x dataset x metric
# ---------------------------------------------------------------------------------------------------------------

def default_scores(dataset, scores, variants, atoms):
    """{(runner, metric): (default score over all test samples it predicted, default complete)}."""
    out = {}
    ok = atoms[atoms['dataset'] == dataset].groupby('method')['atom_status'].apply(lambda s: bool((s == 'ok').all()))
    for metric in METRICS:
        sample, _ = benchmark_eval.sample_metric(scores, metric)
        seed_mean = sample.groupby([scores['method'], scores['sample']]).mean()
        for _, v in variants[variants['is_default']].iterrows():
            s = seed_mean.loc[v['method']] if v['method'] in seed_mean.index.get_level_values(0) else pd.Series([])
            out[(v['runner'], metric)] = (float(s.mean()) if s.notna().any() else np.nan,
                                          bool(ok.get(v['method'], False)))
    return out


def summary_table(deltas, defaults, id_col=ID_COL):
    """One row per runner x dataset x metric (columns: module docstring; <id_col> = ID_COL by default)."""
    rows = []
    for (runner, dataset, metric), g in deltas.groupby(['runner', 'dataset', 'metric'], sort=False):
        score, complete = defaults[(runner, dataset, metric)]
        row = dict(runner=runner, dataset=dataset, metric=metric, average=g['average'].iloc[0],
                   default_score=score, default_complete=complete,
                   n_arms=len(g), n_complete=int(g['complete'].sum()))
        row['default_' + id_col] = g['default_' + id_col].iloc[0]
        has = g[g['mean_d'].notna()]
        if len(has) and has['mean_d'].max() > 0:
            best = has.loc[has['mean_d'].idxmax()]
            row.update([('best_' + id_col, best[id_col])])
            row.update(best_d=best['mean_d'], best_ci_low=best['ci_low'],
                       best_ci_high=best['ci_high'])
        else:
            row['best_' + id_col] = row['default_' + id_col]
            row.update(best_d=0.0, best_ci_low=np.nan, best_ci_high=np.nan)
        if len(has):
            worst = has.loc[has['mean_d'].idxmin()]
            row.update([('worst_' + id_col, worst[id_col]), ('worst_d', worst['mean_d'])])
        for name in ['superior', 'superior_delta', 'equivalent', 'noninferior', 'inferior']:
            row['n_' + name] = int((g[name] == True).sum())  # noqa: E712 (NaN-safe)
        rows.append(row)
    cols = ['runner', 'dataset', 'metric', 'average', 'default_' + id_col, 'default_score', 'default_complete', 'n_arms',
            'n_complete', 'best_' + id_col, 'best_d', 'best_ci_low', 'best_ci_high', 'worst_' + id_col, 'worst_d',
            'n_superior', 'n_superior_delta', 'n_equivalent', 'n_noninferior', 'n_inferior']
    t = pd.DataFrame(rows)
    for c in cols:
        if c not in t:
            t[c] = np.nan
    return t[cols]


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------

def main(in_dir, out_dir):
    # --- Part A: the tables of the main benchmark eval (without pairwise_deltas.csv)
    benchmark_eval.main(in_dir, out_dir, pairwise=False)

    manifest = benchmark_eval.load_manifest(in_dir)
    variants = variant_table(manifest)
    atoms = pd.read_csv(os.path.join(out_dir, 'atoms.csv'), keep_default_na=False, na_values=[''])
    datasets = [d for d in config.DATASETS if d in set(variants['dataset'])]

    # --- Part B: every arm vs the default
    p_delta = os.path.join(out_dir, 'arm_deltas.csv')
    p_sum = os.path.join(out_dir, 'arm_summary.csv')
    if done(p_delta, p_sum):
        print('arm deltas / summary: exist')
        return
    deltas, defaults = [], {}
    for dataset in datasets:
        scores = pd.read_csv(os.path.join(out_dir, 'scores', dataset + '.csv'))
        v = variants[variants['dataset'] == dataset]
        deltas.append(arm_delta_table(dataset, scores, v, atoms))
        for (runner, metric), val in default_scores(dataset, scores, v, atoms).items():
            defaults[(runner, dataset, metric)] = val
        print('arm deltas {}: {} rows'.format(dataset, len(deltas[-1])))
    deltas = pd.concat(deltas, ignore_index=True)
    write_csv(deltas, p_delta)
    print('arm deltas:', p_delta)

    # --- Part C: summary
    write_csv(summary_table(deltas, defaults), p_sum)
    print('arm summary:', p_sum)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR,
                        help='preprocessing_ablation output root (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='output directory (default: %(default)s)')
    args = parser.parse_args()
    main(os.path.abspath(args.in_dir), os.path.abspath(args.out))
