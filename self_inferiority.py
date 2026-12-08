"""
Self-inferiority of the full-data benchmark (step 7 seeds): a check of the margin config.DELTA against the retraining
noise. For every stochastic method x dataset, each model seed is compared with every other seed of the same method
(same data, same splits, same parameters; only the model seed differs), as a paired per-test-sample difference with a
patient cluster bootstrap CI (as the pairwise method comparison of benchmark_eval.py, Part 7). A margin below the
retraining noise would call a model inferior to its own retrained copy; the smallest ci_low over the ordered seed pairs
(per method and over methods) is therefore a lower reference for delta.

Env: fx_plot (pandas).

Usage:
    python self_inferiority.py [--in DIR] [--out DIR]
        --in: step-7 eval output (default results/benchmark_eval; reads scores/<dataset>.csv)
        --out: output directory (default results/self_inferiority)

Sample score: as benchmark_eval.py (sample_metric): macro F1 (NaN-mean of f1_<l>) for multi-class datasets, F1 of
label 1 for the binary ones; one value per atom x test sample (single seed, no seed mean). Methods with fewer than 2
seeds (deterministic methods) are skipped.

Outputs (<out> = results/self_inferiority by default):
    ci.csv  one row per method x dataset x ordered seed pair (seed_a, seed_b), seed_a != seed_b (3 seeds: 6 rows):
            dataset, average ('macro' / 'binary'), method, seed_a, seed_b, n_samples (test samples predicted by both
            seeds, folds pooled), n_total (test samples of the dataset), n_patients, mean_delta (mean over the test
            samples of d = score(seed_a) - score(seed_b)), sd_delta, median_delta, q1_delta, q3_delta, ci_low /
            ci_high (95 % percentile CI of mean_delta from a cluster bootstrap over patients (donors for Imstat):
            N_BOOT resamples of the patients of the paired samples with replacement, patient_id from the split CSV).
            The two orders of a pair share their bootstrap resamples, so the row (b, a) mirrors (a, b):
            mean_delta -> -mean_delta, [ci_low, ci_high] -> [-ci_high, -ci_low].
    summary.csv  per method x dataset, from ci.csv (pairs with a CI): method, dataset, n_pairs (unordered seed
            pairs), min_ci_low (smallest ci_low over the ordered pairs: every pair is non-inferior in both orders
            for any delta > -min_ci_low; the main result; its pair: ci.csv), n_pass (unordered pairs non-inferior in
            both orders at config.DELTA, i.e. their CI lies inside +-delta: ci_low > -delta and ci_high < delta),
            pass_rate (n_pass / n_pairs), all_pass (n_pass == n_pairs).
    summary_methods.csv  summary.csv aggregated over the datasets, per method: method, n_datasets, n_pairs (sum),
            min_ci_low (min over the datasets), n_datasets_pass (datasets with all_pass), n_pass (sum), pass_rate
            (n_pass / n_pairs).
Each part is skipped if its output exists (OVERWRITE = False); the next part then reads it back.
"""

import argparse
import itertools
import os

import numpy as np
import pandas as pd

import config
from benchmark_eval import sample_metric
from validation.core.seeding import derive_seed
from validation.eval_helpers import write_csv

IN_DIR = os.path.join(config.RESULTS, 'benchmark_eval')
OUT_DIR = os.path.join(config.RESULTS, 'self_inferiority')
OVERWRITE = False

METRIC = 'f1'  # Score of the margin: macro F1 / F1 of label 1 (as benchmark_eval.py and the step-8 eval)
N_BOOT = 10000  # Bootstrap resamples for the CI of the mean paired delta (as benchmark_eval.py)

COLUMNS = ['dataset', 'average', 'method', 'seed_a', 'seed_b', 'n_samples', 'n_total', 'n_patients', 'mean_delta',
           'sd_delta', 'median_delta', 'q1_delta', 'q3_delta', 'ci_low', 'ci_high']


def ci_table(dataset, scores):
    """Ordered seed pairs of every method with at least 2 seeds (columns: module docstring)."""
    patient = pd.read_csv(os.path.join(config.DATA_SPLITS, dataset + '.csv'),
                          dtype={'patient_id': str}).set_index('sample')['patient_id']
    sample, average = sample_metric(scores, METRIC)
    rows = []
    for method in sorted(scores['method'].unique()):
        m = scores['method'] == method
        wide = sample[m].groupby([scores.loc[m, 'split'], scores.loc[m, 'sample'],
                                  scores.loc[m, 'seed']]).mean().unstack('seed')  # Rows: split x sample
        seeds = sorted(wide.columns)
        if len(seeds) < 2:
            continue
        pat = patient.loc[wide.index.get_level_values('sample')].to_numpy()
        for a, b in itertools.combinations(seeds, 2):
            d = (wide[a] - wide[b]).to_numpy()
            keep = ~np.isnan(d)  # Samples predicted by both seeds
            d, p = d[keep], pat[keep]
            base = dict(dataset=dataset, average=average, method=method, n_samples=len(d), n_total=len(wide),
                        n_patients=len(set(p)))
            if len(d) < 2:
                st = dict.fromkeys(['mean_delta', 'sd_delta', 'median_delta', 'q1_delta', 'q3_delta', 'ci_low',
                                    'ci_high'], np.nan)
            else:
                # Cluster bootstrap over patients, numbered in the order of their first paired sample
                groups = list(pd.unique(p))
                gi = np.array([groups.index(x) for x in p])
                sums = np.bincount(gi, weights=d, minlength=len(groups))
                ns = np.bincount(gi, minlength=len(groups)).astype(float)
                rng = np.random.default_rng(derive_seed('self_inferiority', dataset, METRIC, method, a, b))
                idx = rng.integers(0, len(groups), size=(N_BOOT, len(groups)))
                boot = sums[idx].sum(axis=1) / ns[idx].sum(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                q1, med, q3 = np.percentile(d, [25, 50, 75])
                st = dict(mean_delta=float(d.mean()), sd_delta=float(d.std(ddof=1)), median_delta=float(med),
                          q1_delta=float(q1), q3_delta=float(q3), ci_low=float(lo), ci_high=float(hi))
            rows.append(dict(base, seed_a=a, seed_b=b, **st))
            rows.append(dict(base, seed_a=b, seed_b=a, mean_delta=-st['mean_delta'], sd_delta=st['sd_delta'],
                             median_delta=-st['median_delta'], q1_delta=-st['q3_delta'], q3_delta=-st['q1_delta'],
                             ci_low=-st['ci_high'], ci_high=-st['ci_low']))
    return pd.DataFrame(rows, columns=COLUMNS)


def summary_table(ci):
    """Summary of the seed pairs per method x dataset (columns: module docstring)."""
    rows = []
    for (method, dataset), o in ci.dropna(subset=['ci_low']).groupby(['method', 'dataset'], sort=False):
        t = o[o['seed_a'] < o['seed_b']]  # Unordered pairs; the reversed order mirrors the CI
        n_pass = int(((t['ci_low'] > -config.DELTA) & (t['ci_high'] < config.DELTA)).sum())
        rows.append(dict(method=method, dataset=dataset, n_pairs=len(t), min_ci_low=float(o['ci_low'].min()),
                         n_pass=n_pass, pass_rate=n_pass / float(len(t)), all_pass=n_pass == len(t)))
    return pd.DataFrame(rows)


def method_table(summary):
    """summary.csv aggregated over the datasets, per method (columns: module docstring)."""
    g = summary.groupby('method', sort=False)
    t = g.agg(n_datasets=('dataset', 'size'), n_pairs=('n_pairs', 'sum'), min_ci_low=('min_ci_low', 'min'),
              n_datasets_pass=('all_pass', 'sum'), n_pass=('n_pass', 'sum')).reset_index()
    t['pass_rate'] = t['n_pass'] / t['n_pairs'].astype(float)
    return t


def sort_table(t):
    """Methods in plot order (config.PLOT_METHODS), datasets in run order (config.DATASETS)."""
    methods = [m for m in config.PLOT_METHODS if m in set(t['method'])] + sorted(set(t['method']) -
                                                                                 set(config.PLOT_METHODS))
    t = t.assign(method=pd.Categorical(t['method'], methods),
                 dataset=pd.Categorical(t['dataset'], [d for d in config.DATASETS if d in set(t['dataset'])]))
    t = t.sort_values(['method', 'dataset', 'seed_a', 'seed_b'])
    return t.assign(method=t['method'].astype(str), dataset=t['dataset'].astype(str))


def main(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # --- Part 1: CI table of the ordered seed pairs
    p_ci = os.path.join(out_dir, 'ci.csv')
    if not OVERWRITE and os.path.exists(p_ci):
        ci = pd.read_csv(p_ci)
    else:
        tables = []
        for dataset in config.DATASETS:
            p = os.path.join(in_dir, 'scores', dataset + '.csv')
            if not os.path.exists(p):
                continue
            t = ci_table(dataset, pd.read_csv(p, low_memory=False))
            tables.append(t)
            print('{}: {} ordered pairs'.format(dataset, len(t)))
        ci = sort_table(pd.concat(tables, ignore_index=True))
        write_csv(ci, p_ci)
    print('ci:', p_ci)

    # --- Part 2: summary per method x dataset
    p_sum = os.path.join(out_dir, 'summary.csv')
    if not OVERWRITE and os.path.exists(p_sum):
        summary = pd.read_csv(p_sum)
    else:
        summary = summary_table(ci)
        write_csv(summary, p_sum)
    print('summary:', p_sum)

    # --- Part 3: summary per method (over the datasets)
    p_met = os.path.join(out_dir, 'summary_methods.csv')
    if not OVERWRITE and os.path.exists(p_met):
        methods = pd.read_csv(p_met)
    else:
        methods = method_table(summary)
        write_csv(methods, p_met)
    print('summary per method:', p_met)
    print(methods.round(4).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR, help='step-7 eval output (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='output directory (default: %(default)s)')
    args = parser.parse_args()
    main(os.path.abspath(args.in_dir), os.path.abspath(args.out))
