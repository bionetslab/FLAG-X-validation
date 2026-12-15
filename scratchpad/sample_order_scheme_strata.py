"""
Why is round robin worse than random on BLAST110 and better on LT? Per test-sample stratum: mean score over all
predicted test samples and trials of a scheme (macro F1, binary datasets F1 of label 1), round robin - random, per
margin x dataset x method x stratum. Descriptive, no CI. Findings in working_notes/sample_order_robustness_analysis.md.

    scheme_strata.csv  delta, dataset, runner, stratum, n_test_samples (samples of the stratum in the dataset),
                       random, round_robin (mean score), diff (round_robin - random)

Env: fx_plot (envs/plot.yml)

Usage:
    python scratchpad/sample_order_scheme_strata.py
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ROOT, RESULTS, DATA_CURATED  # noqa: E402

IN_DIR = os.path.join(RESULTS, 'sample_order_robustness_eval')
OUT_DIR = os.path.join(ROOT, 'scratchpad', 'results', 'sample_order_robustness_drivers')
OVERWRITE = True

DELTAS = ['0.02', '0.04']
# As sample_order_robustness.STRATA (datasets with round robin)
STRATA = {'imstat': 'lysis', 'lt1': 'subtype', 'lt2': 'subtype', 'lt1b': 'subtype', 'lt2b': 'subtype',
          'blast110_p1': 'sample_type', 'blast110_p2': 'sample_type', 'blast110_p3': 'sample_type',
          'blast110_p4': 'sample_type'}


def read_scores(delta, dataset):
    path = os.path.join(IN_DIR, 'delta_' + delta, 'scores', dataset + '.csv')
    return pd.read_csv(path if os.path.exists(path) else path + '.gz', low_memory=False)


def stratum_diff(delta, dataset):
    col = STRATA[dataset]
    s = read_scores(delta, dataset)
    s = s[s['predicted'].astype(bool)]
    f1 = [c for c in s.columns if c.startswith('f1_')]
    s['score'] = s['f1_1'] if dataset.startswith('blast110') else s[f1].mean(axis=1, skipna=True)
    s[['runner', 'scheme']] = s['method'].str.split('__', expand=True)
    meta = pd.read_csv(os.path.join(DATA_CURATED, dataset, 'meta_samples.csv'), dtype=str)[['sample', col]]
    s = s.merge(meta, on='sample')
    g = s.groupby(['runner', col, 'scheme'])['score'].mean().unstack('scheme').reset_index()
    g = g.rename(columns={col: 'stratum'})
    g['diff'] = g['round_robin'] - g['random']
    g['n_test_samples'] = g['stratum'].map(meta[col].value_counts())
    g.insert(0, 'dataset', dataset)
    g.insert(0, 'delta', delta)
    return g[['delta', 'dataset', 'runner', 'stratum', 'n_test_samples', 'random', 'round_robin', 'diff']]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, 'scheme_strata.csv')
    if os.path.exists(path) and not OVERWRITE:
        return
    r = pd.concat([stratum_diff(delta, d) for delta in DELTAS for d in STRATA], ignore_index=True)
    r.to_csv(path, index=False)
    print(path)
    pd.set_option('display.width', 200)
    pd.set_option('display.max_rows', 200)
    t = r.groupby(['dataset', 'stratum', 'delta'])['diff'].mean().unstack('delta').round(4)
    t['n'] = r.groupby(['dataset', 'stratum'])['n_test_samples'].first()
    print(t)


if __name__ == '__main__':
    main()
