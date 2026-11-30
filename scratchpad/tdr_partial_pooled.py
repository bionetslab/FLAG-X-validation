"""
Quick check (not part of the pipeline): step-8 results from partial runs, pooled over the folds whose lanes are
complete. Env: fx_plot.

Per method x dataset: the complete folds are those whose 3 trial lanes have no atom left to run (no 'missing' /
'started' atom in the eval's atoms.csv). With at least MIN_FOLDS complete folds, the scope 'pooled' is recomputed over
these folds only, with the step-8 eval functions (same per-sample trial means, patient bootstrap, criteria, orders,
stability rule, delta sweep). Bootstrap resamples: own seed key per fold set (not shared with the eval). A method x
dataset with all folds complete gives the same cells as the eval (other resamples, so CIs differ slightly).

Input: a step-8 eval output dir (--eval; needs atoms.csv, sample_scores.csv, train_class_counts/).
Output (--out, default <eval>/partial/), in the eval's format so that plot_training_data_requirements.py runs on it:
    curves.csv, minimal.csv (scope 'pooled' = the complete folds; extra columns folds, n_folds), sample_scores.csv
    (only the complete folds), folds.csv (complete folds per method x dataset), atoms.csv and train_class_counts/
    (copied from the eval).
"""

import argparse
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
import training_data_requirements_eval as ev  # noqa: E402

EVAL_DIR = os.path.join(config.RESULTS, 'training_data_requirements_eval_prelim')
MIN_FOLDS = 3
UNFINISHED = ('missing', 'started')


def main(eval_dir, out):
    os.makedirs(out, exist_ok=True)
    manifest = ev.load_manifest(ev.IN_DIR)
    atoms = pd.read_csv(os.path.join(eval_dir, 'atoms.csv'), dtype={'n_samples': str, 'n_events': str},
                        keep_default_na=False, na_values=[''])
    samples = ev.read_cells(os.path.join(eval_dir, 'sample_scores.csv'))
    trials = list(range(ev.N_TRIALS))
    curves, kept, folds_rows = [], [], []
    for dataset in config.DATASETS:
        lanes = ev.lane_table(dataset, manifest, atoms)
        a = atoms[atoms['dataset'] == dataset]
        for method in sorted(a['method'].unique()):
            am = a[a['method'] == method]
            unfinished = set(am.loc[am['status'].isin(UNFINISHED), 'split'])
            folds = sorted(int(k) for k in am['split'].unique() if k not in unfinished)
            fs = ','.join(map(str, folds))
            folds_rows.append(dict(method=method, dataset=dataset, folds=fs, n_folds=len(folds)))
            if len(folds) < MIN_FOLDS:
                continue
            s = samples[(samples['dataset'] == dataset) & (samples['method'] == method)
                        & samples['split'].isin(folds)]
            ln = lanes[(lanes['method'] == method) & lanes['split'].isin(folds)]
            # Own resamples per fold set: the subset key of boot_counts is the scope name, unless all splits are in
            scope = [('pooled_' + '_'.join(map(str, folds)), folds, trials, 'trial_mean')]
            c = ev.curve_table(dataset, ln, s, scope_list=scope)
            c['scope'] = 'pooled'
            c['folds'], c['n_folds'] = fs, len(folds)
            curves.append(c)
            kept.append(s)
    curves = pd.concat(curves, ignore_index=True)
    folds = pd.DataFrame(folds_rows)
    minimal = ev.minimal_table(curves).merge(folds, on=['method', 'dataset'], how='left')
    ev.write_csv(curves, os.path.join(out, 'curves.csv'))
    ev.write_csv(minimal, os.path.join(out, 'minimal.csv'))
    ev.write_csv(pd.concat(kept, ignore_index=True), os.path.join(out, 'sample_scores.csv'))
    ev.write_csv(folds, os.path.join(out, 'folds.csv'))
    shutil.copy(os.path.join(eval_dir, 'atoms.csv'), os.path.join(out, 'atoms.csv'))
    dst = os.path.join(out, 'train_class_counts')
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(os.path.join(eval_dir, 'train_class_counts'), dst)
    with pd.option_context('display.width', 250, 'display.max_rows', 500):
        print(folds.pivot(index='dataset', columns='method', values='folds').to_string())
    print('written to', out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--eval', dest='eval_dir', default=EVAL_DIR)
    p.add_argument('--out', default=None, help='default: <eval>/partial')
    a = p.parse_args()
    main(a.eval_dir, a.out or os.path.join(a.eval_dir, 'partial'))
