"""
Evaluation of the class imbalance ablation (PLAN.md step 9; class_imbalance_ablation.py,
working_notes/class_imbalance_ablation_plan.md, section "Eval"): the tables of the main benchmark eval on the ablation
atoms, plus the paired comparison of every class imbalance arm with the default ('none') per method x dataset. Same
tables as preprocessing_ablation_eval.py, whose functions are reused with the arm columns of this ablation.

Env: fx_plot (pandas).

Usage:
    python class_imbalance_ablation_eval.py [--in DIR] [--out DIR]
        --in: class_imbalance_ablation.py output root (default results/class_imbalance_ablation)
        --out: output directory (default results/class_imbalance_ablation_eval)

Part A (benchmark_eval.main, pairwise=False): atoms.csv, scores/<dataset>.csv, failures.csv, populations/<dataset>.csv,
population_agreement.csv, fold_seed_scores.csv, fold_seed_variability.csv, resources.csv, all columns as in
benchmark_eval.py. method = the variant <runner>__<arm_id> (e.g. rf__balanced_alpha0.5); atoms.csv also has the
manifest columns runner, n_samples, n_events, cell_source, stable, delta, is_default, arm, alpha. The 'prior' atoms
reuse the fit of 'none' (class_imbalance_ablation.py), so their fit time / memory repeat those of 'none'.
pairwise_deltas.csv is not written (Part B compares each arm with the default).

Part B: arm_deltas.csv, one row per runner x dataset x metric x arm (all arms except 'none'; runners in the order of
config.PLOT_METHODS, arms in manifest order): the columns of preprocessing_ablation_eval.py Part B with the arm columns
arm_id (variant suffix: 'prior_alpha0.0', 'balanced_alpha0.5', ...), arm ('prior' / 'balanced' / 'weighted'), alpha,
and default_arm_id ('none') instead of pp_id, trafo_id, trafo, trafo_param, scaling, default_pp_id:
    n_test, n_test_total, n_patients, complete, mean_score, mean_default, mean_d (mean over the test samples of
    d = arm - default; sample score = mean over the seeds that predicted the sample), sd_d, median_d, q1_d, q3_d,
    ci_low / ci_high (95 % percentile CI of mean_d, cluster bootstrap over patients (donors for Imstat), N_BOOT
    resamples, one resample matrix per dataset shared by all runners, arms and metrics, seed
    derive_seed('cia_eval', dataset)), margin (config.DELTA), superior (ci_low > 0) / superior_delta (ci_low > margin) /
    noninferior / equivalent / inferior with one-sided bootstrap p-values. No multiplicity correction (4-6 arms per runner x dataset x metric).

Part C: arm_summary.csv, one row per runner x dataset x metric (descriptive): the columns of
preprocessing_ablation_eval.py Part C with default_arm_id / best_arm_id / worst_arm_id instead of the *_pp_id columns
(best arm: largest mean_d, 'none' if no arm has mean_d > 0; selected on the same data, so best_d is optimistic).

No per-class deltas (user, 2026-12-15). Each part is skipped if its outputs exist (OVERWRITE; Part A:
benchmark_eval.OVERWRITE).
"""

import argparse
import os

import pandas as pd

import benchmark_eval
import config
import preprocessing_ablation_eval as ppa_eval
from validation.eval_helpers import write_csv

IN_DIR = os.path.join(config.RESULTS, 'class_imbalance_ablation')
OUT_DIR = os.path.join(config.RESULTS, 'class_imbalance_ablation_eval')
OVERWRITE = False

ARM_COLS = ['arm_id', 'arm', 'alpha']  # arm_id: variant suffix, derived from the manifest column method
ID_COL = 'arm_id'
SEED_KEY = 'cia_eval'  # Bootstrap seed derive_seed(SEED_KEY, dataset)


def done(*paths):
    return not OVERWRITE and all(os.path.exists(p) for p in paths)


def variant_table(manifest):
    """preprocessing_ablation_eval.variant_table with arm_id = <method> without '<runner>__'; checks the arms."""
    for r in manifest:
        prefix = r['runner'] + '__'
        if not r['method'].startswith(prefix):
            raise ValueError('method {} does not start with {}'.format(r['method'], prefix))
        r['arm_id'] = r['method'][len(prefix):]
    v = ppa_eval.variant_table(manifest, arm_cols=ARM_COLS)
    bad = v[v['is_default'] != (v['arm'] == 'none')]
    if len(bad):
        raise ValueError('is_default does not match arm none: {}'.format(bad['method'].tolist()))
    return v


def main(in_dir, out_dir):
    # --- Part A: the tables of the main benchmark eval (without pairwise_deltas.csv)
    benchmark_eval.main(in_dir, out_dir, pairwise=False)

    variants = variant_table(benchmark_eval.load_manifest(in_dir))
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
        deltas.append(ppa_eval.arm_delta_table(dataset, scores, v, atoms, arm_cols=ARM_COLS, id_col=ID_COL,
                                               seed_key=SEED_KEY))
        for (runner, metric), val in ppa_eval.default_scores(dataset, scores, v, atoms).items():
            defaults[(runner, dataset, metric)] = val
        print('arm deltas {}: {} rows'.format(dataset, len(deltas[-1])))
    deltas = pd.concat(deltas, ignore_index=True)
    write_csv(deltas, p_delta)
    print('arm deltas:', p_delta)

    # --- Part C: summary
    write_csv(ppa_eval.summary_table(deltas, defaults, id_col=ID_COL), p_sum)
    print('arm summary:', p_sum)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR,
                        help='class_imbalance_ablation output root (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='output directory (default: %(default)s)')
    args = parser.parse_args()
    main(os.path.abspath(args.in_dir), os.path.abspath(args.out))
