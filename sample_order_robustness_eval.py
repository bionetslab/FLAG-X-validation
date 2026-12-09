"""
Evaluation of the sample order robustness runs (PLAN.md step 9, sample_order_robustness.py): the tables of the main
benchmark eval on the trial atoms, the paired non-inferiority of every single trial to the full-data model (step 7),
and the fraction of non-inferior trials per method x dataset x order scheme.

Env: fx_plot (pandas).

Margins: every run of sample_order_robustness.py lives in <in>/delta_<delta> (one per margin of the minimal cell:
0.02, 0.04). The eval runs on all of them that are on disk (a directory delta_* with manifests/), no argument. The
margin of a run is its directory name; a manifest column delta (the 0.04 manifests; the 0.02 ones have none, i.e.
config.DELTA) must agree. Every trial is judged at the margin its cell was selected at.

Usage:
    python sample_order_robustness_eval.py [--in DIR] [--baseline DIR] [--step8 DIR] [--out DIR]
        --in: sample_order_robustness.py output root (default results/sample_order_robustness; runs in delta_*/)
        --baseline: step-7 eval output (default results/benchmark_eval; reads scores/<dataset>.csv)
        --step8: step-8 eval output (default results/training_data_requirements_eval; reads curves.csv)
        --out: output directory (default results/sample_order_robustness_eval)

Part A (benchmark_eval.main), per margin in <out>/delta_<delta>/: atoms.csv, scores/<dataset>.csv, failures.csv,
populations/<dataset>.csv, population_agreement.csv, fold_seed_scores.csv, fold_seed_variability.csv,
pairwise_deltas.csv, resources.csv, all columns as in benchmark_eval.py, with:
    - method = the variant <runner>__<scheme> (e.g. rf__random, rf__round_robin); seed = the trial (0 .. N_TRIALS-1;
      each trial draws new training samples, events and model seed); atoms.csv also has the manifest columns runner,
      n_samples, n_events (the step-8 minimal cell), scheme, stable; train_downsampling is empty (null).
    - atoms.csv always has the column delta (the 0.02 manifests have none: added from the run directory).
    - fold_seed_variability.csv: seed_sd / rerun_range are the spread over the trials.
    - pairwise_deltas.csv: all pairs of variants per dataset (e.g. rf__random vs rf__round_robin, rf__random vs
      hgb__random), on the sample scores averaged over the trials.

Part B: trial_scores.csv (<out>, all margins), one row per delta x runner x dataset x scheme x trial (all trials of
the manifests):
    delta (the margin of the run), runner, dataset, scheme, trial, n_samples, n_events (the step-8 minimal cell the
    trial was trained on),
    complete (the atoms of all outer folds are ok),
    n_test (test samples with a defined d), n_test_total (test samples of the dataset), n_patients (patients of the
    n_test samples),
    mean_score, mean_baseline, mean_d: means over the n_test samples of the trial's score, the step-7 score and
    d = score - baseline. Score per test sample: macro F1 (NaN-mean of the per-class F1) or, for datasets with 2
    labels, the F1 of label 1 (benchmark_eval.sample_metric). Every test sample lies in one outer fold, so a trial has
    exactly one score per test sample (from the trial's atom of that fold); baseline = the step-7 score of the same
    runner and test sample, averaged over the step-7 seeds that predicted it (as step 8). Samples with an undefined d
    are left out.
    ci_low, ci_high: 95 % percentile CI of mean_d from a cluster bootstrap over patients (split CSV column patient_id:
    donors for Imstat, one sample per patient elsewhere): N_BOOT resamples of the patients with replacement, mean of a
    resample = sum of d over the drawn patients' samples / their number; one resample matrix per dataset, shared by all
    runners, schemes and trials, seed derive_seed('sor_eval', dataset).
    decision (paired non-inferiority to the full-data model at the run's margin delta, as step 8):
        noninferior     ci_low > -delta
        inferior        ci_high < -delta
        inconclusive    ci_low <= -delta <= ci_high (-delta lies within the CI)
        empty           the trial is not complete (a failed / killed / missing fold atom) or has < 2 samples with d
    step8_mean_d, step8_ci_low, step8_ci_high: the step-8 result of the same minimal cell (curves.csv, scope pooled:
    mean over the 3 step-8 trials per test sample, then over the test samples).

Part C: pass_rates.csv (<out>, all margins), one row per delta x runner x dataset x scheme:
    delta, runner, dataset, scheme, n_samples, n_events, n_trials (trials in the manifest), n_complete, n_noninferior,
    n_inconclusive, n_inferior (counts of the Part-B decisions; incomplete trials have none),
    pass_rate = n_noninferior / n_trials (fraction of non-inferior trials; incomplete trials count as not passing; a CI
    can be computed post hoc from n_noninferior / n_trials, e.g. Clopper-Pearson),
    median_d, q025_d, q975_d (median and 2.5 / 97.5 % quantiles of mean_d over the complete trials),
    step8_mean_d, step8_ci_low, step8_ci_high (as Part B).

Rows in the order of delta, config.PLOT_METHODS (runner), config.DATASETS and sample_order_robustness.SCHEMES. Each part
is skipped if its outputs exist (Part A: benchmark_eval.OVERWRITE; Parts B / C: OVERWRITE, and only if they hold
exactly the margins on disk).
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

import benchmark_eval
import config
from sample_order_robustness import SCHEMES
from training_data_requirements_eval import baseline_scores
from validation.core.runs import delta_key
from validation.core.seeding import derive_seed
from validation.eval_helpers import write_csv

IN_DIR = os.path.join(config.RESULTS, 'sample_order_robustness')
BASELINE_DIR = os.path.join(config.RESULTS, 'benchmark_eval')
STEP8_DIR = os.path.join(config.RESULTS, 'training_data_requirements_eval')
OUT_DIR = os.path.join(config.RESULTS, 'sample_order_robustness_eval')
OVERWRITE = False

N_BOOT = 10000
CI_LEVEL = 0.95

KEYS = ['delta', 'runner', 'dataset', 'scheme']
STEP8_COLS = ['step8_mean_d', 'step8_ci_low', 'step8_ci_high']


def done(*paths):
    return not OVERWRITE and all(os.path.exists(p) for p in paths)


def boot_counts(dataset, n_groups):
    """N_BOOT x G matrix: how often each patient is drawn in each resample (G draws with replacement)."""
    rng = np.random.default_rng(derive_seed('sor_eval', dataset))
    idx = rng.integers(0, n_groups, size=(N_BOOT, n_groups))
    counts = np.zeros((N_BOOT, n_groups))
    np.add.at(counts, (np.repeat(np.arange(N_BOOT), n_groups), idx.ravel()), 1)
    return counts


def step8_context(step8_dir):
    """{(runner, dataset, n_samples, n_events): (mean_d, ci_low, ci_high)} of the pooled step-8 cells (str keys)."""
    c = pd.read_csv(os.path.join(step8_dir, 'curves.csv'), dtype={'n_samples': str, 'n_events': str})
    c = c[c['scope'] == 'pooled']
    return dict(((r.method, r.dataset, r.n_samples, r.n_events), (r.mean_d, r.ci_low, r.ci_high))
                for r in c.itertuples())


def sort_rows(t):
    """Delta, runner order of config.PLOT_METHODS, datasets of config.DATASETS, schemes of SCHEMES (stable sort)."""
    key = {'runner': config.PLOT_METHODS, 'dataset': config.DATASETS, 'scheme': SCHEMES}
    order = [t[c].map(lambda v, o=o: o.index(v) if v in o else len(o)) for c, o in key.items()]
    return t.assign(_r=order[0], _d=order[1], _s=order[2]).sort_values(
        ['delta', '_r', '_d', '_s'] + (['trial'] if 'trial' in t else []), kind='mergesort').drop(
        columns=['_r', '_d', '_s'])


def add_delta_column(path, delta):
    """
    atoms.csv of one margin with the column delta (after stable): the manifests of delta 0.02 have none, so
    benchmark_eval.py writes none there; added from the run directory, so every atoms.csv names its margin.
    """
    a = pd.read_csv(path, keep_default_na=False, na_values=[''], dtype=str)
    if 'delta' in a:
        return
    a.insert(list(a.columns).index('stable') + 1, 'delta', delta_key(delta))
    write_csv(a, path)


def margin_runs(in_dir):
    """[(delta, run directory)] of the runs on disk (<in>/delta_*/ with manifests), ascending delta."""
    runs = []
    for path in glob.glob(os.path.join(in_dir, 'delta_*')):
        if os.path.isdir(os.path.join(path, 'manifests')):
            runs.append((float(os.path.basename(path)[len('delta_'):]), path))
    if not runs:
        raise SystemExit('no runs (delta_*/manifests) in {}'.format(in_dir))
    return sorted(runs)


# ---------------------------------------------------------------------------------------------------------------
# Part B: one row per trial
# ---------------------------------------------------------------------------------------------------------------

def trial_table(dataset, scores, atoms, baseline, step8, delta):
    """
    Per-trial paired non-inferiority for one dataset (columns: module docstring).

    Args:
        dataset (str): Dataset name.
        scores (pd.DataFrame): Score table of the dataset (Part A, scores/<dataset>.csv).
        atoms (pd.DataFrame): atoms.csv rows of the dataset (Part A).
        baseline (pd.DataFrame): baseline_scores(dataset) (step 7: method, split, sample, baseline).
        step8 (dict): step8_context.
        delta (float): Margin of the run (decision).
    """
    split_csv = pd.read_csv(os.path.join(config.DATA_SPLITS, dataset + '.csv'), dtype={'patient_id': str})
    patient = split_csv.set_index('sample')['patient_id']
    n_folds = atoms['split'].nunique()

    # Trials: one per method variant x seed of the manifest; complete = all fold atoms ok
    a = atoms.groupby(['method', 'seed'], sort=False)
    trials = a.agg(runner=('runner', 'first'), scheme=('scheme', 'first'), n_samples=('n_samples', 'first'),
                   n_events=('n_events', 'first'),
                   complete=('atom_status', lambda s: bool(len(s) == n_folds and (s == 'ok').all()))).reset_index()

    # Score per test sample x trial (rows: test samples of the dataset, columns: trials)
    s = scores.copy()
    if s.duplicated(['method', 'seed', 'sample']).any():
        raise ValueError('{}: a test sample has several atoms in one trial'.format(dataset))
    s['score'], _ = benchmark_eval.sample_metric(s, 'f1')
    wide = s.pivot_table(index='sample', columns=['method', 'seed'], values='score', aggfunc='first', dropna=False)
    samples = sorted(s['sample'].unique())
    wide = wide.reindex(index=samples, columns=pd.MultiIndex.from_frame(trials[['method', 'seed']]))
    runner_of = dict(zip(trials['method'], trials['runner']))
    base = baseline.set_index(['method', 'sample'])['baseline']
    b = np.column_stack([
        np.array([base.get((runner_of[m], x), np.nan) for x in samples]) for m in trials['method']])
    sc = wide.to_numpy(dtype=float)
    d = sc - b
    valid = ~np.isnan(d)
    d0 = np.where(valid, d, 0.0)

    # Patient cluster bootstrap: one resample matrix for all trials of the dataset
    groups = sorted(patient.loc[samples].unique())
    onehot = np.zeros((len(groups), len(samples)))
    onehot[[groups.index(p) for p in patient.loc[samples]], np.arange(len(samples))] = 1
    counts = boot_counts(dataset, len(groups))
    with np.errstate(invalid='ignore', divide='ignore'):
        boot_n = counts @ (onehot @ valid.astype(float))  # N_BOOT x trials
        boot = np.where(boot_n > 0, counts @ (onehot @ d0) / boot_n, np.nan)
    q = [100 * (1 - CI_LEVEL) / 2, 100 * (1 + CI_LEVEL) / 2]

    margin = delta
    rows = []
    for j, tr in trials.iterrows():
        v = valid[:, j]
        n = int(v.sum())
        row = dict(delta=delta, runner=tr['runner'], dataset=dataset, scheme=tr['scheme'], trial=int(tr['seed']),
                   n_samples=tr['n_samples'], n_events=tr['n_events'], complete=bool(tr['complete']), n_test=n,
                   n_test_total=len(samples), n_patients=int(patient.loc[np.array(samples)[v]].nunique()),
                   decision='')
        if n:
            row.update(mean_score=float(sc[v, j].mean()), mean_baseline=float(b[v, j].mean()),
                       mean_d=float(d[v, j].mean()))
        if n >= 2:
            lo, hi = np.nanpercentile(boot[:, j], q)
            row.update(ci_low=float(lo), ci_high=float(hi))
            if tr['complete']:
                row['decision'] = ('noninferior' if lo > -margin else 'inferior' if hi < -margin else 'inconclusive')
        ctx = step8.get((tr['runner'], dataset, str(tr['n_samples']), str(tr['n_events'])), (np.nan,) * 3)
        row.update(zip(STEP8_COLS, ctx))
        rows.append(row)
    cols = (KEYS + ['trial', 'n_samples', 'n_events', 'complete', 'n_test', 'n_test_total', 'n_patients',
                    'mean_score', 'mean_baseline', 'mean_d', 'ci_low', 'ci_high', 'decision'] + STEP8_COLS)
    t = pd.DataFrame(rows)
    for c in cols:
        if c not in t:
            t[c] = np.nan
    return t[cols]


# ---------------------------------------------------------------------------------------------------------------
# Part C: fraction of non-inferior trials
# ---------------------------------------------------------------------------------------------------------------

def pass_rate_table(trials):
    rows = []
    for key, g in trials.groupby(KEYS, sort=False):
        dec = g['decision']
        md = g.loc[g['complete'] & g['mean_d'].notna(), 'mean_d']
        row = dict(zip(KEYS, key))
        row.update(n_samples=g['n_samples'].iloc[0], n_events=g['n_events'].iloc[0], n_trials=len(g),
                   n_complete=int(g['complete'].sum()), n_noninferior=int((dec == 'noninferior').sum()),
                   n_inconclusive=int((dec == 'inconclusive').sum()), n_inferior=int((dec == 'inferior').sum()))
        row['pass_rate'] = row['n_noninferior'] / float(row['n_trials'])
        if len(md):
            row.update(median_d=float(md.median()), q025_d=float(md.quantile(0.025)),
                       q975_d=float(md.quantile(0.975)))
        row.update((c, g[c].iloc[0]) for c in STEP8_COLS)
        rows.append(row)
    cols = (KEYS + ['n_samples', 'n_events', 'n_trials', 'n_complete', 'n_noninferior', 'n_inconclusive',
                    'n_inferior', 'pass_rate', 'median_d', 'q025_d', 'q975_d'] + STEP8_COLS)
    t = pd.DataFrame(rows)
    for c in cols:
        if c not in t:
            t[c] = np.nan
    return t[cols]


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------

def main(in_dir, out_dir, baseline_dir, step8_dir):
    runs = margin_runs(in_dir)
    deltas = [d for d, _ in runs]
    print('margins on disk:', ', '.join(delta_key(d) for d in deltas))

    # --- Part A: the tables of the main benchmark eval, per margin
    for delta, run_dir in runs:
        a_dir = os.path.join(out_dir, 'delta_' + delta_key(delta))
        benchmark_eval.main(run_dir, a_dir)
        add_delta_column(os.path.join(a_dir, 'atoms.csv'), delta)

    p_trials = os.path.join(out_dir, 'trial_scores.csv')
    p_pass = os.path.join(out_dir, 'pass_rates.csv')

    def current(path):  # Exists, OVERWRITE off and holds exactly the margins on disk
        return done(path) and sorted(pd.read_csv(path, usecols=['delta'])['delta'].unique()) == deltas

    # --- Part B: per-trial non-inferiority, all margins
    if current(p_trials):
        trials = pd.read_csv(p_trials, keep_default_na=False, na_values=[''])
    else:
        step8 = step8_context(step8_dir)
        parts = []
        for delta, _ in runs:
            a_dir = os.path.join(out_dir, 'delta_' + delta_key(delta))
            atoms = pd.read_csv(os.path.join(a_dir, 'atoms.csv'), keep_default_na=False, na_values=[''],
                                dtype={'n_samples': str, 'n_events': str})
            if 'delta' in atoms and not np.allclose(atoms['delta'].astype(float), delta):
                raise ValueError('{}: manifest column delta != {}'.format(a_dir, delta_key(delta)))
            for dataset in [d for d in config.DATASETS if d in set(atoms['dataset'])]:
                scores = pd.read_csv(os.path.join(a_dir, 'scores', dataset + '.csv'))
                parts.append(trial_table(dataset, scores, atoms[atoms['dataset'] == dataset],
                                         baseline_scores(dataset, baseline_dir), step8, delta))
                print('trial scores delta {} {}: {} trials'.format(delta_key(delta), dataset, len(parts[-1])))
        trials = sort_rows(pd.concat(parts, ignore_index=True))
        write_csv(trials, p_trials)
    print('trial scores:', p_trials)

    # --- Part C: fraction of non-inferior trials, all margins
    if not current(p_pass):
        write_csv(pass_rate_table(trials), p_pass)
    print('pass rates:', p_pass)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR,
                        help='sample_order_robustness output root (default: %(default)s)')
    parser.add_argument('--baseline', default=BASELINE_DIR, help='step-7 eval output (default: %(default)s)')
    parser.add_argument('--step8', default=STEP8_DIR, help='step-8 eval output (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='output directory (default: %(default)s)')
    args = parser.parse_args()
    main(os.path.abspath(args.in_dir), os.path.abspath(args.out), os.path.abspath(args.baseline),
         os.path.abspath(args.step8))
