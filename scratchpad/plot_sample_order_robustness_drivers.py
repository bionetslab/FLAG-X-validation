"""Env: fx_plot. Usage: python scratchpad/plot_sample_order_robustness_drivers.py

What drives the step-9 pass rate (sample order robustness at the step-8 minimal cell)? Exploratory figures and tables of
the investigation summarized in working_notes/sample_order_robustness_analysis.md. Random scheme only (SCHEME).

Reads results/sample_order_robustness_eval/ (trial_scores, pass_rates, delta_<d>/atoms; .csv or .csv.gz), the step-9
atoms results/sample_order_robustness/delta_<d>/atoms/ (training samples per trial), the step-8 atoms
results/training_data_requirements/atoms/ and curves.csv of its eval (training samples and lower CI bound of the 3
step-8 trials), and the step-7 per-sample scores results/benchmark_eval/scores/ (proxy of sample informativeness).

-> scratchpad/figures/sample_order_robustness_drivers/
    pass_rate_scatter.pdf   pass rate over the size of the minimal cell: rows = margins, left = training samples,
                            right = total training events (mean over the ok atoms); marker = method, color = dataset
    pass_rate_samples.pdf   pass rate over the training samples, one panel per dataset; color = method, marker =
                            margin (filled circle 0.02, open triangle 0.04)
    pass_rate_shift.pdf     pass rate over the shift (mean d of the complete fresh trials - step-8 mean d of the cell),
                            one panel per margin, r_S per panel
    train_score_<d>.pdf     grid dataset x method: per complete trial the mean step-7 score of its training samples
                            (same method, seed mean, all folds pooled) vs its lower CI bound; step-8 trials as diamonds
-> scratchpad/results/sample_order_robustness_drivers/
    cells.csv               per margin x runner x dataset: pass rate, cell, total training events, step-8 mean d / CI,
                            fresh mean d, shift, SD of the per-trial mean d, median single-trial CI half-width, r_S of
                            the training score vs ci_low
    spearman.csv            per margin: r_S of the pass rate with each column of cells.csv (descriptive)
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import benchmark_eval
from config import (RESULTS, PLOT_METHODS, PLOT_DATASETS, METHOD_NAMES, DATASET_NAMES, DATASET_COLORS, METHOD_COLORS,
                    PAGE_WIDTH, PAGE_HEIGHT, FONT_MIN, DELTA, DELTA_LENIENT)
from plot_sample_order_robustness import (read_table, IN_DIR, DELTAS, DELTA_COLORS, STEP8_MS, LW,  # Also PLOT_RC
                                          GRID_COLOR)

SOR_DIR = os.path.join(RESULTS, 'sample_order_robustness')  # Step-9 atoms (training samples per trial)
STEP7_DIR = os.path.join(RESULTS, 'benchmark_eval')  # Step-7 per-sample scores
STEP8_DIR = os.path.join(RESULTS, 'training_data_requirements')  # Step-8 atoms (training samples per trial)
STEP8_EVAL_DIR = os.path.join(RESULTS, 'training_data_requirements_eval')  # Step-8 per-trial CIs (curves.csv)
FIG_DIR = os.path.join(HERE, 'figures', 'sample_order_robustness_drivers')
RES_DIR = os.path.join(HERE, 'results', 'sample_order_robustness_drivers')

SCHEME = 'random'
SCATTER_SCHEME = TRAIN_SCHEME = SCHEME
SCATTER_HEIGHT = 4.6  # inch, incl. the legend
SCATTER_MARKERS = {'mlp': 'o', 'som': 's', 'rf': '^', 'hgb': 'D'}
SCATTER_MS = 3.5
SAMPLES_COLS = 5
SAMPLES_HEIGHT = 3.6  # inch, incl. the legend
SAMPLES_MARKERS = {DELTA: ('o', True), DELTA_LENIENT: ('^', False)}  # Marker and filled per margin
SHIFT_HEIGHT = 2.9  # inch, incl. the legend
TRAIN_MS = 1.6


def train_events(in_dir, delta):
    """Mean total training events (ok atoms) per runner x dataset x scheme of the margin's run."""
    a = read_table(os.path.join(in_dir, 'delta_{:g}'.format(delta)), 'atoms',
                   usecols=['runner', 'dataset', 'scheme', 'atom_status', 'n_train_events'])
    a = a[a['atom_status'] == 'ok']
    return a.groupby(['runner', 'dataset', 'scheme'])['n_train_events'].mean()


def plot_pass_scatter(passes, events, path):
    """
    Pass rate (SCATTER_SCHEME) over the size of the minimal cell: rows = margins, left = training samples, right = total
    training events (mean over the trials' atoms); marker = method, color = dataset; one y-range.
    """
    passes = passes.assign(delta=passes['delta'].round(6))
    passes = passes[passes['scheme'] == SCATTER_SCHEME]
    datasets = [d for d in PLOT_DATASETS if d in set(passes['dataset'])]
    methods = [m for m in PLOT_METHODS if m in set(passes['runner'])]
    fig, axes = plt.subplots(len(DELTAS), 2, figsize=(PAGE_WIDTH, SCATTER_HEIGHT), sharey=True, squeeze=False,
                             layout='constrained')
    for i, delta in enumerate(DELTAS):
        p = passes[passes['delta'] == delta]
        ev = events[delta]
        for j, ax in enumerate(axes[i]):
            for r in p.itertuples():
                x = r.n_samples if j == 0 else ev.loc[(r.runner, r.dataset, r.scheme)]
                ax.plot(x, r.pass_rate, marker=SCATTER_MARKERS[r.runner], ms=SCATTER_MS, ls='',
                        color=DATASET_COLORS[r.dataset], mec='0.2', mew=0.3, alpha=0.9)
            if j == 0:
                ax.set_xscale('log', base=2)
                ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
                ax.set_xticklabels(['1', '2', '4', '8', '16', '32', '64'])
                ax.set_xlabel('Training samples (minimal cell)')
                ax.set_ylabel('Pass rate (δ = {:g})'.format(delta))
            else:
                ax.set_xscale('log')
                ax.set_xlabel('Total training events (minimal cell)')
            ax.set_ylim(-0.03, 1.03)
            ax.grid(lw=0.3, color=GRID_COLOR)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
    handles = [Line2D([], [], marker=SCATTER_MARKERS[m], ms=SCATTER_MS, ls='', color='0.6', mec='0.2', mew=0.3,
                      label=METHOD_NAMES[m]) for m in methods]
    handles += [Line2D([], [], marker='o', ms=SCATTER_MS, ls='', color=DATASET_COLORS[d], mec='0.2', mew=0.3,
                       label=DATASET_NAMES[d]) for d in datasets]
    fig.legend(handles=handles, loc='outside lower center', ncol=7, frameon=False, columnspacing=1.0,
               handletextpad=0.3)
    fig.savefig(path)
    plt.close(fig)


def plot_pass_samples(passes, path):
    """
    Pass rate (SCATTER_SCHEME) over the training samples of the minimal cell, one panel per dataset (PLOT_DATASETS
    order, SAMPLES_COLS per row); color = method, marker = margin (filled circle 0.02, open triangle 0.04); shared
    axes.
    """
    passes = passes.assign(delta=passes['delta'].round(6))
    passes = passes[passes['scheme'] == SCATTER_SCHEME]
    datasets = [d for d in PLOT_DATASETS if d in set(passes['dataset'])]
    methods = [m for m in PLOT_METHODS if m in set(passes['runner'])]
    n_rows = int(np.ceil(len(datasets) / float(SAMPLES_COLS)))
    fig, axes = plt.subplots(n_rows, SAMPLES_COLS, figsize=(PAGE_WIDTH, SAMPLES_HEIGHT), sharex=True, sharey=True,
                             squeeze=False, layout='constrained')
    for k, d in enumerate(datasets):
        ax = axes[k // SAMPLES_COLS, k % SAMPLES_COLS]
        for r in passes[passes['dataset'] == d].itertuples():
            marker, filled = SAMPLES_MARKERS[r.delta]
            color = METHOD_COLORS[r.runner]
            ax.plot(r.n_samples, r.pass_rate, marker=marker, ms=SCATTER_MS, ls='', mew=0.6,
                    color=color, mfc=color if filled else 'none', mec=color, alpha=0.9)
        ax.set_title(DATASET_NAMES[d])
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 4, 16, 64])
        ax.set_xticklabels(['1', '4', '16', '64'])
        ax.set_xlim(0.7, 90)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(lw=0.3, color=GRID_COLOR)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        if k % SAMPLES_COLS == 0:
            ax.set_ylabel('Pass rate')
        if k + SAMPLES_COLS >= len(datasets):
            ax.set_xlabel('Training samples')
    for k in range(len(datasets), n_rows * SAMPLES_COLS):
        axes.ravel()[k].remove()
    handles = [Line2D([], [], marker='o', ms=SCATTER_MS, ls='', color=METHOD_COLORS[m], label=METHOD_NAMES[m])
               for m in methods]
    handles += [Line2D([], [], marker=mk, ms=SCATTER_MS, ls='', color='0.3', mfc='0.3' if f else 'none', mew=0.6,
                       label='δ = {:g}'.format(dl)) for dl, (mk, f) in SAMPLES_MARKERS.items()]
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False, columnspacing=1.2,
               handletextpad=0.3)
    fig.savefig(path)
    plt.close(fig)


def plot_pass_shift(passes, trials, path):
    """
    Pass rate (SCATTER_SCHEME) over the shift of the cell: mean of mean_d over the complete trials - step-8 mean d;
    one panel per margin, marker = method, color = dataset, vertical line at 0, Spearman r_S per panel (descriptive).
    """
    keys = ['delta', 'runner', 'dataset', 'scheme']
    passes = passes.assign(delta=passes['delta'].round(6))
    passes = passes[passes['scheme'] == SCATTER_SCHEME]
    trials = trials.assign(delta=trials['delta'].round(6))
    trials = trials[(trials['scheme'] == SCATTER_SCHEME) & trials['complete'].astype(bool)]
    fresh = trials.groupby(keys)['mean_d'].mean().rename('fresh_mean_d').reset_index()
    passes = passes.merge(fresh, on=keys, how='left')
    passes['shift'] = passes['fresh_mean_d'] - passes['step8_mean_d']
    datasets = [d for d in PLOT_DATASETS if d in set(passes['dataset'])]
    methods = [m for m in PLOT_METHODS if m in set(passes['runner'])]
    fig, axes = plt.subplots(1, len(DELTAS), figsize=(PAGE_WIDTH, SHIFT_HEIGHT), sharey=True, squeeze=False,
                             layout='constrained')
    for ax, delta in zip(axes[0], DELTAS):
        p = passes[passes['delta'] == delta].dropna(subset=['shift', 'pass_rate'])
        for r in p.itertuples():
            ax.plot(r.shift, r.pass_rate, marker=SCATTER_MARKERS[r.runner], ms=SCATTER_MS, ls='',
                    color=DATASET_COLORS[r.dataset], mec='0.2', mew=0.3, alpha=0.9)
        ax.axvline(0, color='0.4', lw=LW, ls=':', zorder=1)
        rs = spearmanr(p['shift'], p['pass_rate'])[0]
        ax.text(0.03, 0.97, 'r$_S$ = {:.2f}'.format(rs), transform=ax.transAxes, ha='left', va='top')
        ax.set_title('δ = {:g}'.format(delta))
        ax.set_xlabel('Shift of mean Δ F1 (fresh trials − step 8)')
        ax.set_ylim(-0.03, 1.03)
        ax.grid(lw=0.3, color=GRID_COLOR)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].set_ylabel('Pass rate')
    handles = [Line2D([], [], marker=SCATTER_MARKERS[m], ms=SCATTER_MS, ls='', color='0.6', mec='0.2', mew=0.3,
                      label=METHOD_NAMES[m]) for m in methods]
    handles += [Line2D([], [], marker='o', ms=SCATTER_MS, ls='', color=DATASET_COLORS[d], mec='0.2', mew=0.3,
                       label=DATASET_NAMES[d]) for d in datasets]
    fig.legend(handles=handles, loc='outside lower center', ncol=7, frameon=False, columnspacing=1.0,
               handletextpad=0.3)
    fig.savefig(path)
    plt.close(fig)


def step7_sample_scores():
    """{(runner, dataset): {sample: step-7 score (seed mean; macro F1 or F1 of label 1)}}."""
    out = {}
    for d in PLOT_DATASETS:
        sc = pd.read_csv(os.path.join(STEP7_DIR, 'scores', d + '.csv'))
        sc['score'], _ = benchmark_eval.sample_metric(sc, 'f1')
        for m, g in sc.groupby('method'):
            out[(m, d)] = g.groupby('sample')['score'].mean().to_dict()
    return out


def mean_train_score(samples, scores):
    """Mean step-7 score over a list of training samples (all folds of a trial pooled)."""
    v = [scores[s] for s in samples if s in scores and not np.isnan(scores[s])]
    return float(np.mean(v)) if v else np.nan


def step9_train_scores(delta, cells, scores):
    """Per runner x dataset x trial (TRAIN_SCHEME): mean step-7 score of the training samples of all folds."""
    rows = []
    base = os.path.join(SOR_DIR, 'delta_{:g}'.format(delta), 'atoms')
    for runner, dataset in cells:
        per_trial = {}
        for f in glob.glob(os.path.join(base, '{}__{}'.format(runner, TRAIN_SCHEME), dataset, 'split_*_seed_*.json')):
            with open(f) as fh:
                a = json.load(fh)
            if a.get('status') == 'ok':
                per_trial.setdefault(a['trial'], []).extend(a['train_samples'])
        sc = scores[(runner, dataset)]
        rows += [dict(runner=runner, dataset=dataset, trial=t, train_score=mean_train_score(v, sc))
                 for t, v in per_trial.items()]
    return pd.DataFrame(rows)


def step8_trials(delta, passes, scores):
    """
    Per runner x dataset x step-8 trial at the minimal cell of the margin: mean step-7 score of the training samples
    of all folds (step-8 atoms; the sample set depends only on n_samples) and the trial's lower CI bound (curves.csv,
    scope trial_<t>).
    """
    c = pd.read_csv(os.path.join(STEP8_EVAL_DIR, 'curves.csv'), dtype={'n_samples': str, 'n_events': str})
    c = c[c['scope'].str.startswith('trial_')].set_index(['method', 'dataset', 'n_samples', 'n_events', 'scope'])
    rows = []
    for r in passes[(passes['delta'] == delta) & (passes['scheme'] == TRAIN_SCHEME)].itertuples():
        ns, ne = str(r.n_samples), str(r.n_events)
        for trial_dir in sorted(glob.glob(os.path.join(STEP8_DIR, 'atoms', r.runner, r.dataset, 'split_0', 'trial_*'))):
            t = os.path.basename(trial_dir)
            samples = []
            for split_dir in glob.glob(os.path.join(STEP8_DIR, 'atoms', r.runner, r.dataset, 'split_*')):
                for f in sorted(glob.glob(os.path.join(split_dir, t, 'ns_{}__ne_*.json'.format(ns)))):
                    with open(f) as fh:
                        info = json.load(fh)
                    if 'train_samples' in info:  # Skipped atoms (budget) have none
                        samples += info['train_samples']
                        break
            key = (r.runner, r.dataset, ns, ne, t)
            rows.append(dict(runner=r.runner, dataset=r.dataset, trial=t,
                             train_score=mean_train_score(samples, scores[(r.runner, r.dataset)]),
                             ci_low=c.loc[key, 'ci_low'] if key in c.index else np.nan))
    return pd.DataFrame(rows)


def train_score_data(passes, trials, delta, scores):
    """Complete fresh trials of the margin with their training score, and the step-8 trials (step8_trials)."""
    passes = passes.assign(delta=passes['delta'].round(6))
    trials = trials.assign(delta=trials['delta'].round(6))
    t = trials[(trials['delta'] == delta) & (trials['scheme'] == TRAIN_SCHEME) & trials['complete'].astype(bool)]
    cells = sorted(set(zip(t['runner'], t['dataset'])))
    t = t.merge(step9_train_scores(delta, cells, scores), on=['runner', 'dataset', 'trial'], how='left')
    return t, step8_trials(delta, passes, scores)


def plot_train_score(passes, trials, delta, path, scores):
    """
    Grid dataset (rows) x method (columns), margin delta, TRAIN_SCHEME: per complete trial the mean step-7 score of
    its training samples (x, all folds pooled) vs its lower CI bound (y); the 3 step-8 trials of the same cell as black
    diamonds; -delta line; Spearman r_S of the fresh trials (descriptive); x per panel, one y-range per figure.
    """
    t, s8 = train_score_data(passes, trials, delta, scores)
    datasets = [d for d in PLOT_DATASETS if d in set(t['dataset'])]
    methods = [m for m in PLOT_METHODS if m in set(t['runner'])]
    lo = min(t['ci_low'].min(), s8['ci_low'].min())
    hi = max(t['ci_low'].max(), s8['ci_low'].max(), -delta)
    pad = 0.05 * (hi - lo)
    fig, axes = plt.subplots(len(datasets), len(methods), figsize=(PAGE_WIDTH, PAGE_HEIGHT), sharey=True,
                             squeeze=False, layout='constrained')
    for i, d in enumerate(datasets):
        for j, m in enumerate(methods):
            ax = axes[i, j]
            g = t[(t['runner'] == m) & (t['dataset'] == d)].dropna(subset=['train_score', 'ci_low'])
            e = s8[(s8['runner'] == m) & (s8['dataset'] == d)].dropna(subset=['train_score', 'ci_low'])
            if len(g):
                ax.plot(g['train_score'], g['ci_low'], marker='o', ms=TRAIN_MS, ls='', color=METHOD_COLORS[m],
                        mew=0, alpha=0.6, rasterized=True)
                rs = spearmanr(g['train_score'], g['ci_low'])[0]
                ax.text(0.03, 0.95, 'r$_S$ = {:.2f}'.format(rs), transform=ax.transAxes, ha='left', va='top',
                        fontsize=FONT_MIN)
            else:
                ax.text(0.5, 0.5, 'not run', transform=ax.transAxes, ha='center', va='center', fontsize=FONT_MIN,
                        color='0.4')
                ax.set_xticks([])
            if len(e):
                ax.plot(e['train_score'], e['ci_low'], marker='D', ms=STEP8_MS, ls='', color='k', mec='w', mew=0.3,
                        zorder=4)
            ax.axhline(-delta, color=DELTA_COLORS[delta], lw=LW, ls=':', zorder=1)
            ax.set_ylim(lo - pad, hi + pad)
            ax.tick_params(labelsize=FONT_MIN, pad=1)
            if len(g):
                ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            ax.grid(lw=0.3, color=GRID_COLOR)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            if i == 0:
                ax.set_title(METHOD_NAMES[m])
            if j == 0:
                ax.set_ylabel(DATASET_NAMES[d], fontsize=FONT_MIN + 1)
    fig.supxlabel('Mean step-7 score of the training samples (all folds of a trial)')
    fig.supylabel('Lower 95 % CI bound of Δ F1 (δ = {:g})'.format(delta))
    handles = [Line2D([], [], marker='o', ms=TRAIN_MS + 1, ls='', color='0.5', mew=0, label='Fresh trial (step 9)'),
               Line2D([], [], marker='D', ms=STEP8_MS, ls='', color='k', mec='w', mew=0.3, label='Step-8 trial'),
               Line2D([], [], color=DELTA_COLORS[delta], lw=LW, ls=':', label='−δ = −{:g}'.format(delta))]
    fig.legend(handles=handles, loc='outside upper center', ncol=len(handles), frameon=False)
    fig.savefig(path, dpi=600)
    plt.close(fig)

def tables(passes, trials, scores):
    """cells.csv and spearman.csv (module docstring)."""
    keys = ['delta', 'runner', 'dataset']
    p = passes.assign(delta=passes['delta'].round(6))
    p = p[p['scheme'] == SCHEME].copy()
    t = trials.assign(delta=trials['delta'].round(6))
    t = t[(t['scheme'] == SCHEME) & t['complete'].astype(bool)]
    t = t.assign(half_width=t['mean_d'] - t['ci_low'])
    g = t.groupby(keys).agg(fresh_mean_d=('mean_d', 'mean'), sd_mean_d=('mean_d', 'std'),
                            median_half_width=('half_width', 'median')).reset_index()
    p = p.merge(g, on=keys, how='left')
    p['shift'] = p['fresh_mean_d'] - p['step8_mean_d']
    p['step8_half_width'] = p['step8_mean_d'] - p['step8_ci_low']
    p['step8_slack'] = p['step8_ci_low'] + p['delta']
    ev, rs = [], []
    for delta in DELTAS:
        e = train_events(IN_DIR, delta).xs(SCHEME, level='scheme').rename('n_train_events').reset_index()
        ev.append(e.assign(delta=delta))
        tt, _ = train_score_data(passes, trials, delta, scores)
        for (m, d), x in tt.dropna(subset=['train_score', 'ci_low']).groupby(['runner', 'dataset']):
            rs.append(dict(delta=delta, runner=m, dataset=d,
                           rs_train_score=spearmanr(x['train_score'], x['ci_low'])[0]))
    p = p.merge(pd.concat(ev), on=keys, how='left').merge(pd.DataFrame(rs), on=keys, how='left')
    cols = keys + ['n_samples', 'n_events', 'n_train_events', 'pass_rate', 'step8_mean_d', 'step8_ci_low',
                   'step8_half_width', 'step8_slack', 'fresh_mean_d', 'shift', 'sd_mean_d', 'median_half_width',
                   'rs_train_score']
    p = p[cols]
    os.makedirs(RES_DIR, exist_ok=True)
    p.to_csv(os.path.join(RES_DIR, 'cells.csv'), index=False)
    rows = []
    for delta, x in p.groupby('delta'):
        for c in ['n_samples', 'n_train_events', 'step8_slack', 'shift', 'sd_mean_d', 'median_half_width',
                  'rs_train_score']:
            v = x.dropna(subset=[c, 'pass_rate'])
            rows.append(dict(delta=delta, variable=c, n_cells=len(v),
                             rs_pass_rate=spearmanr(v[c], v['pass_rate'])[0]))
    pd.DataFrame(rows).to_csv(os.path.join(RES_DIR, 'spearman.csv'), index=False)
    print(RES_DIR)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    trials, passes = read_table(IN_DIR, 'trial_scores'), read_table(IN_DIR, 'pass_rates')
    scores = step7_sample_scores()
    plot_pass_scatter(passes, dict((d, train_events(IN_DIR, d)) for d in DELTAS),
                      os.path.join(FIG_DIR, 'pass_rate_scatter.pdf'))
    plot_pass_samples(passes, os.path.join(FIG_DIR, 'pass_rate_samples.pdf'))
    plot_pass_shift(passes, trials, os.path.join(FIG_DIR, 'pass_rate_shift.pdf'))
    for delta in DELTAS:
        plot_train_score(passes, trials, delta, os.path.join(FIG_DIR, 'train_score_{:g}.pdf'.format(delta)), scores)
    print(FIG_DIR)
    tables(passes, trials, scores)


if __name__ == '__main__':
    main()
