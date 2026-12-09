"""
Training data requirement figures (PLAN.md step 8, working_notes/training_data_requirements_eval_plan.md), from the
outputs of training_data_requirements_eval.py. Scores: macro F1, binary datasets (2 labels) the F1 of label 1
('F1 macro' / 'F1 binary' in the axis labels). Only the scope 'pooled' (all outer folds, trial means); only eligible
cells (all 5 folds x 3 trials in budget and ok); other cells are not drawn (a line has a gap there).

    delta_main.pdf   main figure (as legacy fig5_num_samples, as paired differences): one panel per dataset
                     (GRID_DATASETS order, GRID_COLS per row, legend in the free panels);
                     x = training samples (cells with MAIN_EVENTS events per sample, the same cap for all methods:
                     with all events the larger cells exceed the budget; cells with the same training data as all
                     events, i.e. the cap is at least the largest selected sample, from the all-events cells), y = mean paired difference d =
                     score(cell) - score(full-data model) over the test samples (trial means, all folds pooled) with
                     its 95 % bootstrap CI (band; patients resampled, donors for Imstat); one line per method of
                     MAIN_METHODS (method colors); solid line at 0 (= full-data model), dotted line at -delta (PRIMARY_DELTA); bottom right
                     corner: 'All data: x | y | ...' = each method's full-data score (step 7, seed means, mean over
                     all test samples; 3 decimals, method colors); a line cut off by the resource budget (larger
                     cells not eligible because of a timeout / OOM / cutoff skip / post-hoc budget) ends with a
                     cross. One y-range for all panels (from MAIN_YMIN; R4.5: no truncated, differing axes).
    delta_per_events.pdf   one row per dataset, one column per method; x = training samples, y = mean paired
                     difference d = score(cell) - score(full-data model) over the test samples, with its 95 % CI
                     (band); one line per events cap (a line cut off by the resource budget ends with a cross, as in
                     delta_main.pdf); line at 0 annotated with the full-data score (3 decimals);
                     dotted line at -delta (PRIMARY_DELTA); red ring = minimal cell (paired non-inferiority
                     at delta: lower CI bound > -delta; greedy: fewest samples, then fewest events; STABLE). One
                     common y-range D_YLIM (lower values are cut off).
    delta_sensitivity.pdf   greedy minimal cell over the margin delta, exact (delta_steps.csv: the cell changes
                     exactly at the critical margins delta_crit of the cells, no delta grid); log axis SENS_XLIM:
                     panels A-J one per dataset (layout as delta_main.pdf, centered titles), y = its training samples
                     ('Training samples'), x = 'Non-inferiority margin δ'; one step line per method; vertical lines at
                     the SENS_DELTAS margins (config.DELTA dotted, config.DELTA_LENIENT dashed). No line where no cell
                     passes. Panels K / L (the free panels of the last row, one per SENS_DELTAS margin): per method a
                     box (method color, SUMMARY_BOX_ALPHA) of the minimal cell's training samples at that margin over
                     the datasets ('all' = mean training samples per fold; whiskers 1.5 IQR, no fliers), the datasets
                     as jittered points (config.DATASET_COLORS, SUMMARY_JITTER) behind the box; no y label (same axis
                     as the dataset panels). Bold panel letters A-L; legend beneath the figure (methods, margins,
                     datasets in config.PLOT_DATASETS order).

    minority_scatter.pdf   (as legacy fig6s_minority_count, with Δ) one row per dataset, one column per method; one
                     point per completed atom (status ok and in budget; cell x outer fold x trial, i.e. one trained
                     model): x = minority count of its training set = the smallest class count of the whole training
                     set (per-sample class counts after downsampling summed over the training samples, minimum over
                     all classes of the dataset, no class excluded; 0 if a class is missing from the training set;
                     symlog, so 0 is shown), y = Δ = mean over the fold's test samples of (atom score - full-data score); color =
                     training samples. Points below SCATTER_YMIN are drawn at it as open markers. r_S = Spearman
                     correlation of the panel's points, descriptive only (no p-value: the points share test samples
                     and nested training data, so they are not independent). Lines at 0 and -delta.

Training samples axis (x of delta_main / delta_per_events, y of delta_sensitivity): log2 scale, ticks = powers of 2;
'all' = all training samples of the fold, drawn at the mean number of training samples per fold (split CSVs: Imstat 100,
Flowcyt 24, LT 78.4, BLAST110 76-86) as a triangle; an open triangle at d = 0 marks the full-data model where the cell
(all samples, cap) is the step-7 model itself (cap >= every sample's events; full_alias). x-range shared within the
X_GROUPS groups (Imstat, Flowcyt, the LT datasets, the BLAST110 tubes), tick labels on every panel, no x-axis label
(explained in the caption). In delta_sensitivity, 'all' is its own tick (powers of 2 too close to it unlabelled).
minority_scatter colors the training samples by their position in X_GRID (the union of the sample grids).

Order, names and colors of the datasets and methods: config.py, section Plotting.

Env: fx_plot (envs/plot.yml)

Usage:
    python plot_training_data_requirements.py [--in DIR] [--out DIR]
        --in: output of training_data_requirements_eval.py (default results/training_data_requirements_eval; dummy:
              results/training_data_requirements_dummy_eval)
        --out: figure directory (default figures/training_data_requirements)

Inputs: <in>/curves.csv, <in>/minimal.csv, <in>/delta_steps.csv, <in>/sample_scores.csv, <in>/atoms.csv,
    <in>/train_class_counts/<dataset>.csv
Outputs: <out>/delta_main.pdf, <out>/delta_per_events.pdf, <out>/delta_sensitivity.pdf, <out>/minority_scatter.pdf
"""

import argparse
import csv
import os

import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy.stats import spearmanr

from config import (DATA_CURATED, DATA_SPLITS, RESULTS, FIGURES, PLOT_DATASETS, DATASET_NAMES, PLOT_METHODS, METHOD_NAMES,
                    METHOD_COLORS, DATASET_COLORS, PAGE_WIDTH, PAGE_HEIGHT, PLOT_RC, FONT_ANNOT, FONT_MIN, FONT_PANEL, DELTA,
                    DELTA_LENIENT)
from training_data_requirements import N_EVENTS, N_SAMPLES

# Final printed size: every figure is PAGE_WIDTH wide and at most PAGE_HEIGHT tall, font sizes FONT_* (config.py)
plt.rcParams.update(PLOT_RC)

OVERWRITE = True  # If False, existing figures are skipped

IN_DIR = os.path.join(RESULTS, 'training_data_requirements_eval')
OUT_DIR = os.path.join(FIGURES, 'training_data_requirements')

PRIMARY_DELTA = DELTA  # Margin of the minimal cell in delta_per_events.pdf
STABLE = True  # Minimal cell with the stability rule (primary since 2026-12-04, user)
MAIN_EVENTS = 300000 # 100000  # Events per training sample of delta_main.pdf (an N_EVENTS value or 'all')
MAIN_YMIN = -0.2  # Lower end of the y-axis of delta_main.pdf (lower values are cut off); None: from the data
MAIN_METHODS = ['rf', 'mlp']
CUT_MS, CUT_MEW = 3.5, 0.9  # Cross at the end of a line cut off by the resource budget (delta_main.pdf)  # Methods in delta_main.pdf (drawn in the order of config.PLOT_METHODS)
# Panel order of delta_main.pdf and delta_sensitivity.pdf (GRID_COLS per row; legend in the free panels of the last
# row): differs from config.PLOT_DATASETS so that rows pair the datasets
GRID_DATASETS = ['imstat', 'flowcyt', 'lt1', 'lt2', 'blast110_p1', 'blast110_p2', 'lt1b', 'lt2b', 'blast110_p3',
                 'blast110_p4']
GRID_COLS = 4
# x positions of the curve figures (equally spaced): the union of the sample grids of all datasets
X_GRID = sorted(set(v for g in N_SAMPLES.values() for v in g if v != 'all')) + ['all']
X_TICK_LABELED = (1, 2, 4, 8, 16, 32, 'all')  # Tick labels; the other grid positions get an unlabelled tick
X_TICKS = [1, 2, 4, 8, 16, 32, 64]  # Log2 axis of the training samples
# x-axis groups: panels of one group share the x-range (up to its largest 'all'); the others are independent
X_GROUPS = {'imstat': 'imstat', 'flowcyt': 'flowcyt', 'lt1': 'lt', 'lt2': 'lt', 'lt1b': 'lt', 'lt2b': 'lt',
            'blast110_p1': 'blast110', 'blast110_p2': 'blast110', 'blast110_p3': 'blast110',
            'blast110_p4': 'blast110'}
X_PAD = 1.25  # x-range: X_PAD-fold margin left of 1 and right of the group's largest 'all' (log scale)
ALL_MARKER, ALL_MS = '^', 2.6  # 'all' training samples (drawn at the mean number of training samples per fold)
X_LABELS = [str(v) if v in X_TICK_LABELED else '' for v in X_GRID]
EVENT_LABELS = {100: '100', 300: '300', 1000: '1k', 3000: '3k', 10000: '10k', 30000: '30k', 100000: '100k',
                300000: '300k', 'all': 'all'}
EVENT_CMAP = plt.get_cmap('magma')  # Color of the events cap, from EVENT_CMAP_RANGE[0] (smallest) to [1] ('all')
EVENT_CMAP_RANGE = (0.0, 0.8)
SENS_XLIM = (0.001, 0.1)  # delta range of delta_sensitivity.pdf (steps outside are cut off)
SENS_DELTAS = [(DELTA, ':'), (DELTA_LENIENT, '--')]  # delta_sensitivity.pdf: margins marked (line style) and summarized; primary first
SUMMARY_BOX_ALPHA = 0.4  # Summary panels: box opacity (the dataset points lie behind the boxes)
SUMMARY_JITTER = 0.15  # Summary panels: horizontal jitter of the dataset points (half width, in box widths)
D_YLIM = (-0.2, 0.05)  # y-range of delta_per_events.pdf
SHOW_CI = True  # CI bands in delta_per_events.pdf (delta_main.pdf always has them)
MINIMAL_COLOR = '#CC3311'  # Ring of the minimal cell in delta_per_events.pdf
FULL_LABEL_COLOR = '0.3'  # 'All data:' and the separators of the full-data scores in the Δ figures
LW = 0.8
MS = 1.8  # Marker size
GRID_COLOR = '0.9'
SAMPLES_CMAP = plt.get_cmap('viridis')  # minority_scatter.pdf: color = training samples (1 ... all)
SCATTER_YMIN = -0.3  # minority_scatter.pdf: lower end of the y-axis; lower points are drawn at it as open markers
SCATTER_MS = 2.0  # Marker size (points^2 for scatter: SCATTER_MS ** 2)


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------

def grid_value(v):
    return 'all' if str(v) == 'all' else int(float(v))


def read_table(path):
    t = pd.read_csv(path, dtype={'n_samples': str, 'n_events': str}, keep_default_na=False, na_values=[''])
    for c in ('n_samples', 'n_events'):
        t[c] = [grid_value(v) if isinstance(v, str) else np.nan for v in t[c]]
    return t


def x_pos(ns):
    return X_GRID.index(ns)


def n_train_all(dataset, _cache={}):
    """Mean number of training samples per outer fold (split CSV): the x position of 'all'."""
    if dataset not in _cache:
        with open(os.path.join(DATA_SPLITS, dataset + '.csv')) as f:
            rows = list(csv.DictReader(f))
        cols = [c for c in rows[0] if c.startswith('split_')]
        _cache[dataset] = np.mean([sum(r[c] == 'train' for r in rows) for c in cols])
    return _cache[dataset]


def x_val(ns, dataset):
    return n_train_all(dataset) if ns == 'all' else float(ns)


def full_alias(rows, dataset):
    """
    The step-7 alias of one curve (rows: all pooled rows of one method x dataset x events cap, incl. ineligible
    ones): if the curve has no 'all' training samples cell, (all samples, cap) has the training data of the full-data
    model (cap >= every sample's events; dropped by the manifest), so its d is 0 by construction. Returns None or
    (x of 'all', connect): connect = the curve's largest cell is eligible (the line runs on to the alias point).
    """
    if rows.empty or (rows['n_samples'] == 'all').any():
        return None
    last = max(rows['n_samples'])
    connect = bool(rows.loc[rows['n_samples'] == last, 'eligible'].astype(bool).all())
    return n_train_all(dataset), connect


def draw_curve(ax, g, col, color, cut=None, ms=MS, alias=None):
    """
    Line through g (sorted by x) with a dot per cell, a triangle at 'all' training samples and a cross at the cut
    (budget_cut) instead of a dot; markers drawn right after the line, so the plot order holds. alias (full_alias):
    open triangle at (x, 0) = the full-data model, joined to the line if connect.
    """
    if alias is not None and alias[1] and len(g):
        ax.plot([g['x'].iloc[-1], alias[0]], [g[col].iloc[-1], 0.0], color=color, lw=LW)
    ax.plot(g['x'], g[col], color=color, lw=LW)
    is_all = (g['n_samples'] == 'all').to_numpy()
    dot = ~is_all & (g['x'] != cut).to_numpy()
    ax.plot(g['x'][dot], g[col][dot], ls='', marker='o', ms=ms, color=color)
    ax.plot(g['x'][is_all], g[col][is_all], ls='', marker=ALL_MARKER, ms=ALL_MS, color=color)
    if cut is not None:
        ax.plot(cut, g.loc[g['x'] == cut, col].iloc[0], ls='', marker='x', ms=CUT_MS, mew=CUT_MEW, color=color)
    if alias is not None:
        ax.plot(alias[0], 0.0, ls='', marker=ALL_MARKER, ms=ALL_MS, mfc='white', mec=color, mew=0.7)


def sci_label(v):
    """Scientific notation (mathtext): 300000 -> 3 × 10^5, 10000 -> 10^4."""
    e = int(np.floor(np.log10(v)))
    m = v / 10.0 ** e
    m = '{:g}'.format(m)
    return '$10^{{{}}}$'.format(e) if m == '1' else '${} \\times 10^{{{}}}$'.format(m, e)


def event_color(ne):
    lo, hi = EVENT_CMAP_RANGE
    return EVENT_CMAP(lo + (hi - lo) * N_EVENTS.index(ne) / (len(N_EVENTS) - 1.0))


def score_label(dataset):
    k = len(pd.read_csv(os.path.join(DATA_CURATED, dataset, 'meta_labels.csv')))
    return 'F1 binary' if k == 2 else 'F1 macro'


def datasets_methods(curves):
    datasets = [d for d in PLOT_DATASETS if d in set(curves['dataset'])]
    methods = [m for m in PLOT_METHODS if m in set(curves['method'])]
    return datasets, methods


def pooled(curves):
    """Eligible cells of the scope 'pooled', sorted by n_samples."""
    c = curves[(curves['scope'] == 'pooled') & curves['eligible'].astype(bool)].copy()
    c['x'] = [x_val(ns, d) for ns, d in zip(c['n_samples'], c['dataset'])]
    return c.sort_values('x')


def full_data_scores(samples):
    """Full-data (step 7) score per method x dataset: mean of the seed means over the test samples, and its n."""
    b = samples.drop_duplicates(['method', 'dataset', 'sample'])
    return b.groupby(['method', 'dataset'])['baseline'].agg(['mean', 'count'])


def x_group_max(dataset):
    """Largest 'all' (mean training samples per fold) of the dataset's x group."""
    return max(n_train_all(d) for d, g in X_GROUPS.items() if g == X_GROUPS[dataset])


def setup_x(ax, dataset, labels=True):
    """log2 x-axis, range shared within the dataset's X_GROUPS group; ticks = powers of 2 inside the range."""
    hi = x_group_max(dataset) * X_PAD
    ticks = [t for t in X_TICKS if t < hi]
    ax.set_xscale('log', base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks] if labels else [])
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlim(1 / X_PAD, hi)
    ax.grid(axis='y', lw=0.3, color=GRID_COLOR)
    ax.set_axisbelow(True)


def annotate_full(ax, items, corner=False):
    """
    Full-data scores in a Δ panel (3 decimals): items = [(score, color)], one per method. Default: the numbers only,
    above the y = 0 line at the left end; corner=True: 'All data: x | y | ...' in the bottom right corner, each number
    in its color.
    """
    stroke = [pe.withStroke(linewidth=1.5, foreground='white')]
    if not corner:  # One line of text at the 0 line (one color: the first item's)
        ax.annotate(' | '.join('{:.3f}'.format(v) for v, _ in items), xy=(0.02, 0),
                    xycoords=('axes fraction', 'data'), xytext=(0, 1), textcoords='offset points', ha='left',
                    va='bottom', fontsize=FONT_MIN, color=items[0][1], zorder=5, path_effects=stroke)
        return
    parts = [TextArea('All data:', textprops=dict(fontsize=FONT_MIN, color=FULL_LABEL_COLOR, path_effects=stroke))]
    for k, (v, color) in enumerate(items):
        if k:
            parts.append(TextArea('|', textprops=dict(fontsize=FONT_MIN, color=FULL_LABEL_COLOR)))
        parts.append(TextArea('{:.3f}'.format(v), textprops=dict(fontsize=FONT_MIN, color=color, path_effects=stroke)))
    box = AnchoredOffsetbox(loc='lower right', child=HPacker(children=parts, pad=0, sep=2), pad=0.1, borderpad=0.4,
                            frameon=False)
    box.set_zorder(5)
    ax.add_artist(box)


def event_lines(ax, c, col, lo=None, hi=None, rows=None, dataset=None, atoms=None):
    """
    One line per events cap of a method x dataset (c: pooled eligible rows; rows: all pooled rows, for the step-7
    alias and, with atoms, the budget cut); optional CI band from columns lo / hi. Lines in N_EVENTS order, each with
    its markers (draw_curve), so the plot order holds.
    """
    for ne in N_EVENTS:
        g = c[c['n_events'] == ne]
        if g.empty:
            continue
        color = event_color(ne)
        alias = full_alias(rows[rows['n_events'] == ne], dataset) if rows is not None else None
        cut = None
        if rows is not None and atoms is not None:
            r = rows[rows['n_events'] == ne]
            cut = budget_cut(r, atoms, r['method'].iloc[0], dataset) if len(r) else None
        draw_curve(ax, g, col, color, cut, alias=alias)
        if SHOW_CI and lo is not None:
            ax.fill_between(g['x'], g[lo], g[hi], color=color, alpha=0.15, lw=0)


def event_legend(fig, extra):
    handles = [Line2D([], [], color=event_color(ne), lw=LW, marker='o', ms=MS, label='all' if ne == 'all' else sci_label(ne))
               for ne in N_EVENTS] + extra
    # Two rows: the events caps, then the other entries (pads to len(N_EVENTS) columns; legend fills column-wise)
    n = len(N_EVENTS)
    extra = handles[n:] + [Line2D([], [], ls='', label='')] * (n - len(handles[n:]))
    handles = [h for pair in zip(handles[:n], extra) for h in pair]
    fig.legend(handles=handles, loc='outside lower center', ncol=n, frameon=False,
               title='Events per training sample', columnspacing=1.0, handlelength=1.5)


def row_col_labels(axes, datasets, methods, ylabel, xlabel=True):
    for j, m in enumerate(methods):
        axes[0, j].set_title(METHOD_NAMES[m])
    for i, d in enumerate(datasets):
        axes[i, 0].set_ylabel('{}\n{}'.format(DATASET_NAMES[d], ylabel(d)))
    for j in range(len(methods)) if xlabel else ():
        axes[-1, j].set_xlabel('Training samples')


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------

def panel_grid(curves, row_height, sharex=True, **kwargs):
    """Datasets in GRID_DATASETS order (those present), and a figure with GRID_COLS panels per row."""
    present = set(curves['dataset'])
    datasets = [d for d in GRID_DATASETS if d in present]
    n_rows = int(np.ceil(len(datasets) / float(GRID_COLS)))
    fig, axes = plt.subplots(n_rows, GRID_COLS, figsize=(PAGE_WIDTH, row_height * n_rows), sharex=sharex,
                             constrained_layout=True, squeeze=False, **kwargs)
    return datasets, fig, axes


def grid_legend(fig, axes, n_used, handles, title=None):
    """Removes the unused panels; legend in one axis spanning the free panels of the last row (else below)."""
    n_rows, n_cols = axes.shape
    n_free = n_rows * n_cols - n_used
    for ax in axes.ravel()[n_used:]:
        ax.remove()
    if n_free:
        lax = fig.add_subplot(axes[0, 0].get_gridspec()[n_rows - 1, n_cols - n_free:])
        lax.axis('off')
        lax.legend(handles=handles, loc='center', frameon=False, title=title)
    else:
        fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False, title=title)


def curves_at_events(curves, n_events):
    """
    Curve rows (all scopes) at one events cap. A cell the manifest dropped in every lane (the cap is at least the
    largest selected training sample, so the training data equal those of (n_samples, 'all')) is taken from the
    (n_samples, 'all') row, e.g. the whole curve for datasets whose samples all have fewer events than the cap.
    """
    keys = ['scope', 'method', 'dataset', 'n_samples']
    at = curves[curves['n_events'] == n_events]
    alt = curves[curves['n_events'] == 'all']
    have = set(map(tuple, at[keys].to_numpy()))
    fill = alt[[k not in have for k in map(tuple, alt[keys].to_numpy())]]
    return pd.concat([at, fill], ignore_index=True)


def budget_cut(cur, atoms, method, dataset):
    """
    x position of the last eligible cell of one curve (pooled rows at one events cap, incl. ineligible ones) if the
    curve is cut off by the resource budget there, else None: some larger cell is not eligible and one of its atoms
    exceeded the budget (timeout, OOM, skipped by a cutoff, or not in budget post hoc).
    """
    g = cur[(cur['method'] == method) & (cur['dataset'] == dataset)].copy()
    g['x'] = [x_val(ns, dataset) for ns in g['n_samples']]
    ok = g[g['eligible'].astype(bool)]
    if ok.empty:
        return None
    last = ok['x'].max()
    beyond = g[(g['x'] > last) & ~g['eligible'].astype(bool)]
    if beyond.empty:
        return None
    a = atoms[(atoms['method'] == method) & (atoms['dataset'] == dataset)]
    cells = set(zip(beyond['n_samples'], beyond['n_events']))
    a = a[[k in cells for k in zip(a['n_samples'], a['n_events'])]]
    over = a['status'].isin(['timeout', 'oom', 'skipped']) | ~a['in_budget'].astype(bool)
    return last if over.any() else None


def plot_delta_main(curves, samples, atoms, path, n_events, methods):
    """
    Main figure (n_events events per sample for all methods), one panel per dataset (GRID_DATASETS order), one line
    per method of `methods`: the mean paired difference d to the full-data model with its CI, lines at 0 and -delta,
    the full-data scores in the bottom right corner. A line cut off by the resource budget (budget_cut) ends with a
    cross instead of a dot.
    """
    cur = curves_at_events(curves, n_events)
    cur = cur[cur['scope'] == 'pooled']
    c = pooled(cur)
    methods = [m for m in PLOT_METHODS if m in methods and m in set(curves['method'])]
    c = c[c['method'].isin(methods)]
    full = full_data_scores(samples)
    col, lo, hi = 'mean_d', 'ci_low', 'ci_high'
    datasets, fig, axes = panel_grid(curves, 0.18 * PAGE_HEIGHT, sharex=False, sharey=True)
    n_cols = GRID_COLS
    axes2d, axes = axes, axes.ravel()
    # One range for all panels: from MAIN_YMIN (lower values are cut off; None: the lowest CI bound, at least -2
    # delta) up to the highest CI bound (at least delta)
    ymin = MAIN_YMIN if MAIN_YMIN is not None else min(np.floor(np.nanmin(c[lo]) * 50) / 50.0, -2 * PRIMARY_DELTA)
    ylim = (ymin, max(np.ceil(np.nanmax(c[hi]) * 50) / 50.0, PRIMARY_DELTA))
    for k, d in enumerate(datasets):
        ax = axes[k]
        ax.axhline(0, color='0.3', lw=0.5)
        ax.axhline(-PRIMARY_DELTA, color='0.3', lw=LW, ls=':')
        for m in methods:
            g = c[(c['dataset'] == d) & (c['method'] == m)]
            color = METHOD_COLORS[m]
            cut = budget_cut(cur, atoms, m, d)
            alias = full_alias(cur[(cur['dataset'] == d) & (cur['method'] == m)], d)
            draw_curve(ax, g, col, color, cut, alias=alias)
            ax.fill_between(g['x'], g[lo], g[hi], color=color, alpha=0.2, lw=0)
        annotate_full(ax, [(full.loc[(m, d), 'mean'], METHOD_COLORS[m]) for m in methods if (m, d) in full.index],
                      corner=True)
        setup_x(ax, d)  # x tick labels on every panel, no x-axis label
        ax.set_ylim(*ylim)
        ax.set_title(DATASET_NAMES[d])
        ax.set_ylabel('Δ ' + score_label(d))
        ax.text(-0.02, 1.02, chr(ord('A') + k), transform=ax.transAxes, fontsize=FONT_PANEL, fontweight='bold',
                ha='right', va='bottom')
    handles = [Line2D([], [], color=METHOD_COLORS[m], lw=LW, marker='o', ms=MS, label=METHOD_NAMES[m])
               for m in methods]
    handles += [Line2D([], [], color='0.3', lw=LW, ls=':', label='−δ = −{}'.format(PRIMARY_DELTA)),
                Line2D([], [], color='0.3', ls='', marker=ALL_MARKER, ms=ALL_MS, label='all training samples'),
                Line2D([], [], color='0.3', ls='', marker=ALL_MARKER, ms=ALL_MS, mfc='white', mew=0.7,
                       label='all data'),
                Line2D([], [], color='0.3', ls='', marker='x', ms=CUT_MS, mew=CUT_MEW, label='budget limit')]
    title = '{} events per training sample'.format('All' if n_events == 'all' else sci_label(n_events))
    grid_legend(fig, axes2d, len(datasets), handles, title)
    fig.savefig(path)
    plt.close(fig)


def plot_delta_per_events(curves, minimal, samples, atoms, path):
    """Mean paired difference to the full-data model per events cap, with the minimal cell at PRIMARY_DELTA."""
    c = pooled(curves)
    full = full_data_scores(samples)
    datasets, methods = datasets_methods(curves)
    mn = minimal[(minimal['scope'] == 'pooled') & (minimal['criterion'] == 'noninf')
                 & np.isclose(minimal['delta'], PRIMARY_DELTA) & (minimal['order'] == 'greedy')
                 & (minimal['stable'].astype(bool) == STABLE) & minimal['found'].astype(bool)]
    fig, axes = plt.subplots(len(datasets), len(methods), figsize=(PAGE_WIDTH, PAGE_HEIGHT), sharex=False,
                             sharey=True, constrained_layout=True, squeeze=False)
    for i, d in enumerate(datasets):
        for j, m in enumerate(methods):
            ax = axes[i, j]
            ax.axhline(0, color='0.3', lw=0.5)
            ax.axhline(-PRIMARY_DELTA, color='0.3', lw=LW, ls=':')
            g = c[(c['dataset'] == d) & (c['method'] == m)]
            rows = curves[(curves['scope'] == 'pooled') & (curves['dataset'] == d) & (curves['method'] == m)]
            event_lines(ax, g, 'mean_d', 'ci_low', 'ci_high', rows=rows, dataset=d, atoms=atoms)
            r = mn[(mn['dataset'] == d) & (mn['method'] == m)]
            if len(r):
                r = r.iloc[0]
                ax.plot(x_val(r['n_samples'], d), r['mean_d'], 'o', ms=5.5, mfc='none', mec=MINIMAL_COLOR, mew=1.2,
                        zorder=4)
            if (m, d) in full.index:
                annotate_full(ax, [(full.loc[(m, d), 'mean'], '0.2')])
            setup_x(ax, d)  # x tick labels on every panel, no x-axis label
            ax.set_ylim(*D_YLIM)
    row_col_labels(axes, datasets, methods, lambda d: 'Δ ' + score_label(d), xlabel=False)
    event_legend(fig, [Line2D([], [], color='0.3', ls='', marker=ALL_MARKER, ms=ALL_MS, label='all samples'),
                       Line2D([], [], color='0.3', ls='', marker=ALL_MARKER, ms=ALL_MS, mfc='white', mew=0.7,
                              label='all data'),
                       Line2D([], [], color='0.3', lw=LW, ls=':', label='−δ = −{}'.format(PRIMARY_DELTA)),
                       Line2D([], [], color='0.3', ls='', marker='x', ms=CUT_MS, mew=CUT_MEW, label='budget limit'),
                       Line2D([], [], ls='', marker='o', ms=5.5, mfc='none', mec=MINIMAL_COLOR, mew=1.2,
                              label='minimal')])
    fig.savefig(path)
    plt.close(fig)


def count_label(v, _pos=None):
    """Tick label of a count axis: 0, 1, 10, 100, 1k, 10k, 100k, 1M, ..."""
    for div, suffix in ((1e6, 'M'), (1e3, 'k')):
        if v >= div:
            return '{:g}{}'.format(v / div, suffix)
    return '{:g}'.format(v)


def minority_counts(in_dir, dataset):
    """
    Minority count of every training set of the dataset: {(split, trial, n_samples, n_events): count}, count = the
    smallest class count of the whole training set (per-sample class counts summed over the training samples, minimum
    over all classes of the dataset; 0 if a class is missing). From <in>/train_class_counts/<dataset>.csv.
    """
    t = read_table(os.path.join(in_dir, 'train_class_counts', dataset + '.csv'))
    cols = [c for c in t.columns if c.startswith('n_') and c[2:].isdigit()]
    g = t.groupby(['split', 'trial', 'n_samples', 'n_events'], sort=False)[cols].sum()
    return dict(zip(g.index, g.to_numpy().min(axis=1)))


def panel_letter(ax, k):
    """Bold panel letter k (0 = A) left above the panel (as delta_main.pdf)."""
    ax.text(-0.02, 1.02, chr(ord('A') + k), transform=ax.transAxes, fontsize=FONT_PANEL, fontweight='bold',
            ha='right', va='bottom')


def minimal_at(steps, delta):
    """Rows of steps (one order x stable x scope) whose interval contains delta: the minimal cell per method x dataset."""
    return steps[(steps['delta_low'] < delta) & (delta <= steps['delta_high'])]


def plot_sensitivity_summary(ax, st, datasets, methods, delta):
    """
    Summary panel: per method a box (method color) of the minimal cell's training samples at delta over the datasets
    ('all' = mean training samples per fold), the datasets as jittered points (dataset colors) behind the box.
    """
    cells = minimal_at(st, delta)
    rng = np.random.default_rng(0)  # Fixed jitter
    for j, m in enumerate(methods):
        g = cells[(cells['method'] == m) & cells['dataset'].isin(datasets)]
        y = np.array([x_val(ns, d) for ns, d in zip(g['n_samples'], g['dataset'])])
        if not len(y):
            continue
        x = j + rng.uniform(-SUMMARY_JITTER, SUMMARY_JITTER, len(y))
        ax.scatter(x, y, s=SCATTER_MS ** 2, c=[DATASET_COLORS[d] for d in g['dataset']], lw=0, zorder=1)
        ax.boxplot([y], positions=[j], widths=0.6, patch_artist=True, showfliers=False, zorder=2,
                   boxprops=dict(facecolor=METHOD_COLORS[m], alpha=SUMMARY_BOX_ALPHA, lw=LW * 0.6),
                   medianprops=dict(color='black', lw=LW), whiskerprops=dict(lw=LW * 0.6),
                   capprops=dict(lw=LW * 0.6))
    n_max = max(n_train_all(d) for d in datasets)
    ax.set_yscale('log', base=2)
    ax.set_yticks([t for t in X_TICKS if t < n_max * 1.25])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: '{:g}'.format(v)))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.set_ylim(0.8, n_max * 1.25)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([METHOD_NAMES[m].replace(' classifier', '') for m in methods])  # Short: colors in the legend
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.set_title('δ = {:g}'.format(delta))
    ax.grid(axis='y', lw=0.3, color=GRID_COLOR)
    ax.set_axisbelow(True)


def plot_sensitivity(curves, steps, path):
    """
    Training samples of the greedy minimal cell over delta (exact steps), one panel per dataset (GRID_DATASETS order),
    one step line per method; summary panels (one per SENS_DELTAS margin) in the free panels of the last row; legend
    beneath the figure.
    """
    methods = datasets_methods(curves)[1]
    st = steps[(steps['scope'] == 'pooled') & (steps['order'] == 'greedy') & (steps['stable'].astype(bool) == STABLE)]
    lo, hi = SENS_XLIM
    datasets, fig, axes = panel_grid(curves, 0.16 * PAGE_HEIGHT)
    n_rows, n_cols = axes.shape
    if n_rows * n_cols - len(datasets) < len(SENS_DELTAS):
        raise ValueError('not enough free panels for the summary panels')
    for k, d in enumerate(datasets):
        ax = axes[k // n_cols, k % n_cols]
        for m in methods:
            color = METHOD_COLORS[m]
            g = st[(st['dataset'] == d) & (st['method'] == m)].sort_values('delta_low')
            g = g[(g['delta_high'] > lo) & (g['delta_low'] < hi)]  # Steps inside the window
            if not len(g):  # No results of this method on this dataset, or no cell passes in the window
                continue
            x = list(np.clip(g['delta_low'].to_numpy(dtype=float), lo, hi)) + [hi]
            y = [x_val(v, d) for v in g['n_samples']]
            ax.step(x, y + y[-1:], where='post', color=color, lw=LW)
        n_all = n_train_all(d)  # log2 axis; 'all' as its own tick (powers of 2 too close to it unlabelled)
        ticks = [t for t in X_TICKS if t * 1.4 < n_all]
        ax.set_yscale('log', base=2)
        ax.set_yticks(ticks + [n_all])
        ax.set_yticklabels([str(t) for t in ticks] + ['all'])
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.set_ylim(0.8, n_all * 1.25)
        if k % n_cols == 0:  # First dataset of a row: y label (the others have the same axes)
            ax.set_ylabel('Training samples')
        ax.set_title(DATASET_NAMES[d])
        panel_letter(ax, k)
        ax.set_xscale('log')
        ax.set_xlim(lo, hi)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([0.001, 0.01, 0.1])
        ax.set_xticklabels(['0.001', '0.01', '0.1'])
        for delta, ls in SENS_DELTAS:
            ax.axvline(delta, color='0.3', lw=LW, ls=ls)
        ax.grid(axis='y', lw=0.3, color=GRID_COLOR)
        ax.set_axisbelow(True)
        if k + n_cols >= len(datasets):  # Lowest panel of its column: x label and tick labels
            ax.set_xlabel('Non-inferiority margin δ')
            ax.xaxis.set_tick_params(labelbottom=True)
    # Free panels of the last row: replaced by unshared axes, the first len(SENS_DELTAS) get the summaries
    gs = axes[0, 0].get_gridspec()
    for i, k in enumerate(range(len(datasets), n_rows * n_cols)):
        axes.ravel()[k].remove()
        if i < len(SENS_DELTAS):
            sax = fig.add_subplot(gs[k // n_cols, k % n_cols])
            plot_sensitivity_summary(sax, st, datasets, methods, SENS_DELTAS[i][0])  # No y label: keeps the grid
            panel_letter(sax, len(datasets) + i)
    handles = [Line2D([], [], color=METHOD_COLORS[m], lw=LW, label=METHOD_NAMES[m]) for m in methods]
    handles += [Line2D([], [], color='0.3', lw=LW, ls=ls, label='δ = {:g}'.format(delta)) for delta, ls in SENS_DELTAS]
    handles += [Line2D([], [], ls='', marker='o', ms=SCATTER_MS * 1.5, mew=0, color=DATASET_COLORS[d],
                       label=DATASET_NAMES[d]) for d in PLOT_DATASETS if d in datasets]  # Plot order
    fig.legend(handles=handles, loc='outside lower center', ncol=int(np.ceil(len(handles) / 2.0)), frameon=False,
               columnspacing=1.0, handlelength=1.8)
    fig.savefig(path)
    plt.close(fig)


def atom_points(in_dir, samples):
    """
    One row per completed atom (status ok and in budget): method, dataset, split, trial, n_samples, n_events, minority
    (smallest class count of its training set, minority_counts) and d (mean over the fold's test samples of the
    atom's score - the full-data score; samples where either is undefined are left out).
    """
    a = read_table(os.path.join(in_dir, 'atoms.csv'))
    a = a[(a['status'] == 'ok') & a['in_budget'].astype(bool)]
    cell = ['method', 'dataset', 'n_samples', 'n_events', 'split']
    rows = []
    for d, g in a.groupby('dataset', sort=False):
        mc = minority_counts(in_dir, d)
        s = samples[samples['dataset'] == d]
        for t in sorted(g['trial'].unique()):
            diff = (s['score_t{}'.format(t)] - s['baseline']).rename('d')
            mean_d = pd.concat([s[cell], diff], axis=1).groupby(cell, sort=False)['d'].mean()
            gt = g[g['trial'] == t]
            keys = list(zip(gt['method'], gt['dataset'], gt['n_samples'], gt['n_events'], gt['split']))
            rows.append(pd.DataFrame({
                'method': gt['method'].to_numpy(), 'dataset': d, 'split': gt['split'].to_numpy(), 'trial': t,
                'n_samples': gt['n_samples'].to_numpy(), 'n_events': gt['n_events'].to_numpy(),
                'minority': [mc.get((sp, t, ns, ne), np.nan) for sp, ns, ne in
                             zip(gt['split'], gt['n_samples'], gt['n_events'])],
                'd': [mean_d.get(k, np.nan) for k in keys]}))
    return pd.concat(rows, ignore_index=True)


def plot_minority_scatter(curves, samples, in_dir, path):
    """Δ against the minority count of the training set, one point per completed atom, dataset x method grid."""
    pts = atom_points(in_dir, samples)
    pts = pts[np.isfinite(pts['d']) & np.isfinite(pts['minority'])]
    datasets, methods = datasets_methods(curves)
    ymax = max(PRIMARY_DELTA, np.ceil(pts['d'].max() * 50) / 50.0)
    xmax = pts['minority'].max()
    norm = len(X_GRID) - 1.0
    fig, axes = plt.subplots(len(datasets), len(methods), figsize=(PAGE_WIDTH, PAGE_HEIGHT), sharey=True,
                             constrained_layout=True, squeeze=False)
    for i, d in enumerate(datasets):
        for j, m in enumerate(methods):
            ax = axes[i, j]
            ax.axhline(0, color='0.3', lw=0.5)
            ax.axhline(-PRIMARY_DELTA, color='0.3', lw=LW, ls=':')
            g = pts[(pts['dataset'] == d) & (pts['method'] == m)].copy()
            g['c'] = [x_pos(v) / norm for v in g['n_samples']]
            g = g.sort_values('c')  # More training samples drawn on top
            low = g['d'] < SCATTER_YMIN
            ax.scatter(g.loc[~low, 'minority'], g.loc[~low, 'd'], s=SCATTER_MS ** 2, c=SAMPLES_CMAP(g.loc[~low, 'c']),
                       lw=0, alpha=0.6, rasterized=True)
            ax.scatter(g.loc[low, 'minority'], np.full(low.sum(), SCATTER_YMIN), s=SCATTER_MS ** 2,
                       facecolors='none', edgecolors=SAMPLES_CMAP(g.loc[low, 'c']), lw=0.4, alpha=0.6, clip_on=False,
                       rasterized=True)
            if len(g) >= 3:
                r = spearmanr(g['minority'], g['d'])[0]
                ax.text(0.03, 0.95, 'r$_S$ = {:.2f}'.format(r), transform=ax.transAxes, ha='left', va='top',
                        fontsize=FONT_MIN, path_effects=[pe.withStroke(linewidth=1.5, foreground='white')])
            ax.set_xscale('symlog', linthresh=1)
            ax.set_xlim(-0.3, xmax * 2)
            ax.xaxis.set_major_locator(FixedLocator([0] + [10 ** e for e in range(0, 9, 2) if 10 ** e <= xmax * 2]))
            ax.xaxis.set_major_formatter(FuncFormatter(count_label))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(SCATTER_YMIN, ymax)
            ax.grid(axis='y', lw=0.3, color=GRID_COLOR)
            ax.set_axisbelow(True)
            if i < len(datasets) - 1:
                ax.set_xticklabels([])
    row_col_labels(axes, datasets, methods, lambda d: 'Δ ' + score_label(d))
    for j in range(len(methods)):
        axes[-1, j].set_xlabel('Minority count')
    shown = ['1', '2', '4', '8', '16', '32', '64', 'all']
    handles = [Line2D([], [], ls='', marker='o', ms=SCATTER_MS + 1, mec='none',
                      mfc=SAMPLES_CMAP(X_GRID.index('all' if v == 'all' else int(v)) / norm), label=v) for v in shown]
    handles += [Line2D([], [], color='0.3', lw=LW, ls=':', label='−δ = −{}'.format(PRIMARY_DELTA)),
                Line2D([], [], ls='', marker='o', ms=SCATTER_MS + 1, mfc='none', mec='0.3', mew=0.4,
                       label='below {}'.format(SCATTER_YMIN))]
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False,
               title='Training samples', columnspacing=1.0, handlelength=1.0)
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------

def main(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    curves = read_table(os.path.join(in_dir, 'curves.csv'))
    minimal = read_table(os.path.join(in_dir, 'minimal.csv'))
    steps = read_table(os.path.join(in_dir, 'delta_steps.csv'))
    samples = read_table(os.path.join(in_dir, 'sample_scores.csv'))
    atoms = read_table(os.path.join(in_dir, 'atoms.csv'))
    figures = [
        ('delta_main.pdf', lambda p: plot_delta_main(curves, samples, atoms, p, MAIN_EVENTS, MAIN_METHODS)),
        ('delta_per_events.pdf', lambda p: plot_delta_per_events(curves, minimal, samples, atoms, p)),
        ('delta_sensitivity.pdf', lambda p: plot_sensitivity(curves, steps, p)),
        ('minority_scatter.pdf', lambda p: plot_minority_scatter(curves, samples, in_dir, p)),
    ]
    for name, plot in figures:
        path = os.path.join(out_dir, name)
        if os.path.exists(path) and not OVERWRITE:
            continue
        plot(path)
        print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR, help='eval output (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='figure directory (default: %(default)s)')
    args = parser.parse_args()
    main(os.path.abspath(args.in_dir), os.path.abspath(args.out))
