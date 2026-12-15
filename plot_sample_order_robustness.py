"""
Sample order robustness (sample_order_robustness_eval.py): the lower 95 % CI bound of every trial at the step-8 minimal
cell, for both margins and both sampling schemes.

    ci_low_strips.pdf  one panel per dataset (config.PLOT_DATASETS order, GRID_COLS per row), x = method
                       (config.PLOT_METHODS order); per method four strips (SLOTS: delta 0.02 / 0.04 x scheme random /
                       round robin), one point per trial (lower 95 % patient cluster bootstrap CI bound of the mean
                       paired d = trial score - step-7 seed-mean score, folds pooled), with a box (quartiles, whiskers
                       1.5 IQR, no fliers). Color = margin (DELTA_COLORS), round robin a lighter shade. Dotted lines at
                       -delta in the margin colors: a trial is non-inferior iff its point lies above the line of its
                       margin. Black diamond = step-8 lower CI bound of the same cell (the value that selected the cell;
                       identical for both schemes). Trials with a failed fold (incomplete) as grey crosses at their
                       partial bound, not in the box. Above each strip: the number of non-inferior trials
                       (pass_rates.csv n_noninferior; incomplete trials count as not passing) out of n_trials = 100; '–'
                       where the strip does not exist (round robin on Flowcyt; SOM Flowcyt at 0.02, whose minimal cell
                       is all data). One y-range for the whole figure (all points).
    ci_low_strips_random.pdf  identical, but only the random scheme (SLOTS_RANDOM: two wider strips per method, color =
                       margin, legend without the scheme).
    decision_bars.pdf  the test decision of every trial (pass_rates.csv): one panel per margin, one horizontal 100 %
                       stacked bar per method x dataset (random scheme), grouped by dataset (config.PLOT_DATASETS
                       order, methods in config.PLOT_METHODS order), split into non-inferior (CI above -delta; margin
                       color), inconclusive (-delta within the CI; light grey), inferior (CI below -delta; dark grey)
                       and incomplete (a fold failed; hatched). Bottom group 'All datasets': the counts pooled over the
                       datasets per method (percent of the trials run). '–' where the cell was not run (SOM Flowcyt at
                       0.02).
    decision_bars_schemes.pdf  the same with two bars per method (random, round robin in a lighter shade); Flowcyt
                       has no round robin.
    scheme_delta.pdf   round robin vs random, descriptive (no test): two panels, left the difference of the pass rates
                       (round robin - random, pass_rates.csv), right the difference of the mean over the complete trials
                       of the per-trial mean d (trial_scores.csv); y = dataset (config.PLOT_DATASETS order, only
                       datasets with round robin, so no Flowcyt), one row per dataset with one point per margin x
                       method (color = margin, marker SCHEME_MARKERS), each with a small vertical offset
                       (SCHEME_STEP; margins first, then methods), semi-transparent fills; line at 0.
    ci_caterpillar_<delta>.pdf  one figure per margin (random scheme): one panel per dataset (as the strips), x =
                       method; per method the complete trials sorted by ci_low (ascending, so the non-inferior ones on
                       the right), each trial a vertical line from ci_low to ci_high (95 % patient cluster bootstrap CI
                       of the mean paired d) with a dot at its mean d; line color = decision (non-inferior: margin
                       color, inconclusive: mid grey, inferior: near black). Right of each block: the step-8 CI of the
                       cell (thick black line, open diamond at its mean d). Dotted line at -delta, grey line at 0. Above each
                       block: a small 100 % stacked bar of the counts inferior · inconclusive · non-inferior (decision
                       colors) over the x span of the trial lines, so each segment sits above the trials of its
                       decision (plot_caterpillar(bars=False) leaves it out); above it the three counts, left-aligned
                       and evenly spaced from the start of the trial span, and '+n incomplete' (left-aligned) where a
                       fold failed (incomplete trials are not drawn); '–' where the cell was not run. One y-range per
                       figure.

Env: fx_plot (envs/plot.yml)

Usage:
    python plot_sample_order_robustness.py [--in DIR] [--out DIR]
        --in: sample_order_robustness_eval.py output (default results/sample_order_robustness_eval; reads
              trial_scores.csv, pass_rates.csv, uncompressed or .csv.gz)
        --out: figure directory (default figures/sample_order_robustness)
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

from config import (RESULTS, FIGURES, PLOT_METHODS, PLOT_DATASETS, METHOD_NAMES, DATASET_NAMES, PAGE_WIDTH,
                    PAGE_HEIGHT, PLOT_RC, FONT_MIN, FONT_ANNOT, DELTA, DELTA_LENIENT)

# Final printed size: PAGE_WIDTH wide, font sizes FONT_* (config.py)
plt.rcParams.update(PLOT_RC)

IN_DIR = os.path.join(RESULTS, 'sample_order_robustness_eval')
OUT_DIR = os.path.join(FIGURES, 'sample_order_robustness')
OVERWRITE = True  # If False, existing figures are skipped

GRID_COLS = 2
HEIGHT = PAGE_HEIGHT * 0.95  # inch, incl. the legend
DELTAS = [DELTA, DELTA_LENIENT]
SCHEME_NAMES = {'random': 'random', 'round_robin': 'round robin'}
DELTA_COLORS = {DELTA: '#4477AA', DELTA_LENIENT: '#CC6677'}  # Paul Tol's 'bright' blue / red
LIGHTEN = 0.5  # Round robin: mix of the margin color with white
# Strips per method: (delta, scheme) and the x offset from the method's position (methods 1 apart)
SLOTS = [(DELTA, 'random', -0.33), (DELTA, 'round_robin', -0.14), (DELTA_LENIENT, 'random', 0.14),
         (DELTA_LENIENT, 'round_robin', 0.33)]
# The same for ci_low_strips_random.pdf (random scheme only)
SLOTS_RANDOM = [(DELTA, 'random', -0.2), (DELTA_LENIENT, 'random', 0.2)]
BOX_WIDTH = 0.15
BOX_WIDTH_RANDOM = 0.25
JITTER = 0.3  # Half-width of the uniform horizontal jitter of the points, as a fraction of the box width
POINT_S = 1.2  # Scatter marker area (pt^2)
POINT_ALPHA = 0.45
STEP8_MS = 2.6
LW = 0.5
GRID_COLOR = '0.9'
SEED = 0  # Jitter
# scheme_delta.pdf
SCHEME_HEIGHT = 2.0  # inch, incl. the legend
SCHEME_MARKERS = {'mlp': 'o', 'som': 's', 'rf': '^', 'hgb': 'D'}
SCHEME_MS = 2.8
SCHEME_FILL_ALPHA = 0.7  # Marker fills semi-transparent (edges opaque), so exact ties show through
SCHEME_STEP = 0.02  # y spacing of the points (margin x method) within a dataset row (datasets 1 apart)
# decision_bars*.pdf
BARS_HEIGHT = PAGE_HEIGHT * 0.6  # inch, incl. the legend
BARS_HEIGHT_SCHEMES = PAGE_HEIGHT * 0.9
BAR_H = 0.8  # Bar thickness (1 = no gap between the bars of a group)
GROUP_GAP = 0.8  # Extra space between datasets (in bars)
INCONCLUSIVE_COLOR = '0.85'
INFERIOR_COLOR = '0.25'
INCOMPLETE_HATCH = '//////'
# ci_caterpillar_<delta>.pdf
CAT_LEFT, CAT_RIGHT = -0.42, 0.26  # x range of the trial lines around a method's position
CAT_STEP8_OFF = 0.36  # x offset of the step-8 CI
CAT_LW = 0.3
CAT_DOT_S = 0.25  # Scatter marker area (pt^2) of the trial means
CAT_STEP8_LW = 1.0
CAT_STEP8_MS = 1.8
CAT_BAR_Y0, CAT_BAR_H = 1.015, 0.035  # Bottom and height of the count bars (axes fraction)
CAT_COUNT_STEP = 0.25  # x spacing of the counts (data units, methods 1 apart)
CAT_COLORS = {'inconclusive': '0.65', 'inferior': '0.1'}  # noninferior: margin color
DECISIONS = ['n_noninferior', 'n_inconclusive', 'n_inferior', 'n_incomplete']
DECISION_NAMES = {'n_noninferior': 'non-inferior', 'n_inconclusive': 'inconclusive', 'n_inferior': 'inferior',
                  'n_incomplete': 'incomplete'}


def read_table(in_dir, name, **kwargs):
    """name.csv from in_dir, or name.csv.gz if only the compressed file exists; kwargs to pd.read_csv."""
    path = os.path.join(in_dir, name + '.csv')
    return pd.read_csv(path if os.path.exists(path) else path + '.gz', **kwargs)


def shade(delta, scheme):
    """Strip color: the margin color, lightened for round robin."""
    c = np.array(to_rgb(DELTA_COLORS[delta]))
    return tuple(c + (1 - c) * LIGHTEN) if scheme == 'round_robin' else tuple(c)


def plot_strips(trials, passes, path, slots=SLOTS, box_width=BOX_WIDTH):
    """Lower CI bounds per trial as strips + boxes, one panel per dataset (module docstring); slots: strips per method
    ((delta, scheme, x offset)), box_width: width of a strip's box."""
    schemes = sorted(set(s for _, s, _ in slots))
    jitter = JITTER * box_width
    trials = trials.assign(delta=trials['delta'].round(6), complete=trials['complete'].astype(bool))
    passes = passes.assign(delta=passes['delta'].round(6)).set_index(['delta', 'runner', 'dataset', 'scheme'])
    datasets = [d for d in PLOT_DATASETS if d in set(trials['dataset'])]
    methods = [m for m in PLOT_METHODS if m in set(trials['runner'])]
    n_rows = int(np.ceil(len(datasets) / float(GRID_COLS)))
    fig, axes = plt.subplots(n_rows, GRID_COLS, figsize=(PAGE_WIDTH, HEIGHT), sharey=True, squeeze=False,
                             layout='constrained')
    rng = np.random.default_rng(SEED)
    vals = trials['ci_low'].dropna()
    pad = 0.04 * (vals.max() - vals.min())
    ylim = (vals.min() - pad, max(vals.max(), 0) + pad)
    for k, d in enumerate(datasets):
        ax = axes[k // GRID_COLS, k % GRID_COLS]
        top = blended_transform_factory(ax.transData, ax.transAxes)
        for i, m in enumerate(methods):
            for delta, scheme, off in slots:
                x = i + off
                color = shade(delta, scheme)
                g = trials[(trials['delta'] == delta) & (trials['runner'] == m) & (trials['dataset'] == d) &
                           (trials['scheme'] == scheme)]
                key = (delta, m, d, scheme)
                if not len(g) or key not in passes.index:
                    ax.text(x, 1.01, '–', transform=top, ha='center', va='bottom', fontsize=FONT_MIN, color='0.4')
                    continue
                ok = g[g['complete']].dropna(subset=['ci_low'])
                bad = g[~g['complete']].dropna(subset=['ci_low'])
                ax.scatter(x + rng.uniform(-jitter, jitter, len(ok)), ok['ci_low'], s=POINT_S, color=color,
                           alpha=POINT_ALPHA, linewidths=0, zorder=2, rasterized=True)
                if len(bad):
                    ax.scatter(x + rng.uniform(-jitter, jitter, len(bad)), bad['ci_low'], s=POINT_S * 4, marker='x',
                               color='0.35', linewidths=0.4, zorder=3)
                dark = tuple(0.6 * np.array(to_rgb(DELTA_COLORS[delta])))
                ax.boxplot(ok['ci_low'], positions=[x], widths=box_width, showfliers=False, patch_artist=True,
                           manage_ticks=False, zorder=3,
                           boxprops=dict(facecolor='none', edgecolor=dark, lw=LW),
                           medianprops=dict(color=dark, lw=LW * 1.6), whiskerprops=dict(color=dark, lw=LW),
                           capprops=dict(color=dark, lw=LW))
                ax.plot(x, g['step8_ci_low'].iloc[0], marker='D', ms=STEP8_MS, color='k', mec='w', mew=0.3, ls='',
                        zorder=4)
                ax.text(x, 1.01, str(int(passes.loc[key, 'n_noninferior'])), transform=top, ha='center',
                        va='bottom', fontsize=FONT_MIN, color=dark)
        for delta in DELTAS:
            ax.axhline(-delta, color=DELTA_COLORS[delta], lw=LW, ls=':', zorder=1)
        ax.axhline(0, color='0.6', lw=LW, zorder=1)
        ax.set_xlim(-0.55, len(methods) - 0.45)
        ax.set_ylim(*ylim)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([METHOD_NAMES[m] for m in methods])
        ax.set_title(DATASET_NAMES[d], pad=8)
        if k % GRID_COLS == 0:
            ax.set_ylabel('Lower 95 % CI bound of Δ F1')
        ax.grid(axis='y', lw=0.3, color=GRID_COLOR)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    for k in range(len(datasets), n_rows * GRID_COLS):
        axes.ravel()[k].remove()
    handles = [Patch(facecolor=shade(dl, s), edgecolor='none',
                     label='δ = {:g}'.format(dl) + (', ' + SCHEME_NAMES[s] if len(schemes) > 1 else ''))
               for dl, s, _ in slots]
    handles += [Line2D([], [], color=DELTA_COLORS[dl], lw=LW, ls=':', label='−δ = −{:g}'.format(dl)) for dl in DELTAS]
    handles += [Line2D([], [], marker='D', ms=STEP8_MS, color='k', mec='w', mew=0.3, ls='',
                       label='Step-8 selection'),
                Line2D([], [], marker='x', ms=STEP8_MS, color='0.35', mew=0.6, ls='', label='Incomplete trial')]
    fig.legend(handles=handles, loc='outside lower center', ncol=4 if len(schemes) > 1 else len(handles),
               frameon=False, columnspacing=1.0, handlelength=1.8)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def plot_decisions(passes, path, schemes, height):
    """Decision counts per trial as 100 % stacked horizontal bars, one panel per margin (module docstring); schemes:
    bars per method, in this order."""
    passes = passes.assign(delta=passes['delta'].round(6), n_incomplete=passes['n_trials'] - passes['n_complete'])
    passes = passes[passes['scheme'].isin(schemes)]
    datasets = [d for d in PLOT_DATASETS if d in set(passes['dataset'])]
    methods = [m for m in PLOT_METHODS if m in set(passes['runner'])]
    # y positions from the top: per group (datasets + pooled) the methods x schemes, a gap between the groups
    groups = [(d, DATASET_NAMES[d]) for d in datasets] + [(None, 'All datasets')]
    rows, labels, y = [], [], 0.0
    for d, name in groups:
        y0 = y
        for m in methods:
            for sc in schemes:
                rows.append((d, m, sc, y))
                y += 1
        labels.append((name, (y0 + y - 1) / 2.0))
        y += GROUP_GAP
    fig, axes = plt.subplots(1, len(DELTAS), figsize=(PAGE_WIDTH, height), sharey=True, squeeze=False,
                             layout='constrained')
    for ax, delta in zip(axes[0], DELTAS):
        p = passes[passes['delta'] == delta].set_index(['runner', 'dataset', 'scheme'])
        pooled = passes[passes['delta'] == delta].groupby(['runner', 'scheme'])[DECISIONS + ['n_trials']].sum()
        for d, m, sc, yy in rows:
            if d is None:
                r = pooled.loc[(m, sc)] if (m, sc) in pooled.index else None
            else:
                r = p.loc[(m, d, sc)] if (m, d, sc) in p.index else None
            if r is None:
                ax.text(1, yy, '–', ha='left', va='center', fontsize=FONT_MIN, color='0.4')
                continue
            left = 0.0
            for dec in DECISIONS:
                w = 100.0 * r[dec] / r['n_trials']
                if not w:
                    continue
                if dec == 'n_noninferior':
                    kw = dict(color=shade(delta, sc))
                elif dec == 'n_inconclusive':
                    kw = dict(color=INCONCLUSIVE_COLOR)
                elif dec == 'n_inferior':
                    kw = dict(color=INFERIOR_COLOR)
                else:
                    kw = dict(color='w', hatch=INCOMPLETE_HATCH, edgecolor='0.5', lw=0)
                ax.barh(yy, w, left=left, height=BAR_H, **kw)
                left += w
        ax.axhline(rows[-len(methods) * len(schemes)][3] - (1 + GROUP_GAP) / 2.0, color='0.5', lw=LW)
        ax.axvline(50, color='0.6', lw=LW, ls=':', zorder=3)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel('Trials (%)')
        ax.set_title('δ = {:g}'.format(delta))
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    ax = axes[0, 0]
    ax.set_ylim(rows[-1][3] + 0.5 + BAR_H / 2.0, -0.5 - BAR_H / 2.0 + 0.4)
    ax.set_yticks([yy for _, _, sc, yy in rows if sc == schemes[0]] if len(schemes) == 1 else
                  [yy + (len(schemes) - 1) / 2.0 for _, _, sc, yy in rows if sc == schemes[0]])
    ax.set_yticklabels([METHOD_NAMES[m] for _, m, sc, _ in rows if sc == schemes[0]], fontsize=FONT_MIN)
    for name, yy in labels:
        ax.annotate(name, xy=(0, yy), xycoords=('axes fraction', 'data'), xytext=(-48, 0),
                    textcoords='offset points', ha='right', va='center', fontsize=FONT_ANNOT)
    handles = [Patch(facecolor=shade(dl, sc), edgecolor='none',
                     label='Non-inferior, δ = {:g}'.format(dl) + (', ' + SCHEME_NAMES[sc] if len(schemes) > 1 else ''))
               for dl in DELTAS for sc in schemes]
    handles += [Patch(facecolor=INCONCLUSIVE_COLOR, edgecolor='none', label='Inconclusive'),
                Patch(facecolor=INFERIOR_COLOR, edgecolor='none', label='Inferior'),
                Patch(facecolor='w', edgecolor='0.5', hatch=INCOMPLETE_HATCH, lw=0, label='Incomplete')]
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles) if len(handles) <= 5 else 4,
               frameon=False, columnspacing=1.0, handlelength=1.4)
    fig.savefig(path)
    plt.close(fig)


def plot_caterpillar(trials, delta, path, bars=True):
    """Per-trial CIs sorted by ci_low, one panel per dataset (module docstring), random scheme, margin delta;
    bars: a stacked bar of the decision counts between each block and its counts."""
    trials = trials.assign(delta=trials['delta'].round(6), complete=trials['complete'].astype(bool))
    trials = trials[(trials['delta'] == round(delta, 6)) & (trials['scheme'] == 'random')]
    colors = dict(CAT_COLORS, noninferior=DELTA_COLORS[delta])
    datasets = [d for d in PLOT_DATASETS if d in set(trials['dataset'])]
    methods = [m for m in PLOT_METHODS if m in set(trials['runner'])]
    n_rows = int(np.ceil(len(datasets) / float(GRID_COLS)))
    fig, axes = plt.subplots(n_rows, GRID_COLS, figsize=(PAGE_WIDTH, HEIGHT), sharey=True, squeeze=False,
                             layout='constrained')
    ok_all = trials[trials['complete']]
    lo, hi = min(ok_all['ci_low'].min(), ok_all['step8_ci_low'].min()), max(ok_all['ci_high'].max(), 0)
    pad = 0.04 * (hi - lo)
    for k, d in enumerate(datasets):
        ax = axes[k // GRID_COLS, k % GRID_COLS]
        top = blended_transform_factory(ax.transData, ax.transAxes)
        for i, m in enumerate(methods):
            g = trials[(trials['runner'] == m) & (trials['dataset'] == d)]
            if not len(g):
                ax.text(i, 1.01, '–', transform=top, ha='center', va='bottom', fontsize=FONT_MIN, color='0.4')
                continue
            ok = g[g['complete']].sort_values('ci_low')
            x = i + np.linspace(CAT_LEFT, CAT_RIGHT, len(ok))
            c = [colors[dec] for dec in ok['decision']]
            ax.vlines(x, ok['ci_low'], ok['ci_high'], colors=c, lw=CAT_LW, zorder=2)
            ax.scatter(x, ok['mean_d'], s=CAT_DOT_S, color='k', linewidths=0, zorder=3)
            s8 = g.iloc[0]
            ax.vlines(i + CAT_STEP8_OFF, s8['step8_ci_low'], s8['step8_ci_high'], colors='k', lw=CAT_STEP8_LW,
                      zorder=3)
            ax.plot(i + CAT_STEP8_OFF, s8['step8_mean_d'], marker='D', ms=CAT_STEP8_MS, color='w', mec='k',
                    mew=0.4, ls='', zorder=4)
            decs = ['inferior', 'inconclusive', 'noninferior']  # Left to right, as the sorted trials
            counts = [int((ok['decision'] == dec).sum()) for dec in decs]
            # x span of the trial lines incl. half a trial spacing on both sides (start of the bar and the counts)
            half = 0.5 * (CAT_RIGHT - CAT_LEFT) / max(len(ok) - 1, 1)
            x0, width = i + CAT_LEFT - half, (CAT_RIGHT - CAT_LEFT + 2 * half) / float(len(ok))
            if bars:
                # Stacked bar, each trial one equal share, so the segments sit above the trials of their decision
                left = x0
                for n, dec in zip(counts, decs):
                    ax.add_patch(Rectangle((left, CAT_BAR_Y0), n * width, CAT_BAR_H, transform=top, clip_on=False,
                                           facecolor=colors[dec], edgecolor='none', zorder=3))
                    left += n * width
            y_text = CAT_BAR_Y0 + CAT_BAR_H + 0.01 if bars else 1.01
            for k_n, (n, dec) in enumerate(zip(counts, decs)):
                ax.text(x0 + k_n * CAT_COUNT_STEP, y_text, str(n), transform=top, ha='left', va='bottom',
                        fontsize=FONT_MIN,
                        color=tuple(0.8 * np.array(to_rgb(colors[dec]))) if dec != 'inferior' else colors[dec])
            n_bad = int((~g['complete']).sum())
            if n_bad:
                ax.text(x0, y_text + 0.07, '+{} incomplete'.format(n_bad), transform=top, ha='left', va='bottom',
                        fontsize=FONT_MIN, color='0.4')
        ax.axhline(-delta, color=DELTA_COLORS[delta], lw=LW, ls=':', zorder=1)
        ax.axhline(0, color='0.6', lw=LW, zorder=1)
        ax.set_xlim(-0.55, len(methods) - 0.45)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([METHOD_NAMES[m] for m in methods])
        ax.set_title(DATASET_NAMES[d], pad=20 if bars else 14)
        if k % GRID_COLS == 0:
            ax.set_ylabel('Δ F1 (95 % CI per trial)')
        ax.grid(axis='y', lw=0.3, color=GRID_COLOR)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    for k in range(len(datasets), n_rows * GRID_COLS):
        axes.ravel()[k].remove()
    handles = [Line2D([], [], color=colors[dec], lw=1.2, label=name) for dec, name in
               [('inferior', 'Inferior'), ('inconclusive', 'Inconclusive'), ('noninferior', 'Non-inferior')]]
    handles += [Line2D([], [], marker='o', ms=1.2, color='k', ls='', label='Trial mean Δ'),
                Line2D([], [], marker='D', ms=CAT_STEP8_MS, color='k', mfc='w', mec='k', mew=0.4, lw=CAT_STEP8_LW,
                       label='Step-8 selection'),
                Line2D([], [], color=DELTA_COLORS[delta], lw=LW, ls=':', label='−δ = −{:g}'.format(delta))]
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False, columnspacing=1.0,
               handlelength=1.8)
    fig.savefig(path)
    plt.close(fig)


def plot_scheme_delta(trials, passes, path):
    """Round robin - random per method x dataset x margin: pass rate and mean per-trial mean d (module docstring)."""
    keys = ['delta', 'runner', 'dataset']
    passes = passes.assign(delta=passes['delta'].round(6))
    trials = trials.assign(delta=trials['delta'].round(6))
    trials = trials[trials['complete'].astype(bool)]
    rate = passes.pivot_table(index=keys, columns='scheme', values='pass_rate')
    mean_d = trials.groupby(keys + ['scheme'])['mean_d'].mean().unstack('scheme')
    diff = pd.DataFrame({'pass_rate': rate['round_robin'] - rate['random'],
                         'mean_d': mean_d['round_robin'] - mean_d['random']}).dropna().reset_index()
    datasets = [d for d in PLOT_DATASETS if d in set(diff['dataset'])]
    methods = [m for m in PLOT_METHODS if m in set(diff['runner'])]
    slots = [(dl, m) for dl in DELTAS for m in methods]
    off = {key: (j - (len(slots) - 1) / 2.0) * SCHEME_STEP for j, key in enumerate(slots)}
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, SCHEME_HEIGHT), sharey=True, layout='constrained')
    for ax, col, xlabel in [(axes[0], 'pass_rate', 'Δ pass rate (round robin − random)'),
                            (axes[1], 'mean_d', 'Δ F1 (round robin − random)')]:
        for r in diff.itertuples():
            y = datasets.index(r.dataset) + off[(r.delta, r.runner)]
            ax.plot(getattr(r, col), y, marker=SCHEME_MARKERS[r.runner], ms=SCHEME_MS, ls='',
                    mfc=to_rgba(DELTA_COLORS[r.delta], SCHEME_FILL_ALPHA), mec='0.2', mew=0.3, zorder=3)
        for k in range(len(datasets) - 1):
            ax.axhline(k + 0.5, color=GRID_COLOR, lw=LW, zorder=1)
        ax.axvline(0, color='0.4', lw=LW, zorder=2)
        lim = 1.08 * diff[col].abs().max()
        ax.set_xlim(-lim, lim)
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', lw=0.3, color=GRID_COLOR)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_ylim(len(datasets) - 0.5, -0.5)
    axes[0].set_yticks(range(len(datasets)))
    axes[0].set_yticklabels([DATASET_NAMES[d] for d in datasets])
    handles = [Line2D([], [], marker=SCHEME_MARKERS[m], ms=SCHEME_MS, ls='', mfc=to_rgba('0.6', SCHEME_FILL_ALPHA),
                      mec='0.2', mew=0.3,
                      label=METHOD_NAMES[m]) for m in methods]
    handles += [Patch(facecolor=to_rgba(DELTA_COLORS[dl], SCHEME_FILL_ALPHA), edgecolor='none',
                      label='δ = {:g}'.format(dl)) for dl in DELTAS]
    fig.legend(handles=handles, loc='outside lower center', ncol=len(handles), frameon=False, columnspacing=1.2,
               handletextpad=0.3)
    fig.savefig(path)
    plt.close(fig)


def main(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    trials, passes = read_table(in_dir, 'trial_scores'), read_table(in_dir, 'pass_rates')
    for name, slots, box_width in [('ci_low_strips.pdf', SLOTS, BOX_WIDTH),
                                   ('ci_low_strips_random.pdf', SLOTS_RANDOM, BOX_WIDTH_RANDOM)]:
        path = os.path.join(out_dir, name)
        if os.path.exists(path) and not OVERWRITE:
            continue
        plot_strips(trials, passes, path, slots, box_width)
        print(path)
    for name, schemes, height in [('decision_bars.pdf', ['random'], BARS_HEIGHT),
                                  ('decision_bars_schemes.pdf', ['random', 'round_robin'], BARS_HEIGHT_SCHEMES)]:
        path = os.path.join(out_dir, name)
        if os.path.exists(path) and not OVERWRITE:
            continue
        plot_decisions(passes, path, schemes, height)
        print(path)
    for delta in DELTAS:
        path = os.path.join(out_dir, 'ci_caterpillar_{:g}.pdf'.format(delta))
        if os.path.exists(path) and not OVERWRITE:
            continue
        plot_caterpillar(trials, delta, path)
        print(path)
    path = os.path.join(out_dir, 'scheme_delta.pdf')
    if not os.path.exists(path) or OVERWRITE:
        plot_scheme_delta(trials, passes, path)
        print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR,
                        help='sample_order_robustness_eval.py output (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='figure directory (default: %(default)s)')
    args = parser.parse_args()
    main(args.in_dir, args.out)

