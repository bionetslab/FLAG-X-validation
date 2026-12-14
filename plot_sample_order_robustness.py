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
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from config import (RESULTS, FIGURES, PLOT_METHODS, PLOT_DATASETS, METHOD_NAMES, DATASET_NAMES, PAGE_WIDTH,
                    PAGE_HEIGHT, PLOT_RC, FONT_MIN, DELTA, DELTA_LENIENT)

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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR,
                        help='sample_order_robustness_eval.py output (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='figure directory (default: %(default)s)')
    args = parser.parse_args()
    main(args.in_dir, args.out)

