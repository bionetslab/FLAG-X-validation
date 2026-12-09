"""
Self-inferiority of the full-data benchmark (self_inferiority.py): the retraining noise of every stochastic method
against the margin config.DELTA, as a supplementary figure.

    ci_pairs.pdf  one panel; x = method (config.PLOT_METHODS order), per method one vertical 95 % CI bar with a point at
                  the mean paired difference for every unordered seed pair (3 pairs x 10 datasets), dodged and grouped
                  by dataset (config.PLOT_DATASETS order, color (config.DATASET_COLORS) and marker per dataset, legend
                  underneath; within a dataset by ci_low, largest first). Each pair is shown in its worse order: of
                  (a, b) and (b, a) the one with the lower ci_low (the reversed order mirrors the CI, so nothing is
                  lost; the bars point down). The pair is non-inferior in both orders if and only if
                  its lower end lies above the dotted line at -delta; the lowest end per method is min_ci_low of the
                  summary. Bars beyond YLIM are clipped; a triangle at the edge marks them.
                  Above each method: n_pass / n_pairs of summary_methods.csv (seed pairs = bars whose lower end lies
                  above -delta).
    ci_pairs_selected.pdf  identical, but only the methods SELECTED_METHODS (MLP, SOM, RF, HGB; config.PLOT_METHODS
                  order) and y-range YLIM_SELECTED.

Env: fx_plot (envs/plot.yml)

Usage:
    python plot_self_inferiority.py [--in DIR] [--out DIR]
        --in: self_inferiority.py output (default results/self_inferiority; reads ci.csv, summary_methods.csv)
        --out: figure directory (default figures/self_inferiority)
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from config import (RESULTS, FIGURES, PLOT_METHODS, PLOT_DATASETS, METHOD_NAMES, DATASET_COLORS, DATASET_NAMES,
                    PAGE_WIDTH, PLOT_RC, FONT_MIN, DELTA)

# Final printed size: PAGE_WIDTH wide, font sizes FONT_* (config.py)
plt.rcParams.update(PLOT_RC)

IN_DIR = os.path.join(RESULTS, 'self_inferiority')
OUT_DIR = os.path.join(FIGURES, 'self_inferiority')
OVERWRITE = True  # If False, existing figures are skipped

HEIGHT = 2.8  # inch
YLIM = (-0.05, 0.02)  # Mean paired difference (seed_a - seed_b) in the worse order
YLIM_SELECTED = (-0.025, 0.015)  # The same for ci_pairs_selected.pdf
GROUP_WIDTH = 0.84  # Width of one method's group of bars on the x-axis (methods 1 apart)
DATASET_GAP = 0.6  # Gap between the datasets of a method, in units of one bar slot
MARKERS = ['o', 's', 'D', '^', 'v', '<', '>', 'P', 'X', '*']  # One per dataset (PLOT_DATASETS order)
LW = 0.6
MS = 1.8
SELECTED_METHODS = ['mlp', 'som', 'rf', 'hgb']  # Methods of ci_pairs_selected.pdf


def plot_ci_pairs(ci, methods_summary, path, keep=None, ylim=YLIM):
    """CI bars of the unordered seed pairs per method with the pass counts (module docstring); keep: methods to show
    (default all), ylim: y-range."""
    ci = ci.dropna(subset=['ci_low'])
    ci = ci.assign(pair=ci[['seed_a', 'seed_b']].min(axis=1).astype(str) + '-' +
                   ci[['seed_a', 'seed_b']].max(axis=1).astype(str))
    pairs = ci.loc[ci.groupby(['method', 'dataset', 'pair'])['ci_low'].idxmin()]  # Worse order of every pair
    methods = [m for m in PLOT_METHODS if m in set(pairs['method']) and (keep is None or m in keep)]
    datasets = [d for d in PLOT_DATASETS if d in set(pairs['dataset'])]
    n_pairs = pairs.groupby(['method', 'dataset']).size().max()
    # Slot positions within a group: datasets one after the other, a gap between them
    slots = [i * (n_pairs + DATASET_GAP) + j for i in range(len(datasets)) for j in range(n_pairs)]
    scale = GROUP_WIDTH / slots[-1]
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH, HEIGHT))
    lo, hi = ylim
    for k, m in enumerate(methods):
        for i, d in enumerate(datasets):
            t = pairs[(pairs['method'] == m) & (pairs['dataset'] == d)].sort_values('ci_low', ascending=False)
            for j, r in enumerate(t.itertuples()):
                x = k - GROUP_WIDTH / 2 + slots[i * n_pairs + j] * scale
                ax.plot([x, x], [max(r.ci_low, lo), min(r.ci_high, hi)], color=DATASET_COLORS[d], lw=LW,
                        solid_capstyle='butt')
                ax.plot(x, np.clip(r.mean_delta, lo, hi), marker=MARKERS[i], ms=MS, color=DATASET_COLORS[d],
                        mec='0.2', mew=0.25, ls='')
                if r.ci_low < lo:
                    ax.plot(x, lo, marker='v', ms=MS + 0.6, color='0.2', ls='', clip_on=False)
                if r.ci_high > hi:
                    ax.plot(x, hi, marker='^', ms=MS + 0.6, color='0.2', ls='', clip_on=False)
    passed = methods_summary.set_index('method')
    for k, m in enumerate(methods):
        ax.text(k, hi, '{}/{}'.format(int(passed.loc[m, 'n_pass']), int(passed.loc[m, 'n_pairs'])), ha='center',
                va='bottom', fontsize=FONT_MIN, color='0.3')
    ax.axhline(-DELTA, color='0.3', lw=LW, ls=':', zorder=0)
    ax.axhline(0, color='0.6', lw=LW, zorder=0)
    ax.set_xlim(-0.6, len(methods) - 0.4)
    ax.set_ylim(lo, hi)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([METHOD_NAMES[m] for m in methods])
    ax.set_ylabel('Δ F1 between seeds')
    ax.spines[['top', 'right']].set_visible(False)
    handles = [Line2D([], [], marker=MARKERS[i], ms=MS + 1, color=DATASET_COLORS[d], mec='0.2', mew=0.25, ls='',
                      label=DATASET_NAMES[d]) for i, d in enumerate(datasets)]
    handles.append(Line2D([], [], color='0.3', lw=LW, ls=':', label='−δ = −{}'.format(DELTA)))
    fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    ci = pd.read_csv(os.path.join(in_dir, 'ci.csv'))
    methods_summary = pd.read_csv(os.path.join(in_dir, 'summary_methods.csv'))
    for name, keep, ylim in [('ci_pairs.pdf', None, YLIM), ('ci_pairs_selected.pdf', SELECTED_METHODS, YLIM_SELECTED)]:
        path = os.path.join(out_dir, name)
        if os.path.exists(path) and not OVERWRITE:
            continue
        plot_ci_pairs(ci, methods_summary, path, keep, ylim)
        print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR, help='self_inferiority.py output (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='figure directory (default: %(default)s)')
    args = parser.parse_args()
    main(os.path.abspath(args.in_dir), os.path.abspath(args.out))
