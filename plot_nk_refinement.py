"""
NK refinement figure (reviewer comments R1.3, R3.3, R4.8; working_notes/nk_refinement.md).

    nk_refinement.pdf   2 x 2 panels:
        A / B / C   paired per-sample deltas of precision / recall / F1 of NK for the COMPARISONS (x) and methods
                    (hue): every test sample drawn as a point (its delta of the seed means); dashed line at 0;
                    optional (switches below): box (SHOW_BOX: median and quartiles, whiskers 1.5 IQR, no fliers),
                    median as a horizontal line in the method color (SHOW_MEDIAN), light grey band at ±config.DELTA
                    (SHOW_DELTA_BAND), mean delta and its 95 % bootstrap CI (donors) as a white diamond with a bar
                    (SHOW_MEAN_CI, CI_COLOR). Points with |delta| > DELTA_MAX_CAP as open rings at the edge
                    (display only). One y-range for A-C.
        D           label changes per sample: other -> NK (gained) upwards, NK -> other (lost) downwards, in % of the
                    sample's old NK events; samples sorted by the total change.

Conditions train/eval labels: e.g. 'NO' = trained on the new labels, evaluated against the old ones.

Env: fx_plot (envs/plot.yml)

Usage:
    python plot_nk_refinement.py [--in DIR] [--out DIR]
        --in: output of nk_refinement.py eval (default results/nk_refinement)
        --out: figure directory (default figures/nk_refinement)

Inputs: <in>/deltas.csv, <in>/delta_summary.csv, <in>/label_changes.csv
Outputs: <out>/nk_refinement.pdf
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config import (RESULTS, FIGURES, PLOT_METHODS, METHOD_NAMES, METHOD_COLORS, PAGE_WIDTH, PLOT_RC, FONT_PANEL,
                    FONT_ANNOT, DELTA)

plt.rcParams.update(PLOT_RC)

# ### Parameters #######################################################################################################
OVERWRITE = True  # If False, an existing figure is skipped
IN_DIR = os.path.join(RESULTS, 'nk_refinement')
OUT_DIR = os.path.join(FIGURES, 'nk_refinement')

# Comparisons on the x-axis (a - b, as in deltas.csv) with their tick labels
COMPARISONS = [
    ('NN-OO', 'NN − OO'),
    ('NO-OO', 'NO − OO'),
    ('NN-NO', 'NN − NO'),
    ('ON-OO', 'ON − OO'),
]
METRIC_PANELS = [('prec', 'Δ precision (NK)'), ('rec', 'Δ recall (NK)'), ('f1', 'Δ F1 (NK)')]
SHOW_BOX = False  # Box plot (median, quartiles, whiskers 1.5 IQR) behind the points
SHOW_MEDIAN = True  # Median as a horizontal line in the method color
MEDIAN_LINEWIDTH = 1.5
# Points with |delta| > DELTA_MAX_CAP are drawn as open rings at +-DELTA_MAX_CAP (edge of the plot); None = no cap.
# Display only: medians, means and CIs use all values.
DELTA_MAX_CAP = 0.2
N_LEGEND_COLS = 4  # Legend entries per row
SHOW_MEAN_CI = True  # Mean delta + 95 % bootstrap CI on top of the points
CI_COLOR = 'darkred'  # Mean marker edge and CI bar
SHOW_DELTA_BAND = True  # Light grey band -DELTA .. +DELTA (config.DELTA, margin of steps 7 / 8)
BAND_COLOR = '0.9'
GROUP_WIDTH = 0.8  # Width of one comparison group on the x-axis (shared by the methods)
JITTER = 0.06  # Half-width of the point jitter (deterministic, seed 0)
FIG_HEIGHT = 4.6
########################################################################################################################


def panel_letter(ax, k):
    ax.set_title('ABCD'[k], loc='left', fontweight='bold', fontsize=FONT_PANEL)


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(axis='y', linestyle='--', linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)


def plot_deltas(ax, deltas, summary, metric, methods, rng):
    """Points per sample for each comparison x method; optional box, median line, mean + CI."""
    w = GROUP_WIDTH / len(methods)
    for i, (comp, _) in enumerate(COMPARISONS):
        for j, m in enumerate(methods):
            x = i - GROUP_WIDTH / 2 + w * (j + 0.5)
            d = deltas[(deltas['comparison'] == comp) & (deltas['method'] == m) & (deltas['metric'] == metric)]
            d = d['delta'].dropna().to_numpy()
            if len(d) == 0:
                continue
            color = METHOD_COLORS[m]
            if SHOW_BOX:
                ax.boxplot([d], positions=[x], widths=w * 0.8, showfliers=False, patch_artist=True,
                           boxprops={'facecolor': color, 'alpha': 0.9, 'edgecolor': 'black', 'linewidth': 0.6},
                           medianprops={'color': 'black', 'linewidth': 0.9},
                           whiskerprops={'linewidth': 0.6}, capprops={'linewidth': 0.6}, zorder=2)
            xj = x + rng.uniform(-JITTER, JITTER, len(d))
            out = np.zeros(len(d), bool) if DELTA_MAX_CAP is None else np.abs(d) > DELTA_MAX_CAP
            ax.scatter(xj[~out], d[~out], s=3, color=color, edgecolors='black', linewidths=0.2,
                       alpha=0.6 if SHOW_BOX else 0.8, zorder=3)
            if out.any():  # Beyond the cap: open rings at the edge
                ax.scatter(xj[out], np.sign(d[out]) * DELTA_MAX_CAP, s=8, facecolors='none', edgecolors=color,
                           linewidths=0.6, zorder=3, clip_on=False)
            if SHOW_MEDIAN:
                ax.hlines(np.median(d), x - w * 0.4, x + w * 0.4, color=color, linewidth=MEDIAN_LINEWIDTH, zorder=3.5)
            if SHOW_MEAN_CI:
                s = summary[(summary['comparison'] == comp) & (summary['method'] == m)
                            & (summary['metric'] == metric)].iloc[0]
                ax.errorbar(x, s['mean_delta'], yerr=[[s['mean_delta'] - s['ci_low']], [s['ci_high'] - s['mean_delta']]],
                            fmt='D', markersize=3, markerfacecolor='white', markeredgecolor=CI_COLOR,
                            markeredgewidth=0.6, ecolor=CI_COLOR, elinewidth=0.8, capsize=1.5, zorder=4)
    if SHOW_DELTA_BAND:
        ax.axhspan(-DELTA, DELTA, color=BAND_COLOR, linewidth=0, zorder=0)
    ax.axhline(0, color='0.3', linestyle='--', linewidth=0.6, zorder=1)
    ax.set_xticks(range(len(COMPARISONS)), [label for _, label in COMPARISONS])
    ax.set_xlim(-0.5, len(COMPARISONS) - 0.5)
    style(ax)


def plot_label_changes(ax, lc):
    lc = lc.assign(gained=100 * lc['frac_gained_of_old_nk'], lost=100 * lc['frac_lost_of_old_nk'])
    lc = lc.sort_values(['frac_changed_of_old_nk', 'sample'], ascending=[False, True]).reset_index(drop=True)
    x = np.arange(len(lc))
    ax.bar(x, lc['gained'], width=1.0, color='#4c72b0', label='other → NK')
    ax.bar(x, -lc['lost'], width=1.0, color='#dd8452', label='NK → other')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_xlim(-0.5, len(lc) - 0.5)
    ax.set_xticks([])
    ax.set_xlabel('Samples (sorted by total change, n = {})'.format(len(lc)))
    ax.set_ylabel('Changed labels (% of old NK events)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: '{:g}'.format(abs(v))))
    ax.legend(loc='lower right', frameon=False, fontsize=FONT_ANNOT)
    tot = lc[['n_lost', 'n_gained', 'n_nk_old']].sum()
    ax.text(0.98, 0.97, '{:,} of {:,} NK events changed\n(lost {:,}, gained {:,})'.format(
        int(tot['n_lost'] + tot['n_gained']), int(tot['n_nk_old']), int(tot['n_lost']), int(tot['n_gained'])),
        transform=ax.transAxes, ha='right', va='top', fontsize=FONT_ANNOT)
    style(ax)


def plot_figure(in_dir, path):
    deltas = pd.read_csv(os.path.join(in_dir, 'deltas.csv'))
    summary = pd.read_csv(os.path.join(in_dir, 'delta_summary.csv'))
    lc = pd.read_csv(os.path.join(in_dir, 'label_changes.csv'))
    methods = [m for m in PLOT_METHODS if m in set(deltas['method'])]

    fig, axes = plt.subplots(2, 2, figsize=(PAGE_WIDTH, FIG_HEIGHT), layout='constrained')
    rng = np.random.default_rng(0)
    delta_axes = [axes[0, 0], axes[0, 1], axes[1, 0]]
    for k, (ax, (metric, label)) in enumerate(zip(delta_axes, METRIC_PANELS)):
        plot_deltas(ax, deltas, summary, metric, methods, rng)
        ax.set_ylabel(label)
        panel_letter(ax, k)
    lo = min(ax.get_ylim()[0] for ax in delta_axes)
    hi = max(ax.get_ylim()[1] for ax in delta_axes)
    if DELTA_MAX_CAP is not None:  # The rings sit on the cap; a small margin keeps them inside the axes
        pad = 0.04 * DELTA_MAX_CAP
        lo, hi = max(lo, -DELTA_MAX_CAP - pad), min(hi, DELTA_MAX_CAP + pad)
    for ax in delta_axes:
        ax.set_ylim(lo, hi)
    plot_label_changes(axes[1, 1], lc)
    panel_letter(axes[1, 1], 3)

    handles = [Patch(facecolor=METHOD_COLORS[m], edgecolor='black', linewidth=0.6, label=METHOD_NAMES[m])
               for m in methods]
    if SHOW_MEAN_CI:
        handles.append(Line2D([], [], linestyle='-', color=CI_COLOR, marker='D', markersize=3,
                              markerfacecolor='white', markeredgewidth=0.6, label='Mean Δ, 95 % CI'))
    if DELTA_MAX_CAP is not None:
        handles.append(Line2D([], [], linestyle='', marker='o', markersize=3, markerfacecolor='none',
                              markeredgecolor='0.3', markeredgewidth=0.6,
                              label='|Δ| > {:g} (at the edge)'.format(DELTA_MAX_CAP)))
    if SHOW_DELTA_BAND:
        handles.append(Patch(facecolor=BAND_COLOR, edgecolor='none', label='±δ = {:g}'.format(DELTA)))
    fig.legend(handles=handles, loc='outside lower center', ncol=min(len(handles), N_LEGEND_COLS), frameon=False, columnspacing=1.2,
               handlelength=1.5)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main(in_dir, out_dir):
    path = os.path.join(out_dir, 'nk_refinement.pdf')
    if os.path.exists(path) and not OVERWRITE:
        print('exists, skipped:', path)
        return
    plot_figure(in_dir, path)
    print('written:', path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR, help='nk_refinement.py output (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='figure directory (default: %(default)s)')
    args = parser.parse_args()
    main(os.path.abspath(args.in_dir), os.path.abspath(args.out))
