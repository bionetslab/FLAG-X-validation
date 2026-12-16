"""
Class imbalance ablation (class_imbalance_ablation_eval.py): every arm vs the default 'none'. Two candidate formats of
the per-dataset figure (one is chosen for the paper) and a summary over the datasets.

    heatmap.pdf   (option A) three panels side by side: Δ precision, Δ recall, Δ F1 (arm - none, mean over the test
                  samples of the seed means; macro average for multi-class datasets, label 1 for binary ones). Rows =
                  method x arm (config.PLOT_METHODS order, arms ARM_ORDER), columns = datasets (config.PLOT_DATASETS
                  order). Color = mean Δ on a diverging scale with a signed square-root norm (small effects stay
                  visible, the large prior-correction losses don't swamp it), capped at ±VMAX. Symbol = decision at
                  config.DELTA (patient cluster bootstrap CI; markers SYMBOLS): ▲ superior by more than δ (ci_low > δ; gold with
                  a black edge, HIGHLIGHT), △ strictly superior only (0 < ci_low ≤ δ), ● equivalent, ○ non-inferior only,
                  ▼ inferior, empty = inconclusive.
    ci.pdf        (option B) Δ F1 with its 95 % CI: one panel per method, y = dataset, per dataset one horizontal bar per
                  arm (color = arm type, dark α = 0 / light α = 0.5), dot = mean Δ; lines at 0 and ±δ. Bars beyond
                  XLIM_F1 are clipped with a triangle at the edge.
    box.pdf       summary per method over the datasets (descriptive, no test): three panels stacked (Δ precision,
                  Δ recall, Δ F1), x = arm grouped by method (config.PLOT_METHODS order, arms ARM_ORDER), one box per
                  method x arm over the per-dataset mean Δ (box edge = arm color as in B), over it one point per
                  dataset (config.DATASET_COLORS, fixed horizontal offset per dataset); lines at 0 and ±δ.
    box_heatmap_f1.pdf  F1 only, two rows sharing the x-axis (arm grouped by method, as in the summary): top the summary
                  boxes of Δ F1, bottom the heatmap of A transposed (rows = datasets, columns = method x arm; color and
                  symbols as in A).

Env: fx_plot (envs/plot.yml)

Usage:
    python plot_class_imbalance_ablation.py [--in DIR] [--out DIR]
        --in: class_imbalance_ablation_eval.py output (default results/class_imbalance_ablation_eval; reads
              arm_deltas.csv, uncompressed or .csv.gz)
        --out: figure directory (default figures/class_imbalance_ablation)
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
from matplotlib.lines import Line2D

from config import (RESULTS, FIGURES, PLOT_METHODS, PLOT_DATASETS, METHOD_NAMES, DATASET_NAMES, DATASET_COLORS,
                    PAGE_WIDTH, PLOT_RC, FONT_MIN, FONT_TITLE, DELTA)

# Final printed size: PAGE_WIDTH wide, font sizes FONT_* (config.py)
plt.rcParams.update(PLOT_RC)

IN_DIR = os.path.join(RESULTS, 'class_imbalance_ablation_eval')
OUT_DIR = os.path.join(FIGURES, 'class_imbalance_ablation')
OVERWRITE = True  # If False, existing figures are skipped

ARM_ORDER = ['prior_alpha0.0', 'prior_alpha0.5', 'balanced_alpha0.0', 'balanced_alpha0.5', 'weighted_alpha0.0',
             'weighted_alpha0.5']
ARM_TYPE_NAMES = {'prior': 'Prior corr.', 'balanced': 'Resampling', 'weighted': 'Class weights'}
ARM_COLORS = {  # Arm type = hue, α = shade (dark α = 0, light α = 0.5); Paul Tol's high-contrast / light pairs
    'prior_alpha0.0': '#BB5566', 'prior_alpha0.5': '#EE99AA',
    'balanced_alpha0.0': '#004488', 'balanced_alpha0.5': '#77AADD',
    'weighted_alpha0.0': '#117733', 'weighted_alpha0.5': '#99DDAA',
}
METRICS = [('prec', 'Δ precision'), ('rec', 'Δ recall'), ('f1', 'Δ F1')]
LW = 0.6
MS = 2.2

# Option A
VMAX = 0.3  # Color cap (|Δ|); the norm is signed square root
CMAP = 'RdBu'  # Red = loss, blue = gain
CBAR_TICKS = [-0.3, -0.1, -0.03, 0, 0.03, 0.1, 0.3]
ROW_H = 0.13  # inch per heatmap row
# Decision symbols of both heatmaps (markers, not glyphs, so cells and legend match): marker, filled, label
SYMBOLS = {'superior_delta': ('^', True, 'superior by > δ'), 'superior': ('^', False, 'superior (> 0)'),
           'equivalent': ('o', True, 'equivalent'), 'noninferior': ('o', False, 'non-inferior'),
           'inferior': ('v', True, 'inferior')}  # Inconclusive: no symbol
SYMBOL_MS = 2.4  # Marker size of the symbols
HIGHLIGHT = '#DDAA33'  # Fill of the 'superior by > δ' symbol (gold, black edge), stands out on red and blue cells
HIGHLIGHT_MS = 3.4
# Option B
XLIM_F1 = (-0.25, 0.06)
BAR_STEP = 0.13  # y-distance of the arm bars within a dataset (datasets 1 apart)
# Summary
SUMMARY_HEIGHT = 5.6  # inch
METHOD_GAP = 0.8  # Extra x-space between the methods (arms 1 apart)
BOX_W = 0.62
POINT_SPREAD = 0.5  # Horizontal range of the dataset points within a box
# Composite (F1)
COMPOSITE_BOX_H = 1.9  # inch, box row
COMPOSITE_ROW_H = 0.17  # inch per heatmap row (dataset)
COMPOSITE_XLABEL_ANGLE = 45  # Rotation (degrees) of the method x arm labels under the heatmap


def arm_label(arm_id):
    kind, alpha = arm_id.split('_alpha')
    return '{}, α = {:g}'.format(ARM_TYPE_NAMES[kind], float(alpha))


def decision(r):
    """Decision key of SYMBOLS for a comparison (first that applies, module docstring) or None (inconclusive)."""
    for key in ['superior_delta', 'superior', 'inferior', 'equivalent', 'noninferior']:
        if r[key] == True:  # noqa: E712 (NaN-safe)
            return key
    return None


def sqrt_norm(vmax):
    f = lambda x: np.sign(x) * np.sqrt(np.abs(x))
    return FuncNorm((f, lambda y: np.sign(y) * y ** 2), vmin=-vmax, vmax=vmax, clip=True)


def ordered(d):
    methods = [m for m in PLOT_METHODS if m in set(d['runner'])]
    datasets = [x for x in PLOT_DATASETS if x in set(d['dataset'])]
    rows = [(m, a) for m in methods for a in ARM_ORDER if ((d['runner'] == m) & (d['arm_id'] == a)).any()]
    return methods, datasets, rows


def plot_heatmap(d, path):
    """Option A (module docstring)."""
    methods, datasets, rows = ordered(d)
    norm, cmap = sqrt_norm(VMAX), plt.get_cmap(CMAP)
    height = len(rows) * ROW_H + 1.6
    fig, axes = plt.subplots(1, len(METRICS), figsize=(PAGE_WIDTH, height), sharey=True)
    for ax, (metric, title) in zip(axes, METRICS):
        t = d[d['metric'] == metric].set_index(['runner', 'arm_id', 'dataset'])
        z = np.full((len(rows), len(datasets)), np.nan)
        for i, (m, a) in enumerate(rows):
            for j, x in enumerate(datasets):
                if (m, a, x) in t.index:
                    z[i, j] = t.loc[(m, a, x), 'mean_d']
        # Vector cells (pcolormesh), not an image: PDF viewers would smooth a scaled raster
        im = ax.pcolormesh(np.arange(len(datasets) + 1) - 0.5, np.arange(len(rows) + 1) - 0.5,
                           np.ma.masked_invalid(z), cmap=cmap, norm=norm, edgecolors='face', linewidth=0.1)
        ax.set_xlim(-0.5, len(datasets) - 0.5)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        for i, (m, a) in enumerate(rows):
            for j, x in enumerate(datasets):
                if (m, a, x) not in t.index:
                    continue
                draw_cell_symbol(ax, j, i, t.loc[(m, a, x)], z[i, j], norm, cmap)
        # White separators between the methods
        bounds = [i for i in range(1, len(rows)) if rows[i][0] != rows[i - 1][0]]
        for b in bounds:
            ax.axhline(b - 0.5, color='white', lw=1.5)
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels([DATASET_NAMES[x] for x in datasets], rotation=90)
        ax.set_title(title, fontsize=FONT_TITLE)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([arm_label(a) for _, a in rows])
    # Method names left of the arm labels
    starts = [0] + bounds + [len(rows)]
    fig.tight_layout(rect=(0.03, 0.09, 1, 1), w_pad=0.4)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    x_left = min(l.get_window_extent(renderer).x0 for l in axes[0].get_yticklabels()) / fig.dpi / PAGE_WIDTH
    for k in range(len(starts) - 1):
        y_mid = (starts[k] + starts[k + 1] - 1) / 2
        y_fig = axes[0].transData.transform((0, y_mid))[1] / fig.dpi / height
        fig.text(x_left - 0.008, y_fig, METHOD_NAMES[rows[starts[k]][0]].replace(' classifier', ''), rotation=90, ha='right', va='center',
                 fontsize=FONT_TITLE)
    x0 = axes[0].get_position().x0
    cax = fig.add_axes([x0, 0.035, 0.25, 0.016])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend='both', ticks=CBAR_TICKS)
    cb.ax.set_xticklabels(['{:g}'.format(v) for v in CBAR_TICKS])
    cb.ax.tick_params(labelsize=FONT_MIN)
    cb.outline.set_linewidth(0.4)
    cb.set_label('Δ arm − default (no balancing)', fontsize=FONT_MIN + 1)
    symbol_legend(fig, x0 + 0.29, 0.015)
    fig.savefig(path)
    plt.close(fig)


def plot_ci(d, path):
    """Option B (module docstring)."""
    d = d[d['metric'] == 'f1']
    methods, datasets, _ = ordered(d)
    lo, hi = XLIM_F1
    fig, axes = plt.subplots(1, len(methods), figsize=(PAGE_WIDTH, 5.2), sharey=True)
    for ax, m in zip(axes, methods):
        for j, x in enumerate(datasets):
            t = d[(d['runner'] == m) & (d['dataset'] == x)].set_index('arm_id')
            for k, a in enumerate(ARM_ORDER):
                y = j + (k - (len(ARM_ORDER) - 1) / 2) * BAR_STEP
                if a not in t.index:
                    continue
                r = t.loc[a]
                c = ARM_COLORS[a]
                ax.plot([max(r['ci_low'], lo), min(r['ci_high'], hi)], [y, y], color=c, lw=LW + 0.2,
                        solid_capstyle='butt')
                ax.plot(np.clip(r['mean_d'], lo, hi), y, 'o', ms=MS - 0.6, color=c, mec='0.2', mew=0.2)
                if r['ci_low'] < lo:
                    ax.plot(lo, y, '<', ms=MS, color='0.2', clip_on=False)
                if r['ci_high'] > hi:
                    ax.plot(hi, y, '>', ms=MS, color='0.2', clip_on=False)
        for v, ls, col in [(0, '-', '0.6'), (-DELTA, ':', '0.3'), (DELTA, ':', '0.3')]:
            ax.axvline(v, color=col, lw=LW, ls=ls, zorder=0)
        for j in range(1, len(datasets)):
            ax.axhline(j - 0.5, color='0.9', lw=0.4, zorder=0)
        ax.set_xlim(lo, hi)
        ax.set_title(METHOD_NAMES[m], fontsize=FONT_TITLE)
        ax.set_xlabel('Δ F1 (arm − default)')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_yticks(range(len(datasets)))
    axes[0].set_yticklabels([DATASET_NAMES[x] for x in datasets])
    axes[0].set_ylim(len(datasets) - 0.5, -0.5)
    handles = [Line2D([], [], color=ARM_COLORS[a], lw=LW + 0.6, marker='o', ms=MS, mec='0.2', mew=0.2,
                      label=arm_label(a)) for a in ARM_ORDER]
    handles.append(Line2D([], [], color='0.3', lw=LW, ls=':', label='±δ = ±{}'.format(DELTA)))
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def x_positions(rows, methods):
    """x of every method x arm (arms 1 apart, METHOD_GAP between the methods) and the center of each method."""
    xs, x = [], 0.0
    for k, (m, a) in enumerate(rows):
        if k and m != rows[k - 1][0]:
            x += METHOD_GAP
        xs.append(x)
        x += 1
    centers = []
    for m in methods:
        mx = [xs[k] for k, r in enumerate(rows) if r[0] == m]
        centers.append((min(mx) + max(mx)) / 2)
    return xs, centers


def draw_boxes(ax, t, rows, xs, datasets):
    """Boxes over the datasets per method x arm with the dataset points, lines at 0 and ±δ (t: one metric)."""
    offsets = dict((x_, (i - (len(datasets) - 1) / 2) * POINT_SPREAD / (len(datasets) - 1))
                   for i, x_ in enumerate(datasets))
    for k, (m, a) in enumerate(rows):
        g = t[(t['runner'] == m) & (t['arm_id'] == a)].set_index('dataset')['mean_d'].dropna()
        c = ARM_COLORS[a]
        ax.boxplot(g.values, positions=[xs[k]], widths=BOX_W, whis=(0, 100), showfliers=False,
                   patch_artist=True, boxprops=dict(facecolor='none', edgecolor=c, lw=LW + 0.3),
                   medianprops=dict(color=c, lw=LW + 0.6), whiskerprops=dict(color=c, lw=LW),
                   capprops=dict(color=c, lw=LW))
        for x_, v in g.items():
            ax.plot(xs[k] + offsets[x_], v, 'o', ms=MS - 0.2, color=DATASET_COLORS[x_], mec='0.3', mew=0.2,
                    zorder=3)
    for v, ls, col in [(0, '-', '0.6'), (-DELTA, ':', '0.3'), (DELTA, ':', '0.3')]:
        ax.axhline(v, color=col, lw=LW, ls=ls, zorder=0)


def draw_cell_symbol(ax, x, y, r, z, norm, cmap):
    """Decision symbol of a cell: dark or white by the cell's luminance; 'superior by > δ' gold with a black edge."""
    key = decision(r)
    if key is None:
        return
    marker, filled, _ = SYMBOLS[key]
    if key == 'superior_delta':
        ax.plot(x, y, marker, ms=HIGHLIGHT_MS, mfc=HIGHLIGHT, mec='black', mew=0.4, zorder=4)
        return
    rgb = cmap(norm(z))[:3]
    c = '0.1' if 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] > 0.5 else 'white'
    ax.plot(x, y, marker, ms=SYMBOL_MS, mfc=c if filled else 'none', mec=c, mew=0.5, zorder=4)


def symbol_legend(fig, x, y):
    """Legend of the decision symbols, lower left corner at figure fraction (x, y)."""
    handles = []
    for key, (marker, filled, label) in SYMBOLS.items():
        if key == 'superior_delta':
            h = Line2D([], [], marker=marker, ls='', ms=HIGHLIGHT_MS + 0.6, mfc=HIGHLIGHT, mec='black', mew=0.4)
        else:
            h = Line2D([], [], marker=marker, ls='', ms=SYMBOL_MS + 0.6, mfc='0.1' if filled else 'none', mec='0.1',
                       mew=0.5)
        h.set_label(label)
        handles.append(h)
    handles.append(Line2D([], [], ls='', label='(δ = {}; blank: inconclusive)'.format(DELTA)))
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(x, y), ncol=3, frameon=False,
               fontsize=FONT_MIN + 1, handlelength=1.0, handletextpad=0.3, columnspacing=1.0, borderaxespad=0)


def plot_box(d, path):
    """Summary over the datasets (module docstring)."""
    methods, datasets, rows = ordered(d)
    xs, centers = x_positions(rows, methods)
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(PAGE_WIDTH, SUMMARY_HEIGHT), sharex=True)
    for ax, (metric, title) in zip(axes, METRICS):
        draw_boxes(ax, d[d['metric'] == metric], rows, xs, datasets)
        ax.set_ylabel(title)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='x', length=0)
    axes[-1].set_xticks(centers)
    axes[-1].set_xticklabels([METHOD_NAMES[m] for m in methods])
    axes[-1].set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    arm_h = [Line2D([], [], color=ARM_COLORS[a], lw=LW + 1.2, label=arm_label(a)) for a in ARM_ORDER]
    ds_h = [Line2D([], [], marker='o', ms=MS + 0.6, ls='', color=DATASET_COLORS[x_], mec='0.3', mew=0.2,
                   label=DATASET_NAMES[x_]) for x_ in datasets]
    ds_h.append(Line2D([], [], color='0.3', lw=LW, ls=':', label='±δ = ±{}'.format(DELTA)))
    fig.legend(handles=arm_h, loc='lower center', bbox_to_anchor=(0.5, 0.055), ncol=3, frameon=False,
               handletextpad=0.4, columnspacing=1.2)
    fig.legend(handles=ds_h, loc='lower center', ncol=6, frameon=False, handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.13, 1, 1), h_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def plot_box_heatmap_f1(d, path):
    """F1 composite: summary boxes over the transposed heatmap (module docstring)."""
    t = d[d['metric'] == 'f1']
    methods, datasets, rows = ordered(t)
    xs, centers = x_positions(rows, methods)
    norm, cmap = sqrt_norm(VMAX), plt.get_cmap(CMAP)
    heat_h = len(datasets) * COMPOSITE_ROW_H
    height = COMPOSITE_BOX_H + heat_h + 1.75
    inch = lambda v: v / height  # inch from the bottom -> figure fraction
    fig, (ax_b, ax_h) = plt.subplots(2, 1, figsize=(PAGE_WIDTH, height), sharex=True,
                                     gridspec_kw=dict(height_ratios=[COMPOSITE_BOX_H, heat_h]))
    draw_boxes(ax_b, t, rows, xs, datasets)
    ax_b.set_ylabel('Δ F1 (arm − default)')
    ax_b.spines[['top', 'right', 'bottom']].set_visible(False)
    ax_b.tick_params(axis='x', length=0)
    for c, m in zip(centers, methods):
        ax_b.text(c, 1.02, METHOD_NAMES[m], transform=ax_b.get_xaxis_transform(), ha='center', va='bottom',
                  fontsize=FONT_TITLE)
    # Heatmap: rows = datasets, columns = method x arm at the box positions; one pcolormesh per method block
    ti = t.set_index(['runner', 'arm_id', 'dataset'])
    for m in methods:
        ks = [k for k, r in enumerate(rows) if r[0] == m]
        z = np.full((len(datasets), len(ks)), np.nan)
        for jj, k in enumerate(ks):
            for i, x_ in enumerate(datasets):
                if (m, rows[k][1], x_) in ti.index:
                    z[i, jj] = ti.loc[(m, rows[k][1], x_), 'mean_d']
        x_edges = np.append(np.array([xs[k] for k in ks]) - 0.5, xs[ks[-1]] + 0.5)
        im = ax_h.pcolormesh(x_edges, np.arange(len(datasets) + 1) - 0.5, np.ma.masked_invalid(z), cmap=cmap,
                             norm=norm, edgecolors='face', linewidth=0.1)
        for jj, k in enumerate(ks):
            for i, x_ in enumerate(datasets):
                if (m, rows[k][1], x_) in ti.index:
                    draw_cell_symbol(ax_h, xs[k], i, ti.loc[(m, rows[k][1], x_)], z[i, jj], norm, cmap)
    ax_h.set_ylim(len(datasets) - 0.5, -0.5)
    ax_h.set_yticks(range(len(datasets)))
    ax_h.set_yticklabels([DATASET_NAMES[x_] for x_ in datasets])
    ax_h.set_xticks(xs)
    ax_h.set_xticklabels([arm_label(a) for _, a in rows], rotation=COMPOSITE_XLABEL_ANGLE, ha='right',
                         rotation_mode='anchor')
    ax_h.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax_h.tick_params(length=0)
    for sp in ax_h.spines.values():
        sp.set_visible(False)
    fig.tight_layout(rect=(0, inch(0.52), 1, 1 - inch(0.1)), h_pad=0.3)
    x0 = ax_h.get_position().x0
    cax = fig.add_axes([x0, inch(0.17), 0.3, inch(0.07)])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend='both', ticks=CBAR_TICKS)
    cb.ax.set_xticklabels(['{:g}'.format(v) for v in CBAR_TICKS])
    cb.ax.tick_params(labelsize=FONT_MIN)
    cb.outline.set_linewidth(0.4)
    cb.set_label('Δ F1 (arm − default)', fontsize=FONT_MIN + 1)
    symbol_legend(fig, x0 + 0.34, inch(0.06))
    ds_h = [Line2D([], [], marker='o', ms=MS + 0.6, ls='', color=DATASET_COLORS[x_], mec='0.3', mew=0.2,
                   label=DATASET_NAMES[x_]) for x_ in datasets]
    ds_h.append(Line2D([], [], color='0.3', lw=LW, ls=':', label='±δ'))
    fig.legend(handles=ds_h, loc='lower center', bbox_to_anchor=(0.5, inch(0.36)), ncol=11, frameon=False, handlelength=1.4,
               fontsize=FONT_MIN + 1, handletextpad=0.1, columnspacing=0.5)
    fig.savefig(path)
    plt.close(fig)


def main(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(in_dir, 'arm_deltas.csv')
    d = pd.read_csv(path if os.path.exists(path) else path + '.gz')  # .csv.gz if only the compressed file exists
    for name, fn in [('heatmap.pdf', plot_heatmap), ('ci.pdf', plot_ci),
                     ('box.pdf', plot_box), ('box_heatmap_f1.pdf', plot_box_heatmap_f1)]:
        path = os.path.join(out_dir, name)
        if os.path.exists(path) and not OVERWRITE:
            continue
        fn(d, path)
        print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR,
                        help='class_imbalance_ablation_eval.py output (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='figure directory (default: %(default)s)')
    args = parser.parse_args()
    main(os.path.abspath(args.in_dir), os.path.abspath(args.out))
