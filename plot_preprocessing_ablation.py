"""
Preprocessing ablation (preprocessing_ablation_eval.py): every preprocessing arm vs the default input (D3) per method x
dataset, Δ F1 (macro average for multi-class datasets, label 1 for binary ones). Supplementary figures.

The default arm (log10-ch__none where config.LOG10_CUTOFFS has channel-wise cut-offs, i.e. Imstat and the LT datasets,
otherwise log10-c100__none) is included as Δ = 0 in the summary over the datasets (boxes), so every arm
summarizes all datasets it exists for; log10-ch exists only for the datasets with channel-wise cut-offs.

    heatmap.pdf   all methods side by side (one panel per method, config.PLOT_METHODS order), each as
                  som_heatmap.pdf; method panels share the rows.
    som_heatmap.pdf  SOM only: rows = arms grouped by scaling (transformation order TRAFO_ORDER), columns =
                  datasets (config.PLOT_DATASETS order); color = mean Δ F1 (signed square-root norm as in
                  plot_class_imbalance_ablation.py), symbols = decision at config.DELTA as there (gold ▲ superior by
                  more than δ, △ superior, ● equivalent, ○ non-inferior, ▼ inferior, blank inconclusive);
                  'D' = the dataset's default arm, grey = arm not run on the dataset (no channel-wise cut-offs).
    box.pdf       one row per method, x = arm grouped by scaling (transformation order TRAFO_ORDER), one box
                  per arm over the datasets (min-max whiskers; box color = transformation family), over it one point
                  per dataset (config.DATASET_COLORS); lines at 0 and ±δ; shared y-range YLIM, points beyond it as
                  triangles at the edge.

Env: fx_plot (envs/plot.yml)

Usage:
    python plot_preprocessing_ablation.py [--in DIR] [--out DIR]
        --in: preprocessing_ablation_eval.py output (default results/preprocessing_ablation_eval; reads
              arm_deltas.csv, uncompressed or .csv.gz)
        --out: figure directory (default figures/preprocessing_ablation)
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from config import (RESULTS, FIGURES, PLOT_METHODS, PLOT_DATASETS, METHOD_NAMES, DATASET_NAMES, DATASET_COLORS,
                    PAGE_WIDTH, PLOT_RC, FONT_MIN, FONT_TITLE, DELTA)
# Heatmap color scale and decision symbols, identical to the class imbalance figures
from plot_class_imbalance_ablation import sqrt_norm, draw_cell_symbol, symbol_legend, VMAX, CMAP, CBAR_TICKS

# Final printed size: PAGE_WIDTH wide, font sizes FONT_* (config.py)
plt.rcParams.update(PLOT_RC)

IN_DIR = os.path.join(RESULTS, 'preprocessing_ablation_eval')
OUT_DIR = os.path.join(FIGURES, 'preprocessing_ablation')
OVERWRITE = True  # If False, existing figures are skipped

PARAMS = [50, 100, 150, 300, 700, 1500]  # Uniform log10 cut-offs = arcsinh cofactors (preprocessing_ablation.py)
TRAFO_ORDER = (['log10-ch'] + ['log10-c{}'.format(p) for p in PARAMS] + ['asinh-cf{}'.format(p) for p in PARAMS]
               + ['none'])
SCALINGS = [('none', 'No scaling'), ('zscore', 'z-score'), ('minmax', 'Min-max')]
FAMILY_COLORS = {'log10_cutoff': '#004488', 'arcsinh': '#EE7733', 'none': '0.35'}  # Paul Tol high-contrast blue, orange
FAMILY_NAMES = {'log10_cutoff': 'log10 cut-off', 'arcsinh': 'arcsinh', 'none': 'untransformed'}
YLIM = (-0.1, 0.08)  # Δ F1 of the boxes; beyond: points as triangles at the edge
LW = 0.7
MS = 2.2

# SOM heatmap
HEAT_ROW_H = 0.115  # inch per arm
HEAT_W_PAD = 0.3  # Padding between the method panels of heatmap.pdf (fraction of the font size)
# Boxes
BOX_HEIGHT = 6.6  # inch
SCALING_GAP = 1.2  # Extra x-space between the scaling groups (arms 1 apart)
BOX_W = 0.7
POINT_SPREAD = 0.55


def trafo_family(trafo_id):
    return 'none' if trafo_id == 'none' else ('arcsinh' if trafo_id.startswith('asinh') else 'log10_cutoff')


def trafo_label(trafo_id):
    if trafo_id == 'none':
        return 'untransformed'
    if trafo_id == 'log10-ch':
        return 'log10 ch.'
    return '{} {}'.format('log10' if trafo_id.startswith('log10') else 'asinh', trafo_id.split('-c')[-1].lstrip('f'))


def f1_with_defaults(d):
    """F1 rows of arm_deltas.csv plus one row per runner x dataset for the default arm (mean_d = 0, no decision)."""
    f = d[d['metric'] == 'f1'].copy()
    defaults = f[['runner', 'dataset', 'default_pp_id']].drop_duplicates()
    rows = defaults.rename(columns={'default_pp_id': 'pp_id'}).assign(mean_d=0.0, is_default=True)
    rows['trafo_id'], rows['scaling'] = rows['pp_id'].str.split('__').str[0], rows['pp_id'].str.split('__').str[1]
    f['is_default'] = False
    return pd.concat([f, rows], ignore_index=True)


def ordered(f):
    methods = [m for m in PLOT_METHODS if m in set(f['runner'])]
    datasets = [x for x in PLOT_DATASETS if x in set(f['dataset'])]
    return methods, datasets


def ref_lines(ax, horizontal=True):
    for v, ls, col in [(0, '-', '0.6'), (-DELTA, ':', '0.3'), (DELTA, ':', '0.3')]:
        (ax.axhline if horizontal else ax.axvline)(v, color=col, lw=LW - 0.1, ls=ls, zorder=0)


def heat_matrix(f, datasets):
    """Rows (scaling x transformation), mean Δ F1 per row x dataset (0 for the default arm, NaN = not run)."""
    defaults = f.groupby('dataset')['default_pp_id'].first()
    rows = [(sc, t) for sc, _ in SCALINGS for t in TRAFO_ORDER]
    t = f.set_index(['pp_id', 'dataset'])
    z = np.full((len(rows), len(datasets)), np.nan)
    for i, (sc, tid) in enumerate(rows):
        for j, x in enumerate(datasets):
            pp = '{}__{}'.format(tid, sc)
            if (pp, x) in t.index:
                z[i, j] = t.loc[(pp, x), 'mean_d']
            elif pp == defaults[x]:
                z[i, j] = 0.0
    return rows, t, defaults, z


def draw_heat(ax, f, datasets, norm, cmap):
    """One method's heatmap into ax (module docstring); returns the color mesh."""
    rows, t, defaults, z = heat_matrix(f, datasets)
    # Not run (no channel-wise cut-offs): grey; vector cells (pcolormesh)
    ax.pcolormesh(np.arange(len(datasets) + 1) - 0.5, np.arange(len(rows) + 1) - 0.5,
                  np.where(np.isnan(z), 1.0, np.nan), cmap='Greys', vmin=0, vmax=6, edgecolors='face', linewidth=0.1)
    im = ax.pcolormesh(np.arange(len(datasets) + 1) - 0.5, np.arange(len(rows) + 1) - 0.5, np.ma.masked_invalid(z),
                       cmap=cmap, norm=norm, edgecolors='face', linewidth=0.1)
    for i, (sc, tid) in enumerate(rows):
        for j, x in enumerate(datasets):
            pp = '{}__{}'.format(tid, sc)
            if (pp, x) in t.index:
                draw_cell_symbol(ax, j, i, t.loc[(pp, x)], z[i, j], norm, cmap)
            elif pp == defaults[x]:
                ax.text(j, i, 'D', ha='center', va='center', fontsize=FONT_MIN, fontweight='bold', color='0.1')
    for b in range(len(TRAFO_ORDER), len(rows), len(TRAFO_ORDER)):
        ax.axhline(b - 0.5, color='white', lw=2)
    ax.set_xlim(-0.5, len(datasets) - 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([DATASET_NAMES[x] for x in datasets], rotation=90)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([trafo_label(tid) for _, tid in rows], fontsize=FONT_MIN + 0.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def heat_annotations(fig, ax0, im, height, cbar_w):
    """Scaling group labels left of ax0, colorbar and symbol legend underneath."""
    for k, (sc, sc_name) in enumerate(SCALINGS):
        y_mid = k * len(TRAFO_ORDER) + (len(TRAFO_ORDER) - 1) / 2
        y_fig = ax0.transData.transform((0, y_mid))[1] / fig.dpi / height
        fig.text(0.01, y_fig, sc_name, rotation=90, ha='left', va='center', fontsize=FONT_TITLE)
    x0 = ax0.get_position().x0
    cax = fig.add_axes([x0, 0.72 / height, cbar_w, 0.1 / height])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend='both', ticks=CBAR_TICKS)
    cb.ax.set_xticklabels(['{:g}'.format(v) for v in CBAR_TICKS])
    cb.ax.tick_params(labelsize=FONT_MIN)
    cb.outline.set_linewidth(0.4)
    cb.set_label('Δ F1 (arm − default); D = default, grey = not run', fontsize=FONT_MIN + 1)
    symbol_legend(fig, 0.02, 0.04 / height)


def plot_heatmap(d, path):
    """All methods side by side (module docstring)."""
    f = d[d['metric'] == 'f1']
    methods, datasets = ordered(f)
    norm, cmap = sqrt_norm(VMAX), plt.get_cmap(CMAP)
    height = len(SCALINGS) * len(TRAFO_ORDER) * HEAT_ROW_H + 1.65
    fig, axes = plt.subplots(1, len(methods), figsize=(PAGE_WIDTH, height), sharey=True)
    for ax, m in zip(axes, methods):
        im = draw_heat(ax, f[f['runner'] == m], datasets, norm, cmap)
        ax.set_title(METHOD_NAMES[m].replace(' classifier', ''), fontsize=FONT_TITLE)
    fig.tight_layout(rect=(0.035, 1.15 / height, 1, 1), w_pad=HEAT_W_PAD)
    heat_annotations(fig, axes[0], im, height, 0.3)
    fig.savefig(path)
    plt.close(fig)


def plot_som_heatmap(d, path, runner='som'):
    """SOM heatmap (module docstring); runner: the method shown."""
    f = d[(d['metric'] == 'f1') & (d['runner'] == runner)]
    _, datasets = ordered(f)
    norm, cmap = sqrt_norm(VMAX), plt.get_cmap(CMAP)
    height = len(SCALINGS) * len(TRAFO_ORDER) * HEAT_ROW_H + 2.0
    fig, ax = plt.subplots(figsize=(PAGE_WIDTH * 0.62, height))
    im = draw_heat(ax, f, datasets, norm, cmap)
    ax.set_title('{}: Δ F1 vs default preprocessing'.format(METHOD_NAMES[runner]), fontsize=FONT_TITLE)
    fig.tight_layout(rect=(0.06, 1.15 / height, 1, 1))
    heat_annotations(fig, ax, im, height, 0.42)
    fig.savefig(path)
    plt.close(fig)


def plot_box(d, path):
    """Boxes (module docstring)."""
    f = f1_with_defaults(d)
    methods, datasets = ordered(f)
    lo, hi = YLIM
    arms = [(sc, tid) for sc, _ in SCALINGS for tid in TRAFO_ORDER]
    xs, x = [], 0.0
    for k, (sc, tid) in enumerate(arms):
        if k and sc != arms[k - 1][0]:
            x += SCALING_GAP
        xs.append(x)
        x += 1
    offsets = dict((x_, (i - (len(datasets) - 1) / 2) * POINT_SPREAD / (len(datasets) - 1))
                   for i, x_ in enumerate(datasets))
    fig, axes = plt.subplots(len(methods), 1, figsize=(PAGE_WIDTH, BOX_HEIGHT), sharex=True, sharey=True)
    for ax, m in zip(axes, methods):
        ref_lines(ax)
        g_m = f[f['runner'] == m]
        for k, (sc, tid) in enumerate(arms):
            g = g_m[(g_m['scaling'] == sc) & (g_m['trafo_id'] == tid)].set_index('dataset')['mean_d'].dropna()
            if not len(g):
                continue
            c = FAMILY_COLORS[trafo_family(tid)]
            ax.boxplot(np.clip(g.values, lo, hi), positions=[xs[k]], widths=BOX_W, whis=(0, 100), showfliers=False,
                       patch_artist=True, boxprops=dict(facecolor='none', edgecolor=c, lw=LW),
                       medianprops=dict(color=c, lw=LW + 0.4), whiskerprops=dict(color=c, lw=LW - 0.1),
                       capprops=dict(color=c, lw=LW - 0.1))
            for x_, v in g.items():
                xp = xs[k] + offsets[x_]
                if v < lo or v > hi:
                    ax.plot(xp, lo if v < lo else hi, 'v' if v < lo else '^', ms=MS, color=DATASET_COLORS[x_],
                            mec='0.3', mew=0.2, zorder=3, clip_on=False)
                else:
                    ax.plot(xp, v, 'o', ms=MS - 0.6, color=DATASET_COLORS[x_], mec='0.3', mew=0.15, zorder=3)
        ax.set_ylim(lo, hi)
        ax.set_ylabel('{}\nΔ F1'.format(METHOD_NAMES[m]))
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='x', length=0)
    for sc_i, (sc, sc_name) in enumerate(SCALINGS):
        ks = [k for k, a in enumerate(arms) if a[0] == sc]
        axes[0].text((xs[ks[0]] + xs[ks[-1]]) / 2, 1.04, sc_name, transform=axes[0].get_xaxis_transform(),
                     ha='center', va='bottom', fontsize=FONT_TITLE)
    axes[-1].set_xticks(xs)
    axes[-1].set_xticklabels([trafo_label(tid) for _, tid in arms], rotation=90, fontsize=FONT_MIN)
    axes[-1].set_xlim(xs[0] - 0.7, xs[-1] + 0.7)
    fam_h = [Patch(facecolor='none', edgecolor=FAMILY_COLORS[k], label=FAMILY_NAMES[k])
             for k in ['log10_cutoff', 'arcsinh', 'none']]
    ds_h = [Line2D([], [], marker='o', ms=MS + 0.4, ls='', color=DATASET_COLORS[x_], mec='0.3', mew=0.2,
                   label=DATASET_NAMES[x_]) for x_ in datasets]
    ds_h.append(Line2D([], [], color='0.3', lw=LW - 0.1, ls=':', label='±δ'))
    fig.legend(handles=fam_h, loc='lower center', bbox_to_anchor=(0.5, 0.045), ncol=3, frameon=False,
               handletextpad=0.4, columnspacing=1.5)
    fig.legend(handles=ds_h, loc='lower center', ncol=11, frameon=False, fontsize=FONT_MIN + 1, handlelength=1.4,
               handletextpad=0.1, columnspacing=0.5)
    fig.tight_layout(rect=(0, 0.08, 1, 0.98), h_pad=0.4)
    fig.savefig(path)
    plt.close(fig)


def main(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(in_dir, 'arm_deltas.csv')
    d = pd.read_csv(path if os.path.exists(path) else path + '.gz')  # .csv.gz if only the compressed file exists
    for name, fn in [('heatmap.pdf', plot_heatmap), ('som_heatmap.pdf', plot_som_heatmap), ('box.pdf', plot_box)]:
        path = os.path.join(out_dir, name)
        if os.path.exists(path) and not OVERWRITE:
            continue
        fn(d, path)
        print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR,
                        help='preprocessing_ablation_eval.py output (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='figure directory (default: %(default)s)')
    args = parser.parse_args()
    main(os.path.abspath(args.in_dir), os.path.abspath(args.out))
