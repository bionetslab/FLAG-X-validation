"""Env: fx_plot. Usage: python scratchpad/plot_delta_requirements.py
(reads results/training_data_requirements_eval/delta_steps.csv).

Training data requirement per method across a few non-inferiority margins: training samples of the step-8 minimal
cell (pooled, greedy, stability rule as plot_training_data_requirements.STABLE) at each delta of DELTAS, read off the
exact steps (delta_steps.csv: minimal cell for delta_low < delta <= delta_high). One panel per method, one line per
dataset (config.DATASET_COLORS); no passing cell at a delta: cross at the top edge. Last panel: median over the
datasets per method (method colors), only where every dataset has a cell. 'all' training samples = mean training
samples per fold (split CSVs). Log2 y axis, shared.
-> scratchpad/figures/delta_requirements/delta_requirements.png (300 dpi) and
   scratchpad/results/delta_requirements/delta_requirements.csv (one row per method x dataset x delta).
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from config import (PLOT_DATASETS, DATASET_NAMES, DATASET_COLORS, PLOT_METHODS, METHOD_NAMES, METHOD_COLORS,
                    PAGE_WIDTH, PAGE_HEIGHT, FONT_PANEL)
import plot_training_data_requirements as P  # Also sets PLOT_RC

DELTAS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
IN = os.path.join(P.IN_DIR, 'delta_steps.csv')
FIG = os.path.join(HERE, 'figures', 'delta_requirements', 'delta_requirements.png')
CSV = os.path.join(HERE, 'results', 'delta_requirements', 'delta_requirements.csv')
LW, MS = 0.8, 2.0
Y_TOP = None  # Set in main


def table():
    st = P.read_table(IN)
    st = st[(st['scope'] == 'pooled') & (st['order'] == 'greedy') & (st['stable'].astype(bool) == P.STABLE)]
    rows = []
    for delta in DELTAS:
        for r in P.minimal_at(st, delta).itertuples(index=False):
            rows.append({'method': r.method, 'dataset': r.dataset, 'delta': delta, 'n_samples': r.n_samples,
                         'n_events': r.n_events, 'n_train': P.x_val(r.n_samples, r.dataset)})
    t = pd.DataFrame(rows)
    # Complete method x dataset x delta grid: no passing cell -> n_train NaN (n_samples '')
    full = pd.MultiIndex.from_product([sorted(t['method'].unique()), sorted(t['dataset'].unique()), DELTAS],
                                      names=['method', 'dataset', 'delta']).to_frame(index=False)
    t = full.merge(t, how='left', on=['method', 'dataset', 'delta'])
    t[['n_samples', 'n_events']] = t[['n_samples', 'n_events']].fillna('')
    print('no passing cell:', t.loc[t['n_train'].isna(), ['method', 'dataset', 'delta']].values.tolist())
    return t


def main():
    t = table()
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    t.to_csv(CSV, index=False)
    methods = [m for m in PLOT_METHODS if m in set(t['method'])]
    datasets = [d for d in PLOT_DATASETS if d in set(t['dataset'])]
    global Y_TOP
    Y_TOP = max(P.n_train_all(d) for d in datasets) * 1.25  # Top of the y axis; crosses for 'no passing cell'
    n_max = Y_TOP / 1.25
    fig, axes = plt.subplots(1, len(methods) + 1, figsize=(PAGE_WIDTH, 0.26 * PAGE_HEIGHT), sharey=True,
                             constrained_layout=True)
    for j, m in enumerate(methods):
        ax = axes[j]
        for d in datasets:
            g = t[(t['method'] == m) & (t['dataset'] == d)].sort_values('delta')
            ax.plot(g['delta'], g['n_train'], color=DATASET_COLORS[d], lw=LW, marker='o', ms=MS)
            miss = g[g['n_train'].isna()]
            if len(miss):  # An empty unclipped line breaks constrained_layout
                ax.plot(miss['delta'], [Y_TOP] * len(miss), ls='', marker='x', ms=MS * 1.6, mew=0.9,
                        color=DATASET_COLORS[d], clip_on=False)
        ax.set_title(METHOD_NAMES[m])
    # Median only where every dataset has a cell (NaN otherwise)
    med = t.groupby(['method', 'delta'])['n_train'].agg(lambda v: v.median() if v.notna().all() else np.nan)
    med = med.reset_index()
    ax = axes[-1]
    for m in methods:
        g = med[med['method'] == m].sort_values('delta')
        ax.plot(g['delta'], g['n_train'], color=METHOD_COLORS[m], lw=LW * 1.5, marker='o', ms=MS,
                label=METHOD_NAMES[m].replace(' classifier', ''))
    ax.set_title('Median')
    ax.legend(loc='lower left', frameon=False, handlelength=1.5, borderaxespad=0.2)
    for k, ax in enumerate(axes):
        ax.set_yscale('log', base=2)
        ax.set_yticks([v for v in P.X_TICKS if v < n_max * 1.25])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: '{:g}'.format(v)))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.set_ylim(0.8, Y_TOP)
        ax.set_xticks(DELTAS)
        ax.set_xticklabels(['{:g}'.format(v) if i % 2 == 0 else '' for i, v in enumerate(DELTAS)])
        ax.set_xlim(DELTAS[0] - 0.005, DELTAS[-1] + 0.005)
        ax.axvline(P.PRIMARY_DELTA, color='0.3', lw=LW, ls=':')
        ax.grid(axis='y', lw=0.3, color=P.GRID_COLOR)
        ax.set_axisbelow(True)
        ax.text(-0.02, 1.02, chr(ord('A') + k), transform=ax.transAxes, fontsize=FONT_PANEL, fontweight='bold',
                ha='right', va='bottom')
    axes[0].set_ylabel('Training samples')
    axes[len(axes) // 2].set_xlabel('Non-inferiority margin δ')  # One label for the row (supxlabel clashes with the outside legend)
    handles = [Line2D([], [], color=DATASET_COLORS[d], lw=LW, marker='o', ms=MS, label=DATASET_NAMES[d])
               for d in datasets]
    handles += [Line2D([], [], color='0.3', ls='', marker='x', ms=MS * 1.6, mew=0.9, label='no passing cell'),
                Line2D([], [], color='0.3', lw=LW, ls=':', label='δ = {:g}'.format(P.PRIMARY_DELTA))]
    fig.legend(handles=handles, loc='outside lower center', ncol=int(np.ceil(len(handles) / 2.0)), frameon=False,
               columnspacing=1.0, handlelength=1.8)
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, dpi=300)
    plt.close(fig)
    print(FIG)
    print(CSV)


if __name__ == '__main__':
    main()
