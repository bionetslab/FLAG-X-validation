"""Env: fx_plot. Usage: python scratchpad/plot_delta_requirements_box.py
(reads results/training_data_requirements_eval/delta_steps.csv).

Training data requirement per method at a few non-inferiority margins, in the box format of the summary panels of
delta_sensitivity.pdf (plot_training_data_requirements.plot_sensitivity_summary): one panel per delta of DELTAS
(from plot_delta_requirements.py), per method a box (method color) of the training samples of the step-8 minimal cell
(pooled, greedy, STABLE; exact steps) over the datasets, the datasets as points (DATASET_COLORS) behind the box. 'all'
training samples = mean training samples per fold. A box with fewer datasets than the others (no passing cell at that
delta) gets 'n = k' at the bottom of the panel. The maximum over the datasets is written above each box ('all' =
all training samples). Log2 y axis, shared.
-> scratchpad/figures/delta_requirements/delta_requirements_box.png (300 dpi)
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from config import PLOT_DATASETS, DATASET_NAMES, DATASET_COLORS, PLOT_METHODS, PAGE_WIDTH, PAGE_HEIGHT, FONT_MIN
import plot_training_data_requirements as P  # Also sets PLOT_RC
from plot_delta_requirements import DELTAS, IN

FIG = os.path.join(HERE, 'figures', 'delta_requirements', 'delta_requirements_box.png')
Y_TICKS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]  # Powers of 2 and the midpoints 3 x 2^k (log2 axis)


def main():
    st = P.read_table(IN)
    st = st[(st['scope'] == 'pooled') & (st['order'] == 'greedy') & (st['stable'].astype(bool) == P.STABLE)]
    methods = [m for m in PLOT_METHODS if m in set(st['method'])]
    datasets = [d for d in P.GRID_DATASETS if d in set(st['dataset'])]
    fig, axes = plt.subplots(1, len(DELTAS), figsize=(PAGE_WIDTH, 0.24 * PAGE_HEIGHT), sharey=True,
                             constrained_layout=True)
    for k, (ax, delta) in enumerate(zip(axes, DELTAS)):
        P.plot_sensitivity_summary(ax, st, datasets, methods, delta)
        P.panel_letter(ax, k)
        ax.tick_params(axis='x', labelsize=FONT_MIN)  # Method names fit unrotated in a sixth of the width
        ax.set_yticks([v for v in Y_TICKS if v < ax.get_ylim()[1]])  # Finer than the powers of 2 of K/L
        cells = P.minimal_at(st, delta)
        for j, m in enumerate(methods):
            g = cells[(cells['method'] == m) & cells['dataset'].isin(datasets)]
            if len(g):  # Maximum above the box ('all' if the largest cell is all training samples)
                y = [P.x_val(ns, d) for ns, d in zip(g['n_samples'], g['dataset'])]
                i = int(np.argmax(y))
                ns = g['n_samples'].iloc[i]
                ax.annotate('all' if ns == 'all' else str(ns), (j, y[i]), xytext=(0, 1.5), textcoords='offset points',
                            ha='center', va='bottom', fontsize=FONT_MIN)
            n = len(g)  # Incomplete boxes: number of datasets with a passing cell
            if n < len(datasets):
                ax.text(j, 0.02, 'n = {}'.format(n), transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                        fontsize=FONT_MIN)
    axes[0].set_ylabel('Training samples')
    handles = [Line2D([], [], ls='', marker='o', ms=P.SCATTER_MS * 1.5, mew=0, color=DATASET_COLORS[d],
                      label=DATASET_NAMES[d]) for d in PLOT_DATASETS if d in datasets]
    fig.legend(handles=handles, loc='outside lower center', ncol=int(np.ceil(len(handles) / 2.0)), frameon=False,
               columnspacing=1.0, handlelength=1.0)
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, dpi=300)
    plt.close(fig)
    print(FIG)


if __name__ == '__main__':
    main()
