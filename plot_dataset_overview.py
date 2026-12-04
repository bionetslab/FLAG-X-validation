"""
Dataset overview figures: sample sizes and class distribution.

Part 1 collects the plotting data from the curated datasets (data/curated, see curate_data.py) into CSVs in
results/dataset_overview:
- sample_sizes.csv: dataset, sample, n_events + all columns of meta_samples.csv
- class_balance.csv: dataset, label, name, count, percentage (pooled over all samples of a dataset)
- class_balance_samples.csv: dataset, sample, label, name, count, percentage (per sample) + all columns of
  meta_samples.csv

Part 2 plots one figure per main function from these CSVs into figures/dataset_overview. Bar panel style as in the
legacy figures (legacy/main_plotting.py: fig8s_dataset_size, fig9s_class_balance).

Hue: the plotting functions take a list of meta_samples.csv columns (e.g. ['sample_type', 'subtype']). Each dataset uses
the first listed column it has; datasets without any of them are plotted without hue. The hue groups have the same
color / marker in all panels and are explained in one legend under the figure; the per-panel legend of the sample size
bars only shows the mean and SD lines.

Size: every figure is drawn at its final printed size, config.PAGE_WIDTH wide and at most config.PAGE_HEIGHT tall (one
A4 text block), font sizes config.FONT_*. Bar counts in class_balance.pdf are in 10^6 events, like the y axis.

Env: fx_plot (envs/plot.yml)
"""

import os
import random
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, ScalarFormatter

from config import (DATA_CURATED, RESULTS, FIGURES, DATASETS, PLOT_DATASETS, DATASET_NAMES, PAGE_WIDTH, PAGE_HEIGHT,
                    PLOT_RC, FONT_PANEL, FONT_ANNOT, FONT_MIN)


OVERWRITE = True  # If False, existing CSVs of part 1 are reused

RES_DIR = os.path.join(RESULTS, 'dataset_overview')
FIG_DIR = os.path.join(FIGURES, 'dataset_overview')

# Order of the class labels (short names from meta_labels.csv) on the x-axis of the class balance panels
LABEL_ORDER = ['HSPC', 'M', 'M16', 'Ma', 'T', 'Th', 'NK', 'G', 'B', 'dyB', 'Blast', 'X', 'O']

# Sample size figure: Lt1b / Lt2b left out, they have the same samples as Lt1 / Lt2 (same sample sizes)
SAMPLE_SIZES_DATASETS = [d for d in PLOT_DATASETS if d not in ('lt1b', 'lt2b')]
SAMPLE_SIZES_TITLES = {
    'lt1': f"{DATASET_NAMES['lt1']} | {DATASET_NAMES['lt1b']}", 'lt2': f"{DATASET_NAMES['lt2']} | {DATASET_NAMES['lt2b']}",
}

# Class balance figures: wide panels for the multi-class datasets, narrow ones for the binary datasets
CLASS_BALANCE_DATASETS = [
    'imstat', 'flowcyt', 'lt1', 'lt2', 'lt1b', 'lt2b', 'blast110_p1', 'blast110_p2', 'blast110_p3', 'blast110_p4',
]
CLASS_BALANCE_MOSAIC = """
    AAABBB
    CCCDDD
    EFGHIJ
    """

# Legend labels of the hue groups (BLAST110 sample types; the data keep the original codes)
GROUP_LABELS = {'AML_Dx': 'AML diagnosis', 'AML_FU': 'AML follow-up', 'NBM': 'Normal bone marrow'}

# Marker styles of the hue groups in the strip plots (colors: Set2)
HUE_MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
BOX_WIDTH_IN = 0.2  # Printed box width (in) in class_balance_box.pdf, same in all panels
BOX_ALPHA = 0.7  # Opacity of the box faces (the strip points lie behind the boxes)

Y_MARGIN = 1.3  # Lower y limit of class_balance_box.pdf: power of 10 below the data divided by this factor
LETTER_SHIFT_IN = 0.23  # Shift (in) of the panel letters to the left of the axes edge in class_balance_box.pdf
NARROW_PANELS = 'EFGHIJ'  # Narrow panels of CLASS_BALANCE_MOSAIC: names with a space ('BLAST110 P1') on two lines


def two_lines(name: str) -> str:
    # 'BLAST110 P1' -> 'BLAST110\nP1' (narrow panels / crowded tick labels)
    return name.replace(' ', '\n', 1)

# Final printed size, font sizes FONT_* (config.py)
plt.rcParams.update(PLOT_RC)


# ### Part 1: plotting data ############################################################################################

def collect_plotting_data():
    sample_sizes = []
    class_balance = []
    class_balance_samples = []
    for dataset in DATASETS:  # Iterate over datasets
        # Load meta data
        data_dir = os.path.join(DATA_CURATED, dataset)
        meta_samples = pd.read_csv(os.path.join(data_dir, 'meta_samples.csv'))
        meta_labels = pd.read_csv(os.path.join(data_dir, 'meta_labels.csv'))

        counts = pd.Series(0, index=meta_labels['label'])
        for _, row in meta_samples.iterrows():  # Iterate over samples 
            # Add entry to sample_sizes
            y = np.load(os.path.join(data_dir, row['sample'] + '_y.npy'))
            sample_sizes.append({'dataset': dataset, 'sample': row['sample'], 'n_events': y.shape[0], **row.to_dict()})

            # Add entries to class_balance_samples
            sample_counts = pd.Series(y).value_counts()
            counts = counts.add(sample_counts, fill_value=0)
            for label, name in zip(meta_labels['label'], meta_labels['name']):
                count = int(sample_counts.get(label, 0))
                class_balance_samples.append({
                    'dataset': dataset,
                    'sample': row['sample'],
                    'label': label,
                    'name': name,
                    'count': count,
                    'percentage': count / y.shape[0] * 100,
                    **row.to_dict(),
                })

        for label, name in zip(meta_labels['label'], meta_labels['name']):
            class_balance.append({
                'dataset': dataset,
                'label': label,
                'name': name,
                'count': int(counts[label]),
                'percentage': round(counts[label] / counts.sum() * 100, 2),
            })

    os.makedirs(RES_DIR, exist_ok=True)
    pd.DataFrame(class_balance).to_csv(os.path.join(RES_DIR, 'class_balance.csv'), index=False)
    pd.DataFrame(class_balance_samples).to_csv(os.path.join(RES_DIR, 'class_balance_samples.csv'), index=False)
    pd.DataFrame(sample_sizes).to_csv(os.path.join(RES_DIR, 'sample_sizes.csv'), index=False)


# ### Part 2: figures ##################################################################################################

def plot_sample_sizes(hue: list[str] | None = None):
    df = pd.read_csv(os.path.join(RES_DIR, 'sample_sizes.csv'))
    df['group'] = add_hue_groups(df, hue)
    styles = get_hue_styles(df['group'])  # Same group colors in all panels, one legend under the figure

    # 4 of the former 5 rows (Lt1b / Lt2b left out), same panel height as before
    fig = plt.figure(figsize=(PAGE_WIDTH, PAGE_HEIGHT * 4 / 5), constrained_layout=True, dpi=300)
    axd = fig.subplot_mosaic(
        """
        AB
        CD
        EF
        GH
        """
    )

    for dataset, key in zip(SAMPLE_SIZES_DATASETS, 'ABCDEFGH'):
        df_dataset = df[df['dataset'] == dataset]
        has_groups = df_dataset['group'].notna().any()
        sample_sizes_panel(
            sample_sizes=df_dataset['n_events'].to_numpy(),
            title=SAMPLE_SIZES_TITLES.get(dataset, DATASET_NAMES[dataset]),
            ax=axd[key],
            groups=df_dataset['group'].to_numpy() if has_groups else None,
            group_colors={g: c for g, (c, _) in styles.items()},
            legend_loc='upper left' if dataset == 'imstat' else None,  # Imstat: the lower right is covered by bars
        )

    if styles:
        fig.legend(handles=[Patch(facecolor=c, edgecolor='none', label=GROUP_LABELS.get(g, g)) for g, (c, _) in styles.items()],
                   loc='outside lower center', ncol=len(styles), frameon=False)

    annotate_mosaic(fig=fig, axd=axd, fontsize=FONT_PANEL)

    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIG_DIR, 'sample_sizes.pdf'), dpi=fig.dpi)
    plt.close(fig)


def plot_sample_sizes_box(hue: list[str] | None = None, log_scale: bool = True):
    df = pd.read_csv(os.path.join(RES_DIR, 'sample_sizes.csv'))
    df = df[df['dataset'].isin(SAMPLE_SIZES_DATASETS)]  # Lt1b / Lt2b left out (same samples as Lt1 / Lt2)
    df['dataset_name'] = df['dataset'].map(DATASET_NAMES)
    df['group'] = add_hue_groups(df, hue)

    fig, ax = plt.subplots(figsize=(PAGE_WIDTH, 2.8), constrained_layout=True, dpi=300)

    styles = get_hue_styles(df['group'])
    box_strip_panel(
        data=df, x='dataset_name', y='n_events', order=[DATASET_NAMES[d] for d in SAMPLE_SIZES_DATASETS],
        styles=styles, log_scale=log_scale, ax=ax,
    )
    ax.set_xticks(range(len(SAMPLE_SIZES_DATASETS)), [
        SAMPLE_SIZES_TITLES[d] if d in SAMPLE_SIZES_TITLES else two_lines(DATASET_NAMES[d])
        for d in SAMPLE_SIZES_DATASETS
    ])
    if styles:
        ax.legend(handles=hue_legend_handles(styles), loc='upper left')

    ax.set_xlabel(None)
    ax.set_ylabel('Number of events per sample')

    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIG_DIR, 'sample_sizes_box.pdf'), dpi=fig.dpi)
    plt.close(fig)


def plot_class_balance():
    df = pd.read_csv(os.path.join(RES_DIR, 'class_balance.csv'))

    palette = get_label_palette(df['name'])

    fig = plt.figure(figsize=(PAGE_WIDTH, 7.0), constrained_layout=True, dpi=300)
    axd = fig.subplot_mosaic(CLASS_BALANCE_MOSAIC)

    for dataset, key in zip(CLASS_BALANCE_DATASETS, 'ABCDEFGHIJ'):
        class_balance_panel(
            class_balance=df[df['dataset'] == dataset],
            title=two_lines(DATASET_NAMES[dataset]) if key in NARROW_PANELS else DATASET_NAMES[dataset],
            palette=palette,
            ax=axd[key],
        )
        if key not in 'ACE':
            axd[key].set_ylabel(None)

    annotate_mosaic(fig=fig, axd=axd, fontsize=FONT_PANEL)

    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIG_DIR, 'class_balance.pdf'), dpi=fig.dpi)
    plt.close(fig)


def plot_class_balance_box(hue: list[str] | None = None, log_scale: bool = True):
    df = pd.read_csv(os.path.join(RES_DIR, 'class_balance_samples.csv'))
    df['group'] = add_hue_groups(df, hue)

    palette = get_label_palette(df['name'])
    styles = get_hue_styles(df['group'])

    fig = plt.figure(figsize=(PAGE_WIDTH, 7.0), constrained_layout=True, dpi=300)
    # More horizontal padding than the default (3 pt): gap between the one-line titles of the narrow BLAST110 panels and
    # the letter of the next panel
    fig.get_layout_engine().set(w_pad=8 / 72)
    axd = fig.subplot_mosaic(CLASS_BALANCE_MOSAIC)

    def draw_panels(box_widths: dict, axes_widths_in: dict) -> None:
        for dataset, key in zip(CLASS_BALANCE_DATASETS, 'ABCDEFGHIJ'):
            df_dataset = df[df['dataset'] == dataset]
            ax = axd[key]
            ax.clear()
            box_strip_panel(
                data=df_dataset, x='name',  y='percentage',
                order=[name for name in LABEL_ORDER if name in set(df_dataset['name'])],
                styles=styles, log_scale=log_scale, ax=ax, box_palette=palette, width=box_widths.get(key, 0.5),
            )
            ax.set_title(DATASET_NAMES[dataset])
            ax.set_xlabel(None)  # The tick labels are the cell type labels
            ax.set_ylabel('Events per sample (%)' if key in 'ACE' else None)
            if log_scale:
                # Lower limit slightly below the next power of 10 below the data (factor Y_MARGIN), so that the bottom of
                # every axis has a labeled tick and points exactly at that power of 10 (Lt2: 0.01 %) do not touch the axis
                y_min = df_dataset.loc[df_dataset['percentage'] > 0, 'percentage'].min()
                y_bottom = 10 ** np.floor(np.log10(y_min))
                ax.set_ylim(bottom=y_bottom / Y_MARGIN)
                # Minor ticks only from the bottom tick upwards (none in the margin below it)
                y_top = ax.get_ylim()[1]
                ax.yaxis.set_minor_locator(FixedLocator([
                    m * 10.0 ** e for e in range(int(np.log10(y_bottom)), int(np.ceil(np.log10(y_top))) + 1)
                    for m in range(2, 10) if m * 10.0 ** e <= y_top
                ]))
                # Percentages as plain numbers (0.001, ..., 100) instead of powers of 10
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
                ax.yaxis.set_minor_formatter(NullFormatter())
        annotate_mosaic(fig=fig, axd=axd, fontsize=FONT_PANEL)
        # Letters LETTER_SHIFT_IN left of the axes edge (same printed shift in all panels), so that they do not sit
        # under the two-line titles of the narrow panels ('BLAST110\nP1')
        for key, ax in axd.items():
            ax.set_title(key, loc='left', fontsize=FONT_PANEL, fontweight='bold',
                         x=-LETTER_SHIFT_IN / axes_widths_in.get(key, np.inf))

    leg = None
    if styles:
        # Space for the legend under the figure (moved under the BLAST110 panels below)
        leg = fig.legend(handles=hue_legend_handles(styles), loc='outside lower center', ncol=len(styles),
                         frameon=False)

    # Two passes: the first one gives the panel widths, the second one draws boxes of the same printed width
    # (BOX_WIDTH_IN) in all panels (the jitter of the points matches the box width) and shifts the letters by the same
    # printed distance (LETTER_SHIFT_IN)
    draw_panels(box_widths={}, axes_widths_in={})
    fig.canvas.draw()
    axes_widths_in = {key: ax.get_window_extent().width / fig.dpi for key, ax in axd.items()}
    box_widths = {key: BOX_WIDTH_IN / (axes_widths_in[key] / len(ax.get_xticks())) for key, ax in axd.items()}
    draw_panels(box_widths=box_widths, axes_widths_in=axes_widths_in)

    # Freeze the layout, then place the elements that need the final panel positions
    fig.canvas.draw()
    fig.set_layout_engine('none')
    to_fig = fig.transFigure.inverted()
    x_left, x_right = axd['G'].get_position().x0, axd['J'].get_position().x1
    x_center = (x_left + x_right) / 2

    if leg is not None:
        # Legend centered under the BLAST110 panels (the hue groups are BLAST110 sample types)
        y_bottom = leg.get_window_extent().transformed(to_fig).y0
        leg.set_loc('lower center')
        leg.set_bbox_to_anchor((x_center, y_bottom), transform=fig.transFigure)

    os.makedirs(FIG_DIR, exist_ok=True)
    plt.savefig(os.path.join(FIG_DIR, 'class_balance_box.pdf'), dpi=fig.dpi)
    plt.close(fig)


# ### Helpers ##########################################################################################################

# Adapted from legacy/validation/plt/plotting.py, plot_sample_sizes (mean, std and total always shown; optional hue)
def sample_sizes_panel(
        sample_sizes: np.ndarray, title: str, ax: plt.Axes, groups: np.ndarray | None = None,
        group_colors: dict | None = None, legend_loc: str | None = None,
) -> None:
    # groups: hue group per sample (colors from group_colors); the groups are explained in the figure legend, the panel
    # legend shows only the mean and SD lines

    # Enforce scientific notation for y axis
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((3, 3))
    ax.yaxis.set_major_formatter(formatter)

    order = np.argsort(sample_sizes, kind='stable')
    sample_sizes = sample_sizes[order]
    n = len(sample_sizes)
    x = np.arange(1, n + 1)

    # No bar edges: with ~100 thin bars the edges dominate the bar color
    if groups is None:
        ax.bar(x=x, height=sample_sizes, color='lightblue', edgecolor='none')
    else:
        # One color per group, bars still sorted by size
        groups = groups[order]
        for group in sorted(set(groups)):
            mask = groups == group
            ax.bar(x=x[mask], height=sample_sizes[mask], color=group_colors[group], edgecolor='none')

    m = sample_sizes.mean()
    std = sample_sizes.std()
    sd_label = f'SD: {round(std):,}'
    ax.axhline(y=m, color='darkred', linestyle='-', linewidth=0.9, label=f'Mean: {round(m):,}')
    if m - std > sample_sizes.min():
        ax.axhline(y=m - std, color='gold', linestyle='--', linewidth=0.9, label=sd_label)
    if m + std < sample_sizes.max():
        ax.axhline(y=m + std, color='gold', linestyle='--', linewidth=0.9,
                   label=None if m - std > sample_sizes.min() else sd_label)

    # Total events as the legend title: always directly above the mean and SD entries, in the same box
    legend_kwargs = dict(title=f'Total events: {sample_sizes.sum():,}', title_fontsize=FONT_ANNOT, fontsize=FONT_ANNOT,
                         alignment='left')
    # Default: lower right without groups, upper left with groups (bars sorted ascending, so the upper left is free)
    if legend_loc is None:
        legend_loc = 'lower right' if groups is None else 'upper left'
    ax.legend(loc=legend_loc, **legend_kwargs)

    # x-ticks: always 1 and n, plus matplotlib's ticks in between; an in-between tick closer than half a tick spacing to
    # 1 or n is dropped so that the labels do not overlap (e.g. n=107: 1, 20, ..., 80, 107 instead of ..., 80, 100, 107)
    inner = [round(t) for t in ax.get_xticks() if 1 < t < n]
    spacing = inner[1] - inner[0] if len(inner) >= 2 else n
    inner = [t for t in inner if t - 1 >= spacing / 2 and n - t >= spacing / 2]
    ax.set_xticks([1] + inner + [n])
    ax.set_xticklabels([str(t) for t in [1] + inner + [n]])

    ax.set_title(title)
    ax.set_xlabel('Sample (sorted by size)')
    ax.set_ylabel('Number of events')


# Adapted from legacy/validation/plt/plotting.py, plot_class_balance (takes precomputed counts)
def class_balance_panel(class_balance: pd.DataFrame, title: str, palette: dict, ax: plt.Axes) -> None:

    # Enforce scientific notation for y axis
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((6, 6))  # 10^6: short tick labels (up to 7.3e7 events per dataset)
    ax.yaxis.set_major_formatter(formatter)

    order = [name for name in LABEL_ORDER if name in set(class_balance['name'])]

    sns.barplot(
        data=class_balance, x='name', y='count', hue='name', order=order, palette=palette, legend=False, ax=ax
    )

    # Count (in 10^6, the unit of the y axis, 3 significant digits) and percentage above each bar (inside the bar for
    # the largest class)
    total = class_balance['count'].sum()
    max_count = class_balance['count'].max()
    for idx, name in enumerate(order):
        row = class_balance[class_balance['name'] == name].iloc[0]
        y_pos = row['count'] * 0.85 if row['count'] == max_count else row['count'] + 0.01 * total
        count = f"{row['count'] / 1e6:#.3g}"
        ax.text(x=idx, y=y_pos, s=f"{count}\n{row['percentage']}%", ha='center', va='bottom', fontsize=FONT_MIN)

    ax.set_title(title)
    ax.set_xlabel(None)  # The tick labels are the cell type labels
    ax.set_ylabel('Number of events')


def box_strip_panel(
        data: pd.DataFrame,
        x: str,
        y: str,
        order: list[str],
        styles: dict,
        log_scale: bool,
        ax: plt.Axes,
        box_palette: dict | None = None,
        width: float = 0.5,
) -> None:
    # One box per x category (outliers not drawn, all samples are shown as strip points). Strip points are colored and
    # marked by their hue group (column 'group', see add_hue_groups), points without group are gray circles. width: box
    # width in x data units (1 = category spacing); the jitter of the points spans the same width.

    # Zero values cannot be shown on a log axis: they are left out (explained in the figure caption)
    if log_scale:
        data = data[data[y] > 0]

    if box_palette is None:
        sns.boxplot(data=data, x=x, y=y, order=order, color='lightblue', showfliers=False, log_scale=log_scale,
                    linewidth=0.6, width=width, ax=ax)
    else:
        sns.boxplot(
            data=data, x=x, y=y, order=order, hue=x, palette=box_palette, legend=False, showfliers=False,
            log_scale=log_scale, linewidth=0.6, width=width, ax=ax,
        )

    # Semi-transparent box faces above the strip points, so that the points stay visible
    for patch in ax.patches:
        patch.set_facecolor(to_rgba(patch.get_facecolor(), BOX_ALPHA))
        patch.set_zorder(2)

    rng_state = np.random.get_state()
    np.random.seed(0)  # Reproducible jitter
    # clip_on=False: points at the lower axis limit (a power of 10, see plot_class_balance_box) are drawn in full
    strip_kwargs = dict(x=x, y=y, order=order, jitter=width / 2, size=2.2, alpha=0.9, zorder=1, clip_on=False,
                        log_scale=log_scale, ax=ax)
    no_group = data[data['group'].isna()]
    if len(no_group) > 0:
        sns.stripplot(data=no_group, color='dimgray', marker='o', **strip_kwargs)
    for group, (color, marker) in styles.items():
        data_group = data[data['group'] == group]
        if len(data_group) > 0:
            sns.stripplot(data=data_group, color=color, marker=marker, **strip_kwargs)
    np.random.set_state(rng_state)


def get_hue_column(df: pd.DataFrame, hue: list[str] | None) -> str | None:
    # First column of hue that the dataset has (non-empty in the CSV, which holds the meta columns of all datasets)
    for col in hue or []:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def add_hue_groups(df: pd.DataFrame, hue: list[str] | None) -> pd.Series:
    # Per dataset: the values of its hue column (see get_hue_column), NaN for datasets without hue
    groups = pd.Series(np.nan, index=df.index, dtype=object)
    for dataset, df_dataset in df.groupby('dataset'):
        hue_col = get_hue_column(df_dataset, hue)
        if hue_col is not None:
            groups[df_dataset.index] = df_dataset[hue_col].astype(str)
    return groups


def get_hue_styles(groups: pd.Series) -> dict:
    # Hue group -> (color, marker)
    group_values = sorted(groups.dropna().unique())
    return {g: (c, m) for g, c, m in zip(group_values, sns.color_palette('Set2'), HUE_MARKERS)}


def hue_legend_handles(styles: dict) -> list[Line2D]:
    return [
        Line2D([], [], color=color, marker=marker, linestyle='none', markersize=3.5,
               label=GROUP_LABELS.get(group, group))
        for group, (color, marker) in styles.items()
    ]


def get_label_palette(names: pd.Series) -> dict:
    # One color per class label name across all datasets (as in legacy: shuffled with a fixed seed)
    names = sorted(set(names))
    random.Random(42).shuffle(names)
    return dict(zip(names, sns.color_palette('Set3') + sns.color_palette('Pastel1')))


# Copied from legacy/validation/plt/plotting.py, annotate_mosaic (unused arguments removed)
def annotate_mosaic(fig: plt.Figure, axd: dict, fontsize: float) -> None:
    # Annotate subplot mosaic tiles with their labels
    # MOD: as a left-aligned title (level with the panel title, as in plot_benchmark.py) instead of a text shifted to the
    # left and up from 95 % of the axes height, which overlapped the top y tick label of tall panels
    for label, ax in axd.items():
        ax.set_title(label, loc='left', fontsize=fontsize, fontweight='bold')


if __name__ == '__main__':

    # Part 1
    csv_files = ('sample_sizes.csv', 'class_balance.csv', 'class_balance_samples.csv')
    csvs_exist = all(os.path.exists(os.path.join(RES_DIR, f)) for f in csv_files)
    if csvs_exist and not OVERWRITE:
        print('Plotting data already collected, skipped')
    else:
        print('Collecting plotting data ...')
        collect_plotting_data()

    # Part 2
    plot_sample_sizes(hue=['sample_type'])
    plot_sample_sizes_box(hue=['sample_type'])
    plot_class_balance()
    plot_class_balance_box(hue=['sample_type'])

    print('done')
