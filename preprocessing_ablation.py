"""
Preprocessing ablation (PLAN.md step 9, D3; working_notes/preprocessing_ablation_plan.md): RF, HGB, the FLAG-X MLP
and the FLAG-X SOM trained on the minimal training sets of step 8 with alternative input transformations x scalings,
mirroring the main benchmark (benchmark.py, step 7): same outer splits, 3 model seeds with the step-7 model seeds, all
test samples predicted in full, same atom / counts layout, so the tables of benchmark_eval.py can be computed on the
atoms later (eval script, to be written).

One atom = (method, preprocessing arm, dataset, outer split, seed): fit the arm's Preprocessor and the model on the
method's minimal cell (n_min training samples x ne_min events per sample), predict every test sample in full, store per
test sample the evaluation counts and the time / memory of fit and predict. No predictions are stored (SAVE_LABELS).

Preprocessing arms = transformation x scaling (validation.core.preprocessing.Preprocessor, fitted on the atom's
training data only):
    transformations: 'log10-ch' (log10 with the channel-wise cut-offs of config.LOG10_CUTOFFS; only datasets that have
    them: Imstat, LT1 / LT2 and the binary versions), 'log10-c<c>' (log10 with the uniform cut-off c,
    LOG10_UNIFORM_CUTOFFS), 'asinh-cf<c>' (arcsinh with cofactor c, ARCSINH_COFACTORS); no untransformed arm
    (never used for flow data, and the reviewer asked about the cut-offs, not about preprocessing in general);
    scalings: SCALINGS ('none', 'zscore', 'minmax' with range (0, 1)).
    All arms are run, also the main-benchmark input (manifest column is_default: 'log10-ch__none', or 'log10-c100__none'
    for Flowcyt / BLAST110). Arm id pp_id = '<trafo id>__<scaling>', e.g. 'asinh-cf150__zscore'.
    The hyperparameters are the ones tuned on the default input and are the same for all arms.

Env: the env of the array (ARRAYS below, as training_data_requirements.py), e.g. fx_sklearn for 'sklearn_cpu'.
Python 3.5-compatible like benchmark.py.

Minimal cell (step-8 eval, MINIMAL_CONFIGS = minimal_configs.json, the block of the margin MINIMAL_DELTA =
config.DELTA_LENIENT = 0.04, user 2026-12-09; benchmark_local.minimal_cells):
the pooled cell of the method x dataset, with or without the stability rule (STABLE), the same for all splits, seeds and
arms; no minimal cell -> all data (cell_source 'fallback_all').

Seeds (none of them depends on the arm, so the arms of a method x dataset x split x seed see identical training data
and model seed and are paired per test sample):
    sample order derive_seed('preproc_ablation', dataset, split, seed) -> the first n_min training samples (a fresh draw,
    not the step-8 trials the minimal cell was selected on); per sample the first ne_min events of the stratified event
    order of step 8 (training_data_requirements.event_order, seed derive_seed('preproc_ablation', dataset, split, seed,
    sample)); join shuffle derive_seed('preproc_ablation', dataset, split, seed, n_min, ne_min, 'join'). Model seed
    derive_seed('benchmark', runner, dataset, split, seed), as in step 7. The data seeds do not depend on the method
    either: methods with the same cell see the same training data.
Hyperparameters (D6): as step 8 (training_data_requirements.frozen_params): Imstat per outer split, all other datasets
the consensus config, SOM n_epochs = 100 (PARAM_OVERRIDES); frozen into the manifest.

Tasks (SLURM array):
    One array per (env, runners), all on CPU: sklearn_cpu (rf, hgb), flagx_cpu (som), mlp_cpu (mlp); one manifest
    and one SLURM script (slurm_scripts/ppa_<array>.sh) per array. One array task = (runner, dataset, outer split,
    transformation) and runs its N_SEEDS x len(SCALINGS) atoms sequentially in this process (seeds = replicates of
    the condition; the scalings of a seed share the training data, which is loaded once). Array task i runs the
    atoms of manifest column task == i.

Commands:
    python preprocessing_ablation.py manifest <array> [--configs PATH] [--out DIR]
        Writes the frozen atom list <out>/manifests/<array>.csv (order dataset -> runner -> split -> transformation
        (= task) -> seed -> scaling), creates the SLURM log dir, prints the cell per runner x dataset and the number of
        tasks T (SLURM: --array=0-<T-1>). Any env with numpy works (no method code is imported).
    python preprocessing_ablation.py run <array> [<task> | all] [--out DIR] [--smoke]
        Runs the atoms of task <task> (default: $SLURM_ARRAY_TASK_ID), or of all tasks sequentially ('all'). Must run
        in the array's env. --smoke: at most SMOKE['n_train'] training samples x SMOKE['n_events'] events,
        SMOKE['n_test'] test samples at SMOKE['test_frac'] of their events (only with --out, for testing).
    python preprocessing_ablation.py atom <array> <index> [--out DIR] [--smoke]
        One atom (manifest row <index>), for debugging.
    python preprocessing_ablation.py missing <array> [--out DIR]
        Tasks with atoms that have no JSON yet (never started), as a SLURM --array range.
    python preprocessing_ablation.py status <array> [--out DIR]
        Per runner x dataset: atoms ok / failed / started (killed: timeout, OOM, node failure) / missing, the cell, max
        training events, fit time, peak RAM of fit / predict; then the SLURM range of the tasks with atoms not ok.
    python preprocessing_ablation.py pilot <array> [--out DIR]
        SLURM index list of the pilot tasks: per runner x dataset the task of the first outer split with the default
        transformation (task times before the full run).

Outputs (<out> = results/preprocessing_ablation; <variant> = <runner>__<pp_id>; <stem> = split_<i>_seed_<r>):
    manifests/<array>.csv: the step-7 columns (method = variant, train_downsampling = null, so benchmark.atom_paths and
        benchmark_eval.py work on it) plus runner, pp_id, trafo_id, trafo, trafo_param, trafo_params, scaling,
        is_default, the cell (n_samples, n_events, cell_source, stable) and the training size.
    atoms/<variant>/<dataset>/<stem>.json: identity, preprocessing arm, cell, params, seeds, training / test samples,
        n_train_events (total, per class, per sample x class), fitted preprocessor, resources of the fit (incl. the
        preprocessing fit) and of each test sample's predict (incl. the transform), run metadata, status ('started'
        written first and kept if the job was killed, 'ok', 'failed' + traceback), phase (fit / predict / done),
        n_test_done.
    counts/<variant>/<dataset>/<stem>.csv: one row per test sample x true class (columns as in benchmark_local.py).
    logs/ppa_<array>/: SLURM logs.
An atom with an existing JSON is skipped (OVERWRITE = False, as step 7); delete the JSON to rerun it.
"""

import argparse
import importlib
import json
import os
import sys
import traceback
from collections import OrderedDict

import numpy as np

import config
import training_data_requirements as tdr
from benchmark import atom_id, atom_paths, save_npz  # Same paths as step 7 (train_downsampling = null)
from benchmark_local import minimal_cells
from validation.core.data import load_meta_labels, load_sample, load_split, outer_splits
from validation.core.evaluation import class_counts, confusion_counts
from validation.core.preprocessing import Preprocessor, preprocessor_state
from validation.core.resources import track_resources
from validation.core.runs import (delta_key, index_ranges, n_threads, now, read_manifest, run_metadata, save_csv,
                                 save_json)
from validation.core.sampling import downsample_indices, join_samples
from validation.core.seeding import derive_seed

# ### Parameters #######################################################################################################
DATASETS = config.DATASETS
OUT = os.path.join(config.RESULTS, 'preprocessing_ablation')
MINIMAL_CONFIGS = os.path.join(config.RESULTS, 'training_data_requirements_eval', 'minimal_configs.json')
OVERWRITE = False  # False: atoms with a JSON are skipped (as step 7)

STABLE = True  # Minimal cell with the stability rule (primary variant since the step-8 eval, 2026-12-04)
MINIMAL_DELTA = config.DELTA_LENIENT  # Margin of the minimal cell (0.04; user, 2026-12-09); manifest column delta

# Grid (all arms are run, also the main-benchmark input). log10 with channel-wise cut-offs is added for every dataset
# whose config.LOG10_CUTOFFS entry is a dict
# Same grid for both (decided 2026-12-07): 100 = default (recomputed in this run), 50 below it, 150 = common arcsinh
# default, then ~x2 steps up to 1500 = top of the channel-wise fluorescence cut-offs (config.LOG10_CUTOFFS)
LOG10_UNIFORM_CUTOFFS = [50, 100, 150, 300, 700, 1500]
ARCSINH_COFACTORS = [50, 100, 150, 300, 700, 1500]
SCALINGS = ['none', 'zscore', 'minmax']  # minmax: range (0, 1)

N_SEEDS = 3  # Model seeds 0..2, as step 7 (all methods here are stochastic)
SAVE_LABELS = False  # Per-cell predicted labels per test sample (counts suffice for the eval tables)
SAVE_PROBA = False  # Also the probabilities (only with SAVE_LABELS)

SEED_KEY = 'preproc_ablation'  # Prefix of the data seeds (sample order, event order, join)
STEP7_SEED_KEY = 'benchmark'  # Prefix of the model seed (= step 7)

# Array = one SLURM array job per (env, runners): env, device, runners (as training_data_requirements.py; the MLP on CPU)
ARRAYS = OrderedDict([
    ('sklearn_cpu', ('fx_sklearn', 'cpu', ['rf', 'hgb'])),
    ('flagx_cpu', ('fx_flagx_cpu', 'cpu', ['som'])),
    ('mlp_cpu', ('fx_flagx_cpu', 'cpu', ['mlp'])),
])

SMOKE = {'n_train': 2, 'n_events': 1000, 'n_test': 2, 'test_frac': 0.01}  # --smoke
########################################################################################################################


# ### Grid #############################################################################################################

def transformations(dataset):
    """[(trafo_id, trafo, trafo_params, trafo_param)] of a dataset; trafo_param = scalar for the tables."""
    out = []
    if isinstance(config.LOG10_CUTOFFS.get(dataset), dict):
        out.append(('log10-ch', 'log10_cutoff', {'cutoff': config.LOG10_CUTOFFS[dataset]}, 'channelwise'))
    for c in LOG10_UNIFORM_CUTOFFS:
        out.append(('log10-c{}'.format(c), 'log10_cutoff', {'cutoff': c}, c))
    for c in ARCSINH_COFACTORS:
        out.append(('asinh-cf{}'.format(c), 'arcsinh', {'cofactor': c}, c))
    return out


def is_default(dataset, trafo, trafo_params, scaling):
    """True for the input of the main benchmark (shared_preprocessor(dataset, 'shared'))."""
    return (trafo == 'log10_cutoff' and trafo_params['cutoff'] == config.LOG10_CUTOFFS[dataset]
            and scaling == 'none')


def sample_order(dataset, split, seed, train):
    """Per-seed permutation of the outer training samples (the first n_min are used)."""
    rng = np.random.RandomState(derive_seed(SEED_KEY, dataset, split, seed))
    return [train[i] for i in rng.permutation(len(train))]


# ### Manifest #########################################################################################################

COLUMNS = ['index', 'task', 'atom_id', 'method', 'runner', 'dataset', 'split', 'seed', 'pp_id', 'trafo_id', 'trafo',
           'trafo_param', 'trafo_params', 'scaling', 'is_default', 'n_samples', 'n_events', 'cell_source', 'stable',
           'delta', 'n_train_samples_split', 'n_train_samples', 'n_train_events', 'config_id', 'param_source', 'params',
           'train_downsampling']


def write_manifest(array, out, configs_path):
    _, _, runners = ARRAYS[array]
    cells = minimal_cells(configs_path, MINIMAL_DELTA, STABLE)
    sizes = dict((d, tdr.sample_sizes(d)) for d in DATASETS)
    rows, index, task, report = [], 0, 0, OrderedDict()
    # Dataset outermost (config.DATASETS order: Imstat, LT, then Flowcyt and BLAST110 last), runner inside: SLURM starts
    # low indices first, so the cheap datasets finish first for both runners and give early partial results
    for dataset in DATASETS:
        for runner in runners:
            if (runner, dataset) not in cells:
                raise ValueError('{}: no entry for {} x {}'.format(configs_path, runner, dataset))
            cell = cells[(runner, dataset)]
            source = 'minimal' if cell is not None else 'fallback_all'
            ns, ne = cell if cell is not None else ('all', 'all')
            trafos = transformations(dataset)
            report[(runner, dataset)] = ('{} x {}{}'.format(ns, ne, '' if cell is not None else '*'),
                                         len(trafos) * len(SCALINGS))
            for split in outer_splits(dataset):
                train = load_split(dataset, 'split_{}'.format(split))['train']
                cid, params, psource = tdr.frozen_params(runner, dataset, split)
                for trafo_id, trafo, trafo_params, trafo_param in trafos:
                    for seed in range(N_SEEDS):
                        order = sample_order(dataset, split, seed, train)
                        selected = order if ns == 'all' else order[:ns]
                        n_train = sum(sizes[dataset][s] if ne == 'all' else min(sizes[dataset][s], ne)
                                      for s in selected)
                        for scaling in SCALINGS:
                            pp_id = '{}__{}'.format(trafo_id, scaling)
                            method = '{}__{}'.format(runner, pp_id)
                            rows.append([index, task, atom_id(method, dataset, split, seed, None), method, runner,
                                         dataset, split, seed, pp_id, trafo_id, trafo, trafo_param,
                                         json.dumps(trafo_params, sort_keys=True), scaling,
                                         is_default(dataset, trafo, trafo_params, scaling), ns, ne, source, STABLE,
                                         delta_key(MINIMAL_DELTA), len(train), len(selected), n_train, cid, psource,
                                         json.dumps(params, sort_keys=True), json.dumps(None)])
                            index += 1
                    task += 1
    path = os.path.join(out, 'manifests', array + '.csv')
    save_csv(path, COLUMNS, rows)
    log_dir = os.path.join(out, 'logs', 'ppa_' + array)  # --output of the SLURM script; must exist at submission
    if not os.path.isdir(log_dir):
        os.makedirs(log_dir)
    print('{:<8} {:<12} {:>14} {:>5}'.format('runner', 'dataset', 'cell', 'arms'))
    for (runner, dataset), (cell, n_arms) in report.items():
        print('{:<8} {:<12} {:>14} {:>5}'.format(runner, dataset, cell, n_arms))
    if any(c.endswith('*') for c, _ in report.values()):
        print('* = no minimal cell, all data (fallback_all)')
    print('{}: {} tasks, {} atoms ({}), manifest {}'.format(array, task, len(rows), ', '.join(
        '{} {}'.format(r, sum(1 for row in rows if row[4] == r)) for r in runners), path))
    print('SLURM: --array=0-{}'.format(task - 1))


def manifest_rows(array, out):
    return read_manifest(os.path.join(out, 'manifests', array + '.csv'))


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


# ### Training data ####################################################################################################

def training_data(dataset, split, seed, train, ns, ne, labels):
    """
    Training data of a dataset x split x seed for the cell (ns, ne): the first ns samples of the seed's sample order,
    each the first ne events of its stratified event order (memory-mapped, only the selected rows are read), joined
    and shuffled. Returns (X, y, sample_ids, train_samples, stats); stats: per-sample sizes and class counts.
    """
    selected = train if ns == 'all' else train[:ns]
    Xs, ys, n_sample, n_sample_class = [], [], OrderedDict(), OrderedDict()
    for s in selected:
        X, y = load_sample(dataset, s, mmap=True)
        y = np.asarray(y)
        n_sample[s] = int(y.shape[0])
        if ne == 'all':
            X = np.asarray(X)
        else:
            idx = np.sort(tdr.event_order(y, derive_seed(SEED_KEY, dataset, split, seed, s))[:ne])
            X, y = np.asarray(X[idx]), y[idx]
        n_sample_class[s] = OrderedDict((str(l), int(np.sum(y == l))) for l in labels)
        Xs.append(X)
        ys.append(y)
    X, y, sample_ids = join_samples(Xs, ys, selected, shuffle=True,
                                    seed=derive_seed(SEED_KEY, dataset, split, seed, ns, ne, 'join'))
    stats = OrderedDict([('n_train_events_sample', n_sample),  # Before downsampling
                         ('n_train_events', int(y.shape[0])),  # Used for training
                         ('n_train_events_per_class', OrderedDict((str(l), int(np.sum(y == l))) for l in labels)),
                         ('n_train_events_sample_per_class', n_sample_class)])  # Used for training, per sample
    return X, y, sample_ids, selected, stats


# ### One atom #########################################################################################################

def run_atom(array, row, out, smoke=False, cache=None):
    """
    One atom. cache: dict reused across the atoms of a task; holds the training data of the last (dataset, split,
    seed, cell), so the scalings of a seed load it once (the arrays are not modified by the atoms).
    """
    env, device, _ = ARRAYS[array]
    method, runner_name, dataset = row['method'], row['runner'], row['dataset']
    split, seed = int(row['split']), int(row['seed'])
    ns, ne = tdr.size_value(row['n_samples']), tdr.size_value(row['n_events'])
    params = json.loads(row['params'])
    trafo_params = json.loads(row['trafo_params'])
    json_path, counts_path, pred_dir = atom_paths(out, row)
    if os.path.exists(json_path) and not OVERWRITE:
        print('skip {} (exists)'.format(row['atom_id']))
        return

    if smoke:
        ns = SMOKE['n_train'] if ns == 'all' else min(ns, SMOKE['n_train'])
        ne = SMOKE['n_events'] if ne == 'all' else min(ne, SMOKE['n_events'])
    column = 'split_{}'.format(split)
    info = OrderedDict([
        ('atom_id', row['atom_id']), ('method', method), ('runner', runner_name), ('array', array), ('env', env),
        ('device', device), ('task', int(row['task'])), ('dataset', dataset), ('split', split), ('seed', seed),
        ('split_column', column), ('pp_id', row['pp_id']), ('trafo', row['trafo']), ('trafo_params', trafo_params),
        ('scaling', row['scaling']), ('is_default', row['is_default'] == 'True'),
        ('n_samples', ns), ('n_events', ne), ('cell_source', row['cell_source']), ('stable', row['stable']),
        ('delta', row['delta']),
        ('config_id', row['config_id']), ('param_source', row['param_source']), ('params', params),
        ('status', 'started'), ('phase', 'fit'), ('error', None), ('stratified', tdr.STRATIFIED), ('smoke', smoke),
        ('save_labels', SAVE_LABELS), ('save_proba', SAVE_PROBA),
        ('seeds', {'model': derive_seed(STEP7_SEED_KEY, runner_name, dataset, split, seed),
                   'order': derive_seed(SEED_KEY, dataset, split, seed),
                   'data': "derive_seed('{}', dataset, split, seed, sample)".format(SEED_KEY),
                   'join': derive_seed(SEED_KEY, dataset, split, seed, ns, ne, 'join')}),
        ('start', now()), ('end', None),
    ])
    save_json(json_path, info)
    print('{} start {}'.format(now(), row['atom_id']))
    sys.stdout.flush()

    try:
        runner = importlib.import_module('validation.runners.' + runner_name)
        info['metadata'] = run_metadata(runner.MODULES)
        if info['metadata']['conda_env'] != env:
            print('WARNING: running in env {!r}, array {!r} expects {!r}'.format(
                info['metadata']['conda_env'], array, env))
        threads = n_threads()
        # Device actually used: a GPU array run on a node without GPU trains on the CPU
        gpu = device == 'gpu' and bool(info['metadata']['gpus'])
        info['device'] = 'gpu' if gpu else 'cpu'
        if runner.input_arm(params) != 'shared':
            raise ValueError('{}: input arm {!r}; the ablation replaces the shared input only'.format(
                runner_name, runner.input_arm(params)))

        roles = load_split(dataset, column)
        test = roles['test'][:SMOKE['n_test']] if smoke else roles['test']
        labels_meta = load_meta_labels(dataset)
        labels = [r['label'] for r in labels_meta]

        # Training data (the same for every arm of the dataset x split x seed; cached across the atoms of a task)
        key = (dataset, split, seed, ns, ne)
        if cache is None or cache.get('key') != key:
            order = sample_order(dataset, split, seed, roles['train'])
            data = training_data(dataset, split, seed, order, ns, ne, labels)
            if cache is not None:
                cache.clear()
                cache.update([('key', key), ('data', data)])
        else:
            data = cache['data']
        X, y, sample_ids, train, stats = data
        info.update([('train_samples', train), ('test_samples', test), ('labels', labels_meta)])
        info.update(stats)
        info['n_threads'] = threads

        pre = Preprocessor(config.CHANNELS[dataset], row['trafo'], trafo_params, row['scaling'])
        with track_resources(gpu=gpu) as res_fit:
            Xt = pre.fit_transform(X)
            model = runner.build(params, info['seeds']['model'], dataset, threads)
            model = runner.fit(model, Xt, y, sample_ids)
        if hasattr(runner, 'fit_info'):
            info['fit_info'] = runner.fit_info(model)
        del X, Xt, y, sample_ids, data
        info['preprocessor'] = preprocessor_state(pre)
        rows, res_pred = [], OrderedDict()
        info.update([('phase', 'predict'), ('n_test_done', 0),
                     ('resources', OrderedDict([('fit', res_fit), ('predict', res_pred)]))])
        save_json(json_path, info)
        print('{} fit done ({:.1f} s, {} training events)'.format(now(), res_fit['wall_s'], info['n_train_events']))
        sys.stdout.flush()

        # Test samples: predicted in full (smoke: downsampled); counts and the JSON are written after each sample
        header = (['method', 'dataset', 'split', 'seed', 'n_samples', 'n_events', 'config_id', 'sample',
                   'n_events_sample', 'n_events_used', 'label', 'n_true', 'n_pred', 'n_abstained', 'tp', 'fp', 'fn',
                   'tn'] + ['pred_{}'.format(l) for l in labels] + ['pred_abstained'])
        for s in test:
            Xv, yv = load_sample(dataset, s)
            n_sample = int(yv.shape[0])
            if smoke:
                idx = downsample_indices(yv, frac=SMOKE['test_frac'], stratified=True,
                                         seed=derive_seed(SEED_KEY, dataset, split, seed, s))
                Xv, yv = Xv[idx], yv[idx]
            with track_resources(gpu=gpu) as r:
                y_pred, proba = runner.predict(model, pre.transform(Xv), proba=SAVE_LABELS and SAVE_PROBA)
            res_pred[s] = r
            if SAVE_LABELS:
                arrays = {'y_pred': np.asarray(y_pred).astype(np.int16)}
                if proba is not None:
                    arrays['proba'] = np.asarray(proba, dtype=np.float32)
                save_npz(os.path.join(pred_dir, s + '.npz'), **arrays)
            cm = confusion_counts(yv, y_pred, labels)
            cc = class_counts(cm)
            for i, l in enumerate(labels):
                rows.append([method, dataset, split, seed, ns, ne, row['config_id'], s, n_sample, int(yv.shape[0]), l]
                            + [int(cc[k][i]) for k in ('n_true', 'n_pred', 'n_abstained', 'tp', 'fp', 'fn', 'tn')]
                            + [int(v) for v in cm[i]])
            save_csv(counts_path, header, rows)
            info['n_test_done'] = len(res_pred)
            save_json(json_path, info)
            print('{} predicted {} ({:.1f} s)'.format(now(), s, r['wall_s']))
            sys.stdout.flush()

        save_csv(counts_path, header, rows)  # Also with 0 test samples
        info.update([('status', 'ok'), ('phase', 'done')])
    except Exception:
        info['status'] = 'failed'
        info['error'] = traceback.format_exc()
        print(info['error'])
    info['end'] = now()
    save_json(json_path, info)  # Written last: status ok only after the counts exist
    print('{} {} {}'.format(now(), info['status'], row['atom_id']))
    sys.stdout.flush()


def run_task(array, rows, out, smoke=False):
    """All atoms of one task, in manifest order (seed -> scaling), with a shared training data cache."""
    cache = {}
    for row in rows:
        run_atom(array, row, out, smoke=smoke, cache=cache)


def tasks(manifest):
    """OrderedDict {task: [rows]} in manifest order."""
    out = OrderedDict()
    for r in manifest:
        out.setdefault(int(r['task']), []).append(r)
    return out


# ### Status ###########################################################################################################

def print_missing(array, out):
    by_task = tasks(manifest_rows(array, out))
    missing = [t for t, rows in by_task.items() if any(not os.path.exists(atom_paths(out, r)[0]) for r in rows)]
    print('{}: {} of {} tasks with missing atoms'.format(array, len(missing), len(by_task)))
    if missing:
        print('SLURM: --array={}'.format(index_ranges(missing)))


def print_status(array, out):
    """
    Per runner x dataset: atoms per status, the cell, number of arms, max training events, max fit time, max peak RAM
    of fit / predict (also of killed / failed atoms); then the SLURM range of the tasks with atoms that are not ok.
    """
    manifest = manifest_rows(array, out)
    states = ('ok', 'failed', 'started', 'missing')
    table, not_ok = OrderedDict(), set()
    for r in manifest:
        a = load_json(atom_paths(out, r)[0])
        st = 'missing' if a is None else a['status']
        e = table.setdefault((r['runner'], r['dataset']), {
            'n': OrderedDict((s, 0) for s in states), 'cell': '{}x{}'.format(r['n_samples'], r['n_events']),
            'arms': set(), 'train': [], 'fit_s': [], 'fit_gb': [], 'pred_gb': []})
        e['n'][st] += 1
        e['arms'].add(r['pp_id'])
        if st != 'ok':
            not_ok.add(int(r['task']))
        if a is None:
            continue
        if a.get('n_train_events') is not None:
            e['train'].append(a['n_train_events'] / 1e6)
        res = a.get('resources') or {}
        if res.get('fit'):
            e['fit_s'].append(res['fit']['wall_s'])
            e['fit_gb'].append(res['fit']['cpu_rss_peak_mb'] / 1e3)
        e['pred_gb'] += [p['cpu_rss_peak_mb'] / 1e3 for p in (res.get('predict') or {}).values()]

    def mx(v, fmt):
        return fmt.format(max(v)) if v else '-'

    line = '{:<6} {:<12} {:>5} {:>6} {:>7} {:>7}  {:<12} {:>4} {:>7} {:>7} {:>7} {:>8}'
    print(line.format('runner', 'dataset', *(states + ('cell', 'arms', 'train_M', 'fit_s', 'fit_GB', 'pred_GB'))))
    for (runner, dataset), e in table.items():
        print(line.format(runner, dataset, *(list(e['n'].values()) + [
            e['cell'], len(e['arms']), mx(e['train'], '{:.2f}'), mx(e['fit_s'], '{:.0f}'), mx(e['fit_gb'], '{:.1f}'),
            mx(e['pred_gb'], '{:.1f}')])))
    n_ok = sum(e['n']['ok'] for e in table.values())
    print('{}: {} of {} atoms ok'.format(array, n_ok, len(manifest)))
    if not_ok:
        print('tasks not ok: --array={}'.format(index_ranges(sorted(not_ok))))


def print_pilot(array, out):
    """Pilot tasks: per runner x dataset the task of the first outer split with the default transformation."""
    first = OrderedDict()
    for r in manifest_rows(array, out):
        key = (r['runner'], r['dataset'])
        if key not in first and r['is_default'] == 'True' and int(r['split']) == min(outer_splits(r['dataset'])):
            first[key] = int(r['task'])
    indices = sorted(first.values())
    print('{}: {} pilot tasks (first split, default transformation, per runner x dataset)'.format(array, len(indices)))
    print('SLURM: --array={}'.format(index_ranges(indices)))


# ### Main #############################################################################################################

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command')
    for cmd in ('manifest', 'run', 'atom', 'missing', 'status', 'pilot'):
        p = sub.add_parser(cmd)
        p.add_argument('array', choices=list(ARRAYS))
        p.add_argument('--out', default=OUT, help='output root (default results/preprocessing_ablation)')
        if cmd == 'manifest':
            p.add_argument('--configs', default=MINIMAL_CONFIGS, help='minimal_configs.json of the step-8 eval')
        if cmd == 'run':
            p.add_argument('task', nargs='?', default=None, help="task index, 'all', default $SLURM_ARRAY_TASK_ID")
        if cmd == 'atom':
            p.add_argument('index', type=int, help='manifest row')
        if cmd in ('run', 'atom'):
            p.add_argument('--smoke', action='store_true', help='tiny test run (requires --out)')
    args = ap.parse_args()
    if args.command is None:
        ap.error('give a command')

    out = os.path.abspath(args.out)
    if args.command == 'manifest':
        write_manifest(args.array, out, args.configs)
        return
    if args.command == 'missing':
        print_missing(args.array, out)
        return
    if args.command == 'status':
        print_status(args.array, out)
        return
    if args.command == 'pilot':
        print_pilot(args.array, out)
        return

    if args.smoke and out == os.path.abspath(OUT):
        raise SystemExit('--smoke requires --out with a directory other than {} (smoke atoms there would count as '
                         'finished and be skipped by the real runs); run manifest with the same --out first'.format(
                             OUT))
    manifest = manifest_rows(args.array, out)
    if args.command == 'atom':
        run_atom(args.array, manifest[args.index], out, smoke=args.smoke)
        return
    task = args.task if args.task is not None else os.environ.get('SLURM_ARRAY_TASK_ID')
    if task is None:
        raise SystemExit("give a task index or 'all' (or set SLURM_ARRAY_TASK_ID)")
    by_task = tasks(manifest)
    for t in (list(by_task) if task == 'all' else [int(task)]):
        run_task(args.array, by_task[t], out, smoke=args.smoke)


if __name__ == '__main__':
    main()
