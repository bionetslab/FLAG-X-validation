"""
Class imbalance ablation (PLAN.md step 9; reviewer comments R1.4, R4.m4; working_notes/class_imbalance_ablation_plan.md):
RF, HGB, the FLAG-X MLP and the FLAG-X SOM trained on the minimal training sets of step 8 without and with class
imbalance mitigation, mirroring the preprocessing ablation (preprocessing_ablation.py) and the main benchmark
(benchmark.py, step 7): same outer splits, 3 model seeds with the step-7 model seeds, all test samples predicted in
full, same atom / counts layout, so the tables of benchmark_eval.py can be computed on the atoms later (eval script, to
be written).

Arms (per atom, on its training set: pi_k = n_k / n, target share q_k(alpha) = pi_k^alpha / sum_j pi_j^alpha; alpha = 0:
uniform 1/K = full balancing, alpha = 1: q = pi, no change; ALPHAS below):
    'none': default (as steps 7 / 8); manifest column is_default.
    'prior_alpha<a>': threshold adjustment on the 'none' model: argmax of p_k * q_k / pi_k (p = predict_proba; SOM:
        class distribution of the best-matching unit, i.e. a class-weighted vote per unit; abstentions stay -1). No
        own fit: written from the fit of 'none'.
    'balanced_alpha<a>': training data resampled to t_k = n * q_k events per class (largest remainder, sum = n):
        t_k > n_k drawn uniformly at random with replacement, t_k <= n_k uniformly at random without replacement, then
        shuffled; sample_ids follow the events.
    'weighted_alpha<a>': class weights w_k = q_k / pi_k (alpha = 0: n / (K * n_k) = sklearn class_weight='balanced'),
        passed as class_weight={label: w_k} (RF / HGB natively, MLP via the runner -> CrossEntropyLoss weight). Not for
        the SOM (no weighting option in flagx).
    alpha is part of the variant name (repr(float(alpha)): 'balanced_alpha0.0'), so another alpha can be added later
    without clashes: add it to ALPHAS, rewrite the manifest (task indices stay runner x dataset x split; manifest checks
    that the rows of existing atoms are unchanged) and resubmit all tasks; finished atoms are skipped, 'none' is shared
    by all alphas (a task refits it, without rewriting its atom, only if a 'prior_*' atom of the seed is missing).

One atom = (runner, arm, dataset, outer split, seed): fit on the method's minimal cell (n_min training samples x ne_min
events per sample) with the arm, predict every test sample in full, store per test sample the evaluation counts and the
time / memory of fit and predict. No predictions are stored.

Env: the env of the array (ARRAYS below), e.g. fx_sklearn for 'sklearn_cpu'. Python 3.5-compatible like benchmark.py.

Minimal cell (step-8 eval, MINIMAL_CONFIGS = minimal_configs.json, the block of the margin MINIMAL_DELTA =
config.DELTA_LENIENT = 0.04; benchmark_local.minimal_cells): the pooled cell of the method x dataset (STABLE), the same
for all splits, seeds and arms; no minimal cell -> all data (cell_source 'fallback_all').

Seeds (none of them depends on the arm, so the arms of a method x dataset x split x seed see identical training data
and model seed and are paired per test sample): training data as preprocessing_ablation.training_data with the key
SEED_KEY = 'class_imbalance_ablation' (sample order derive_seed(KEY, dataset, split, seed) -> first n_min samples;
per sample the first ne_min events of the step-8 stratified event order, seed derive_seed(KEY, dataset, split, seed,
sample); join shuffle derive_seed(KEY, dataset, split, seed, ns, ne, 'join')), a fresh draw; resampling of 'balanced'
derive_seed(KEY, dataset, split, seed, ns, ne, 'resample', '<alpha>'). Model seed derive_seed('benchmark', runner,
dataset, split, seed), as in step 7.
Hyperparameters (D6): as step 8 (training_data_requirements.frozen_params): Imstat per outer split, all other datasets
the consensus config, SOM n_epochs = 100 (PARAM_OVERRIDES); frozen into the manifest; 'weighted' adds class_weight at
run time (it depends on the training labels).

Tasks (SLURM array):
    One array per (env, runners), all on CPU: sklearn_cpu (rf, hgb), flagx_cpu (som), mlp_cpu (mlp); one manifest and
    one SLURM script (slurm_scripts/cia_<array>.sh) per array. One array task = (runner, dataset, outer split) and runs
    all its atoms (N_SEEDS x arms) sequentially in this process; the arms of a seed share the training data (loaded
    once). Array task i runs the atoms of manifest column task == i.

Commands:
    python class_imbalance_ablation.py manifest <array> [--configs PATH] [--out DIR]
        Writes the frozen atom list <out>/manifests/<array>.csv (order dataset -> runner -> split (= task) -> seed ->
        arm), creates the SLURM log dir, prints the cell per runner x dataset and the number of tasks T (SLURM:
        --array=0-<T-1>). If the manifest exists, every existing atom must keep its row (new arms may be added).
        Any env with numpy works (no method code is imported).
    python class_imbalance_ablation.py run <array> [<task> | all] [--out DIR] [--smoke]
        Runs the atoms of task <task> (default: $SLURM_ARRAY_TASK_ID), or of all tasks sequentially ('all'). Must run
        in the array's env. --smoke: at most SMOKE['n_train'] training samples x SMOKE['n_events'] events,
        SMOKE['n_test'] test samples at SMOKE['test_frac'] of their events (only with --out, for testing).
    python class_imbalance_ablation.py missing <array> [--out DIR]
        Tasks with atoms that have no JSON yet (never started), as a SLURM --array range.
    python class_imbalance_ablation.py status <array> [--out DIR]
        Per runner x dataset: atoms ok / failed / started (killed: timeout, OOM, node failure) / missing, the cell, max
        training events, fit time, peak RAM of fit / predict; then the SLURM range of the tasks with atoms not ok.

Outputs (<out> = results/class_imbalance_ablation; <variant> = <runner>__<arm id>; <stem> = split_<i>_seed_<r>):
    manifests/<array>.csv: the step-7 columns (method = variant, train_downsampling = null, so benchmark.atom_paths and
        benchmark_eval.py work unchanged) + runner, arm, alpha, is_default, the cell.
    atoms/<variant>/<dataset>/<stem>.json: identity (variant, runner, arm, alpha), cell, params (as fitted, incl.
        class_weight), seeds, training / test samples, n_train_events (total, per class: as fitted), class_balance (per
        class n_k, pi_k and per arm q_k, factor q_k / pi_k, weight, target t_k, duplication t_k / n_k, distinct events),
        fit_shared_with (prior: the 'none' atom whose fit it uses), preprocessing, fit_info, proba_classes, resources of
        the fit and of each test sample's predict, run metadata, status ('started' written first and kept if the job
        was killed, 'ok', 'failed' + traceback), phase (fit / predict / done), n_test_done.
    counts/<variant>/<dataset>/<stem>.csv: one row per test sample x true class (columns as in benchmark_local.py).
    logs/cia_<array>/: SLURM logs.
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
from benchmark import atom_id, atom_paths  # Same paths as step 7 (train_downsampling = null)
from benchmark_local import minimal_cells
from preprocessing_ablation import load_json, sample_order, tasks, training_data
from validation.core.data import load_meta_labels, load_sample, load_split, outer_splits
from validation.core.evaluation import class_counts, confusion_counts
from validation.core.preprocessing import preprocessor_state, shared_preprocessor
from validation.core.resources import track_resources
from validation.core.runs import (delta_key, index_ranges, n_threads, now, read_manifest, run_metadata, save_csv,
                                 save_json)
from validation.core.sampling import downsample_indices
from validation.core.seeding import derive_seed

# ### Parameters #######################################################################################################
DATASETS = config.DATASETS
OUT = os.path.join(config.RESULTS, 'class_imbalance_ablation')
MINIMAL_CONFIGS = os.path.join(config.RESULTS, 'training_data_requirements_eval', 'minimal_configs.json')
OVERWRITE = False  # False: atoms with a JSON are skipped (as step 7)

STABLE = True  # Minimal cell with the stability rule (primary variant since the step-8 eval, 2026-12-04)
MINIMAL_DELTA = config.DELTA_LENIENT  # Margin of the minimal cell (0.04); manifest column delta

ALPHAS = [0.0, 0.5]  # Balancing exponent of prior / balanced / weighted (0 = full balancing, 2026-12-11; 0.5 = partial, 2026-12-15; user)
WEIGHTED_RUNNERS = ['rf', 'hgb', 'mlp']  # Runners with a class-weight option (not the SOM)

N_SEEDS = 3  # Model seeds 0..2, as step 7 (all methods here are stochastic)

SEED_KEY = 'class_imbalance_ablation'  # Prefix of the data seeds (sample order, event order, join, resampling)
STEP7_SEED_KEY = 'benchmark'  # Prefix of the model seed (= step 7)

# Array = one SLURM array job per (env, runners): env, device, runners (all on CPU, as the preprocessing ablation)
ARRAYS = OrderedDict([
    ('sklearn_cpu', ('fx_sklearn', 'cpu', ['rf', 'hgb'])),
    ('flagx_cpu', ('fx_flagx_cpu', 'cpu', ['som'])),
    ('mlp_cpu', ('fx_flagx_cpu', 'cpu', ['mlp'])),
])

SMOKE = {'n_train': 2, 'n_events': 1000, 'n_test': 2, 'test_frac': 0.01}  # --smoke
########################################################################################################################


# ### Arms #############################################################################################################

def alpha_key(alpha):
    """Text of an alpha in variant names and seeds: 0 -> '0.0', 0.5 -> '0.5'."""
    return repr(float(alpha))


def arm_id(arm, alpha):
    return arm if arm == 'none' else '{}_alpha{}'.format(arm, alpha_key(alpha))


def arms(runner):
    """[(arm, alpha)] of a runner: 'none' first, then per alpha prior, balanced (and weighted)."""
    out = [('none', None)]
    for a in ALPHAS:
        out += [('prior', a), ('balanced', a)]
        if runner in WEIGHTED_RUNNERS:
            out.append(('weighted', a))
    return out


def target_shares(n_k, alpha):
    """pi_k and q_k(alpha) of the class counts n_k (all > 0)."""
    n_k = np.asarray(n_k, dtype=np.float64)
    pi = n_k / n_k.sum()
    q = pi ** float(alpha)
    return pi, q / q.sum()


def largest_remainder(n, q):
    """Integer targets t_k >= 0 with sum n, closest to n * q_k (largest remainder)."""
    exact = n * np.asarray(q, dtype=np.float64)
    t = np.floor(exact).astype(np.int64)
    rest = int(n - t.sum())
    t[np.argsort(-(exact - t), kind='mergesort')[:rest]] += 1
    return t


def resample_indices(y, alpha, seed):
    """
    Indices of the 'balanced' training set: per class t_k = n * q_k events (with replacement if t_k > n_k, else
    without), shuffled. Returns (idx, {label: (t_k, n_distinct)}).
    """
    rng = np.random.RandomState(seed)
    classes, n_k = np.unique(y, return_counts=True)
    _, q = target_shares(n_k, alpha)
    t = largest_remainder(y.shape[0], q)
    parts, details = [], OrderedDict()
    for c, nk, tk in zip(classes.tolist(), n_k.tolist(), t.tolist()):
        members = np.flatnonzero(y == c)
        pick = rng.choice(members, size=tk, replace=tk > nk)
        parts.append(pick)
        details[c] = (int(tk), int(np.unique(pick).shape[0]))
    idx = np.concatenate(parts)
    return idx[rng.permutation(idx.shape[0])], details


def class_balance(y, arm, alpha, details=None):
    """Per training label: n_k, pi_k; for the arms with alpha also q_k, factor q_k / pi_k (= weight), t_k, dup."""
    classes, n_k = np.unique(y, return_counts=True)
    pi, q = target_shares(n_k, 0.0 if alpha is None else alpha)
    out = OrderedDict()
    for i, c in enumerate(classes.tolist()):
        e = OrderedDict([('n', int(n_k[i])), ('pi', float(pi[i]))])
        if arm != 'none':
            e.update([('q', float(q[i])), ('factor', float(q[i] / pi[i]))])
        if details is not None:
            tk, distinct = details[c]
            e.update([('t', tk), ('dup', tk / float(n_k[i])), ('n_distinct', distinct)])
        out[str(c)] = e
    return out


# ### Manifest #########################################################################################################

COLUMNS = ['index', 'task', 'atom_id', 'method', 'runner', 'arm', 'alpha', 'is_default', 'dataset', 'split', 'seed',
           'n_samples', 'n_events', 'cell_source', 'stable', 'delta', 'n_train_samples_split', 'n_train_samples',
           'n_train_events', 'config_id', 'param_source', 'params', 'train_downsampling']


def write_manifest(array, out, configs_path):
    _, _, runners = ARRAYS[array]
    cells = minimal_cells(configs_path, MINIMAL_DELTA, STABLE)
    sizes = dict((d, tdr.sample_sizes(d)) for d in DATASETS)
    rows, index, task, report = [], 0, 0, OrderedDict()
    # Dataset outermost (config.DATASETS order: Imstat, LT, then Flowcyt and BLAST110 last), runner inside: SLURM starts
    # low indices first, so the cheap datasets finish first
    for dataset in DATASETS:
        for runner in runners:
            if (runner, dataset) not in cells:
                raise ValueError('{}: no entry for {} x {}'.format(configs_path, runner, dataset))
            cell = cells[(runner, dataset)]
            source = 'minimal' if cell is not None else 'fallback_all'
            ns, ne = cell if cell is not None else ('all', 'all')
            report[(runner, dataset)] = ('{} x {}{}'.format(ns, ne, '' if cell is not None else '*'),
                                         len(arms(runner)))
            for split in outer_splits(dataset):
                train = load_split(dataset, 'split_{}'.format(split))['train']
                cid, params, psource = tdr.frozen_params(runner, dataset, split)
                for seed in range(N_SEEDS):
                    order = sample_order(dataset, split, seed, train, seed_key=SEED_KEY)
                    selected = order if ns == 'all' else order[:ns]
                    n_train = sum(sizes[dataset][s] if ne == 'all' else min(sizes[dataset][s], ne) for s in selected)
                    for arm, alpha in arms(runner):
                        method = '{}__{}'.format(runner, arm_id(arm, alpha))
                        rows.append([index, task, atom_id(method, dataset, split, seed, None), method, runner, arm,
                                     '' if alpha is None else alpha_key(alpha), arm == 'none', dataset, split, seed,
                                     ns, ne, source, STABLE, delta_key(MINIMAL_DELTA), len(train), len(selected),
                                     n_train, cid, psource, json.dumps(params, sort_keys=True), json.dumps(None)])
                        index += 1
                task += 1
    path = os.path.join(out, 'manifests', array + '.csv')
    check_existing(path, rows)
    save_csv(path, COLUMNS, rows)
    log_dir = os.path.join(out, 'logs', 'cia_' + array)  # --output of the SLURM script; must exist at submission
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


def check_existing(path, rows):
    """A rewritten manifest must keep every existing atom unchanged (all columns except index); new atoms may be added."""
    if not os.path.exists(path):
        return
    new = dict((r[2], OrderedDict(zip(COLUMNS, [str(v) for v in r]))) for r in rows)
    for old in read_manifest(path):
        r = new.get(old['atom_id'])
        if r is None:
            raise ValueError('{}: atom {} would be dropped; write the manifest to a new --out'.format(
                path, old['atom_id']))
        diff = [c for c in COLUMNS if c != 'index' and old[c] != r[c]]
        if diff:
            raise ValueError('{}: atom {} changes in {}; write the manifest to a new --out'.format(
                path, old['atom_id'], diff))


def manifest_rows(array, out):
    return read_manifest(os.path.join(out, 'manifests', array + '.csv'))


# ### One fit (one or more atoms) ######################################################################################

def fit_groups(rows):
    """
    The rows of a task as fit groups, in manifest order: per seed, 'none' together with the 'prior_*' rows (one fit),
    every other arm alone.
    """
    groups = OrderedDict()
    for r in rows:
        key = (r['seed'], 'none' if r['arm'] in ('none', 'prior') else r['method'])
        groups.setdefault(key, []).append(r)
    return list(groups.values())


def run_group(array, group, out, smoke=False, cache=None):
    """
    One fit and the atoms written from it: the group's pending rows (no JSON yet, or OVERWRITE). The 'none' group fits
    the unchanged training data once and writes 'none' and the prior arms; a 'balanced' / 'weighted' group fits its arm.
    cache: dict reused across the groups of a task; holds the training data of the last (dataset, split, seed, cell).
    """
    pending = [r for r in group if OVERWRITE or not os.path.exists(atom_paths(out, r)[0])]
    if not pending:
        for r in group:
            print('skip {} (exists)'.format(r['atom_id']))
        return
    env, device, _ = ARRAYS[array]
    r0 = group[0]
    runner_name, dataset = r0['runner'], r0['dataset']
    split, seed = int(r0['split']), int(r0['seed'])
    ns, ne = tdr.size_value(r0['n_samples']), tdr.size_value(r0['n_events'])
    fit_arm = 'none' if r0['arm'] in ('none', 'prior') else r0['arm']
    fit_alpha = None if fit_arm == 'none' else float(r0['alpha'])
    none_row = [r for r in group if r['arm'] == 'none']
    params = json.loads(r0['params'])
    if smoke:
        ns = SMOKE['n_train'] if ns == 'all' else min(ns, SMOKE['n_train'])
        ne = SMOKE['n_events'] if ne == 'all' else min(ne, SMOKE['n_events'])
    column = 'split_{}'.format(split)
    seeds = OrderedDict([
        ('model', derive_seed(STEP7_SEED_KEY, runner_name, dataset, split, seed)),
        ('order', derive_seed(SEED_KEY, dataset, split, seed)),
        ('data', "derive_seed('{}', dataset, split, seed, sample)".format(SEED_KEY)),
        ('join', derive_seed(SEED_KEY, dataset, split, seed, ns, ne, 'join'))])
    if fit_arm == 'balanced':
        seeds['resample'] = derive_seed(SEED_KEY, dataset, split, seed, ns, ne, 'resample', alpha_key(fit_alpha))

    infos = OrderedDict()
    for r in pending:
        infos[r['atom_id']] = OrderedDict([
            ('atom_id', r['atom_id']), ('method', r['method']), ('runner', runner_name), ('arm', r['arm']),
            ('alpha', None if r['alpha'] == '' else float(r['alpha'])), ('is_default', r['is_default'] == 'True'),
            ('array', array), ('env', env), ('device', device), ('task', int(r['task'])), ('dataset', dataset),
            ('split', split), ('seed', seed), ('split_column', column),
            ('n_samples', ns), ('n_events', ne), ('cell_source', r['cell_source']), ('stable', r['stable']),
            ('delta', r['delta']), ('config_id', r['config_id']), ('param_source', r['param_source']),
            ('params', params), ('fit_shared_with', none_row[0]['atom_id'] if r['arm'] == 'prior' else None),
            ('status', 'started'), ('phase', 'fit'), ('error', None), ('stratified', tdr.STRATIFIED),
            ('smoke', smoke), ('seeds', seeds), ('start', now()), ('end', None)])

    def save_all():
        for r in pending:
            save_json(atom_paths(out, r)[0], infos[r['atom_id']])

    save_all()
    print('{} start {} ({})'.format(now(), ', '.join(infos), 'fit {}'.format(fit_arm)))
    sys.stdout.flush()

    try:
        runner = importlib.import_module('validation.runners.' + runner_name)
        metadata = run_metadata(runner.MODULES)
        if metadata['conda_env'] != env:
            print('WARNING: running in env {!r}, array {!r} expects {!r}'.format(metadata['conda_env'], array, env))
        threads = n_threads()
        # Device actually used: a GPU array run on a node without GPU trains on the CPU
        gpu = device == 'gpu' and bool(metadata['gpus'])
        roles = load_split(dataset, column)
        test = roles['test'][:SMOKE['n_test']] if smoke else roles['test']
        labels_meta = load_meta_labels(dataset)
        labels = [r['label'] for r in labels_meta]

        # Training data (the same for every arm of the dataset x split x seed; cached across the groups of a task)
        key = (dataset, split, seed, ns, ne)
        if cache is None or cache.get('key') != key:
            order = sample_order(dataset, split, seed, roles['train'], seed_key=SEED_KEY)
            data = training_data(dataset, split, seed, order, ns, ne, labels, seed_key=SEED_KEY)
            if cache is not None:
                cache.clear()
                cache.update([('key', key), ('data', data)])
        else:
            data = cache['data']
        X, y, sample_ids, train, stats = data

        # The arm: resampled training data (balanced) or class weights (weighted)
        fit_params, details = dict(params), None
        if fit_arm == 'balanced':
            idx, details = resample_indices(y, fit_alpha, seeds['resample'])
            X, y, sample_ids = X[idx], y[idx], sample_ids[idx]
        elif fit_arm == 'weighted':
            classes_y, n_k = np.unique(y, return_counts=True)
            pi, q = target_shares(n_k, fit_alpha)
            fit_params['class_weight'] = dict((int(c), float(w)) for c, w in zip(classes_y.tolist(), q / pi))
        n_used = OrderedDict((str(l), int(np.sum(y == l))) for l in labels)
        base_y = data[1]

        for r in pending:
            info = infos[r['atom_id']]
            info['metadata'] = metadata
            info['device'] = 'gpu' if gpu else 'cpu'
            info['params'] = dict(fit_params)
            if isinstance(fit_params.get('class_weight'), dict):  # JSON keys are strings
                info['params']['class_weight'] = OrderedDict(
                    (str(c), w) for c, w in sorted(fit_params['class_weight'].items()))
            info.update([('train_samples', train), ('test_samples', test), ('labels', labels_meta)])
            info.update(stats)
            info.update([('n_train_events', int(y.shape[0])), ('n_train_events_per_class', n_used)])
            alpha = None if r['alpha'] == '' else float(r['alpha'])
            info['class_balance'] = class_balance(base_y, r['arm'], alpha, details)
            info['n_threads'] = threads

        if runner.input_arm(params) != 'shared':
            raise ValueError('{}: input arm {!r}; the ablation uses the shared input only'.format(
                runner_name, runner.input_arm(params)))
        pre = shared_preprocessor(dataset, 'shared')
        with track_resources(gpu=gpu) as res_fit:
            Xt = pre.fit_transform(X)
            model = runner.build(fit_params, seeds['model'], dataset, threads)
            model = runner.fit(model, Xt, y, sample_ids)
        del X, Xt, y, sample_ids
        # Column order of the probabilities: flagx models og_classes_, sklearn classes_
        classes = getattr(model, 'og_classes_', None)
        classes = np.asarray(model.classes_ if classes is None else classes)
        # Prior correction factors q_k / pi_k per probability column (training labels = model classes)
        factors = OrderedDict()
        for r in pending:
            if r['arm'] == 'prior':
                cb = infos[r['atom_id']]['class_balance']
                factors[r['atom_id']] = np.array([cb[str(int(c))]['factor'] for c in classes], dtype=np.float64)
        res_pred = OrderedDict()
        for r in pending:
            info = infos[r['atom_id']]
            if hasattr(runner, 'fit_info'):
                info['fit_info'] = runner.fit_info(model)
            if runner_name == 'mlp':
                info['torch_device'] = str(model.device)
            info.update([('preprocessor', preprocessor_state(pre)), ('proba_classes', [int(c) for c in classes]),
                         ('phase', 'predict'), ('n_test_done', 0),
                         ('resources', OrderedDict([('fit', res_fit), ('predict', res_pred)]))])
        save_all()
        print('{} fit done ({:.1f} s, {} training events)'.format(now(), res_fit['wall_s'], sum(n_used.values())))
        sys.stdout.flush()

        # Test samples: predicted in full (smoke: downsampled); counts and the JSONs are written after each sample
        header = (['method', 'dataset', 'split', 'seed', 'n_samples', 'n_events', 'config_id', 'sample',
                   'n_events_sample', 'n_events_used', 'label', 'n_true', 'n_pred', 'n_abstained', 'tp', 'fp', 'fn',
                   'tn'] + ['pred_{}'.format(l) for l in labels] + ['pred_abstained'])
        counts = OrderedDict((r['atom_id'], []) for r in pending)
        for s in test:
            Xv, yv = load_sample(dataset, s)
            n_sample = int(yv.shape[0])
            if smoke:
                idx = downsample_indices(yv, frac=SMOKE['test_frac'], stratified=True,
                                         seed=derive_seed(SEED_KEY, dataset, split, seed, s))
                Xv, yv = Xv[idx], yv[idx]
            with track_resources(gpu=gpu) as res:
                y_pred, proba = runner.predict(model, pre.transform(Xv), proba=bool(factors))
            res_pred[s] = res
            for r in pending:
                yp = y_pred
                if r['arm'] == 'prior':
                    if proba is None:
                        raise ValueError('{}: no probabilities for the prior correction'.format(runner_name))
                    yp = classes[np.argmax(np.asarray(proba) * factors[r['atom_id']], axis=1)]
                    yp = np.where(np.asarray(y_pred) == -1, -1, yp)  # Abstentions (SOM) stay abstentions
                cm = confusion_counts(yv, yp, labels)
                cc = class_counts(cm)
                for i, l in enumerate(labels):
                    counts[r['atom_id']].append(
                        [r['method'], dataset, split, seed, ns, ne, r['config_id'], s, n_sample, int(yv.shape[0]), l]
                        + [int(cc[k][i]) for k in ('n_true', 'n_pred', 'n_abstained', 'tp', 'fp', 'fn', 'tn')]
                        + [int(v) for v in cm[i]])
                save_csv(atom_paths(out, r)[1], header, counts[r['atom_id']])
                infos[r['atom_id']]['n_test_done'] = len(res_pred)
            save_all()
            print('{} predicted {} ({:.1f} s)'.format(now(), s, res['wall_s']))
            sys.stdout.flush()

        for r in pending:
            save_csv(atom_paths(out, r)[1], header, counts[r['atom_id']])  # Also with 0 test samples
            infos[r['atom_id']].update([('status', 'ok'), ('phase', 'done')])
    except Exception:
        error = traceback.format_exc()
        print(error)
        for info in infos.values():
            info.update([('status', 'failed'), ('error', error)])
    for info in infos.values():
        info['end'] = now()
    save_all()  # Written last: status ok only after the counts exist
    for a, info in infos.items():
        print('{} {} {}'.format(now(), info['status'], a))
    sys.stdout.flush()


def run_task(array, rows, out, smoke=False):
    """All atoms of one task, in manifest order (seed -> arm), with a shared training data cache."""
    cache = {}
    for group in fit_groups(rows):
        run_group(array, group, out, smoke=smoke, cache=cache)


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
        e['arms'].add(r['method'])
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


# ### Main #############################################################################################################

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command')
    for cmd in ('manifest', 'run', 'missing', 'status'):
        p = sub.add_parser(cmd)
        p.add_argument('array', choices=list(ARRAYS))
        p.add_argument('--out', default=OUT, help='output root (default results/class_imbalance_ablation)')
        if cmd == 'manifest':
            p.add_argument('--configs', default=MINIMAL_CONFIGS, help='minimal_configs.json of the step-8 eval')
        if cmd == 'run':
            p.add_argument('task', nargs='?', default=None, help="task index, 'all', default $SLURM_ARRAY_TASK_ID")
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

    if args.smoke and out == os.path.abspath(OUT):
        raise SystemExit('--smoke requires --out with a directory other than {} (smoke atoms there would count as '
                         'finished and be skipped by the real runs); run manifest with the same --out first'.format(
                             OUT))
    task = args.task if args.task is not None else os.environ.get('SLURM_ARRAY_TASK_ID')
    if task is None:
        raise SystemExit("give a task index or 'all' (or set SLURM_ARRAY_TASK_ID)")
    by_task = tasks(manifest_rows(args.array, out))
    for t in (list(by_task) if task == 'all' else [int(task)]):
        run_task(args.array, by_task[t], out, smoke=args.smoke)


if __name__ == '__main__':
    main()
