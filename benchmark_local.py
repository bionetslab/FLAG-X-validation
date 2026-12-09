"""
Local benchmark (PLAN.md step 9, local training): RF, HGB, the FLAG-X MLP (on CPU and on GPU) and the FLAG-X SOM
trained on the minimal training sets of step 8, on a local machine without a scheduler (sequential). Mirrors the main
benchmark (benchmark.py, step 7): same outer splits, one model seed (SEEDS: seed 0, the model seed of the step-7
seed-0 atom), all test samples predicted in full, same output layout, so every local atom pairs with the step-7 atom of
the same method x dataset x split x seed per test sample. Scores, the pairing with step 7 and all comparisons are computed later from the atoms
(benchmark_local_eval.py, to be written).

One atom = (method, dataset, outer split, seed): fit on the method's minimal cell (n_min training samples x ne_min
events per sample), predict every test sample in full, store per test sample the evaluation counts, the predicted
labels and probabilities, and the time / memory of fit and predict.

Env: fx_flagx_cpu for rf, hgb, mlp_cpu, som; fx_flagx_gpu for mlp_gpu (METHODS below; a mismatch only warns).
Threads: core.runs.n_threads() (CPU affinity); set OMP_NUM_THREADS too (HGB, Somoclu), e.g.
    OMP_NUM_THREADS=20 taskset -c 0-19 python benchmark_local.py run rf hgb

Minimal cell (step-8 eval, MINIMAL_CONFIGS = minimal_configs.json, the block of the margin MINIMAL_DELTA =
config.DELTA_LENIENT = 0.04, user 2026-12-09): the pooled (overall) cell of the method x dataset, with or without the
stability rule (STABLE), the same for all splits. mlp_cpu and mlp_gpu use the
cell of 'mlp'. The cell is used as flagged, also ('all', 'all') (= step-7 training data); a method x dataset without a
minimal cell is trained on all data (cell_source 'fallback_all' instead of 'minimal').

Training data: a fresh draw, not the step-8 trials (the minimal cell was selected on those): per (dataset, split,
seed) a random sample order derive_seed('benchmark_local', dataset, split, seed), the first n_min samples; per sample
the first ne_min events of the stratified event order of step 8 (training_data_requirements.event_order, seed
derive_seed('benchmark_local', dataset, split, seed, sample)); join shuffle derive_seed('benchmark_local', dataset,
split, seed, n_min, ne_min, 'join'). The data seeds do not depend on the method: methods with the same cell see the
same training data, and the subsets are nested over n_samples and n_events.

Model seed: derive_seed('benchmark', runner, dataset, split, seed), as in step 7 (runner 'mlp' for mlp_cpu / mlp_gpu).
Hyperparameters (D6): as step 8 (training_data_requirements.frozen_params): Imstat per outer split, all other datasets
the consensus config, SOM n_epochs = 100 (PARAM_OVERRIDES); frozen into the manifest. The MLP device ('cpu' / 'cuda')
is added at run time (flagx MLPClassifier(device=...)); mlp_gpu fails without CUDA.

Commands:
    python benchmark_local.py manifest [--configs PATH] [--out DIR]
        Writes the frozen atom list <out>/manifests/benchmark_local.csv (order dataset -> method -> split -> seed) and
        prints the cells per method x dataset. Any env with numpy works. The columns are a superset of the step-7
        manifest (train_downsampling = null; the cell is in n_samples / n_events), so benchmark.atom_paths and
        benchmark_eval.py work on it unchanged (benchmark_local_eval.py).
    python benchmark_local.py run <method> [<method> ...] [--datasets D [D ...]] [--out DIR] [--smoke]
        Runs all atoms of the methods sequentially, in manifest order (dataset -> method -> ..., so BLAST110 last).
        --datasets: only these datasets (default: all), still in manifest order whatever order they are given in.
        Ctrl-C / a crash leaves the current atom 'started'; the next run reruns it and skips the finished ones. Atoms with status 'ok' are skipped (OVERWRITE = False), started /
        failed ones are rerun. --smoke: first split and seed 0 of every dataset only, at most SMOKE['n_train'] training samples x SMOKE['n_events'] events,
        SMOKE['n_test'] test samples at SMOKE['test_frac'] of their events (requires --out).
    python benchmark_local.py status [--out DIR]
        Per method x dataset: atoms ok / failed / started / missing, the cell, max training events, fit time, peak RAM.

Outputs (<out> = results/benchmark_local; <stem> = split_<i>_seed_<r>; as results/benchmark/):
    manifests/benchmark_local.csv
    atoms/<method>/<dataset>/<stem>.json: identity (method, runner, device), cell (n_samples, n_events, cell_source),
        params, seeds, training / test samples, n_train_events (total, per class, per sample x class), preprocessing,
        fit_info, proba_classes, resources of the fit and of each test sample's predict, run metadata, status
        ('started' written first, 'ok', 'failed' + traceback), phase (fit / predict / done), n_test_done.
    counts/<method>/<dataset>/<stem>.csv: one row per test sample x true class (columns as in benchmark.py).
    predictions/<method>/<dataset>/<stem>/<sample>.npz (git-ignored): 'y_pred' (int16, -1 = abstention) and 'proba'
        (float32, columns = 'classes', the class order of the fitted model) in the event order of the curated sample
        (except --smoke).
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
from benchmark import atom_paths, save_npz  # Same paths as step 7 (train_downsampling = null)
from validation.core.data import load_meta_labels, load_sample, load_split, outer_splits
from validation.core.evaluation import class_counts, confusion_counts
from validation.core.preprocessing import preprocessor_state, shared_preprocessor
from validation.core.resources import track_resources
from validation.core.runs import (delta_key, minimal_configs_entry, n_threads, now, read_manifest, run_metadata,
                                 save_csv, save_json)
from validation.core.sampling import downsample_indices, join_samples
from validation.core.seeding import derive_seed

# ### Parameters #######################################################################################################
DATASETS = config.DATASETS
OUT = os.path.join(config.RESULTS, 'benchmark_local')
MINIMAL_CONFIGS = os.path.join(config.RESULTS, 'training_data_requirements_eval', 'minimal_configs.json')
OVERWRITE = False  # False: atoms with status 'ok' are kept

STABLE = True  # Minimal cell with the stability rule (primary variant since the step-8 eval, 2026-12-04)
MINIMAL_DELTA = config.DELTA_LENIENT  # Margin of the minimal cell (0.04; user, 2026-12-09); manifest column delta

# Seeds of step 7 to run (step 7: 0..2). One seed only (user, 2026-12-07: run time on the laptop; the seed variance at
# the minimal cell is covered by the sample order robustness trials). Seed 0: model seed = the step-7 seed-0 atom
# (all 200 rf / hgb / mlp / som seed-0 atoms of step 7 ok, no train downsampling)
SEEDS = [0]
SAVE_LABELS = True  # Per-cell predicted labels per test sample
SAVE_PROBA = True  # Per-cell probabilities (all methods here have them)

SEED_KEY = 'benchmark_local'  # Prefix of the data seeds (sample order, event order, join)
STEP7_SEED_KEY = 'benchmark'  # Prefix of the model seed (= step 7)

# CLI method -> (runner in validation/runners/, expected env, device); the minimal cell is looked up by the runner
METHODS = OrderedDict([
    ('rf', ('rf', 'fx_flagx_cpu', 'cpu')),
    ('hgb', ('hgb', 'fx_flagx_cpu', 'cpu')),
    ('mlp_cpu', ('mlp', 'fx_flagx_cpu', 'cpu')),
    ('mlp_gpu', ('mlp', 'fx_flagx_gpu', 'gpu')),
    ('som', ('som', 'fx_flagx_cpu', 'cpu')),
])

SMOKE = {'n_train': 2, 'n_events': 1000, 'n_test': 2, 'test_frac': 0.01}  # --smoke
########################################################################################################################

MANIFEST = 'benchmark_local.csv'


# ### Manifest #########################################################################################################

def minimal_cells(path, delta, stable):
    """{(runner, dataset): (n_samples, n_events) or None} of the pooled minimal cells at the margin delta."""
    mc = minimal_configs_entry(path, delta)
    key = 'stable' if stable else 'unstable'
    cells = {}
    for runner, per_dataset in mc['methods'].items():
        for dataset, variants in per_dataset.items():
            c = variants[key]['pooled']
            cells[(runner, dataset)] = None if c is None else (tdr.size_value(c['n_samples']),
                                                              tdr.size_value(c['n_events']))
    print('minimal cells: {} (criterion {}, delta {}, order {}, {})'.format(
        path, mc['criterion'], mc['delta'], mc['order'], key))
    return cells


def sample_order(dataset, split, seed, train):
    """Per-seed permutation of the outer training samples (the first n_min are used)."""
    rng = np.random.RandomState(derive_seed(SEED_KEY, dataset, split, seed))
    return [train[i] for i in rng.permutation(len(train))]


def atom_stem(split, seed):
    return 'split_{}_seed_{}'.format(split, seed)


def write_manifest(out, configs_path):
    cells = minimal_cells(configs_path, MINIMAL_DELTA, STABLE)
    sizes = dict((d, tdr.sample_sizes(d)) for d in DATASETS)
    rows, index, report = [], 0, OrderedDict()
    # Dataset outermost (config.DATASETS order, BLAST110 last), method inside: 'run' follows this order across the
    # given methods, so the small datasets finish first for all methods
    for dataset in DATASETS:
        for method, (runner, _, _) in METHODS.items():
            if (runner, dataset) not in cells:
                raise ValueError('{}: no entry for {} x {}'.format(configs_path, runner, dataset))
            cell = cells[(runner, dataset)]
            source = 'minimal' if cell is not None else 'fallback_all'
            ns, ne = cell if cell is not None else ('all', 'all')
            report[(method, dataset)] = '{} x {}{}'.format(ns, ne, '' if cell is not None else ' (fallback_all)')
            for split in outer_splits(dataset):
                train = load_split(dataset, 'split_{}'.format(split))['train']
                cid, params, psource = tdr.frozen_params(runner, dataset, split)
                for seed in SEEDS:
                    order = sample_order(dataset, split, seed, train)
                    selected = order if ns == 'all' else order[:ns]
                    n_train = sum(sizes[dataset][s] if ne == 'all' else min(sizes[dataset][s], ne) for s in selected)
                    rows.append([index, '{}__{}__{}'.format(method, dataset, atom_stem(split, seed)), method, runner,
                                 dataset, split, seed, ns, ne, source, STABLE, delta_key(MINIMAL_DELTA), len(train),
                                 len(selected), n_train, cid, psource, json.dumps(params, sort_keys=True),
                                 json.dumps(None)])
                    index += 1
    path = os.path.join(out, 'manifests', MANIFEST)
    save_csv(path, ['index', 'atom_id', 'method', 'runner', 'dataset', 'split', 'seed', 'n_samples', 'n_events',
                    'cell_source', 'stable', 'delta', 'n_train_samples_split', 'n_train_samples', 'n_train_events',
                    'config_id', 'param_source', 'params', 'train_downsampling'], rows)
    print('{:<8} {}'.format('method', '  '.join('{:>12}'.format(d) for d in DATASETS)))
    for method in METHODS:
        print('{:<8} {}'.format(method, '  '.join('{:>12}'.format(report[(method, d)].replace(' (fallback_all)', '*'))
                                                    for d in DATASETS)))
    n_fb = sum(1 for v in report.values() if 'fallback' in v)
    print('{} atoms, manifest {}{}'.format(len(rows), path,
                                           '; * = no minimal cell, all data ({} method x dataset)'.format(n_fb)
                                           if n_fb else ''))


def manifest_rows(out):
    path = os.path.join(out, 'manifests', MANIFEST)
    if not os.path.exists(path):
        raise SystemExit('no manifest at {}; run the manifest command first'.format(path))
    return read_manifest(path)


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


# ### One atom #########################################################################################################

def run_atom(row, out, smoke=False):
    method, runner_name, dataset = row['method'], row['runner'], row['dataset']
    _, env, device = METHODS[method]
    split, seed = int(row['split']), int(row['seed'])
    ns, ne = tdr.size_value(row['n_samples']), tdr.size_value(row['n_events'])
    params = json.loads(row['params'])
    json_path, counts_path, pred_dir = atom_paths(out, row)
    old = load_json(json_path)
    if old is not None and old.get('status') == 'ok' and not OVERWRITE:
        print('skip {} (ok)'.format(row['atom_id']))
        return

    if smoke:
        ns = SMOKE['n_train'] if ns == 'all' else min(ns, SMOKE['n_train'])
        ne = SMOKE['n_events'] if ne == 'all' else min(ne, SMOKE['n_events'])
    column = 'split_{}'.format(split)
    info = OrderedDict([
        ('atom_id', row['atom_id']), ('method', method), ('runner', runner_name), ('env', env), ('device', device),
        ('dataset', dataset), ('split', split), ('seed', seed), ('split_column', column),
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
            print('WARNING: running in env {!r}, {!r} expects {!r}'.format(info['metadata']['conda_env'], method, env))
        threads = n_threads()
        gpu = device == 'gpu'
        build_params = dict(params)
        if runner_name == 'mlp':
            if gpu:
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError('{}: CUDA is not available in env {!r}'.format(
                        method, info['metadata']['conda_env']))
            build_params['device'] = 'cuda' if gpu else 'cpu'

        roles = load_split(dataset, column)
        order = sample_order(dataset, split, seed, roles['train'])
        train = order if ns == 'all' else order[:ns]
        test = roles['test'][:SMOKE['n_test']] if smoke else roles['test']
        labels_meta = load_meta_labels(dataset)
        labels = [r['label'] for r in labels_meta]
        info.update([('train_samples', train), ('test_samples', test), ('labels', labels_meta)])

        # Training data: first n_min samples of the order, each the first ne_min events of its stratified event order
        # (memory-mapped, only the selected rows are read), joined and shuffled
        Xs, ys, n_train_sample, n_train_sample_class = [], [], OrderedDict(), OrderedDict()
        for s in train:
            X, y = load_sample(dataset, s, mmap=True)
            y = np.asarray(y)
            n_train_sample[s] = int(y.shape[0])
            if ne == 'all':
                X = np.asarray(X)
            else:
                idx = np.sort(tdr.event_order(y, derive_seed(SEED_KEY, dataset, split, seed, s))[:ne])
                X, y = np.asarray(X[idx]), y[idx]
            n_train_sample_class[s] = OrderedDict((str(l), int(np.sum(y == l))) for l in labels)
            Xs.append(X)
            ys.append(y)
        X, y, sample_ids = join_samples(Xs, ys, train, shuffle=True, seed=info['seeds']['join'])
        del Xs, ys
        info['n_train_events_sample'] = n_train_sample  # Before downsampling
        info['n_train_events'] = int(y.shape[0])  # Used for training
        info['n_train_events_per_class'] = OrderedDict((str(l), int(np.sum(y == l))) for l in labels)
        info['n_train_events_sample_per_class'] = n_train_sample_class  # Used for training, per sample

        arm = runner.input_arm(params)
        info.update([('input_arm', arm), ('n_threads', threads)])
        pre = shared_preprocessor(dataset, arm)
        with track_resources(gpu=gpu) as res_fit:
            Xt = pre.fit_transform(X)
            model = runner.build(build_params, info['seeds']['model'], dataset, threads)
            model = runner.fit(model, Xt, y, sample_ids)
        if hasattr(runner, 'fit_info'):
            info['fit_info'] = runner.fit_info(model)
        if runner_name == 'mlp':
            info['torch_device'] = str(model.device)
        del X, Xt, y, sample_ids
        info['preprocessor'] = preprocessor_state(pre)
        # Column order of the probabilities: flagx models og_classes_, sklearn classes_
        classes = getattr(model, 'og_classes_', None)
        if classes is None:
            classes = model.classes_
        classes = np.asarray(classes)
        info['proba_classes'] = [int(c) for c in classes]
        rows, res_pred = [], OrderedDict()
        info.update([('phase', 'predict'), ('n_test_done', 0),
                     ('resources', OrderedDict([('fit', res_fit), ('predict', res_pred)]))])
        save_json(json_path, info)
        print('{} fit done ({:.1f} s, {} training events)'.format(now(), res_fit['wall_s'], info['n_train_events']))
        sys.stdout.flush()

        # Test samples: predicted in full (smoke: downsampled); counts, labels / probabilities and the JSON are written
        # after each sample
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
                y_pred, proba = runner.predict(model, pre.transform(Xv), proba=SAVE_PROBA)
            res_pred[s] = r
            if SAVE_LABELS or SAVE_PROBA:
                arrays = {}
                if SAVE_LABELS:
                    arrays['y_pred'] = np.asarray(y_pred).astype(np.int16)
                if proba is not None:
                    arrays['proba'] = np.asarray(proba, dtype=np.float32)
                    arrays['classes'] = classes.astype(np.int16)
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
    save_json(json_path, info)  # Written last: status ok only after the counts and predictions exist
    print('{} {} {}'.format(now(), info['status'], row['atom_id']))
    sys.stdout.flush()


# ### Status ###########################################################################################################

def print_status(out):
    manifest = manifest_rows(out)
    states = ('ok', 'failed', 'started', 'missing')
    table = OrderedDict()
    for r in manifest:
        a = load_json(atom_paths(out, r)[0])
        st = 'missing' if a is None else a['status']
        e = table.setdefault((r['method'], r['dataset']), {
            'n': OrderedDict((s, 0) for s in states), 'cell': '{}x{}'.format(r['n_samples'], r['n_events']),
            'train': [], 'fit_s': [], 'fit_gb': []})
        e['n'][st] += 1
        if a is None:
            continue
        if a.get('n_train_events') is not None:
            e['train'].append(a['n_train_events'] / 1e6)
        fit = (a.get('resources') or {}).get('fit')
        if fit:
            e['fit_s'].append(fit['wall_s'])
            e['fit_gb'].append(fit['cpu_rss_peak_mb'] / 1e3)

    def mx(v, fmt):
        return fmt.format(max(v)) if v else '-'

    line = '{:<8} {:<12} {:>3} {:>6} {:>7} {:>7}  {:<12} {:>7} {:>8} {:>7}'
    print(line.format('method', 'dataset', *(states + ('cell', 'train_M', 'fit_s', 'fit_GB'))))
    for (method, dataset), e in table.items():
        print(line.format(method, dataset, *(list(e['n'].values()) + [
            e['cell'], mx(e['train'], '{:.2f}'), mx(e['fit_s'], '{:.0f}'), mx(e['fit_gb'], '{:.1f}')])))
    n_ok = sum(e['n']['ok'] for e in table.values())
    print('{} of {} atoms ok'.format(n_ok, len(manifest)))


# ### Main #############################################################################################################

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command')
    p = sub.add_parser('manifest')
    p.add_argument('--configs', default=MINIMAL_CONFIGS, help='minimal_configs.json of the step-8 eval')
    p.add_argument('--out', default=OUT)
    p = sub.add_parser('run')
    p.add_argument('methods', nargs='+', choices=list(METHODS))
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS,
                   help='only these datasets (default: all); always run in manifest order')
    p.add_argument('--out', default=OUT)
    p.add_argument('--smoke', action='store_true', help='tiny test run (requires --out)')
    p = sub.add_parser('status')
    p.add_argument('--out', default=OUT)
    args = ap.parse_args()
    if args.command is None:
        ap.error('give a command')

    out = os.path.abspath(args.out)
    if args.command == 'manifest':
        write_manifest(out, args.configs)
        return
    if args.command == 'status':
        print_status(out)
        return

    if args.smoke and out == os.path.abspath(OUT):
        raise SystemExit('--smoke requires --out with a directory other than {}'.format(OUT))
    manifest = manifest_rows(out)
    for row in manifest:  # Manifest order: dataset -> method -> split -> seed
        if row['method'] not in args.methods or row['dataset'] not in args.datasets:
            continue
        if args.smoke and (row['seed'] != '0' or int(row['split']) != min(outer_splits(row['dataset']))):
            continue  # Smoke: first split, seed 0 of every dataset
        run_atom(row, out, smoke=args.smoke)


if __name__ == '__main__':
    main()
