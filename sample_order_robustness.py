"""
Robustness of the minimal training set to the sample order (PLAN.md step 9): the step-8 minimal cell (n_min training
samples x ne_min events per sample) of every method x dataset is retrained in N_TRIALS new trials per outer split and
order scheme. A trial draws a new sample order, new event subsets and a new model seed; the eval (next step) gives the
distribution of the trial-level paired delta to the full-data model and the share of trials that pass the criterion.

Order schemes:
    random       a random permutation of the outer training samples; the first n_min are used.
    round_robin  round-robin over strata (STRATA; a meta_samples.csv column): samples shuffled within each stratum,
                 every round takes the next sample of each stratum with samples left, in a stratum order drawn anew
                 per round. Balanced (equal counts per stratum while a stratum has samples left), not proportional
                 to the stratum sizes. Datasets without strata (Flowcyt) are not run in this arm.

Events: per training sample the first ne_min events of a class-stratified random event order
(training_data_requirements.event_order), drawn anew per trial; a sample with fewer events is used completely. Test
samples are predicted in full. Parameters as in step 8 (training_data_requirements.frozen_params: best config, SOM
100 epochs). Seeds (all derive_seed('sor', scheme, ...)): sample order (dataset, split, trial), event order (dataset,
split, trial, sample), join (dataset, split, trial, 'join'), model (method, dataset, split, trial). Order and events do
not depend on the method, so the methods of a trial are paired.

Atom = method x dataset x scheme x outer split x trial. As preprocessing_ablation.py, the manifest uses the step-7
columns so that benchmark.atom_paths and benchmark_eval.py work unchanged: method = the variant <runner>__<scheme>
(e.g. rf__random), seed = the trial, train_downsampling = null; extra columns runner, scheme, n_samples, n_events,
stable. Task (one SLURM array index) = method x dataset x scheme x outer split x block of TRIALS_PER_TASK trials;
tasks ordered block -> dataset -> method -> scheme -> split (SLURM starts array tasks roughly in index order, so trials
0-9 of all cells run first; stopping early leaves the same number of trials for every cell). The worker runs the atoms
of its task one after the other: finished atoms (ok / failed) are skipped; an atom whose JSON is still
'started' after MAX_ATTEMPTS attempts (job killed: OOM, node failure, time limit) is recorded as failed; a Python
error fails only the atom. No time limit per atom; a task killed by the job time limit continues at its unfinished atom
when resubmitted ('missing').

Env: the env of the array (ARRAYS), e.g. fx_sklearn for 'sklearn_cpu'. Python 3.5-compatible.

Margins: the minimal cell is taken from the step-8 minimal_configs.json block of the margin --delta (one of DELTAS:
config.DELTA = 0.02, default, and config.DELTA_LENIENT = 0.04; user, 2026-12-09). Every margin is a separate run with
its own output directory <out> = OUT_ROOT/delta_<delta> (validation.core.runs.delta_key: delta_0.02, delta_0.04), the
same structure inside, and its own SLURM scripts slurm_scripts/sor_<array>_delta<delta>.sh. The seeds do not contain
the margin: trial t draws the same sample order, event orders and model seed at every margin, so the runs are paired
across margins (the smaller cell's samples are a prefix of the larger cell's). The manifests of delta 0.04 have a
column delta; the delta 0.02 manifests were written before (no column; no column = config.DELTA).

Usage (repo root):
    python sample_order_robustness.py manifest [--delta D] [--out DIR]
        Writes <out>/manifests/<array>.csv for every array (one row per atom, frozen) and the SLURM log directories,
        and prints the number of tasks (must match --array in slurm_scripts/sor_<array>_delta<D>.sh).
    python sample_order_robustness.py run <array> <task> [--delta D] [--smoke] [--out DIR]
        Runs one task. --smoke: at most SMOKE samples / events for training, SMOKE test samples downsampled.
    python sample_order_robustness.py missing <array> [--delta D] [--out DIR]
        Tasks with unfinished atoms (exclude tasks still running or pending), as an sbatch command.
    python sample_order_robustness.py status <array> [--delta D] [--out DIR]
        Atom counts per status and runner x dataset x scheme.

Outputs (<out> = results/sample_order_robustness/delta_<D>), layout of step 7 (benchmark.atom_paths), one JSON and one
counts CSV per atom: manifests/<array>.csv; atoms/<runner>__<scheme>/<dataset>/split_<k>_seed_<trial>.json (status, attempt,
seeds, training samples and events per class, params, resources, metadata); counts/<same>.csv (per test sample x class: n_true, n_pred, n_abstained, tp, fp, fn, tn, pred_<label>,
pred_abstained); SLURM logs logs/sor_<array>/.
"""

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from collections import OrderedDict

import numpy as np

import benchmark
import config
import training_data_requirements as tdr
from validation.core.data import load_meta_labels, load_meta_samples, load_sample, load_split, outer_splits
from validation.core.evaluation import class_counts, confusion_counts
from validation.core.preprocessing import preprocessor_state, shared_preprocessor
from validation.core.resources import track_resources
from validation.core.runs import (delta_key, index_ranges, minimal_configs_entry, n_threads, now, read_manifest,
                                 run_metadata, save_csv, save_json)
from validation.core.sampling import downsample_indices, join_samples
from validation.core.seeding import derive_seed

# ### Parameters #######################################################################################################
DATASETS = config.DATASETS
OUT_ROOT = os.path.join(config.RESULTS, 'sample_order_robustness')  # Per margin: OUT_ROOT/delta_<delta>
DELTAS = [config.DELTA, config.DELTA_LENIENT]  # Margins of the minimal cell (minimal_configs.json blocks)
MINIMAL_CONFIGS = os.path.join(config.RESULTS, 'training_data_requirements_eval', 'minimal_configs.json')
OVERWRITE = False  # False: an existing manifest is kept; finished atoms are always kept

STABLE = True  # Minimal cell with the stability rule (primary variant since the step-8 eval, 2026-12-04)

SCHEMES = ['random', 'round_robin']
N_TRIALS = 100
TRIALS_PER_TASK = 10  # Slowest task ~9 h (SOM BLAST110 P3, ~55 min per atom in step 8); --time per array in the scripts

# Strata of the round_robin arm (meta_samples.csv column); None = dataset not run in this arm
STRATA = {
    'imstat': 'lysis',
    'lt1': 'subtype', 'lt2': 'subtype', 'lt1b': 'subtype', 'lt2b': 'subtype',
    'flowcyt': None,
    'blast110_p1': 'sample_type', 'blast110_p2': 'sample_type', 'blast110_p3': 'sample_type',
    'blast110_p4': 'sample_type',
}

ARRAYS = tdr.ARRAYS  # sklearn_cpu (RF, HGB), flagx_cpu (SOM), flagx_gpu (MLP)

MAX_ATTEMPTS = 2  # An atom still 'started' after this many runs (job killed each time) is recorded as failed

SEED_TAG = 'sor'
SMOKE = {'max_samples': 2, 'max_events': 1000, 'n_test': 2, 'test_frac': 0.01}
########################################################################################################################

FINAL = ('ok', 'failed')


# ### Names and paths ##################################################################################################

def variant(runner, scheme):
    return '{}__{}'.format(runner, scheme)


def atom_paths(out, row):
    """(json, counts csv) of a manifest row: the step-7 layout (benchmark.atom_paths)."""
    return benchmark.atom_paths(out, row)[:2]


def out_dir(delta):
    return os.path.join(OUT_ROOT, 'delta_' + delta_key(delta))


def manifest_delta(row):
    """Margin of a manifest row: column delta; the delta 0.02 manifests have none (= config.DELTA)."""
    return float(row.get('delta', config.DELTA))


def manifest_path(out, array):
    return os.path.join(out, 'manifests', '{}.csv'.format(array))


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (IOError, OSError, ValueError):
        return None


# ### Sample orders ####################################################################################################

def random_order(rng, train):
    return [train[i] for i in rng.permutation(len(train))]


def round_robin_order(rng, dataset, train):
    stratum = dict((r['sample'], r[STRATA[dataset]]) for r in load_meta_samples(dataset))
    groups = OrderedDict()
    for s in train:
        groups.setdefault(stratum[s], []).append(s)
    queues = [random_order(rng, groups[k]) for k in sorted(groups)]  # Sorted: independent of the split file order
    order = []
    while any(queues):
        active = [q for q in queues if q]
        for i in rng.permutation(len(active)):
            order.append(active[i].pop(0))
    return order


def sample_order(scheme, dataset, split, trial, train):
    rng = np.random.RandomState(derive_seed(SEED_TAG, scheme, dataset, split, trial))
    if scheme == 'random':
        return random_order(rng, train)
    return round_robin_order(rng, dataset, train)


def scheme_datasets(scheme):
    return [d for d in DATASETS if scheme == 'random' or STRATA[d] is not None]


# ### Manifest #########################################################################################################

MANIFEST_COLS = ['task', 'atom_id', 'method', 'runner', 'scheme', 'dataset', 'split', 'seed', 'n_samples',
                 'n_events', 'stable', 'config_id', 'param_source', 'train_downsampling', 'params', 'delta']


def minimal_cells(delta):
    """{(method, dataset): (n_samples, n_events) or None} of the pooled step-8 minimal cell at the margin delta."""
    res = minimal_configs_entry(MINIMAL_CONFIGS, delta)
    key = 'stable' if STABLE else 'unstable'
    print('minimal cells: {} (criterion {}, delta {}, order {}, {})'.format(
        MINIMAL_CONFIGS, res['criterion'], res['delta'], res['order'], key))
    cells = {}
    for method, by_ds in res['methods'].items():
        for dataset, entry in by_ds.items():
            c = entry[key]['pooled']
            cells[(method, dataset)] = None if c is None else (c['n_samples'], c['n_events'])
    return cells


def write_manifest(array, out, cells, delta):
    path = manifest_path(out, array)
    if os.path.exists(path) and not OVERWRITE:
        print('{}: exists, kept (OVERWRITE = False)'.format(path))
        return checked_manifest(path, delta)
    skipped = set()
    rows, task = [], 0
    for start in range(0, N_TRIALS, TRIALS_PER_TASK):  # Block first: stopping early leaves equal trials everywhere
        for dataset in DATASETS:
            for method in tdr.methods_of(array):
                c = cells.get((method, dataset))
                if c is None or str(c[0]) == 'all':
                    if (method, dataset) not in skipped:
                        skipped.add((method, dataset))
                        print('skipped {} {}: {}'.format(
                            method, dataset, 'no minimal cell' if c is None else 'n_min = all'))
                    continue
                for scheme in SCHEMES:
                    if dataset not in scheme_datasets(scheme):
                        continue
                    for split in outer_splits(dataset):
                        cid, params, source = tdr.frozen_params(method, dataset, split)
                        name = variant(method, scheme)
                        for trial in range(start, min(start + TRIALS_PER_TASK, N_TRIALS)):
                            rows.append(OrderedDict([
                                ('task', task), ('atom_id', benchmark.atom_id(name, dataset, split, trial, None)),
                                ('method', name), ('runner', method), ('scheme', scheme), ('dataset', dataset),
                                ('split', split), ('seed', trial), ('n_samples', c[0]), ('n_events', c[1]),
                                ('stable', STABLE), ('config_id', cid), ('param_source', source),
                                ('train_downsampling', 'null'), ('params', json.dumps(params, sort_keys=True)),
                                ('delta', delta_key(delta))]))
                        task += 1
    save_csv(path, MANIFEST_COLS, [[r[k] for k in MANIFEST_COLS] for r in rows])
    print('{}: {} atoms, {} tasks'.format(path, len(rows), task))
    return checked_manifest(path, delta)


def checked_manifest(path, delta):
    """The manifest rows; ValueError if a row belongs to another margin (wrong --delta / --out)."""
    rows = read_manifest(path)
    if any(abs(manifest_delta(r) - delta) > 1e-12 for r in rows):
        raise ValueError('{}: manifest is not for delta {}'.format(path, delta_key(delta)))
    return rows


def tasks_of(manifest):
    tasks = OrderedDict()
    for r in manifest:
        tasks.setdefault(int(r['task']), []).append(r)
    return tasks


def script_path(array, delta):
    return 'slurm_scripts/sor_{}_delta{}.sh'.format(array, delta_key(delta))


def sbatch_command(array, ids, delta):
    submit = 'sbatch.tinygpu' if ARRAYS[array][1] == 'gpu' else 'sbatch'
    return '{} --array={} {}'.format(submit, index_ranges(ids), script_path(array, delta))


# ### Atom #############################################################################################################

def run_atom(array, row, out, attempt, smoke=False):
    env, device, _ = ARRAYS[array]
    method, dataset, scheme = row['runner'], row['dataset'], row['scheme']
    split, trial = int(row['split']), int(row['seed'])
    ns, ne = int(row['n_samples']), row['n_events']
    ne = 'all' if ne == 'all' else int(ne)
    params = json.loads(row['params'])
    json_path, counts_path = atom_paths(out, row)
    column = 'split_{}'.format(split)
    info = OrderedDict([
        ('atom_id', row['atom_id']), ('method', row['method']), ('runner', method), ('array', array), ('env', env),
        ('device', device), ('dataset', dataset), ('scheme', scheme), ('split', split), ('seed', trial),
        ('trial', trial), ('n_samples', ns),
        ('n_events', ne), ('stable', row['stable'] == 'True'), ('delta', manifest_delta(row)), ('split_column', column),
        ('config_id', row['config_id']), ('param_source', row['param_source']), ('params', params),
        ('status', 'started'), ('phase', 'fit'), ('attempt', attempt), ('error', None), ('smoke', smoke),
        ('seeds', OrderedDict([
            ('order', derive_seed(SEED_TAG, scheme, dataset, split, trial)),
            ('events', 'derive_seed({!r}, {!r}, dataset, split, trial, sample)'.format(SEED_TAG, scheme)),
            ('join', derive_seed(SEED_TAG, scheme, dataset, split, trial, 'join')),
            ('model', derive_seed(SEED_TAG, scheme, method, dataset, split, trial))])),
        ('start', now()), ('end', None),
    ])
    save_json(json_path, info)
    print('{} start {} (attempt {})'.format(now(), row['atom_id'], attempt))
    sys.stdout.flush()

    try:
        runner = importlib.import_module('validation.runners.' + method)
        info['metadata'] = run_metadata(runner.MODULES)
        if info['metadata']['conda_env'] != env:
            print('WARNING: running in env {!r}, array {!r} expects {!r}'.format(
                info['metadata']['conda_env'], array, env))
        threads = n_threads()
        # Device actually used: a GPU array run on a node without GPU (Woody) trains on the CPU
        gpu = device == 'gpu' and bool(info['metadata']['gpus'])
        info['device'] = 'gpu' if gpu else 'cpu'

        roles = load_split(dataset, column)
        order = sample_order(scheme, dataset, split, trial, roles['train'])
        n_use = min(ns, SMOKE['max_samples']) if smoke else ns
        train = order[:n_use]
        test = roles['test'][:SMOKE['n_test']] if smoke else roles['test']
        labels_meta = load_meta_labels(dataset)
        labels = [r['label'] for r in labels_meta]
        info.update([('n_train_available', len(order)), ('train_samples', train), ('test_samples', test),
                     ('labels', labels_meta)])

        # Training data: first ne events of a stratified per-sample event order (memory-mapped, only the selected
        # rows are read), joined and shuffled
        cap = ne if not smoke else (SMOKE['max_events'] if ne == 'all' else min(ne, SMOKE['max_events']))
        Xs, ys, n_sample, n_sample_class = [], [], OrderedDict(), OrderedDict()
        for s in train:
            X, y = load_sample(dataset, s, mmap=True)
            y = np.asarray(y)
            n_sample[s] = int(y.shape[0])
            if cap == 'all':
                X = np.asarray(X)
            else:
                seed = derive_seed(SEED_TAG, scheme, dataset, split, trial, s)
                idx = np.sort(tdr.event_order(y, seed, stratified=True)[:cap])
                X, y = np.asarray(X[idx]), y[idx]
            n_sample_class[s] = OrderedDict((str(l), int(np.sum(y == l))) for l in labels)
            Xs.append(X)
            ys.append(y)
        X, y, sample_ids = join_samples(Xs, ys, train, shuffle=True, seed=info['seeds']['join'])
        del Xs, ys
        info['n_train_events_sample'] = n_sample  # Before downsampling
        info['n_train_events'] = int(y.shape[0])
        info['n_train_events_per_class'] = OrderedDict((str(l), int(np.sum(y == l))) for l in labels)
        info['n_train_events_sample_per_class'] = n_sample_class

        arm = runner.input_arm(params)
        info.update([('input_arm', arm), ('n_threads', threads)])
        pre = shared_preprocessor(dataset, arm)
        with track_resources(gpu=gpu) as res_fit:
            Xt = pre.fit_transform(X)
            model = runner.build(params, info['seeds']['model'], dataset, threads)
            model = runner.fit(model, Xt, y, sample_ids)
        if hasattr(runner, 'fit_info'):
            info['fit_info'] = runner.fit_info(model)
        del X, Xt, y, sample_ids
        info['preprocessor'] = preprocessor_state(pre)
        res_pred = OrderedDict()
        info.update([('phase', 'predict'), ('resources', OrderedDict([('fit', res_fit), ('predict', res_pred)]))])
        save_json(json_path, info)
        print('{} fit done ({:.1f} s)'.format(now(), res_fit['wall_s']))
        sys.stdout.flush()

        header = (['method', 'runner', 'scheme', 'dataset', 'split', 'seed', 'n_samples', 'n_events', 'config_id',
                   'sample',
                   'n_events_sample', 'n_events_used', 'label', 'n_true', 'n_pred', 'n_abstained', 'tp', 'fp', 'fn',
                   'tn'] + ['pred_{}'.format(l) for l in labels] + ['pred_abstained'])
        rows = []
        for s in test:
            Xv, yv = load_sample(dataset, s)
            n_events_sample = int(yv.shape[0])
            if smoke:
                idx = downsample_indices(yv, frac=SMOKE['test_frac'], stratified=True,
                                         seed=derive_seed(SEED_TAG, 'smoke', dataset, split, s))
                Xv, yv = Xv[idx], yv[idx]
            with track_resources(gpu=gpu) as r:
                y_pred, _ = runner.predict(model, pre.transform(Xv), proba=False)
            res_pred[s] = r
            cm = confusion_counts(yv, y_pred, labels)
            cc = class_counts(cm)
            for i, l in enumerate(labels):
                rows.append([row['method'], method, scheme, dataset, split, trial, ns, ne, row['config_id'], s,
                             n_events_sample,
                             int(yv.shape[0]), l]
                            + [int(cc[k][i]) for k in ('n_true', 'n_pred', 'n_abstained', 'tp', 'fp', 'fn', 'tn')]
                            + [int(v) for v in cm[i]])
        save_csv(counts_path, header, rows)
        info.update([('status', 'ok'), ('phase', 'done'), ('n_test_done', len(res_pred))])
    except Exception:
        info['status'] = 'failed'
        info['error'] = traceback.format_exc()
        print(info['error'])
    info['end'] = now()
    save_json(json_path, info)  # Written last: status ok only after the counts exist
    print('{} {} {}'.format(now(), info['status'], row['atom_id']))
    sys.stdout.flush()


# ### Worker ###########################################################################################################

def run_task(array, task, out, smoke, delta):
    rows = tasks_of(checked_manifest(manifest_path(out, array), delta)).get(task)
    if rows is None:
        sys.exit('task {} not in the {} manifest'.format(task, array))
    t0 = time.time()
    for row in rows:
        json_path, _ = atom_paths(out, row)
        prev = load_json(json_path)
        if prev is not None and prev.get('status') in FINAL:
            print('{} skip {} ({})'.format(now(), row['atom_id'], prev['status']))
            continue
        attempt = 1 if prev is None else int(prev.get('attempt', 1)) + 1
        if attempt > MAX_ATTEMPTS:
            prev.update([('status', 'failed'), ('end', now()),
                         ('error', 'killed in {} attempts (OOM, node failure or time limit; see the SLURM logs), '
                                   'last phase {}'.format(MAX_ATTEMPTS, prev.get('phase')))])
            save_json(json_path, prev)
            print('{} failed {}: killed in {} attempts'.format(now(), row['atom_id'], MAX_ATTEMPTS))
            continue
        run_atom(array, row, out, attempt, smoke)
    print('{} task {} done ({:.0f} s)'.format(now(), task, time.time() - t0))


def atom_status(out, row):
    info = load_json(atom_paths(out, row)[0])
    return 'open' if info is None else info.get('status', 'open')


def print_missing(array, out, delta):
    open_tasks = [t for t, rows in tasks_of(checked_manifest(manifest_path(out, array), delta)).items()
                  if any(atom_status(out, r) not in FINAL for r in rows)]
    if not open_tasks:
        print('{}: all tasks finished'.format(array))
        return
    print('{}: {} tasks with unfinished atoms (exclude tasks still running or pending):'.format(array, len(open_tasks)))
    print(sbatch_command(array, open_tasks, delta))


def print_status(array, out, delta):
    counts, total = OrderedDict(), OrderedDict()
    for r in checked_manifest(manifest_path(out, array), delta):
        st = atom_status(out, r)
        key = (r['runner'], r['dataset'], r['scheme'])
        counts.setdefault(key, OrderedDict())
        counts[key][st] = counts[key].get(st, 0) + 1
        total[st] = total.get(st, 0) + 1
    for (m, d, s), c in counts.items():
        print('{:5s} {:12s} {:12s} {}'.format(m, d, s, ', '.join('{} {}'.format(k, v) for k, v in sorted(c.items()))))
    print('total: {}'.format(', '.join('{} {}'.format(k, v) for k, v in sorted(total.items()))))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='cmd')
    sp = sub.add_parser('manifest')
    subs = [sp]
    sp = sub.add_parser('run')
    sp.add_argument('array', choices=list(ARRAYS))
    sp.add_argument('task', type=int)
    sp.add_argument('--smoke', action='store_true')
    subs.append(sp)
    for name in ('missing', 'status'):
        sp = sub.add_parser(name)
        sp.add_argument('array', choices=list(ARRAYS))
        subs.append(sp)
    for sp in subs:
        sp.add_argument('--delta', type=float, default=config.DELTA, choices=DELTAS,
                        help='margin of the minimal cell (default: %(default)s)')
        sp.add_argument('--out', default=None, help='output directory (default: {}/delta_<delta>)'.format(OUT_ROOT))
    args = p.parse_args()
    if args.cmd and args.out is None:
        args.out = out_dir(args.delta)

    if args.cmd == 'manifest':
        cells = minimal_cells(args.delta)
        for array in ARRAYS:
            logs = os.path.join(args.out, 'logs', 'sor_' + array)  # SLURM does not create the log directory
            if not os.path.isdir(logs):
                os.makedirs(logs)
            n_tasks = len(tasks_of(write_manifest(array, args.out, cells, args.delta)))
            print('  ' + sbatch_command(array, list(range(n_tasks)), args.delta))
    elif args.cmd == 'run':
        run_task(args.array, args.task, args.out, args.smoke, args.delta)
    elif args.cmd == 'missing':
        print_missing(args.array, args.out, args.delta)
    elif args.cmd == 'status':
        print_status(args.array, args.out, args.delta)
    else:
        p.print_help()


if __name__ == '__main__':
    main()
