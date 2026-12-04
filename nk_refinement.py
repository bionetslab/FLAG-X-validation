"""
NK refinement (reviewer follow-up): effect of the NK re-gating of Imstat on the trained classifiers.

Dataset imstat_nk (curate_data.py): the Imstat samples (same names, Imstat splits reused) with two binary label vectors,
sample_<NNN>_y_old.npy (original gating) and sample_<NNN>_y_new.npy (NK re-gating), 1 = NK, 0 = other. Every method is
trained once on the old and once on the new labels, and each model is evaluated against both label vectors:
(train_old, eval_old), (train_old, eval_new), (train_new, eval_old), (train_new, eval_new).

One atom = (method, train_labels, outer split, seed): fit on all events of all training samples of the Imstat outer
split, predict every test sample in full, store per test sample the counts for both eval label vectors, the predicted
labels and the time / memory of fit and predict. Sequential, no SLURM.

Env: fx_flagx_cpu for all methods (same Python / sklearn / numpy versions as fx_sklearn; torch CPU, so the MLP runs on
the CPU). Threads: core.runs.n_threads() (CPU affinity, e.g. taskset); set OMP_NUM_THREADS too (HGB, Somoclu). Several
methods can run in parallel as separate processes (--methods), e.g.
    OMP_NUM_THREADS=15 taskset -c 0-14 python nk_refinement.py run --methods mlp

Methods: RF, HGB, MLP (top performers of the main benchmark) and SOM (continuity).
Hyperparameters: the overall (consensus) best config of the Imstat tuning (params_overall_<method>.json), also for the
Imstat folds (slight leakage, accepted: binary task, comparative analysis), with PARAM_OVERRIDES (SOM 100 epochs, as in
training_data_requirements.py).
Seeds: model derive_seed('nk_refinement', method, split, seed), join shuffle derive_seed('nk_refinement', split, seed,
'join'); independent of train_labels, so the old / new atoms of a (method, split, seed) see the same training events
in the same order with the same model seed, and differ only in the labels.
Preprocessing: shared input arm of Imstat (same channels and log10 cut-offs; REF_DATASET).

Commands:
    python nk_refinement.py run [--methods rf hgb mlp som] [--out DIR] [--smoke]
        Runs all atoms of the methods (order method -> split -> seed -> train_labels). Atoms with status 'ok' are
        skipped (OVERWRITE = False), started / failed ones are rerun. --smoke: 3 train / 2 test samples, 1 % of the
        events, split 0, seed 0 (requires --out).
    python nk_refinement.py status [--out DIR]
        Atoms ok / failed / started / missing per method x train_labels.
    python nk_refinement.py scores [--out DIR]
        Per-sample scores from the counts -> <out>/scores.csv (no aggregation).
    python nk_refinement.py eval [--out DIR]
        scores.csv (rewritten), then label_changes.csv, deltas.csv and delta_summary.csv (input of
        plot_nk_refinement.py). Works on partial runs (uses the ok atoms); needs pandas (fx_flagx_cpu, fx_plot).

Outputs (<out> = results/nk_refinement; <stem> = split_<i>_seed_<r>; <tl> = train_old | train_new):
    atoms/<method>/<tl>/<stem>.json: identity, params, seeds, samples, training size, preprocessing, fit_info,
        resources of fit and of each test sample's predict, run metadata, status 'started' (written first) / 'ok' /
        'failed' (+ traceback).
    counts/<method>/<tl>/<stem>.csv: one row per test sample x eval_labels x true class: per-class counts (n_true,
        n_pred, n_abstained, tp, fp, fn, tn) and the confusion row (pred_<label>..., pred_abstained), as in the
        benchmark. Complete only if the JSON status is 'ok'.
    predictions/<method>/<tl>/<stem>/<sample>.npz (git-ignored): 'y_pred' (int8, -1 = abstention) in the event order
        of the curated sample (except --smoke).
    scores.csv: one row per ok atom x test sample x eval_labels: counts and per-class precision / recall / F1
        (n_<l>, npred_<l>, prec_<l>, rec_<l>, f1_<l>, as benchmark_eval.py), abstention, and score = F1 of label 1
        (NK; binary rule of core.scores.f1_from_counts).
    label_changes.csv: one row per sample: NK counts / fractions under the old and the new labels, events NK -> other
        (lost) and other -> NK (gained), as counts, as fraction of the sample's events and of its old NK events.
        Depends on the curated data only (skipped if it exists, unless OVERWRITE).
    deltas.csv: one row per method x metric x comparison x test sample: the seed means of the two conditions
        (value_a, value_b; over the ok atoms' seeds, NaN-skipping) and delta = value_a - value_b. Conditions
        (CONDITIONS) = train/eval labels, e.g. 'NO' = trained on new, evaluated against old; comparisons: COMPARISONS
        (all 6 pairs, 'primary' = the four of the figure). Metrics: prec / rec / f1 of NK (label 1) and f1_macro
        (NaN-mean of f1_0, f1_1). Rows only for samples predicted in both conditions; delta NaN where the metric is
        undefined (e.g. precision without NK predictions).
    delta_summary.csv: one row per method x metric x comparison: n samples / donors with a defined delta, mean / sd
        of both conditions and of delta over these samples, median / quartiles of delta, number of samples with
        delta > 0 / < 0 / = 0, and the 95 % percentile bootstrap CI of the mean delta (N_BOOT resamples of the donors
        with replacement, cluster bootstrap: mean over all samples of the drawn donors; the same resamples for all
        rows). See working_notes/nk_refinement.md.
"""

import argparse
import csv
import importlib
import json
import os
import sys
import traceback
from collections import OrderedDict

import numpy as np

import config
from validation.core.data import load_meta_labels, load_meta_samples, load_split, outer_splits
from validation.core.evaluation import class_counts, confusion_counts
from validation.core.preprocessing import preprocessor_state, shared_preprocessor
from validation.core.resources import track_resources
from validation.core.runs import best_config, n_threads, now, run_metadata, save_csv, save_json
from validation.core.sampling import downsample_indices, join_samples
from validation.core.scores import abstention_rate, class_scores, f1_from_counts
from validation.core.seeding import derive_seed

# ### Parameters #######################################################################################################
DATASET = 'imstat_nk'
REF_DATASET = 'imstat'  # Splits, channels / log10 cut-offs, tuning (best configs)
OUT = os.path.join(config.RESULTS, 'nk_refinement')
BEST_CONFIGS = os.path.join(config.RESULTS, 'tune_hyperparameters_eval', 'best_configs')
OVERWRITE = False

METHODS = ['rf', 'hgb', 'mlp', 'som']
N_SEEDS = 3
LABEL_SETS = ['old', 'new']  # Training and evaluation label vectors (sample_<NNN>_y_<set>.npy)

# As training_data_requirements.py: SOM with 100 instead of the tuned 2000 epochs (compute), map size unchanged
PARAM_OVERRIDES = {'som': {'n_epochs': 100}}

# Eval: conditions = (train labels, eval labels); comparisons a - b (see working_notes/nk_refinement.md)
CONDITIONS = OrderedDict([('OO', ('old', 'old')), ('ON', ('old', 'new')), ('NO', ('new', 'old')),
                          ('NN', ('new', 'new'))])
COMPARISONS = [  # (a, b, meaning, primary)
    ('NN', 'OO', 'self-consistency', True),
    ('NO', 'OO', 'train effect (eval old)', True),
    ('NN', 'NO', 'eval effect (train new)', True),
    ('ON', 'OO', 'eval effect (train old)', True),
    ('NN', 'ON', 'train effect (eval new)', False),
    ('ON', 'NO', 'cross', False),
]
EVAL_METRICS = ['prec', 'rec', 'f1', 'f1_macro']
N_BOOT = 10000
CI_LEVEL = 0.95

SAVE_LABELS = True
SMOKE = {'n_train': 3, 'n_test': 2, 'frac': 0.01}  # --smoke
########################################################################################################################


def load_nk(sample):
    """(X, {'old': y_old, 'new': y_new}) of one imstat_nk sample."""
    d = os.path.join(config.DATA_CURATED, DATASET)
    X = np.load(os.path.join(d, sample + '_X.npy'))
    ys = OrderedDict((ls, np.load(os.path.join(d, '{}_y_{}.npy'.format(sample, ls)))) for ls in LABEL_SETS)
    return X, ys


def frozen_params(method, split):
    """(config_id, params, param_source): overall best config (D6, non-tuning dataset) with PARAM_OVERRIDES."""
    cid, params, source = best_config(method, DATASET, split, BEST_CONFIGS, REF_DATASET)
    override = PARAM_OVERRIDES.get(method)
    if override:
        unknown = set(override) - set(params)
        if unknown:
            raise ValueError('PARAM_OVERRIDES[{!r}]: unknown parameters {}'.format(method, sorted(unknown)))
        params = dict(params)
        params.update(override)
        cid, source = cid + '+override', source + '+override'
    return cid, params, source


def atoms(methods, smoke=False):
    """All atoms (method, train_labels, split, seed) in run order."""
    splits = outer_splits(REF_DATASET)[:1] if smoke else outer_splits(REF_DATASET)
    seeds = range(1) if smoke else range(N_SEEDS)
    return [(m, tl, sp, sd) for m in methods for sp in splits for sd in seeds for tl in LABEL_SETS]


def atom_paths(out, method, train_labels, split, seed):
    """(json, counts csv, predictions dir) of an atom."""
    stem = 'split_{}_seed_{}'.format(split, seed)
    rel = os.path.join(method, 'train_' + train_labels)
    return (os.path.join(out, 'atoms', rel, stem + '.json'), os.path.join(out, 'counts', rel, stem + '.csv'),
            os.path.join(out, 'predictions', rel, stem))


def load_status(path):
    if not os.path.exists(path):
        return 'missing'
    with open(path) as f:
        return json.load(f)['status']


def save_npz(path, **arrays):
    """np.savez_compressed atomically (temporary file, then os.replace)."""
    d = os.path.dirname(path)
    if not os.path.isdir(d):
        os.makedirs(d)
    tmp = '{}.tmp{}'.format(path, os.getpid())
    try:
        with open(tmp, 'wb') as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ### One atom #########################################################################################################

def run_atom(method, train_labels, split, seed, out, smoke=False):
    json_path, counts_path, pred_dir = atom_paths(out, method, train_labels, split, seed)
    atom_id = '{}__{}__train_{}__split_{}_seed_{}'.format(method, DATASET, train_labels, split, seed)
    if not OVERWRITE and load_status(json_path) == 'ok':
        print('skip {} (ok)'.format(atom_id))
        return

    column = 'split_{}'.format(split)
    cid, params, source = frozen_params(method, split)
    model_seed = derive_seed('nk_refinement', method, split, seed)
    info = OrderedDict([
        ('atom_id', atom_id), ('method', method), ('dataset', DATASET), ('train_labels', train_labels),
        ('split', split), ('seed', seed), ('split_column', column), ('split_file', REF_DATASET + '.csv'),
        ('config_id', cid), ('param_source', source), ('params', params),
        ('status', 'started'), ('error', None), ('smoke', smoke),
        ('seeds', {'model': model_seed, 'join': "derive_seed('nk_refinement', split, seed, 'join')",
                   'smoke': "derive_seed('nk_refinement', split, seed, sample)"}),
        ('start', now()), ('end', None),
    ])
    save_json(json_path, info)
    print('{} start {}'.format(now(), atom_id))
    sys.stdout.flush()

    try:
        runner = importlib.import_module('validation.runners.' + method)
        info['metadata'] = run_metadata(runner.MODULES)
        threads = n_threads()

        roles = load_split(REF_DATASET, column)
        train, test = roles['train'], roles['test']
        if smoke:
            train, test = train[:SMOKE['n_train']], test[:SMOKE['n_test']]
        labels_meta = load_meta_labels(DATASET)
        labels = [r['label'] for r in labels_meta]
        info.update([('train_samples', train), ('test_samples', test), ('labels', labels_meta)])

        def smoke_idx(y, s):
            return downsample_indices(y, frac=SMOKE['frac'], stratified=True,
                                      seed=derive_seed('nk_refinement', split, seed, s))

        # Training data: all events (smoke: 1 %), joined and shuffled with a label-independent seed
        Xs, ys = [], []
        for s in train:
            X, yd = load_nk(s)
            y = yd[train_labels]
            if smoke:
                idx = smoke_idx(yd['old'], s)  # Same subset for both label sets
                X, y = X[idx], y[idx]
            Xs.append(X)
            ys.append(y)
        X, y, sample_ids = join_samples(Xs, ys, train, shuffle=True,
                                        seed=derive_seed('nk_refinement', split, seed, 'join'))
        del Xs, ys
        info['n_train_events'] = int(y.shape[0])
        info['n_train_events_per_class'] = OrderedDict((str(l), int(np.sum(y == l))) for l in labels)

        arm = runner.input_arm(params)
        info.update([('input_arm', arm), ('n_threads', threads)])
        pre = shared_preprocessor(REF_DATASET, arm)
        with track_resources() as res_fit:
            Xt = pre.fit_transform(X)
            model = runner.build(params, model_seed, REF_DATASET, threads)
            model = runner.fit(model, Xt, y, sample_ids)
        if hasattr(runner, 'fit_info'):
            info['fit_info'] = runner.fit_info(model)
        del X, Xt, y, sample_ids
        info['preprocessor'] = preprocessor_state(pre)
        res_pred = OrderedDict()
        info['resources'] = OrderedDict([('fit', res_fit), ('predict', res_pred)])
        print('{} fit done ({:.1f} s)'.format(now(), res_fit['wall_s']))
        sys.stdout.flush()

        # Test samples: predict once, count against both label vectors
        header = (['method', 'dataset', 'train_labels', 'eval_labels', 'split', 'seed', 'config_id', 'sample',
                   'n_events_sample', 'n_events_used', 'label', 'n_true', 'n_pred', 'n_abstained', 'tp', 'fp', 'fn',
                   'tn'] + ['pred_{}'.format(l) for l in labels] + ['pred_abstained'])
        rows = []
        for s in test:
            Xv, yd = load_nk(s)
            n_sample = int(Xv.shape[0])
            if smoke:
                idx = smoke_idx(yd['old'], s)
                Xv, yd = Xv[idx], OrderedDict((k, v[idx]) for k, v in yd.items())
            with track_resources() as r:
                y_pred, _ = runner.predict(model, pre.transform(Xv), proba=False)
            res_pred[s] = r
            if SAVE_LABELS:
                save_npz(os.path.join(pred_dir, s + '.npz'), y_pred=np.asarray(y_pred).astype(np.int8))
            for el, yv in yd.items():
                cm = confusion_counts(yv, y_pred, labels)
                cc = class_counts(cm)
                for i, l in enumerate(labels):
                    rows.append([method, DATASET, train_labels, el, split, seed, cid, s, n_sample, int(yv.shape[0]),
                                 l] + [int(cc[k][i]) for k in ('n_true', 'n_pred', 'n_abstained', 'tp', 'fp', 'fn',
                                                               'tn')]
                                + [int(v) for v in cm[i]])
        save_csv(counts_path, header, rows)
        info['status'] = 'ok'
    except Exception:
        info['status'] = 'failed'
        info['error'] = traceback.format_exc()
        print(info['error'])
    info['end'] = now()
    save_json(json_path, info)  # Written last: status ok only after the counts and predictions exist
    print('{} {} {}'.format(now(), info['status'], atom_id))
    sys.stdout.flush()


# ### Status and scores ################################################################################################

def print_status(out):
    states = ('ok', 'failed', 'started', 'missing')
    table = OrderedDict()
    for m, tl, sp, sd in atoms(METHODS):
        st = load_status(atom_paths(out, m, tl, sp, sd)[0])
        table.setdefault((m, tl), OrderedDict((s, 0) for s in states))[st] += 1
    line = '{:<6} {:<6} {:>4} {:>7} {:>8} {:>8}'
    print(line.format('method', 'train', *states))
    for (m, tl), n in table.items():
        print(line.format(m, tl, *n.values()))


def write_scores(out):
    """Per ok atom x test sample x eval_labels: counts and per-class scores from the counts CSVs."""
    labels = [r['label'] for r in load_meta_labels(DATASET)]
    head = ['method', 'dataset', 'train_labels', 'eval_labels', 'split', 'seed', 'config_id', 'sample',
            'n_events_sample', 'n_events_used', 'n_abstained', 'abstention_rate', 'score']
    cols = head + ['{}_{}'.format(m, l) for l in labels for m in ('n', 'npred', 'prec', 'rec', 'f1')]
    rows, n_atoms = [], 0
    for m, tl, sp, sd in atoms(METHODS):
        json_path, counts_path, _ = atom_paths(out, m, tl, sp, sd)
        if load_status(json_path) != 'ok':
            continue
        n_atoms += 1
        with open(counts_path, newline='') as f:
            groups = OrderedDict()
            for r in csv.DictReader(f):
                groups.setdefault((r['sample'], r['eval_labels']), []).append(r)
        for (s, el), g in groups.items():
            g = sorted(g, key=lambda r: int(r['label']))
            if [int(r['label']) for r in g] != labels:
                raise ValueError('unexpected labels for {} / {} in {}'.format(s, el, counts_path))

            def arr(k):
                return np.array([int(r[k]) for r in g])
            tp, fp, fn, n_true, n_pred, n_abst = (arr('tp'), arr('fp'), arr('fn'), arr('n_true'), arr('n_pred'),
                                                  arr('n_abstained'))
            if int(n_true.sum()) != int(g[0]['n_events_used']) or int(n_pred.sum() + n_abst.sum()) != int(
                    n_true.sum()):
                raise ValueError('event count mismatch for {} / {} in {}'.format(s, el, counts_path))
            prec, rec, f1 = class_scores(tp, fp, fn)
            row = OrderedDict((k, g[0][k]) for k in head[:10])
            row.update([('n_abstained', int(n_abst.sum())), ('abstention_rate', abstention_rate(n_abst, n_true)),
                        ('score', f1_from_counts(tp, fp, fn, binary=True))])
            for i, l in enumerate(labels):
                row.update([('n_{}'.format(l), int(n_true[i])), ('npred_{}'.format(l), int(n_pred[i])),
                            ('prec_{}'.format(l), prec[i]), ('rec_{}'.format(l), rec[i]),
                            ('f1_{}'.format(l), f1[i])])
            rows.append([row[c] for c in cols])
    path = os.path.join(out, 'scores.csv')
    save_csv(path, cols, rows)
    print('scores: {} rows from {} ok atoms -> {}'.format(len(rows), n_atoms, path))


# ### Eval ###########################################################################################################

def sample_info():
    """{sample: (donor_id, test split)} of all imstat_nk samples."""
    meta = dict((r['sample'], r['donor_id']) for r in load_meta_samples(DATASET))
    out = {}
    for split in outer_splits(REF_DATASET):
        for s in load_split(REF_DATASET, 'split_{}'.format(split))['test']:
            out[s] = (meta[s], split)
    return out


def write_label_changes(path):
    import pandas as pd
    info = sample_info()
    rows = []
    for r in load_meta_samples(DATASET):
        s = r['sample']
        _, yd = load_nk(s)
        old, new = yd['old'] == 1, yd['new'] == 1
        n, n_old, n_new = len(old), int(old.sum()), int(new.sum())
        lost, gained = int(np.sum(old & ~new)), int(np.sum(~old & new))
        rows.append(OrderedDict([
            ('sample', s), ('donor_id', info[s][0]), ('split', info[s][1]), ('lysis', r['lysis']),
            ('n_events', n), ('n_nk_old', n_old), ('n_nk_new', n_new),
            ('frac_nk_old', n_old / float(n)), ('frac_nk_new', n_new / float(n)),
            ('n_lost', lost), ('n_gained', gained), ('n_changed', lost + gained),
            ('frac_changed', (lost + gained) / float(n)),
            ('frac_lost_of_old_nk', lost / float(n_old) if n_old else np.nan),
            ('frac_gained_of_old_nk', gained / float(n_old) if n_old else np.nan),
            ('frac_changed_of_old_nk', (lost + gained) / float(n_old) if n_old else np.nan),
        ]))
    t = pd.DataFrame(rows)
    save_csv(path, list(t.columns), t.values.tolist())
    print('label changes: {} samples, {} of {} old NK events changed -> {}'.format(
        len(t), int(t['n_changed'].sum()), int(t['n_nk_old'].sum()), path))


def seed_means(scores):
    """Long table method x metric x condition x sample: seed mean (NaN-skipping) and number of seeds predicted."""
    import pandas as pd
    sc = scores.copy()
    sc['f1_macro'] = sc[['f1_0', 'f1_1']].mean(axis=1, skipna=True)
    for m in ('prec', 'rec', 'f1'):
        sc[m] = sc[m + '_1']
    cond = dict(((tr, ev), c) for c, (tr, ev) in CONDITIONS.items())
    sc['condition'] = [cond[(tr, ev)] for tr, ev in zip(sc['train_labels'], sc['eval_labels'])]
    out = []
    for metric in EVAL_METRICS:
        g = sc.groupby(['method', 'condition', 'sample'])
        t = pd.DataFrame({'value': g[metric].mean(), 'n_seeds': g.size()}).reset_index()
        t.insert(1, 'metric', metric)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def write_deltas(out, path_deltas, path_summary):
    import pandas as pd
    scores = pd.read_csv(os.path.join(out, 'scores.csv'))
    means = seed_means(scores)
    info = sample_info()
    donors = sorted(set(d for d, _ in info.values()))
    rng = np.random.default_rng(derive_seed('nk_refinement_eval', 'bootstrap'))
    idx = rng.integers(0, len(donors), size=(N_BOOT, len(donors)))
    counts = np.zeros((N_BOOT, len(donors)))  # How often each donor is drawn per resample (shared by all rows)
    np.add.at(counts, (np.repeat(np.arange(N_BOOT), len(donors)), idx.ravel()), 1)
    q = [100 * (1 - CI_LEVEL) / 2, 100 * (1 + CI_LEVEL) / 2]

    rows, summary = [], []
    for (method, metric), g in means.groupby(['method', 'metric'], sort=False):
        wide = g.pivot(index='sample', columns='condition', values='value')
        n_seeds = g.pivot(index='sample', columns='condition', values='n_seeds')
        for a, b, meaning, primary in COMPARISONS:
            if a not in wide or b not in wide:
                continue
            ns = n_seeds[[a, b]].rename(columns={a: a + '_n', b: b + '_n'})
            both = pd.concat([wide[[a, b]], ns], axis=1).dropna(subset=[a + '_n', b + '_n'])
            t = pd.DataFrame(OrderedDict([
                ('method', method), ('metric', metric), ('comparison', '{}-{}'.format(a, b)), ('cond_a', a),
                ('cond_b', b), ('meaning', meaning), ('primary', primary), ('sample', both.index),
                ('donor_id', [info[s][0] for s in both.index]), ('split', [info[s][1] for s in both.index]),
                ('value_a', both[a].to_numpy()), ('value_b', both[b].to_numpy()),
                ('n_seeds_a', both[a + '_n'].astype(int).to_numpy()),
                ('n_seeds_b', both[b + '_n'].astype(int).to_numpy()),
                ('delta', (both[a] - both[b]).to_numpy())]))
            rows.append(t)

            v = t.dropna(subset=['delta'])
            d = v['delta'].to_numpy()
            st = OrderedDict([('method', method), ('metric', metric), ('comparison', '{}-{}'.format(a, b)),
                              ('cond_a', a), ('cond_b', b), ('meaning', meaning), ('primary', primary),
                              ('n_samples', len(d)), ('n_donors', v['donor_id'].nunique()),
                              ('n_samples_total', len(t))])
            if len(d) >= 2:
                di = np.array([donors.index(x) for x in v['donor_id']])
                sums = np.bincount(di, weights=d, minlength=len(donors))
                ns = np.bincount(di, minlength=len(donors)).astype(float)
                with np.errstate(invalid='ignore', divide='ignore'):
                    boot = (counts @ sums) / (counts @ ns)
                lo, hi = np.nanpercentile(boot, q)
                q1, med, q3 = np.percentile(d, [25, 50, 75])
                st.update([('mean_a', v['value_a'].mean()), ('sd_a', v['value_a'].std(ddof=1)),
                           ('mean_b', v['value_b'].mean()), ('sd_b', v['value_b'].std(ddof=1)),
                           ('mean_delta', d.mean()), ('sd_delta', d.std(ddof=1)), ('median_delta', med),
                           ('q1_delta', q1), ('q3_delta', q3), ('ci_low', lo), ('ci_high', hi),
                           ('n_pos', int(np.sum(d > 0))), ('n_neg', int(np.sum(d < 0))),
                           ('n_zero', int(np.sum(d == 0)))])
            summary.append(st)
    t = pd.concat(rows, ignore_index=True)
    save_csv(path_deltas, list(t.columns), t.values.tolist())
    s = pd.DataFrame(summary)
    save_csv(path_summary, list(s.columns), s.values.tolist())
    print('deltas: {} rows -> {}'.format(len(t), path_deltas))
    print('summary: {} rows -> {}'.format(len(s), path_summary))


def run_eval(out):
    write_scores(out)  # Always rewritten: the run may still be going
    path = os.path.join(out, 'label_changes.csv')
    if OVERWRITE or not os.path.exists(path):
        write_label_changes(path)
    write_deltas(out, os.path.join(out, 'deltas.csv'), os.path.join(out, 'delta_summary.csv'))


# ### Main #############################################################################################################

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command')
    for cmd in ('run', 'status', 'scores', 'eval'):
        p = sub.add_parser(cmd)
        p.add_argument('--out', default=OUT, help='output root (default results/nk_refinement)')
        if cmd == 'run':
            p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
            p.add_argument('--smoke', action='store_true', help='tiny test run (requires --out)')
    args = ap.parse_args()
    if args.command is None:
        ap.error('give a command')
    out = os.path.abspath(args.out)
    if args.command == 'status':
        print_status(out)
        return
    if args.command == 'scores':
        write_scores(out)
        return
    if args.command == 'eval':
        run_eval(out)
        return
    if args.smoke and out == os.path.abspath(OUT):
        raise SystemExit('--smoke requires --out with a directory other than {}'.format(OUT))
    for m, tl, sp, sd in atoms(args.methods, smoke=args.smoke):
        run_atom(m, tl, sp, sd, out, smoke=args.smoke)


if __name__ == '__main__':
    main()
