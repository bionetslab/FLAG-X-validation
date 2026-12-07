"""
Evaluation tables of the local benchmark (PLAN.md step 9, local training; benchmark_local.py): exactly the tables of
the main benchmark, computed by benchmark_eval.py on the local atoms. Comparisons with the full-data benchmark are not
part of this step (covered by the training data requirements and sample order runs); anything else is derived from
these tables when needed.

Env: fx_plot (pandas).

Usage:
    python benchmark_local_eval.py [--in DIR] [--out DIR]
        --in: benchmark_local.py output root (default results/benchmark_local)
        --out: output directory (default results/benchmark_local_eval)

Outputs: as benchmark_eval.py (see its docstring for all columns): atoms.csv, scores/<dataset>.csv, failures.csv,
populations/<dataset>.csv, population_agreement.csv, fold_seed_scores.csv, fold_seed_variability.csv,
pairwise_deltas.csv, resources.csv. Differences that follow from the local run:
    - method = the benchmark_local.py method (rf, hgb, mlp_cpu, mlp_gpu, som); atoms.csv also has the manifest columns
      runner, n_samples, n_events, cell_source, stable (minimal cell of the atom); train_downsampling is empty (null).
    - pairwise_deltas.csv: all pairs of the local methods, incl. mlp_cpu vs. mlp_gpu.
    - No SLURM logs: an interrupted atom (status 'started') has failure 'killed_unknown' and no log.
Each part is skipped if its outputs exist (benchmark_eval.OVERWRITE).
"""

import argparse
import os

import config
import benchmark_eval

IN_DIR = os.path.join(config.RESULTS, 'benchmark_local')
OUT_DIR = os.path.join(config.RESULTS, 'benchmark_local_eval')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--in', dest='in_dir', default=IN_DIR, help='benchmark_local output root (default: %(default)s)')
    parser.add_argument('--out', default=OUT_DIR, help='output directory (default: %(default)s)')
    args = parser.parse_args()
    benchmark_eval.main(os.path.abspath(args.in_dir), os.path.abspath(args.out))
