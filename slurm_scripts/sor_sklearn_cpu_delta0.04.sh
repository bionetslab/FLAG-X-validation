#!/bin/bash -l
# Sample order robustness (PLAN.md step 9, sample_order_robustness.py), array sklearn_cpu, margin delta = 0.04
# (minimal cell of the minimal_configs.json block 0.04; outputs results/sample_order_robustness/delta_0.04/).
# One array task = method x dataset x scheme x outer split x block of trials (TRIALS_PER_TASK atoms), run one after
# the other; finished atoms are skipped, so unfinished tasks are simply resubmitted.
# First, run once (all arrays):
#   python sample_order_robustness.py manifest --delta 0.04       # manifests + log directories; prints the task counts
# Then, submit from the repo root (see slurm_scripts/README.md):
#   sbatch slurm_scripts/sor_sklearn_cpu_delta0.04.sh       # whole array (--array below)
# Resubmission of unfinished tasks (--array on the command line overrides the default):
#   python sample_order_robustness.py missing sklearn_cpu --delta 0.04
# --constraint=icx: Gold 6326 (Ice Lake) nodes only, one CPU type for all atoms (as step 8).
# --time: worst-case task 3.9 h (10 x the slowest step-8 atom at the 0.04 minimal cell: HGB BLAST110 P1); a task killed by
# the limit continues at its open atom when resubmitted
# --array: 1900 tasks (TRIALS_PER_TASK = 10, N_TRIALS = 100); check against the manifest output
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint=icx
#SBATCH --time=06:00:00
#SBATCH --array=0-1899
#SBATCH --job-name=sor_d0.04_sklearn_cpu
#SBATCH --output=results/sample_order_robustness/delta_0.04/logs/sor_sklearn_cpu/%A_%a.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate fx_sklearn

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"

python sample_order_robustness.py run sklearn_cpu "$SLURM_ARRAY_TASK_ID" --delta 0.04
