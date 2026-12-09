#!/bin/bash -l
# Sample order robustness (PLAN.md step 9, sample_order_robustness.py), array flagx_cpu, margin delta = 0.02
# (minimal cell of the minimal_configs.json block 0.02; outputs results/sample_order_robustness/delta_0.02/).
# One array task = method x dataset x scheme x outer split x block of trials (TRIALS_PER_TASK atoms), run one after
# the other; finished atoms are skipped, so unfinished tasks are simply resubmitted.
# First, run once (all arrays):
#   python sample_order_robustness.py manifest --delta 0.02       # manifests + log directories; prints the task counts
# Then, submit from the repo root (see slurm_scripts/README.md):
#   sbatch slurm_scripts/sor_flagx_cpu_delta0.02.sh       # whole array (--array below)
# Resubmission of unfinished tasks (--array on the command line overrides the default):
#   python sample_order_robustness.py missing flagx_cpu --delta 0.02
# --constraint=icx: Gold 6326 (Ice Lake) nodes only, one CPU type for all atoms (as step 8).
# --time: worst-case task 9.4 h (10 x the slowest step-8 atom at the minimal cell: SOM BLAST110 P3); a task killed by
# the limit continues at its open atom when resubmitted
# --array: 900 tasks (TRIALS_PER_TASK = 10, N_TRIALS = 100); check against the manifest output
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint=icx
#SBATCH --time=12:00:00
#SBATCH --array=0-899
#SBATCH --job-name=sor_d0.02_flagx_cpu
#SBATCH --output=results/sample_order_robustness/delta_0.02/logs/sor_flagx_cpu/%A_%a.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate fx_flagx_cpu

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"

python sample_order_robustness.py run flagx_cpu "$SLURM_ARRAY_TASK_ID" --delta 0.02
