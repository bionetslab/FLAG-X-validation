#!/bin/bash -l
# Sample order robustness (PLAN.md step 9, sample_order_robustness.py), array flagx_gpu, margin delta = 0.04
# (minimal cell of the minimal_configs.json block 0.04; outputs results/sample_order_robustness/delta_0.04/).
# One array task = method x dataset x scheme x outer split x block of trials (TRIALS_PER_TASK atoms), run one after
# the other; finished atoms are skipped, so unfinished tasks are simply resubmitted.
# First, run once (all arrays):
#   python sample_order_robustness.py manifest --delta 0.04       # manifests + log directories; prints the task counts
# Then, submit from the repo root on tinyx (see slurm_scripts/README.md):
#   sbatch.tinygpu slurm_scripts/sor_flagx_gpu_delta0.04.sh       # whole array (--array below)
# Resubmission of unfinished tasks (--array on the command line overrides the default):
#   python sample_order_robustness.py missing flagx_gpu --delta 0.04
# Any GPU of the partitions work (RTX 2080 Ti / RTX 3080) and v100 (timings are not evaluated in this step; the GPU
# type is recorded per atom); the methods use 4 threads, as on Woody.
# --time: worst-case task 6.1 h (10 x the slowest step-8 atom at the 0.04 minimal cell: MLP BLAST110 P1); a task killed by
# the limit continues at its open atom when resubmitted
# --array: 950 tasks (TRIALS_PER_TASK = 10, N_TRIALS = 100); check against the manifest output
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --partition=work,v100
#SBATCH --time=08:00:00
#SBATCH --array=0-949
#SBATCH --job-name=sor_d0.04_flagx_gpu
#SBATCH --output=results/sample_order_robustness/delta_0.04/logs/sor_flagx_gpu/%A_%a.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate fx_flagx_gpu

export SLURM_CPUS_PER_TASK=4  # Threads used by the methods (n_threads() reads it), as on Woody
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"

python sample_order_robustness.py run flagx_gpu "$SLURM_ARRAY_TASK_ID" --delta 0.04
