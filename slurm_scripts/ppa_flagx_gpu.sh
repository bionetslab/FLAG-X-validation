#!/bin/bash -l
# Preprocessing ablation (PLAN.md step 9, working_notes/preprocessing_ablation_plan.md).
# One array task = one condition = runner x dataset x outer split x transformation; it runs the 3 seeds x 3 scalings
# (9 atoms) on the step-8 minimal cell sequentially. Same resources as step 8 (1 RTX 2080 Ti, 4 threads).
# First, run
#   python preprocessing_ablation.py manifest flagx_gpu     # prints the number of tasks T; --array must be 0-<T-1>
# Then, submit from the repo root on tinyx (see slurm_scripts/README.md):
#   sbatch.tinygpu slurm_scripts/ppa_flagx_gpu.sh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --time=24:00:00
#SBATCH --job-name=ppa_flagx_gpu
#SBATCH --array=0-624
#SBATCH --output=results/preprocessing_ablation/logs/%x/%A_%a.out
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

python preprocessing_ablation.py run flagx_gpu "$SLURM_ARRAY_TASK_ID"
