#!/bin/bash -l
# Class imbalance ablation (PLAN.md step 9, working_notes/class_imbalance_ablation_plan.md).
# One array task = runner x dataset x outer split; it runs the 3 seeds x all arms (21 atoms, 15 fits) on the step-8
# minimal cell sequentially. Same resources as step 8 (4 cores, Gold 6326 only).
# First, run:
#   python class_imbalance_ablation.py manifest sklearn_cpu     # prints the number of tasks T; --array must be 0-<T-1>
# Then, submit from the repo root (see slurm_scripts/README.md):
#   sbatch slurm_scripts/cia_sklearn_cpu.sh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint=icx
#SBATCH --time=24:00:00
#SBATCH --array=0-99
#SBATCH --job-name=cia_sklearn_cpu
#SBATCH --output=results/class_imbalance_ablation/logs/%x/%A_%a.out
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

python class_imbalance_ablation.py run sklearn_cpu "$SLURM_ARRAY_TASK_ID"
