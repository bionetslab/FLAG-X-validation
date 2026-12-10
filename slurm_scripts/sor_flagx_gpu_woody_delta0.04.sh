#!/bin/bash -l
# Sample order robustness (PLAN.md step 9, sample_order_robustness.py), array flagx_gpu (MLP) on Woody, CPU only,
# margin delta = 0.04 (outputs results/sample_order_robustness/delta_0.04/).
# Same as sor_flagx_gpu_delta0.04.sh (same env, manifest, atoms, logs), but without GPU: the MLP uses a GPU only a few
# per cent (tiny network, batches built by flagx's DataLoader on the CPU), so the remaining tasks run on Woody.
# torch finds no CUDA there and flagx trains on the CPU; the atom JSON records device 'cpu' (metadata.gpus empty).
# Before: cancel the TinyGPU array of this margin, delete the JSONs of its atoms still 'started' (otherwise they
# restart as attempt 2), then list the unfinished tasks:
#   python sample_order_robustness.py missing flagx_gpu --delta 0.04
# and submit the printed range (it prints the TinyGPU command; take only the range) on the Woody frontend, from the
# repo root:
#   sbatch --array=<range> slurm_scripts/sor_flagx_gpu_woody_delta0.04.sh
# --time: Woody maximum (24 h); no CPU timings of the MLP at the minimal cell exist
# --array: none by default; always the range printed by missing
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint=icx
#SBATCH --time=24:00:00
#SBATCH --job-name=sor_d0.04_flagx_gpu_woody
#SBATCH --output=results/sample_order_robustness/delta_0.04/logs/sor_flagx_gpu/%A_%a.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate fx_flagx_gpu

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$SLURM_SUBMIT_DIR"

python sample_order_robustness.py run flagx_gpu "$SLURM_ARRAY_TASK_ID" --delta 0.04
