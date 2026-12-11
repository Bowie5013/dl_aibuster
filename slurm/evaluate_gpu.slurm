#!/bin/bash -l
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=gpu_p100
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --job-name=dl_aibuster_eval
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
#
# Test-set evaluation of every full run of MODEL (all protocols), with 1000 bootstrap resamples.
#   sbatch --export=ALL,MODEL=small_cnn slurm/evaluate_gpu.slurm
# Results land in $VSC_DATA/dl_aibuster/artifacts/results (backed up) and $VSC_DATA/dl_aibuster/plots.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/modules.sh
# Optional: RUNS (glob over run names) and NAME (suffix of the comparison files), e.g.
#   RUNS='*lr3e-4_seed*' NAME=lr3e-4 sbatch slurm/evaluate_gpu.slurm
python 08_evaluate.py --model "${MODEL:-small_cnn}" --bootstrap 1000 --runs "${RUNS:-*}" --name "${NAME:-}" \
    --set "runtime.num_workers=${SLURM_CPUS_PER_TASK:-4}"
