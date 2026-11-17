#!/bin/bash -l
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --job-name=dl_aibuster_tune
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
#
# One hyperparameter trial per array task, validation split of tune.protocol only.
#   python 07_tune_hyperparameters.py --list       (login node: prints N and writes trials.csv)
#   sbatch slurm/preprocess_cpu.slurm ... then, once:  python 07_tune_hyperparameters.py --prepare  (CPU job)
#   sbatch --array=0-$((N-1))%6 slurm/tune_array.slurm     (%6 = at most 6 GPUs at a time: be fair)
#   python 07_tune_hyperparameters.py --summarize

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/modules.sh
python 07_tune_hyperparameters.py --trial-id "$SLURM_ARRAY_TASK_ID"
