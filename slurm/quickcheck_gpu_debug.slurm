#!/bin/bash -l
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=gpu_p100_debug
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --job-name=dl_aibuster_quick
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
#
# 15-minute GPU check before any long job: CUDA visible, AMP works, a quick run trains and saves.
# (Lab 4's template used --gres=shard:1 and --reservation=deeplearning; lab 0 uses --gres=gpu:1.
#  Use whatever your coach tells you for the project.)

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/modules.sh
nvidia-smi
python 01_check_environment.py || true
python 06_train.py --quick --protocol in_domain
python 08_evaluate.py --quick --runs '*in_domain*' --bootstrap 0
