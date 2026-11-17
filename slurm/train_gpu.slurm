#!/bin/bash -l
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --job-name=dl_aibuster_train
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
#
# Full training on one protocol, or on every protocol as a job array.
#   one protocol:   sbatch --export=ALL,PROTOCOL=in_domain,MODEL=small_cnn slurm/train_gpu.slurm
#   all protocols:  ls $VSC_SCRATCH/dl_aibuster/processed/splits > slurm/protocols.txt
#                   sbatch --array=0-$(( $(wc -l < slurm/protocols.txt) - 1 )) slurm/train_gpu.slurm
# Run slurm/quickcheck_gpu_debug.slurm once first. Estimated time: SmallCNN ~0.9 GMAC per 10 s excerpt;
# on an A100 data loading usually dominates: check epoch_time_s in the history after the first job.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/modules.sh
MODEL="${MODEL:-small_cnn}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && -z "${PROTOCOL:-}" ]]; then
    PROTOCOL=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" slurm/protocols.txt)
fi
PROTOCOL="${PROTOCOL:-in_domain}"
echo "model $MODEL | protocol $PROTOCOL"
python 06_train.py --full --model "$MODEL" --protocol "$PROTOCOL"
