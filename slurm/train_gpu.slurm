#!/bin/bash -l
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --job-name=dl_aibuster_train
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
#
# Full training on one protocol, or on every protocol as a job array.
#   one protocol:   sbatch --export=ALL,PROTOCOL=in_domain,MODEL=small_cnn slurm/train_gpu.slurm
#   all protocols:  ls $VSC_SCRATCH/dl_aibuster/processed/splits > slurm/protocols.txt
#                   sbatch --array=0-$(( $(wc -l < slurm/protocols.txt) - 1 )) slurm/train_gpu.slurm
# Seeds and config overrides (environment variables, exported by sbatch's default --export=ALL):
#   SEED=1 TAG=lr3e-4 SETS="train.lr=3e-4 train.patience=10" sbatch --array=0-5 slurm/train_gpu.slurm
#   -> 06_train.py ... --set project.seed=1 --set train.lr=3e-4 --set train.patience=10 --tag lr3e-4_seed1
#   SETS is space-separated section.key=value pairs; TAG and SEED end up in the run name, so runs
#   with different seeds/settings never overwrite each other's checkpoints.
# Run slurm/quickcheck_gpu_debug.slurm once first. Measured: ~64 s/epoch on an A100 with 6 workers,
# data loading bound, runs of 12-24 min. The short --time is on purpose: short jobs get backfilled
# into gaps in the queue far sooner (40 epochs x ~100 s worst case still fits in 1h30).
# Not on P100: the gpu_p100 software stack only has PyTorch 1.12 / Python 3.9 (no tomllib,
# no torch.amp.GradScaler), and PyTorch 2.8+ CUDA 12.8 builds no longer support Pascal GPUs.
# DataLoader workers follow --cpus-per-task (asking more CPUs = faster loading); SETS can override.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/modules.sh
MODEL="${MODEL:-small_cnn}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && -z "${PROTOCOL:-}" ]]; then
    PROTOCOL=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" slurm/protocols.txt)
fi
PROTOCOL="${PROTOCOL:-in_domain}"

EXTRA=(--set "runtime.num_workers=${SLURM_CPUS_PER_TASK:-4}")
for kv in ${SETS:-}; do EXTRA+=(--set "$kv"); done
RUN_TAG="${TAG:-}"
if [[ -n "${SEED:-}" ]]; then
    EXTRA+=(--set "project.seed=$SEED")
    RUN_TAG="${RUN_TAG:+${RUN_TAG}_}seed$SEED"
fi
[[ -n "$RUN_TAG" ]] && EXTRA+=(--tag "$RUN_TAG")

echo "model $MODEL | protocol $PROTOCOL | extra: ${EXTRA[*]:-none}"
python 06_train.py --full --model "$MODEL" --protocol "$PROTOCOL" "${EXTRA[@]}"
