#!/bin/bash -l
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=interactive
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --gres=gpu:a100_80gb_pcie_1g.10gb:1
#SBATCH --mem=32G
#SBATCH --time=09:00:00
#SBATCH --job-name=dl_aibuster_seq
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
#
# All protocols of ONE seed, one after another, then their evaluation: ONE job.
# For the interactive partition, which allows a single job per user (so no job array
# and no separate evaluation job). The GPU is a 1/7 A100 slice (10 GB): plenty for SmallCNN.
#   SEED=0 TAG=lr3e-4 SETS="train.lr=3e-4 train.patience=10" sbatch slurm/train_interactive_seq.slurm
# Close your dashboard/tunnel session first and submit from a login shell: that session
# counts as your one interactive job. Progress: tail -f slurm/logs/dl_aibuster_seq_<jobid>.out
# Or inside a dashboard session WITH a GPU slice (8 cores, enough hours), from the repo folder:
#   SEED=0 TAG=lr3e-4 SETS="..." nohup bash slurm/train_interactive_seq.slurm > slurm/logs/seq_seed0.log 2>&1 &
# nohup keeps it running when you close the browser; deleting the session in the dashboard stops it.

set -uo pipefail   # no -e: one failed protocol must not stop the others
# Started by hand inside a dashboard session, SLURM_SUBMIT_DIR is the session's folder, not the repo.
[[ -f slurm/protocols.txt ]] || cd "${SLURM_SUBMIT_DIR:?run this from the dl_aibuster folder}"
source slurm/modules.sh
MODEL="${MODEL:-small_cnn}"
SEED="${SEED:-0}"
RUN_TAG="${TAG:+${TAG}_}seed$SEED"
EXTRA=(--set "runtime.num_workers=${SLURM_CPUS_PER_TASK:-8}" --set "project.seed=$SEED")
for kv in ${SETS:-}; do EXTRA+=(--set "$kv"); done

failed=()
while read -r PROTOCOL; do
    [[ -z "$PROTOCOL" ]] && continue
    echo "=== $(date +%H:%M) | $MODEL | $PROTOCOL | $RUN_TAG ==="
    python 06_train.py --full --model "$MODEL" --protocol "$PROTOCOL" "${EXTRA[@]}" --tag "$RUN_TAG" \
        || failed+=("$PROTOCOL")
done < slurm/protocols.txt

echo "=== $(date +%H:%M) | evaluation of *$RUN_TAG ==="
python 08_evaluate.py --model "$MODEL" --bootstrap 1000 --runs "*$RUN_TAG" --name "$RUN_TAG" \
    --set "runtime.num_workers=${SLURM_CPUS_PER_TASK:-8}"
echo "=== $(date +%H:%M) | done | failed protocols: ${failed[*]:-none} ==="
