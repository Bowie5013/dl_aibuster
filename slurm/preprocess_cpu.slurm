#!/bin/bash -l
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=batch
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=dl_aibuster_prep
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err
#
# CPU preprocessing: environment check -> index -> explore -> shortcut audit -> spectrograms -> splits.
# No GPU needed. Submit from the repo root:  mkdir -p slurm/logs && sbatch slurm/preprocess_cpu.slurm
# Set SKIP_INDEX=1 to reuse an existing metadata.csv:  sbatch --export=ALL,SKIP_INDEX=1 slurm/preprocess_cpu.slurm
# Time: ~60k files; reading + resampling dominates (expect 1-3 h; check the .out after the first run).

# FEATURES_ONLY=1: only step 03, for a second feature type on the SAME excerpts and splits (AST):
#   EXTRA_CONFIG=config/ast.toml FEATURES_ONLY=1 sbatch slurm/preprocess_cpu.slurm
# (rerunning 04 there would rebuild the splits that the CNN runs were trained on).

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/modules.sh

if [[ "${FEATURES_ONLY:-0}" == "1" ]]; then
    python 03_make_spectrograms.py
    echo "features done: $(date)"
    exit 0
fi
python 01_check_environment.py || echo "environment check reported FAIL items (see above)"
if [[ "${SKIP_INDEX:-0}" != "1" ]]; then python 00b_build_index.py; fi
python 02_explore_data.py
python shortcut_audit.py
python 03_make_spectrograms.py
python 04_split_and_balance.py
python 05_inspect_dataloaders.py --max-batches 20
echo "preprocessing done: $(date)"
