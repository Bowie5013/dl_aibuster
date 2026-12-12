# Sourced by every .slurm file: same software stack for every job.
# One-time setup on a LOGIN node (with these modules loaded):
#   python -m pip install --user -r requirements-cluster.txt
module purge
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
module load matplotlib/3.10.3-gfbf-2025a
module load tqdm/4.67.1-GCCcore-14.2.0
# Optional, only if 'module spider FFmpeg' lists a version built for this toolchain:
# module load FFmpeg/<version>
# EXTRA_CONFIG adds a model preset on top, e.g. EXTRA_CONFIG=config/ast.toml sbatch ...
export AIMUSIC_CONFIG="config/wice.toml${EXTRA_CONFIG:+,$EXTRA_CONFIG}"
export PYTHONUNBUFFERED=1
python -c "import torch, sklearn, soundfile, pandas; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
