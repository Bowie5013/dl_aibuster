#!/bin/bash
# Step 00 - Get the datasets and weights onto wICE.
#
# Compute nodes may have no internet: run every download on a LOGIN node (or the
# OnDemand shell), never inside a Slurm job. Large data goes to $VSC_SCRATCH (fast,
# NOT backed up), code + small outputs to $VSC_DATA.
#
# Usage (on a login node, from the repo folder):
#   bash 00_download_and_upload.sh layout          # create the directory layout
#   bash 00_download_and_upload.sh weights         # ResNet18 weights (course copy, else download)
#   bash 00_download_and_upload.sh fakemusiccaps   # 12.9 GB zip from Zenodo + md5 check + unzip
#   bash 00_download_and_upload.sh fma_small       # 7.2 GiB + sha1 check + unzip
#   bash 00_download_and_upload.sh song_describer  # 3.3 GB
#   bash 00_download_and_upload.sh musiccaps_csv   # captions/ids only (audio is NOT distributed)
#   bash 00_download_and_upload.sh ai_music_large  # ~73 GB parquet from Hugging Face (check quota first!)
#   bash 00_download_and_upload.sh checksums DIR   # write DIR/checksums.sha256
#   bash 00_download_and_upload.sh verify DIR      # sha256sum -c after a copy/upload
#
# From your laptop (local files -> cluster), any of:
#   rsync -avP --partial data_local/FakeMusicCaps/ vscXXXXX@login.hpc.kuleuven.be:/scratch/leuven/XXX/vscXXXXX/dl_aibuster/raw/FakeMusicCaps/
#     (host name: check the VSC docs / lab 0 guide; use your own VSC id and $VSC_SCRATCH path)
#   FileZilla: SFTP to the same host with your VSC key; drag folders into $VSC_SCRATCH/dl_aibuster/raw
#   OnDemand (https://ondemand.hpc.kuleuven.be/): Files -> $VSC_SCRATCH -> Upload (fine for small files only)
# Upload zips, not 30k loose files, then unzip on the cluster; run 'verify' afterwards.
#
# Directory layout (matches config/wice.toml):
#   $VSC_DATA/dl_aibuster/            this repo (code, configs, docs)
#   $VSC_DATA/dl_aibuster/weights/    resnet18-f37072fd.pth
#   $VSC_DATA/dl_aibuster/artifacts/  models, histories, results   (backed up)
#   $VSC_DATA/dl_aibuster/plots/
#   $VSC_SCRATCH/dl_aibuster/raw/     FakeMusicCaps/ fma_small/ fma_metadata/ song_describer/ MusicCaps_human/ ai_music_large/
#   $VSC_SCRATCH/dl_aibuster/downloads/   zips (delete after verify + unzip)
#   $VSC_SCRATCH/dl_aibuster/processed/   metadata.csv, features/<tag>/shard_*.npy, splits/
# Copy final models/results from scratch to $VSC_DATA: scratch is cleaned after some time.

set -euo pipefail

RAW="${VSC_SCRATCH:?run on the cluster (VSC_SCRATCH unset)}/dl_aibuster/raw"
DL="$VSC_SCRATCH/dl_aibuster/downloads"
WEIGHTS="$VSC_DATA/dl_aibuster/weights"

need_space() {  # need_space GB
    local free
    free=$(df -BG --output=avail "$VSC_SCRATCH" | tail -1 | tr -dc 0-9)
    if (( free < $1 )); then echo "Only ${free} GB free on \$VSC_SCRATCH, need ~$1 GB" >&2; exit 1; fi
    echo "free on scratch: ${free} GB"
}

case "${1:-help}" in
layout)
    mkdir -p "$RAW" "$DL" "$WEIGHTS" "$VSC_SCRATCH/dl_aibuster/processed" "$VSC_DATA/dl_aibuster/artifacts" "$VSC_DATA/dl_aibuster/plots"
    echo "created layout under $VSC_SCRATCH/dl_aibuster and $VSC_DATA/dl_aibuster"
    ;;
weights)
    mkdir -p "$WEIGHTS"
    SRC=/staging/leuven/stg_00220/Labs/Lab2/Pretrained/hub/checkpoints/resnet18-f37072fd.pth
    if [[ -f "$SRC" ]]; then cp -v "$SRC" "$WEIGHTS/"; else
        wget -O "$WEIGHTS/resnet18-f37072fd.pth" https://download.pytorch.org/models/resnet18-f37072fd.pth
    fi
    # torchvision embeds the first 8 hex digits of the sha256 in the file name
    sha256sum "$WEIGHTS/resnet18-f37072fd.pth" | grep -q '^f37072fd' && echo "sha256 prefix OK (f37072fd)"
    ;;
fakemusiccaps)
    need_space 30
    mkdir -p "$DL" "$RAW"
    wget -c -O "$DL/FakeMusicCaps.zip" "https://zenodo.org/records/15063698/files/FakeMusicCaps.zip?download=1"
    echo "db418dc95ab7dc378a55f29d6021fd66  $DL/FakeMusicCaps.zip" | md5sum -c -
    unzip -q -n "$DL/FakeMusicCaps.zip" -d "$RAW"
    echo "Now: ls $RAW (folder must be named FakeMusicCaps/<generator>/<ytid>.wav, else set [sources].fakemusiccaps)"
    echo "     python 00a_audit_datasets.py --inspect $RAW/FakeMusicCaps --name fakemusiccaps"
    ;;
fma_small)
    need_space 20
    mkdir -p "$DL" "$RAW"
    wget -c -O "$DL/fma_metadata.zip" https://os.unil.cloud.switch.ch/fma/fma_metadata.zip
    wget -c -O "$DL/fma_small.zip" https://os.unil.cloud.switch.ch/fma/fma_small.zip
    echo "f0df49ffe5f2a6008d7dc83c6915b31835dfe733  $DL/fma_metadata.zip" | sha1sum -c -
    echo "ade154f733639d52e35e32f5593efe5be76c6d70  $DL/fma_small.zip" | sha1sum -c -
    unzip -q -n "$DL/fma_metadata.zip" -d "$RAW"
    unzip -q -n "$DL/fma_small.zip" -d "$RAW"   # 7zip if unzip complains (see the FMA README)
    ;;
song_describer)
    need_space 8
    mkdir -p "$RAW/song_describer"
    wget -c -P "$RAW/song_describer" https://zenodo.org/record/10072001/files/song_describer.csv
    wget -c -O "$DL/sdd_audio.zip" https://zenodo.org/record/10072001/files/audio.zip
    echo "2126b8facfe9468cf806c6154e09bbe5  $DL/sdd_audio.zip" | md5sum -c -
    unzip -q -n "$DL/sdd_audio.zip" -d "$RAW/song_describer"
    ;;
musiccaps_csv)
    mkdir -p "$RAW/MusicCaps_meta"
    wget -c -O "$RAW/MusicCaps_meta/musiccaps-public.csv" \
        https://huggingface.co/datasets/google/MusicCaps/resolve/main/musiccaps-public.csv
    echo "MusicCaps ships ids + captions only. The audio has to come from YouTube: check the terms and agree"
    echo "with your coach before doing that. Put clips as $RAW/MusicCaps_human/<ytid>.wav (10 s, start_s..end_s)."
    ;;
ai_music_large)
    need_space 160   # parquet + extracted audio
    python -m pip install --user -q huggingface_hub pyarrow
    python -c "from huggingface_hub import snapshot_download; snapshot_download('SleepyJesse/ai_music_large', \
repo_type='dataset', local_dir='$DL/ai_music_large_hf')"
    python 00c_extract_hf_parquet.py --src "$DL/ai_music_large_hf" --schema
    echo "Read the schema, then run 00c_extract_hf_parquet.py with --out $RAW/ai_music_large --label-col ..."
    ;;
checksums)
    DIR="${2:?usage: checksums DIR}"
    (cd "$DIR" && find . -type f ! -name checksums.sha256 -print0 | sort -z | xargs -0 sha256sum > checksums.sha256)
    echo "wrote $DIR/checksums.sha256 ($(wc -l < "$DIR/checksums.sha256") files)"
    ;;
verify)
    DIR="${2:?usage: verify DIR}"
    (cd "$DIR" && sha256sum --quiet -c checksums.sha256) && echo "all files OK"
    ;;
*)
    sed -n '2,40p' "$0"
    ;;
esac
