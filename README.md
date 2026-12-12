# Generalizable Detection of AI-Generated Music: CNN pipeline

Binary classification of 10 s clips (human vs AI) with the focus on **unseen generators and unseen
datasets**. Same lab conventions: numbered standalone scripts, shared `common.py`, outputs in
`processed/ artifacts/ plots/`, a CPU quick check before every GPU run.

Everything runs locally on the Phase 0 sample and on wICE; only the config profile changes
(`config/local.toml` vs `config/wice.toml`, chosen with `--config` or `$AIMUSIC_CONFIG`).

## Quick start (laptop, no data needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # optional: CPU wheel
pip install -r requirements.txt
pytest -q                                      # 33 tests: split leakage + model contract
python run_local_baseline.py --synthetic       # whole pipeline on CPU, ~9 min on 2 cores
```

`run_local_baseline` ends with a PASS/FAIL list (outputs exist, train loss decreases, shuffled labels ->
chance). **Its numbers prove the pipeline, not detection performance.**

## Run order

| step | script | what | output |
|---|---|---|---|
| Phase 0 | `00a_audit_datasets.py` | dataset audit table; `--inspect DIR` checks downloaded files | `docs/dataset_audit.md` |
| Phase 0 | `make_local_sample.py [--synthetic]` | ~200 clips/class + metadata CSV | `processed/metadata.csv` |
| Phase 0 | `pytest` | leakage tests (`tests/test_splits.py`), model tests | |
| Phase 0 | `shortcut_audit.py` | cheap-feature AUROCs raw vs normalized, shortcut baseline | `artifacts/shortcut_audit/`, `plots/shortcut_*.png` |
| Phase 0 | `run_local_baseline.py` | all of the below in quick-check mode + sanity checks | |
| 00 | `00_download_and_upload.sh` | login-node downloads, rsync/FileZilla/OnDemand, checksums | `$VSC_SCRATCH/dl_aibuster/raw` |
| 00b/c | `00b_build_index.py`, `00c_extract_hf_parquet.py` | full metadata index; parquet -> audio + manifest | `processed/metadata.csv` |
| 01 | `01_check_environment.py` | modules, packages, GPU, soundfile MP3, ffmpeg, torchvision, weights, paths | `artifacts/environment.json` |
| 02 | `02_explore_data.py` | counts, durations, sample rates, formats, loudness | `artifacts/explore/`, `plots/explore_*.png` |
| 03 | `03_make_spectrograms.py` | normalize -> 10 s excerpts -> log-STFT (torch.stft) -> sharded .npy | `processed/features/<tag>/` |
| 04 | `04_split_and_balance.py` | 3 protocols, track/group-level, train-only balancing + normalizer | `processed/splits/<protocol>/` |
| 05 | `05_inspect_dataloaders.py` | shapes, batches/epoch, class balance per batch | `plots/batch_balance.png` |
| 06 | `06_train.py` | training, restore_best, early stopping, AMP, `--quick`, `--shuffle-labels` | `artifacts/models/`, `histories/`, `plots/curves_*.png` |
| 07 | `07_tune_hyperparameters.py` | `--list / --prepare / --trial-id / --summarize`, validation only | `artifacts/tuning/`, `plots/tuning_summary.png` |
| 08 | `08_evaluate.py` | EER, AUROC, balanced acc (val threshold), confusion, per generator, ROC/DET, bootstrap CIs | `artifacts/results/`, `plots/roc_*.png` |
| 09 | `09_inspect_spectrograms_local.py` | spectrogram grid + clipping/silence/bandwidth flags | `plots/spectrogram_grid.png` |

### On wICE
```bash
cd $VSC_DATA && git clone <repo> dl_aibuster && cd dl_aibuster && mkdir -p slurm/logs
source slurm/modules.sh && python -m pip install --user -r requirements-cluster.txt   # login node, once
bash 00_download_and_upload.sh layout && bash 00_download_and_upload.sh weights
bash 00_download_and_upload.sh fakemusiccaps   # + a human set: fma_small / song_describer
python 01_check_environment.py
sbatch slurm/preprocess_cpu.slurm              # 00b, 02, audit, 03, 04, 05
sbatch slurm/quickcheck_gpu_debug.slurm        # 15 min GPU check
ls $VSC_SCRATCH/dl_aibuster/processed/splits > slurm/protocols.txt
sbatch --array=0-$(( $(wc -l < slurm/protocols.txt) - 1 )) slurm/train_gpu.slurm
sbatch --export=ALL,MODEL=small_cnn slurm/evaluate_gpu.slurm
```
Follow jobs with `squeue --clusters=wice --user=$USER`.

## Design choices (stated once)

- **One normalization chain** (`audio.normalize_waveform`): mono -> 16 kHz -> 7.5 kHz low-pass -> optional MP3
  round-trip -> RMS loudness. 16 kHz because FakeMusicCaps is 16 kHz; anything above 8 kHz in other sources
  would be a pure shortcut.
- **soundfile only** for reading audio, scipy for resampling, `torch.stft` for spectrograms. No torchaudio,
  librosa or ffmpeg is needed; ffmpeg is used only for the optional codec round-trip if soundfile cannot write MP3.
- **Group-level splits**: `group_id` keeps together everything that shares a source: all excerpts of a track,
  and for FakeMusicCaps every generator's clip of one caption plus the human MusicCaps clip (same YouTube id).
  The split functions raise `LeakageError`/`SplitError`; the tests only confirm that.
- **Normalization statistics per protocol**, fitted in step 04 on that protocol's TRAIN excerpts only
  (they depend on the split, so step 03 stores raw dB values).
- **Sharded features**: `(N, F, T)` float16 `.npy` shards + `index.csv`, read with `mmap_mode='r'`. The folder
  name is a hash of all feature settings, so other n_fft/hop values never mix with stale features.
- **Model contract**: `(B, 1, F, T) -> (B, 2)` logits. Every model (SmallCNN, ResNet18, AST) implements this
  and is registered in `model.build_model`; data, training and evaluation code stay unchanged.
- **AST (pretrained Audio Spectrogram Transformer)**: preset `config/ast.toml` on top of the machine profile
  (`--config config/wice.toml,config/ast.toml`, or `EXTRA_CONFIG=config/ast.toml` for Slurm jobs). It
  switches to Kaldi log-mel features (`spectrogram.kind = "fbank"`, tested against the official AST extractor)
  and fine-tuning settings. Once per machine: `python 00d_download_ast.py` on a login node (weights to
  `paths.weights_ast`), then step 03 with the preset; step 04 is not rerun (same excerpt ids). Checkpoints are
  ~350 MB (best) + ~1 GB (`_last.pt` with optimizer state) per run. `train.ast_tiny = true` = random tiny AST
  for CPU code checks.
- **Thresholds come from validation**: balanced accuracy and the confusion matrix on test use the val EER
  threshold; EER/AUROC are threshold-free.
- **Shuffled-label check** permutes train AND val labels (otherwise model selection on true val labels leaks),
  and is compared with untrained networks, the real chance level when inputs differ grossly.

## Known risks

See `PLAN.md` (pitfalls, wICE checklist, timeline) and `docs/dataset_audit.md` (what is verified).
The biggest ones: FakeMusicCaps has no human audio; AI/Human Music Large's schema and class mapping are
undocumented; MuseBench's download location and license were not verifiable; cross-dataset tests shift
generator and human source at the same time.
