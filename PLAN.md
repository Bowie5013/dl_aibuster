# PLAN

Written 2026-11-15. Built and tested in a cloud sandbox (Python 3.13, torch 2.15 CPU, 2 cores, no GPU,
no real audio): everything below "verified here" ran; everything cluster-specific is in the checklist.

## Assumptions (defaults taken, change in config/default.toml)

1. Working sample rate 16 kHz mono (FakeMusicCaps' native rate), 10 s non-overlapping excerpts, at most
   3 per track; last excerpt kept only if >= 9 s (zero-padded).
2. Default human partner for FakeMusicCaps: whatever is downloadable first (Song Describer + FMA small);
   MusicCaps real clips only if your coach agrees with fetching them from YouTube.
3. Default features: log-magnitude STFT, n_fft 1024, hop 320 (20 ms), Hann, 80 dB range, per-bin standardization;
   mel is an ablation (`--set spectrogram.kind="mel"`).
4. Default balancing: undersample the TRAIN excerpts; val/test natural ratio.
5. Model selection = lowest validation loss of the protocol being trained; tuning on in_domain validation only.

Open questions (none blocking):
1. Is downloading MusicCaps audio from YouTube acceptable for the course? (decides the best-matched human set)
2. Project GPU syntax: lab 0 uses `--gres=gpu:1`, the lab 4 template `--gres=shard:1 --reservation=deeplearning`.
3. Is the default $VSC_SCRATCH quota (500 GiB) yours, or shared with other courses?

## Verified here

- `pytest -q`: 33 passed. Mutation check: breaking (a) held-out generator removal, (b) group-level splitting,
  (c) train-only balancing each makes the matching tests fail.
- `python run_local_baseline.py --synthetic`: all checks PASS, ~9 min on 2 CPU cores.
- Shortcut audit on the synthetic data: 9 raw shortcuts (sample rate, channels, bit depth, codec, bitrate,
  RMS, LUFS, bandwidth, duration; AUROC 0.83-1.0) disappear after normalization.
- 07 tuning workflow (list -> prepare new n_fft/hop features -> trials -> summarize), 00b index of a
  FakeMusicCaps-like layout (caption groups link 2 generators + human), 00c parquet extraction (WAV+MP3 bytes),
  soundfile MP3 read/write (libsndfile 1.2.2), ResNet18 code path with random weights.

## Must verify on wICE

- [ ] `source slurm/modules.sh` loads without errors; Python version of the bundle (>= 3.11 for tomllib, else `pip install --user tomli`)
- [ ] `python -c "import torchvision"` with the PyTorch-bundle (ResNet18 option)
- [ ] `python -c "import pandas, scipy"` with the modules; otherwise `pip install --user pandas scipy`
- [ ] after `pip install --user -r requirements-cluster.txt`: `01_check_environment.py` reports `soundfile MP3 decode ... read True`
- [ ] `module spider FFmpeg` (optional; only needed if soundfile cannot write MP3 and you want the codec round-trip)
- [ ] ResNet18 weights at `/staging/leuven/stg_00220/Labs/Lab2/Pretrained/hub/checkpoints/resnet18-f37072fd.pth`; sha256 starts with f37072fd
- [ ] CPU partition name (`batch`) and limits for `slurm/preprocess_cpu.slurm`; max walltime of `gpu_a100_debug`
- [ ] GPU request syntax (`--gres=gpu:1` vs `shard:1` + reservation) for project jobs
- [ ] login node can reach zenodo.org, huggingface.co, os.unil.cloud.switch.ch (download speed)
- [ ] scratch quota vs needs: FakeMusicCaps 13 GB + human set 4-10 GB + features ~0.5 MB/excerpt (55k excerpts ~ 28 GB) + AI/Human Music Large 73 GB parquet (+ extracted audio)
- [ ] first GPU run: `epoch_time_s` in the history; if data loading dominates, raise `runtime.num_workers`
- [ ] AMP on A100 (no NaN losses in the quickcheck job)

## (a) Before cluster access, beyond Phase 0 (prioritized)

1. **Real local sample, before 18/11.** Download FakeMusicCaps (12.9 GB) and FMA small (7.2 GiB) or Song
   Describer (3.3 GB) to a laptop, run `00a_audit_datasets.py --inspect` on both, `make_local_sample.py`
   (real mode) and `shortcut_audit.py`. This turns the audit from "unverified" into evidence, and the shortcut
   plots on REAL data are the strongest thing to show at the intermediate discussion.
2. **Inspect the AI/Human Music Large schema** without the full 73 GB: download one parquet file through the
   HF web UI, then `00a --inspect` / `00c --schema`. Decide whether it can serve as a cross-dataset test set.
3. **Find MuseBench's real release** (paper arXiv 2610.20310; anonymous HF account at review time) and its license.
4. **Spectrogram parameter study on the local sample**: n_fft 512/1024/2048, hop 160/320, stft vs mel,
   top_db 60/80, with `09_inspect_spectrograms_local.py` (visual) and quick 06 runs (validation EER).
   Keep the CPU subset small; the point is to remove obviously bad settings before the GPU search.
5. **Report skeleton (5 pages)**: introduction (Echoes cross-dataset EER 30-42%), related work (FakeMusicCaps,
   SONICS, Deezer's autoencoder detector, M6, MuseBench), data + protocols (the audit table), shortcut
   audit, method, results (placeholders = `artifacts/results/comparison_*.md`), discussion, poster feedback.
6. **Poster skeleton (A1)**: problem, protocol diagram (in-domain / held-out generator / cross-dataset),
   shortcut audit before/after (`plots/shortcut_auroc.png`), results as a train-generator x test-generator
   heatmap, CNN vs Transformer.
7. **Transformer preparation** (second model): same `(B,1,F,T) -> (B,2)` contract; if you use pretrained AST
   weights, download them on a login node like the ResNet weights.
8. **Robustness script**: MP3 at 64/128/320 kbps, additive noise, pitch shift, applied to the test set only
   (reuses `audio.codec_roundtrip`); needed if MuseBench's perturbations are not available.

## (b) Pitfalls specific to AI-music detection and cross-generator generalization

1. **Sample rate and bandwidth are the easiest shortcut.** FakeMusicCaps is 16 kHz; human sets are 44.1 kHz
   MP3 (16 kHz low-pass) or YouTube AAC; generators that output 16/24/32 kHz and are upsampled have nothing
   above their native Nyquist. Mitigation: common 16 kHz + low-pass, verified by the audit.
2. **Codec fingerprints below 8 kHz.** Lossy human sources vs lossless float-WAV AI: pre-echo, spectral holes
   and quantization noise survive resampling. Compare the audit with and without the MP3 round-trip.
3. **Mastering and dynamics.** Gain normalization does not equalize compression/limiting (crest factor,
   loudness range); commercial human music is heavily mastered, open-source generators are not.
4. **Caption/prompt leakage.** FakeMusicCaps uses the same caption for 5 generators, and the caption comes from
   a real MusicCaps clip: split by YouTube id (done), or near-identical content crosses splits.
5. **Content mismatch passes as detection.** If AI and human differ in genre, vocals or instrumentation, the
   model learns style, not generation. Match by captions where possible and report per-genre/vocal breakdowns.
6. **Neural-codec artifacts are not "AI-ness".** MusicGen decodes EnCodec tokens; a detector may learn the
   codec. Human music passed through the same codec would be flagged (test it), and re-encoding can remove the cue.
7. **In-domain validation does not predict out-of-domain performance.** Selecting epochs/hyperparameters on
   in-domain validation optimizes the wrong thing; never select on the held-out generator. Consider a second
   held-out generator as validation (leave-two-out) if time allows.
8. **Thresholds do not transfer.** AUROC can look fine while the val threshold is useless on a new generator
   (all clips scored "human"). Report EER/AUROC and balanced accuracy at the val threshold.
9. **Generator shift and dataset shift are confounded** in cross-dataset tests (new generators AND new human
   sources at once); held-out-generator tests on one dataset isolate the generator effect.
10. **Few tracks per generator in test** give wide confidence intervals: bootstrap over tracks (step 08),
    not over excerpts.
11. **Duplicates across datasets**: FMA appears as the human side in several datasets; Suno/Udio tracks get
    re-uploaded. De-duplicate (group_id fma:<id>) before cross-dataset testing.
12. **Shortcut baseline and untrained networks first.** If logistic regression on cheap features, or an
    untrained CNN, already separates the classes, a high CNN score proves nothing.
13. **Licenses**: FakeMusicCaps CC BY-NC; Suno/Udio outputs follow their terms; do not redistribute audio.

## (c) Timeline

| when | milestone | what |
|---|---|---|
| Mon 16/11 | intermediate update | submit: proposal recap, dataset audit, protocols, Phase 0 pipeline (tests, shortcut audit, synthetic baseline) |
| Mon 16 - Tue 17/11 | real local sample | FakeMusicCaps + FMA/SDD on a laptop, `00a --inspect`, real shortcut audit |
| Wed 18/11 | discussion | show: audit table + which protocols are possible, shortcut audit plots (real if ready, else synthetic), leakage tests + mutation check, pipeline diagram; ask the 3 open questions |
| 19 - 25/11 | cluster setup | downloads to scratch, `preprocess_cpu`, GPU quickcheck, first full in-domain SmallCNN, 5 leave-one-generator-out runs on FakeMusicCaps |
| 26/11 - 02/12 | tuning + transfer | 07 array on in_domain validation; ResNet18 frozen vs full; cross-dataset test sets (AI/Human Music Large, MuseBench if available) |
| 03 - 09/12 | final CNN + Transformer | final CNN runs + 08 with 1000 bootstraps; Transformer on the same splits; robustness perturbations |
| 10 - 12/12 | freeze results | no new experiments after 12/12; figures at 300 dpi from `plots/` |
| 13 - 15/12 | poster | A1 poster, print; submit 15/12 |
| 16/12 | presentation | write down every remark (needed for the rebuttal) |
| 17/12 - 03/01 | report | address feedback, finish CNN vs Transformer comparison, 5-page report + rebuttal; holiday buffer |
| 04/01 | report due | |

**Phase 0 results ready for 18/11:** the dataset audit with verified sources and the protocol feasibility
table; the leakage test suite (33 tests + mutation check); the shortcut audit before/after normalization
(synthetic now, real once the local sample exists); the end-to-end pipeline run with the shuffled-label
and untrained-network controls. Present the synthetic CNN numbers only as "the pipeline works", never as results.
