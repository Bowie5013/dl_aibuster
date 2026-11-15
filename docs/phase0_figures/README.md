Phase 0 outputs from a fresh clone (`pytest` + `python run_local_baseline.py --synthetic`, 2026-11-15, CPU).
SYNTHETIC data: these figures show that the pipeline and the checks work, not detection performance.
- shortcut_auroc.png: single-feature AUROC raw vs normalized vs normalized+MP3 (warning line 0.8)
- mean_spectrum_raw/norm.png: mean spectrum per class and dataset, before/after normalization
- spectrogram_grid.png: step 09 output (gen1's tonal comb is visible in the AI row)
- split_tables.png, batch_balance.png: steps 04/05
- roc/det_small_cnn_quick.png: step 08 on the quick-check runs
- ../phase0_run_log.txt: full console output incl. PASS/FAIL checks
