"""
Phase 0.5 - One command for the whole local pipeline on CPU:

  sample -> shortcut audit -> spectrograms (03) -> splits (04) -> dataloaders (05)
  -> quick CNN training per protocol (06) -> evaluation (08)
  -> shuffled-label sanity check (06 + 08)

It calls the SAME numbered scripts as the cluster pipeline (as subprocesses, with
the same --config), in quick-check mode. At the end it checks:
  * every expected output file exists (history, plot, checkpoint, metrics, tables)
  * training loss went down in every run
  * the shuffled-label run falls to chance on test (|AUROC - 0.5| <= tolerance)
and exits non-zero if any check fails.

  python run_local_baseline.py --synthetic            # no real data needed
  python run_local_baseline.py                        # uses processed/metadata.csv / [sources]
  python run_local_baseline.py --synthetic --all-protocols

These numbers prove the PIPELINE, not performance.
"""

from __future__ import annotations

import subprocess
import sys
import time

import pandas as pd

from common import PIPELINE_DISCLAIMER, Paths, apply_cli_overrides, base_argparser, load_config, load_json


def run(cmd: list[str], log: list[str]) -> None:
    line = " ".join(cmd)
    print(f"\n>>> {line}", flush=True)
    t0 = time.time()
    proc = subprocess.run([sys.executable] + cmd)
    log.append(f"{time.time() - t0:7.1f} s  {line}")
    if proc.returncode != 0:
        raise SystemExit(f"FAILED ({proc.returncode}): {line}")


def random_init_control(cfg, paths, n_models: int = 5) -> list[float]:
    """Test AUROC of UNTRAINED networks (in_domain, same quick test subset as step 08).

    This is the real 'chance' level for the shuffled-label run: if the classes differ
    grossly in their input statistics, even random features separate them, and a
    shuffled-label model cannot be expected to do better than these.
    """
    import torch

    import metrics
    from common import set_seed
    from model import build_model
    from spectrogram import FeatureStore, Normalizer, normalizer_path
    from training import SpectrogramDataset, load_split_frames, make_loader, predict, subset
    fd = paths.feature_dir(cfg)
    store = FeatureStore(fd)
    test = subset(load_split_frames(paths.splits / "in_domain")["test"], int(cfg.quick.eval_subset), int(cfg.project.seed))
    loader = make_loader(SpectrogramDataset(store, test, Normalizer.load(normalizer_path(fd, "in_domain"))),
                         int(cfg.train.batch_size), False, 0, 0)
    out = []
    for k in range(n_models):
        set_seed(1000 + k)
        y, p, _ = predict(build_model(cfg.train.model, dropout=float(cfg.train.dropout), resnet_mode="full"),
                          loader, torch.device("cpu"))
        out.append(metrics.auroc(y, p))
    return out


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--synthetic", action="store_true", help="build the synthetic sample first")
    p.add_argument("--per-class", type=int, default=200)
    p.add_argument("--skip-sample", action="store_true", help="reuse the existing processed/metadata.csv")
    p.add_argument("--skip-audit", action="store_true")
    p.add_argument("--all-protocols", action="store_true",
                   help="train every protocol from step 04 (default: in_domain, first held-out, first cross)")
    p.add_argument("--chance-tol", type=float, default=0.2)
    p.add_argument("--set", action="append", default=[], help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    paths = Paths(cfg)
    common = ["--config", args.config] + sum((["--set", s] for s in args.set), [])
    log: list[str] = []
    t_start = time.time()

    if not args.skip_sample:
        run(["make_local_sample.py", "--per-class", str(args.per_class)] + (["--synthetic"] if args.synthetic else []) + common, log)
    if not args.skip_audit:
        run(["shortcut_audit.py"] + common, log)
    run(["03_make_spectrograms.py"] + common, log)
    run(["04_split_and_balance.py"] + common, log)
    run(["05_inspect_dataloaders.py", "--max-batches", "4"] + common, log)

    protocols = sorted(d.name for d in paths.splits.iterdir() if d.is_dir())
    if not args.all_protocols:
        pick = ["in_domain"] + [p for p in protocols if p.startswith("gen_heldout__")][:1] \
            + [p for p in protocols if p.startswith("cross__")][:1]
        protocols = [p for p in pick if p in protocols]
    model = cfg.train.model
    for prot in protocols:
        run(["06_train.py", "--quick", "--protocol", prot] + common, log)
    run(["08_evaluate.py", "--quick", "--bootstrap", "100"] + common, log)
    run(["06_train.py", "--quick", "--protocol", "in_domain", "--shuffle-labels"] + common, log)
    run(["08_evaluate.py", "--quick", "--include-shuffled", "--runs", "*shuffled*", "--bootstrap", "0",
         "--name", "sanity"] + common, log)

    # ---------------------------------------------------------------- checks
    checks: list[tuple[str, bool, str]] = []
    for prot in protocols:
        name = f"{model}__{prot}__quick"
        files = [paths.models / f"{name}.pt", paths.models / f"{name}_last.pt", paths.histories / f"{name}.json",
                 paths.plots / f"curves_{name}.png", paths.results / name / "metrics.json",
                 paths.plots / f"confusion_{name}.png"]
        missing = [str(f.relative_to(paths.artifacts.parent)) for f in files if not f.exists()]
        checks.append((f"outputs of {name}", not missing, "missing: " + ", ".join(missing) if missing else "all present"))
        h = load_json(paths.histories / f"{name}.json")
        dec = h["train_loss"][-1] < h["train_loss"][0]
        checks.append((f"train loss decreases ({prot})", dec,
                       f"{h['train_loss'][0]:.3f} -> {h['train_loss'][-1]:.3f}"))
    for f in ("comparison_" + model + "_quick.csv", "comparison_" + model + "_quick.md"):
        checks.append((f, (paths.results / f).exists(), ""))
    for f in ("roc_" + model + "_quick.png", "det_" + model + "_quick.png", "split_tables.png"):
        checks.append((f, (paths.plots / f).exists(), ""))
    shuf = load_json(paths.results / f"{model}__in_domain__quick__shuffled" / "metrics.json")["test"]["excerpt"]
    rand = random_init_control(cfg, paths) if model == "small_cnn" else []
    rand_dev = max([abs(a - 0.5) for a in rand], default=0.0)
    allowed = max(args.chance_tol, rand_dev + 0.1)
    near = abs(shuf["auroc"] - 0.5) <= allowed
    checks.append(("shuffled labels -> chance", near,
                   f"test AUROC {shuf['auroc']:.3f}, allowed 0.5 +/- {allowed:.2f} "
                   f"(untrained networks: {', '.join(f'{a:.2f}' for a in rand)})"))

    comp = pd.read_csv(paths.results / f"comparison_{model}_quick.csv")
    base = load_json(paths.audit / "baseline.json") if (paths.audit / "baseline.json").exists() else {}

    print("\n" + "=" * 78)
    print("PHASE 0 LOCAL BASELINE - SUMMARY")
    print("=" * 78)
    print(PIPELINE_DISCLAIMER)
    print("\nQuick-check test results (CNN, tiny subsets, 3 epochs):")
    print(comp[["protocol", "split", "n_excerpts", "EER", "AUROC", "BalAcc@valthr"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if base:
        print("\nShortcut baseline (logistic regression on cheap features, grouped CV):")
        for stage, b in base.items():
            print(f"  {stage:9s} AUROC {b['auroc']:.3f}  EER {b['eer']:.3f}")
    print(f"\nShuffled-label CNN (in_domain test, train+val labels permuted): AUROC {shuf['auroc']:.3f}, "
          f"EER {shuf['eer']:.3f}, bal.acc@val-thr {shuf['bal_acc@val_thr']:.3f}")
    if rand:
        print(f"Untrained CNNs (chance reference): AUROC {', '.join(f'{a:.2f}' for a in rand)}")
        if rand_dev > 0.25:
            print("  NOTE: even untrained networks separate the classes -> the inputs differ grossly; "
                  "check the shortcut audit (noise floor / spectral shape features).")
    print("\nChecks:")
    for name, ok, info in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {info}")
    print("\nTimings:")
    print("\n".join("  " + line for line in log))
    print(f"  total {time.time() - t_start:.0f} s")
    if not all(ok for _, ok, _ in checks):
        raise SystemExit("Some checks FAILED (see above).")
    print("\nAll checks passed. " + PIPELINE_DISCLAIMER)


if __name__ == "__main__":
    main()
