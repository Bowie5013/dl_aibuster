"""
Step 01 - Check the environment: modules, Python packages, GPU, soundfile/MP3,
ffmpeg, torchvision, ResNet18 weights, dataset paths and free space.

Runs locally and on wICE. On wICE, first:
    module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl matplotlib/3.10.3-gfbf-2025a \
                tqdm/4.67.1-GCCcore-14.2.0
    python -m pip install --user -r requirements-cluster.txt
and check FFmpeg with:  module spider FFmpeg

Prints OK / WARN / FAIL per item and writes artifacts/environment.json.
Exit code 1 if anything needed for the pipeline FAILs.
"""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import sys

from common import Paths, apply_cli_overrides, base_argparser, load_config, print_header, save_json

CLUSTER_MODULES = ["PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl", "matplotlib/3.10.3-gfbf-2025a",
                   "tqdm/4.67.1-GCCcore-14.2.0"]
REQUIRED = ["numpy", "scipy", "pandas", "sklearn", "soundfile", "torch", "matplotlib"]
OPTIONAL = ["torchvision", "tqdm", "pyloudnorm", "pyarrow", "pytest", "seaborn", "PIL"]

results: list[tuple[str, str, str]] = []


def record(status: str, item: str, info: str = "") -> None:
    results.append((status, item, info))
    print(f"[{status:4s}] {item:38s} {info}")


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    print_header(f"Step 01: environment ({cfg['_profile']})")
    record("INFO", "python", f"{sys.version.split()[0]} on {platform.node()} ({platform.system()})")
    if sys.version_info < (3, 11):
        record("WARN", "python >= 3.11", "no tomllib: python -m pip install --user tomli")

    on_cluster = "VSC_DATA" in os.environ
    if on_cluster:
        loaded = os.environ.get("LOADEDMODULES", "").split(":")
        for m in CLUSTER_MODULES:
            record("OK" if m in loaded else "FAIL", f"module {m}", "" if m in loaded else f"module load {m}")
    else:
        record("INFO", "modules", "not on a VSC cluster ($VSC_DATA unset): skipped")

    versions = {}
    for name in REQUIRED + OPTIONAL:
        try:
            mod = importlib.import_module(name)
            versions[name] = getattr(mod, "__version__", "?")
            record("OK", f"import {name}", versions[name])
        except Exception as e:  # noqa: BLE001
            record("FAIL" if name in REQUIRED else "WARN", f"import {name}",
                   f"{type(e).__name__}: python -m pip install --user {'scikit-learn' if name == 'sklearn' else name}")

    try:
        import torch
        cuda = torch.cuda.is_available()
        info = f"torch {torch.__version__}, CUDA build {torch.version.cuda}"
        if cuda:
            info += f", {torch.cuda.device_count()} GPU(s): {torch.cuda.get_device_name(0)}"
            x = torch.randn(256, 256, device="cuda")
            torch.stft(x[0], 64, return_complex=True)  # cuFFT works
        want = cfg.runtime.device
        record("OK" if cuda or want != "cuda" else "WARN", "GPU", info + ("" if cuda else " | no GPU visible "
               "(expected on a login node / tunnel; a gpu_a100 job must see one)"))
        import torchvision
        record("OK", "torchvision in PyTorch bundle", torchvision.__version__)
    except ImportError as e:
        record("FAIL" if "torchvision" not in str(e) else "WARN", "torch / torchvision", str(e))

    import audio as A
    rep = A.check_soundfile_mp3()
    status = "OK" if rep["mp3_read"] else "WARN"
    record(status, "soundfile MP3 decode", f"libsndfile {rep['libsndfile']} | listed {rep['mp3_listed']} "
           f"write {rep['mp3_write']} read {rep['mp3_read']} {rep['error']}")
    if not rep["mp3_read"]:
        print("       -> MP3 sources (FMA, Song Describer, MTG-Jamendo) cannot be read. Fix: convert them ONCE to FLAC "
              "on a machine where it works (or with FFmpeg), or pip install --user a soundfile wheel that bundles "
              "libsndfile >= 1.1 (python -m pip install --user --upgrade soundfile).")
    ff = A.ffmpeg_path()
    record("OK" if ff else "WARN", "ffmpeg (optional)", ff or "not on PATH: on wICE try 'module spider FFmpeg'; "
           "the pipeline works without it")
    codec = cfg.normalization.codec_roundtrip
    if codec != "none" and not (rep["mp3_read"] or ff):
        record("FAIL", "codec round-trip", f"codec_roundtrip='{codec}' but no MP3 encoder available")
    try:
        import pyloudnorm  # noqa: F401
    except ImportError:
        if cfg.normalization.loudness == "lufs":
            record("FAIL", "loudness = lufs", "needs pyloudnorm")

    paths = Paths(cfg)
    w = paths.weights_resnet18
    staging = "/staging/leuven/stg_00220/Labs/Lab2/Pretrained/hub/checkpoints/resnet18-f37072fd.pth"
    record("OK" if w.exists() else "WARN", "ResNet18 weights", str(w) if w.exists() else
           f"missing {w}: cp {staging} {w}  (or see 00_download_and_upload.sh)")
    if on_cluster:
        record("OK" if os.path.exists(staging) else "WARN", "weights on course staging", staging)

    record("OK" if paths.data_root.exists() else "WARN", "data_root", str(paths.data_root))
    for name, rel in cfg.sources.items():
        if name == "manifests":
            continue
        d = paths.data_root / rel
        record("OK" if d.exists() else "INFO", f"source {name}", str(d) + ("" if d.exists() else " (not present)"))
    record("OK" if paths.metadata_csv.exists() else "INFO", "metadata csv", str(paths.metadata_csv))
    for label, d in (("processed", paths.processed), ("artifacts", paths.artifacts)):
        target = d if d.exists() else d.parent
        while not target.exists() and target != target.parent:
            target = target.parent
        free = shutil.disk_usage(target).free / 1e9
        record("OK" if free > 20 else "WARN", f"free space ({label})", f"{free:.0f} GB at {target}")

    save_json({"results": results, "versions": versions, "mp3": rep, "ffmpeg": ff},
              Paths(cfg).ensure().artifacts / "environment.json")
    fails = [r for r in results if r[0] == "FAIL"]
    print(f"\n{len(fails)} FAIL, {sum(r[0] == 'WARN' for r in results)} WARN. Saved artifacts/environment.json")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
