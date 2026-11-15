"""
Step 00b - Build the full metadata index from every configured source.

Walks [sources] under paths.data_root with the adapters in datasets.py, probes every
file with soundfile (duration, sample rate, channels, format, subtype) and writes
paths.metadata_csv. On wICE run it as a CPU job (slurm/preprocess_cpu.slurm): probing
~60k files on Lustre takes a while.

Output: processed/metadata.csv (+ processed/metadata_unreadable.csv)
Next:   02_explore_data.py, shortcut_audit.py, 03_make_spectrograms.py
"""

from __future__ import annotations

from common import Paths, apply_cli_overrides, base_argparser, load_config, print_header
from datasets import build_index


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--no-probe", action="store_true", help="do not open files (fast listing only)")
    p.add_argument("--set", action="append", help="config override section.key=value")
    args = p.parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args.set)
    paths = Paths(cfg).ensure()
    print_header(f"Step 00b: index {paths.data_root}")
    df = build_index(cfg, paths.data_root, probe=not args.no_probe)
    if df.empty:
        raise SystemExit("nothing found: check [sources] and paths.data_root")
    bad = df["format"].astype(str).str.startswith("UNREADABLE")
    if bad.any():
        df[bad].to_csv(paths.processed / "metadata_unreadable.csv", index=False)
        print(f"WARNING: {int(bad.sum())} unreadable files (MP3 without libsndfile >= 1.1?) -> metadata_unreadable.csv")
    df = df[~bad]
    df.to_csv(paths.metadata_csv, index=False)
    print(df.groupby(["dataset", "generator", "label"]).size().rename("files").to_string())
    print(f"\nSaved {paths.metadata_csv} ({len(df)} files, {df['group_id'].nunique()} groups)")


if __name__ == "__main__":
    main()
