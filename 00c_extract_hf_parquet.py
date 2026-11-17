"""
Step 00c - Extract audio from Hugging Face parquet files (e.g. SleepyJesse/ai_music_large)
into normal audio files + a manifest.csv that datasets.index_manifest reads.

The schema of that dataset is not documented (see docs/dataset_audit.md), so first:
  python 00c_extract_hf_parquet.py --src $VSC_SCRATCH/dl_aibuster/raw/ai_music_large_hf --schema
then, with the column names you saw:
  python 00c_extract_hf_parquet.py --src ... --out $VSC_SCRATCH/dl_aibuster/raw/ai_music_large \
      --label-col label --label-map "ai=1,human=0" [--source-col source] [--id-col id]

Audio column: a struct with 'bytes' (+ optional 'path'), detected automatically.
File type from the magic bytes (RIFF/fLaC/OggS/ID3 or MPEG sync). Without --id-col the
track id is the sha1 of the audio bytes (removes exact duplicates only).
Needs pyarrow (python -m pip install --user pyarrow). Run on a login node or CPU job.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd


def sniff_ext(b: bytes) -> str:
    if b[:4] == b"RIFF":
        return ".wav"
    if b[:4] == b"fLaC":
        return ".flac"
    if b[:4] == b"OggS":
        return ".ogg"
    if b[:3] == b"ID3" or (len(b) > 1 and b[0] == 0xFF and (b[1] & 0xE0) == 0xE0):
        return ".mp3"
    return ".bin"


def find_audio_col(schema) -> str:
    import pyarrow as pa
    for field in schema:
        if pa.types.is_struct(field.type) and "bytes" in [f.name for f in field.type]:
            return field.name
    raise SystemExit(f"no struct column with a 'bytes' field; schema:\n{schema}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--schema", action="store_true", help="print schema + a few rows and stop")
    p.add_argument("--audio-col", default=None)
    p.add_argument("--label-col", default=None)
    p.add_argument("--label-map", default="", help='e.g. "ai=1,human=0,fake=1,real=0"')
    p.add_argument("--source-col", default=None, help="column with the generator/source name")
    p.add_argument("--id-col", default=None)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    import pyarrow.parquet as pq

    files = sorted(args.src.rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {args.src}")
    schema = pq.ParquetFile(files[0]).schema_arrow
    audio_col = args.audio_col or find_audio_col(schema)
    if args.schema:
        print(f"{len(files)} parquet files, {sum(pq.ParquetFile(f).metadata.num_rows for f in files)} rows")
        print(schema)
        other = [c for c in schema.names if c != audio_col]
        if other:
            print(pq.read_table(files[0], columns=other).slice(0, 5).to_pandas())
        return
    if not args.out or not args.label_col:
        raise SystemExit("--out and --label-col are required (run --schema first)")
    lmap = dict(kv.split("=") for kv in args.label_map.split(",") if kv)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, n = [], 0
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=64):
            d = batch.to_pydict()
            for i, a in enumerate(d[audio_col]):
                raw = a["bytes"]
                label_raw = str(d[args.label_col][i])
                label = int(lmap.get(label_raw, label_raw))
                tid = str(d[args.id_col][i]) if args.id_col else hashlib.sha1(raw).hexdigest()[:16]
                gen = str(d[args.source_col][i]) if args.source_col else ("human" if label == 0 else "unknown_ai")
                if label == 0:
                    gen = "human"
                rel = Path(gen) / f"{tid}{sniff_ext(raw)}"
                (args.out / rel).parent.mkdir(parents=True, exist_ok=True)
                (args.out / rel).write_bytes(raw)
                rows.append({"path": str(rel), "label": label, "generator": gen, "track_id": tid})
                n += 1
                if args.limit and n >= args.limit:
                    break
            if args.limit and n >= args.limit:
                break
        if args.limit and n >= args.limit:
            break
    m = pd.DataFrame(rows)
    dup = m["track_id"].duplicated()
    if dup.any():
        print(f"WARNING: {int(dup.sum())} duplicate ids (identical audio?) dropped")
        m = m[~dup]
    m.to_csv(args.out / "manifest.csv", index=False)
    print(m.groupby(["label", "generator"]).size().to_string())
    print(f"Saved {len(m)} files + {args.out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
