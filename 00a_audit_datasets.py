"""
Step 00a - Dataset audit: the table (docs/dataset_audit.md) and a checklist that
verifies it against the files you actually downloaded.

  python 00a_audit_datasets.py                       # (re)write docs/dataset_audit.md
  python 00a_audit_datasets.py --inspect data_local/FakeMusicCaps --name fakemusiccaps
  python 00a_audit_datasets.py --inspect data_local/ai_music_large --name ai_music_large   # parquet too

A cell is "verified" ONLY with the URL it was checked against (checked 2026-11-15).
Everything else is "unverified" and listed under "Confirm on the files". After you
inspect the files, update AUDIT below and re-run to regenerate the markdown.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from common import ROOT, base_argparser, print_header

V, U = "verified", "unverified"
ZEN_FMC = "https://zenodo.org/records/15063698"
ARX_FMC = "https://arxiv.org/html/2409.10684v2"
HF_FMC = "https://huggingface.co/datasets/DeepFense/FakeMusicCaps/blob/main/README.md"
HF_AIL = "https://huggingface.co/datasets/SleepyJesse/ai_music_large"
ARX_MB = "https://arxiv.org/html/2610.20310"
HF_MC = "https://huggingface.co/api/datasets/google/MusicCaps"
ZEN_SDD = "https://zenodo.org/records/10072001"
GH_FMA = "https://github.com/mdeff/fma"
GH_MTG = "https://github.com/MTG/mtg-jamendo-dataset"

COLUMNS = ["track/song ID (field)", "generator label (field)", "human audio", "AI audio", "license / allowed use",
           "total size", "number of clips", "clip duration", "sample rate", "format / codec", "official splits",
           "perturbations"]

# (value, status, source URL or "")
AUDIT = {
    "FakeMusicCaps (v2)": {
        "track/song ID (field)": ("Y: file stem = MusicCaps YouTube id, e.g. audioldm2/-WvVG0wHcTc.wav (seen in an HF mirror; "
                                  "confirm in the Zenodo zip). Same id under every generator = same caption", V, HF_FMC),
        "generator label (field)": ("Y: generator folder; models = MusicGen-medium, MusicLDM, AudioLDM2-music, "
                                    "Stable Audio Open, Mustango (TTM01-05). Folder names other than 'audioldm2' unverified",
                                    V, ARX_FMC),
        "human audio": ("N (AI only; all 27,605 rows labelled spoof in the mirror). Real MusicCaps audio is NOT included", V, ZEN_FMC),
        "AI audio": ("Y, 27,605 clips from 5 text-to-music models", V, ZEN_FMC),
        "license / allowed use": ("CC BY-NC 4.0 (non-commercial; research use OK). The HF mirror says apache-2.0: "
                                  "follow the original Zenodo record", V, ZEN_FMC),
        "total size": ("12.9 GB zip, md5 db418dc95ab7dc378a55f29d6021fd66", V, ZEN_FMC),
        "number of clips": ("27,605 (~77 h); about 5.5k per generator (from 27,605 / 5, not stated per model)", V, ZEN_FMC),
        "clip duration": ("10 s", V, ZEN_FMC),
        "sample rate": ("16 kHz mono (all outputs converted to mono, resampled to 16 kHz; Stable Audio Open is "
                        "natively 44.1 kHz stereo, Mustango 16 kHz)", V, ARX_FMC),
        "format / codec": ("WAV, 32-bit float", V, ARX_FMC),
        "official splits": ("none shipped as files (paper uses a 320-track test set matched to SunoCaps captions)", U, ""),
        "perturbations": ("none described", U, ""),
    },
    "AI/Human Music Large (SleepyJesse/ai_music_large)": {
        "track/song ID (field)": ("not visible on the card / viewer (viewer fails: TooBigContentError)", U, HF_AIL),
        "generator label (field)": ("no field visible; card lists AI sources SunoCaps 256, Udio 4,872, MusicSet 4,872: "
                                    "recoverable only if a source/path column exists", U, HF_AIL),
        "human audio": ("Y, 10,000 files per the card; source probably benjamin-paine/free-music-archive-full (listed "
                        "as a data source, mapping not stated)", U, HF_AIL),
        "AI audio": ("Y, 10,000 files per the card. RISK: MusicSet (ManzhenWei) may not be AI-generated; if it is "
                     "human music the card's class mapping is wrong", U, HF_AIL),
        "license / allowed use": ("not stated on the card (sources have their own licenses; Udio/Suno outputs: terms "
                                  "of service)", V, HF_AIL),
        "total size": ("73.4 GB (parquet, auto-converted)", V, HF_AIL),
        "number of clips": ("20,000 per the card (viewer estimates ~13.6k rows: CONFLICT, count the parquet rows)", U, HF_AIL),
        "clip duration": ("not stated (full songs likely: Udio/FMA-full)", U, HF_AIL),
        "sample rate": ("not stated", U, HF_AIL),
        "format / codec": ("parquet with embedded audio bytes; inner codec not stated (likely MP3)", U, HF_AIL),
        "official splits": ("one split 'train' only", V, HF_AIL),
        "perturbations": ("none described", U, ""),
    },
    "MuseBench (arXiv 2610.20310)": {
        "track/song ID (field)": ("human sources carry artist/album/release info; field names not given", U, ARX_MB),
        "generator label (field)": ("10 generators: MusicGen, AudioLDM2, Riffusion, MAGNeT, JASCO, Mustango, Stable Audio "
                                    "Open, Lyria RealTime, Suno, Udio (32 s and 130 s variants); label encoding not stated",
                                    V, ARX_MB),
        "human audio": ("Y: 19,903 verified human (9,983 Genius-Lyrics vocal + 9,920 JamendoMaxCaps instrumental) + "
                        "out-of-domain FMA (8,672 tracks before 2010)", V, ARX_MB),
        "AI audio": ("Y, plus human-AI co-created tracks (30 s; generated at 32 kHz, upsampled to 48 kHz)", V, ARX_MB),
        "license / allowed use": ("paper CC BY 4.0; dataset license not stated", U, ARX_MB),
        "total size": ("361,166 tracks, ~5,296 h; GB not stated. Hosted on an anonymous HF account "
                       "(huggingface.co/Anonymousv22222, not reachable from here)", U, ARX_MB),
        "number of clips": ("361,166 tracks (all categories incl. transformed variants)", V, ARX_MB),
        "clip duration": ("variable (Udio 32/130 s, co-created 30 s); detectors use random 10 s excerpts", V, ARX_MB),
        "sample rate": ("48 kHz for co-created; others not stated", U, ARX_MB),
        "format / codec": ("not stated", U, ARX_MB),
        "official splits": ("protocols described: default 70/20/10 and leave-one-model-out (80/20 train/val); "
                            "whether split FILES are shipped is not stated", U, ARX_MB),
        "perturbations": ("Y: MP3 / OGG Vorbis / AAC compression, EQ, pitch/time shift, loudness normalization, "
                          "Gaussian noise, adversarial PGD (surrogates M5, RawNet2)", V, ARX_MB),
    },
}

HUMAN_CANDIDATES = [
    ("MusicCaps (real clips)", "5,521 x 10 s from AudioSet/YouTube; CSV with ytid, start_s, end_s, aspect_list, caption, "
     "author_id, is_balanced_subset, is_audioset_eval. Captions CC BY-SA 4.0; AUDIO NOT DISTRIBUTED, you download it "
     "from YouTube (ToS, missing videos)", HF_MC,
     "Best match (same captions = same genre/description distribution, same 10 s). Bias: YouTube lossy codecs, many "
     "'low quality' recordings, vocals; availability shrinks over time."),
    ("Song Describer Dataset", "706 recordings (95% ~2 min) with 1.1k captions, audio.zip 3.3 GB, CC BY-SA 4.0, "
     "subset of MTG-Jamendo", ZEN_SDD,
     "Captioned, permissive, downloadable. Small; 2-min songs give several excerpts per track (track-level split "
     "needed); Jamendo genre mix (indie/electronic) differs from AudioSet; MP3 source."),
    ("FMA small / large", "small: 8,000 x 30 s, 8 balanced genres, 7.2 GiB; large: 106,574 x 30 s, 93 GiB; MP3; "
     "per-track Creative Commons licenses", GH_FMA,
     "Large and easy. No captions; genres differ from MusicCaps; MP3 encoder fingerprints; many vocal tracks; amateur "
     "mastering. FMA also appears in AI/Human Music Large and MuseBench (out-of-domain): de-duplicate by FMA id."),
    ("MTG-Jamendo (raw_30s)", "55,701 full tracks, 320 kbps MP3, CC licenses, 508 GB (156 GB low quality)", GH_MTG,
     "Many genres with tags; huge download; MP3 source."),
]

SUMMARY = """\
## Written summary

**One-class datasets.** FakeMusicCaps is AI-only (verified). It is only usable as a binary task together
with a matched human set. Recommended: MusicCaps real clips (same captions) if enough YouTube clips can still
be fetched; otherwise Song Describer (captioned, CC) + FMA small for volume. At our 16 kHz working rate the
MP3 16 kHz low-pass of human sources is above Nyquist (8 kHz), so it disappears; codec artifacts below 8 kHz,
loudness, genre and vocals remain possible biases (see shortcut_audit.py).

**Grouping keys.** FakeMusicCaps: group = YouTube id (one caption -> 5 generators + the human MusicCaps clip);
FMA: artist id from tracks.csv; Song Describer / MTG-Jamendo: track id; AI/Human Music Large: unknown until the
parquet schema is inspected (BLOCKING for track-level splits if no id/path column: fall back to a hash of the
audio bytes, which only removes exact duplicates). MuseBench: unknown until downloaded.

**Generator labels.** FakeMusicCaps: folder names (verified models). MuseBench: 10 named generators, encoding
unknown. AI/Human Music Large: no visible field; recoverable only from a source/path column, else only
"AI vs human" (no generator-held-out on this set).

**Which protocols are possible**
| protocol | supported by | status |
|---|---|---|
| (i) in-domain | FakeMusicCaps + matched human set; AI/Human Music Large alone; MuseBench alone | possible (FMC+human as soon as the human set is downloaded) |
| (ii) generator-held-out | FakeMusicCaps (5 generators) + human set; MuseBench (10 generators, if labels are in the files) | possible on FMC; MuseBench to confirm |
| (iii) cross-dataset | train FMC+MusicCaps/SDD/FMA, test AI/Human Music Large (Suno/Udio vs FMA) or MuseBench | possible if both test sets have both classes and readable labels |

**Not possible with what we have:** generator-held-out on AI/Human Music Large without a source column;
robustness per perturbation outside MuseBench; separating "unseen generator" from "unseen dataset" effects in
cross-dataset tests (the test sets differ in both at once: report it as a joint shift); clean cross-dataset
if the same FMA tracks are the human side of two datasets (must be de-duplicated, give them group_id fma:<id>).
"""

CONFIRM = {
    "FakeMusicCaps (v2)": ["zip md5 = db418dc95ab7dc378a55f29d6021fd66", "exact generator folder names and count per folder",
                           "file stems are 11-char YouTube ids and the same ids appear in all 5 folders",
                           "sf.info: 16000 Hz, 1 channel, subtype FLOAT, ~10.0 s",
                           "no human/real folder inside the zip"],
    "AI/Human Music Large (SleepyJesse/ai_music_large)": ["parquet schema (00c_extract_hf_parquet.py --schema)",
                                                         "row count per label (10k/10k vs ~13.6k)",
                                                         "is there a source/generator/path/id column?",
                                                         "what MusicSet is (AI or human) and which side FMA is on",
                                                         "inner codec, sample rate, durations of the audio bytes",
                                                         "license of the repo and its sources"],
    "MuseBench (arXiv 2610.20310)": ["actual download location + license (anonymous HF account at review time)",
                                     "file format, sample rates, metadata fields (track id, generator, category, perturbation)",
                                     "whether split files are shipped", "total size before downloading to $VSC_SCRATCH",
                                     "which human audio is redistributable (Genius-Lyrics audio source?)",
                                     "do not confuse with unrelated 'MuseBench' benchmarks (MLLM arts, MuseAgent scores)"],
}


def write_markdown(path: Path) -> None:
    lines = ["# Dataset audit", "", "Checked online on 2026-11-15. A cell is **verified** only with the source next to it; "
             "everything else is unverified until you inspect the files (`python 00a_audit_datasets.py --inspect ...`).", ""]
    for ds, cells in AUDIT.items():
        lines += [f"## {ds}", "", "| column | value | status | source |", "|---|---|---|---|"]
        for col in COLUMNS:
            v, s, url = cells[col]
            lines.append(f"| {col} | {v} | {s} | {url} |")
        lines += ["", "**Confirm on the files:**"] + [f"- [ ] {c}" for c in CONFIRM[ds]] + [""]
    lines += ["## Candidate human sets (to pair with the AI-only FakeMusicCaps)", "",
              "| dataset | size / license | source | what could still bias the comparison |", "|---|---|---|---|"]
    lines += [f"| {n} | {s} | {u} | {b} |" for n, s, u, b in HUMAN_CANDIDATES]
    lines += ["", SUMMARY]
    path.write_text("\n".join(lines))


YTID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def inspect(root: Path, name: str, probe: int) -> str:
    """Checklist values measured on downloaded files."""
    import pandas as pd
    import soundfile as sf
    out = [f"# Local inspection: {name} ({root})", ""]
    parquet = sorted(root.rglob("*.parquet"))
    if parquet:
        import pyarrow.parquet as pq
        f = pq.ParquetFile(parquet[0])
        rows = sum(pq.ParquetFile(p).metadata.num_rows for p in parquet)
        out += [f"- parquet files: {len(parquet)}, total rows: {rows}", f"- schema of {parquet[0].name}:", "```",
                str(f.schema_arrow), "```", "- next: 00c_extract_hf_parquet.py to write audio files + manifest.csv"]
    audio = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg"})
    if audio:
        folders = Counter(p.parent.name for p in audio)
        stems = Counter(p.stem for p in audio)
        info = []
        for p in audio[:: max(1, len(audio) // probe)][:probe]:
            try:
                i = sf.info(str(p))
                info.append({"sr": i.samplerate, "ch": i.channels, "subtype": i.subtype, "format": i.format,
                             "dur": round(i.duration, 2)})
            except Exception as e:  # noqa: BLE001
                info.append({"sr": None, "ch": None, "subtype": f"ERR {type(e).__name__}", "format": "", "dur": None})
        df = pd.DataFrame(info)
        out += [f"- audio files: {len(audio)}; extensions: {dict(Counter(p.suffix.lower() for p in audio))}",
                f"- folders (candidate generator labels): {dict(folders.most_common(20))}",
                f"- stems that look like YouTube ids: {sum(bool(YTID.match(s)) for s in stems)}/{len(stems)}",
                f"- stems shared across folders (same caption / track in several generators): "
                f"{sum(c > 1 for c in stems.values())}",
                f"- probed {len(df)} files: sample rates {df['sr'].value_counts().to_dict()}, channels "
                f"{df['ch'].value_counts().to_dict()}, subtypes {df['subtype'].value_counts().to_dict()}",
                f"- durations: min {df['dur'].min()} median {df['dur'].median()} max {df['dur'].max()} s"]
    for m in sorted(root.rglob("*.csv"))[:5]:
        head = pd.read_csv(m, nrows=3)
        out += [f"- metadata {m.relative_to(root)}: columns {list(head.columns)}"]
    if not parquet and not audio:
        out.append("- no audio or parquet files found")
    return "\n".join(out) + "\n"


def main():
    p = base_argparser(__doc__.splitlines()[1])
    p.add_argument("--inspect", type=Path, help="folder of a downloaded dataset")
    p.add_argument("--name", default=None)
    p.add_argument("--probe", type=int, default=200, help="files to open with soundfile")
    args = p.parse_args()
    if args.inspect:
        name = args.name or args.inspect.name
        text = inspect(args.inspect, name, args.probe)
        out = ROOT / "docs" / f"dataset_inspection_{name}.md"
        out.write_text(text)
        print(text)
        print(f"Saved {out}. Update AUDIT in this script with what you confirmed, then re-run without --inspect.")
        return
    print_header("Step 00a: dataset audit")
    out = ROOT / "docs" / "dataset_audit.md"
    write_markdown(out)
    n_v = sum(s == V for c in AUDIT.values() for _, s, _ in c.values())
    n_all = sum(len(c) for c in AUDIT.values())
    print(f"{n_v}/{n_all} cells verified online; the rest need the files. Saved {out}")
    for ds, items in CONFIRM.items():
        print(f"\n{ds}: confirm on the files")
        for c in items:
            print(f"  [ ] {c}")


if __name__ == "__main__":
    main()
