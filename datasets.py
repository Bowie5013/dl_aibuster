"""
Source adapters: turn each raw dataset folder into metadata rows
(path, label, generator, dataset, track_id, group_id, duration, sample_rate, format).

Folder layouts marked UNVERIFIED in docs/dataset_audit.md are guesses until you
have inspected the downloaded files; every adapter prints what it found so a wrong
guess is visible immediately. Anything that does not fit an adapter can always be
described in a CSV manifest (path,label,generator,track_id[,group_id]).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from audio import audio_info

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".aiff", ".aif"}


def _files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT)


def _row(path: Path, label: int, generator: str, dataset: str, track_id: str, group_id: str,
         probe: bool = True) -> dict:
    row = {"path": str(path), "label": int(label), "generator": generator, "dataset": dataset,
           "track_id": track_id, "group_id": group_id, "duration": float("nan"),
           "sample_rate": float("nan"), "format": path.suffix.lower().lstrip("."),
           "channels": float("nan"), "subtype": ""}
    if probe:
        try:
            info = audio_info(path)
            row.update(duration=info.duration, sample_rate=info.sample_rate, channels=info.channels,
                       format=info.format.lower(), subtype=info.subtype)
        except Exception as e:  # noqa: BLE001
            row["format"] = f"UNREADABLE({type(e).__name__})"
    return row


def index_fakemusiccaps(root: Path, probe: bool = True) -> list[dict]:
    """<root>/<generator folder>/<ytid>.wav. AI only. group = MusicCaps YouTube id,
    shared by all generators and by the human MusicCaps clip of the same caption."""
    rows = []
    for gen_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        for f in _files(gen_dir):
            ytid = f.stem
            rows.append(_row(f, 1, gen_dir.name, "fakemusiccaps", f"fmc:{gen_dir.name}:{ytid}",
                             f"musiccaps:{ytid}", probe))
    print(f"  fakemusiccaps: {len(rows)} files, generator folders = "
          f"{sorted({r['generator'] for r in rows})}")
    return rows


def index_musiccaps_human(root: Path, probe: bool = True) -> list[dict]:
    """<root>/<ytid>.wav: the real MusicCaps clips you downloaded yourself."""
    rows = [_row(f, 0, "human", "musiccaps_human", f"mc:{f.stem}", f"musiccaps:{f.stem}", probe)
            for f in _files(root)]
    print(f"  musiccaps_human: {len(rows)} files")
    return rows


def index_fma(root: Path, probe: bool = True) -> list[dict]:
    """fma_small/xxx/yyyyyy.mp3. Group = artist id when fma_metadata/tracks.csv is
    found next to it (keeps one artist out of two splits), else the track id."""
    artist = {}
    tracks_csv = root.parent / "fma_metadata" / "tracks.csv"
    if tracks_csv.exists():
        t = pd.read_csv(tracks_csv, header=[0, 1], index_col=0, low_memory=False)
        artist = t[("artist", "id")].astype(str).to_dict()
    rows = []
    for f in _files(root):
        tid = f.stem.lstrip("0") or "0"
        grp = f"fma_artist:{artist[int(tid)]}" if artist and int(tid) in artist else f"fma:{tid}"
        rows.append(_row(f, 0, "human", "fma", f"fma:{tid}", grp, probe))
    print(f"  fma: {len(rows)} files ({'artist groups' if artist else 'no tracks.csv: track groups'})")
    return rows


def index_song_describer(root: Path, probe: bool = True) -> list[dict]:
    """Song Describer audio (MTG-Jamendo subset). Group = file stem (track id)."""
    rows = [_row(f, 0, "human", "song_describer", f"sdd:{f.stem.split('.')[0]}",
                 f"sdd:{f.stem.split('.')[0]}", probe) for f in _files(root)]
    print(f"  song_describer: {len(rows)} files")
    return rows


def index_manifest(csv_path: Path, dataset: str | None = None, probe: bool = True) -> list[dict]:
    """Generic CSV manifest: path,label,generator,track_id[,group_id][,dataset].
    Relative paths are relative to the manifest's folder."""
    m = pd.read_csv(csv_path, dtype=str)
    need = {"path", "label", "generator", "track_id"}
    if not need <= set(m.columns):
        raise ValueError(f"{csv_path}: manifest needs columns {sorted(need)}, has {list(m.columns)}")
    rows = []
    for r in m.itertuples(index=False):
        p = Path(r.path)
        p = p if p.is_absolute() else csv_path.parent / p
        ds = getattr(r, "dataset", None) or dataset or csv_path.parent.name
        grp = getattr(r, "group_id", None) or f"{ds}:{r.track_id}"
        rows.append(_row(p, int(r.label), str(r.generator), str(ds), f"{ds}:{r.track_id}", str(grp), probe))
    print(f"  manifest {csv_path}: {len(rows)} files")
    return rows


ADAPTERS = {
    "fakemusiccaps": index_fakemusiccaps,
    "musiccaps_human": index_musiccaps_human,
    "fma": index_fma,
    "song_describer": index_song_describer,
}


def build_index(cfg, data_root: Path, probe: bool = True) -> pd.DataFrame:
    """All configured sources that exist under data_root, as one metadata table."""
    rows: list[dict] = []
    for name, rel in cfg.sources.items():
        if name == "manifests":
            for m in rel:
                rows += index_manifest(data_root / m, probe=probe)
            continue
        root = data_root / rel
        if not root.exists():
            print(f"  {name}: {root} not found, skipped")
            continue
        if name in ADAPTERS:
            rows += ADAPTERS[name](root, probe)
        elif (root / "manifest.csv").exists():
            rows += index_manifest(root / "manifest.csv", dataset=name, probe=probe)
        else:
            print(f"  {name}: no adapter and no manifest.csv in {root}, skipped")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    dups = df["track_id"].duplicated()
    if dups.any():
        raise ValueError(f"duplicate track_ids across sources, e.g. {df.loc[dups, 'track_id'].head(3).tolist()}")
    return df
