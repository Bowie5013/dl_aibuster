# Dataset audit

Checked online on 2026-11-15. A cell is **verified** only with the source next to it; everything else is unverified until you inspect the files (`python 00a_audit_datasets.py --inspect ...`).

## FakeMusicCaps (v2)

| column | value | status | source |
|---|---|---|---|
| track/song ID (field) | Y: file stem = MusicCaps YouTube id, e.g. audioldm2/-WvVG0wHcTc.wav (seen in an HF mirror; confirm in the Zenodo zip). Same id under every generator = same caption | verified | https://huggingface.co/datasets/DeepFense/FakeMusicCaps/blob/main/README.md |
| generator label (field) | Y: generator folder; models = MusicGen-medium, MusicLDM, AudioLDM2-music, Stable Audio Open, Mustango (TTM01-05). Folder names other than 'audioldm2' unverified | verified | https://arxiv.org/html/2409.10684v2 |
| human audio | N (AI only; all 27,605 rows labelled spoof in the mirror). Real MusicCaps audio is NOT included | verified | https://zenodo.org/records/15063698 |
| AI audio | Y, 27,605 clips from 5 text-to-music models | verified | https://zenodo.org/records/15063698 |
| license / allowed use | CC BY-NC 4.0 (non-commercial; research use OK). The HF mirror says apache-2.0: follow the original Zenodo record | verified | https://zenodo.org/records/15063698 |
| total size | 12.9 GB zip, md5 db418dc95ab7dc378a55f29d6021fd66 | verified | https://zenodo.org/records/15063698 |
| number of clips | 27,605 (~77 h); about 5.5k per generator (from 27,605 / 5, not stated per model) | verified | https://zenodo.org/records/15063698 |
| clip duration | 10 s | verified | https://zenodo.org/records/15063698 |
| sample rate | 16 kHz mono (all outputs converted to mono, resampled to 16 kHz; Stable Audio Open is natively 44.1 kHz stereo, Mustango 16 kHz) | verified | https://arxiv.org/html/2409.10684v2 |
| format / codec | WAV, 32-bit float | verified | https://arxiv.org/html/2409.10684v2 |
| official splits | none shipped as files (paper uses a 320-track test set matched to SunoCaps captions) | unverified |  |
| perturbations | none described | unverified |  |

**Confirm on the files:**
- [ ] zip md5 = db418dc95ab7dc378a55f29d6021fd66
- [ ] exact generator folder names and count per folder
- [ ] file stems are 11-char YouTube ids and the same ids appear in all 5 folders
- [ ] sf.info: 16000 Hz, 1 channel, subtype FLOAT, ~10.0 s
- [ ] no human/real folder inside the zip

## AI/Human Music Large (SleepyJesse/ai_music_large)

| column | value | status | source |
|---|---|---|---|
| track/song ID (field) | not visible on the card / viewer (viewer fails: TooBigContentError) | unverified | https://huggingface.co/datasets/SleepyJesse/ai_music_large |
| generator label (field) | no field visible; card lists AI sources SunoCaps 256, Udio 4,872, MusicSet 4,872: recoverable only if a source/path column exists | unverified | https://huggingface.co/datasets/SleepyJesse/ai_music_large |
| human audio | Y, 10,000 files per the card; source probably benjamin-paine/free-music-archive-full (listed as a data source, mapping not stated) | unverified | https://huggingface.co/datasets/SleepyJesse/ai_music_large |
| AI audio | Y, 10,000 files per the card. RISK: MusicSet (ManzhenWei) may not be AI-generated; if it is human music the card's class mapping is wrong | unverified | https://huggingface.co/datasets/SleepyJesse/ai_music_large |
| license / allowed use | not stated on the card (sources have their own licenses; Udio/Suno outputs: terms of service) | verified | https://huggingface.co/datasets/SleepyJesse/ai_music_large |
| total size | 73.4 GB (parquet, auto-converted) | verified | https://huggingface.co/datasets/SleepyJesse/ai_music_large |
| number of clips | 20,000 per the card (viewer estimates ~13.6k rows: CONFLICT, count the parquet rows) | unverified | https://huggingface.co/datasets/SleepyJesse/ai_music_large |
| clip duration | not stated (full songs likely: Udio/FMA-full) | unverified | https://huggingface.co/datasets/SleepyJesse/ai_music_large |
| sample rate | not stated | unverified | https://huggingface.co/datasets/SleepyJesse/ai_music_large |
| format / codec | parquet with embedded audio bytes; inner codec not stated (likely MP3) | unverified | https://huggingface.co/datasets/SleepyJesse/ai_music_large |
| official splits | one split 'train' only | verified | https://huggingface.co/datasets/SleepyJesse/ai_music_large |
| perturbations | none described | unverified |  |

**Confirm on the files:**
- [ ] parquet schema (00c_extract_hf_parquet.py --schema)
- [ ] row count per label (10k/10k vs ~13.6k)
- [ ] is there a source/generator/path/id column?
- [ ] what MusicSet is (AI or human) and which side FMA is on
- [ ] inner codec, sample rate, durations of the audio bytes
- [ ] license of the repo and its sources

## MuseBench (arXiv 2610.20310)

| column | value | status | source |
|---|---|---|---|
| track/song ID (field) | human sources carry artist/album/release info; field names not given | unverified | https://arxiv.org/html/2610.20310 |
| generator label (field) | 10 generators: MusicGen, AudioLDM2, Riffusion, MAGNeT, JASCO, Mustango, Stable Audio Open, Lyria RealTime, Suno, Udio (32 s and 130 s variants); label encoding not stated | verified | https://arxiv.org/html/2610.20310 |
| human audio | Y: 19,903 verified human (9,983 Genius-Lyrics vocal + 9,920 JamendoMaxCaps instrumental) + out-of-domain FMA (8,672 tracks before 2010) | verified | https://arxiv.org/html/2610.20310 |
| AI audio | Y, plus human-AI co-created tracks (30 s; generated at 32 kHz, upsampled to 48 kHz) | verified | https://arxiv.org/html/2610.20310 |
| license / allowed use | paper CC BY 4.0; dataset license not stated | unverified | https://arxiv.org/html/2610.20310 |
| total size | 361,166 tracks, ~5,296 h; GB not stated. Hosted on an anonymous HF account (huggingface.co/Anonymousv22222, not reachable from here) | unverified | https://arxiv.org/html/2610.20310 |
| number of clips | 361,166 tracks (all categories incl. transformed variants) | verified | https://arxiv.org/html/2610.20310 |
| clip duration | variable (Udio 32/130 s, co-created 30 s); detectors use random 10 s excerpts | verified | https://arxiv.org/html/2610.20310 |
| sample rate | 48 kHz for co-created; others not stated | unverified | https://arxiv.org/html/2610.20310 |
| format / codec | not stated | unverified | https://arxiv.org/html/2610.20310 |
| official splits | protocols described: default 70/20/10 and leave-one-model-out (80/20 train/val); whether split FILES are shipped is not stated | unverified | https://arxiv.org/html/2610.20310 |
| perturbations | Y: MP3 / OGG Vorbis / AAC compression, EQ, pitch/time shift, loudness normalization, Gaussian noise, adversarial PGD (surrogates M5, RawNet2) | verified | https://arxiv.org/html/2610.20310 |

**Confirm on the files:**
- [ ] actual download location + license (anonymous HF account at review time)
- [ ] file format, sample rates, metadata fields (track id, generator, category, perturbation)
- [ ] whether split files are shipped
- [ ] total size before downloading to $VSC_SCRATCH
- [ ] which human audio is redistributable (Genius-Lyrics audio source?)
- [ ] do not confuse with unrelated 'MuseBench' benchmarks (MLLM arts, MuseAgent scores)

## Candidate human sets (to pair with the AI-only FakeMusicCaps)

| dataset | size / license | source | what could still bias the comparison |
|---|---|---|---|
| MusicCaps (real clips) | 5,521 x 10 s from AudioSet/YouTube; CSV with ytid, start_s, end_s, aspect_list, caption, author_id, is_balanced_subset, is_audioset_eval. Captions CC BY-SA 4.0; AUDIO NOT DISTRIBUTED, you download it from YouTube (ToS, missing videos) | https://huggingface.co/api/datasets/google/MusicCaps | Best match (same captions = same genre/description distribution, same 10 s). Bias: YouTube lossy codecs, many 'low quality' recordings, vocals; availability shrinks over time. |
| Song Describer Dataset | 706 recordings (95% ~2 min) with 1.1k captions, audio.zip 3.3 GB, CC BY-SA 4.0, subset of MTG-Jamendo | https://zenodo.org/records/10072001 | Captioned, permissive, downloadable. Small; 2-min songs give several excerpts per track (track-level split needed); Jamendo genre mix (indie/electronic) differs from AudioSet; MP3 source. |
| FMA small / large | small: 8,000 x 30 s, 8 balanced genres, 7.2 GiB; large: 106,574 x 30 s, 93 GiB; MP3; per-track Creative Commons licenses | https://github.com/mdeff/fma | Large and easy. No captions; genres differ from MusicCaps; MP3 encoder fingerprints; many vocal tracks; amateur mastering. FMA also appears in AI/Human Music Large and MuseBench (out-of-domain): de-duplicate by FMA id. |
| MTG-Jamendo (raw_30s) | 55,701 full tracks, 320 kbps MP3, CC licenses, 508 GB (156 GB low quality) | https://github.com/MTG/mtg-jamendo-dataset | Many genres with tags; huge download; MP3 source. |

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
