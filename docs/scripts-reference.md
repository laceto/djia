# Scripts Reference

All commands, env setup, and external config. Run everything from the repo root.

## Environment (Windows)

```bash
venv\Scripts\activate
pip install -r requirements.txt
```

> Dependencies live in **`pyproject.toml`** (single source of truth); `requirements.txt` just
> installs it editable with the dev+dashboard extras (`-e .[dev,dashboard]`).

> **Optional: S-KEY key detection** (deep-learning, much better than the chroma template for
> electronic music). Not on PyPI yet — install its deps via the extra, then the package from GitHub:
> ```bash
> pip install -e ".[skey]"
> git clone https://github.com/deezer/skey && pip install --no-deps ./skey
> ```
> When installed, `analyze` uses it automatically (`key_source="skey"`); otherwise DJIA falls back
> to the chroma method. LangGraph deps (`langgraph`, `langchain-core`) are likewise **not** bundled —
> install separately if you use the Track Tuner.

## CLI (module form — always run from repo root)

Verified against `src/cli.py` (argparse). Flags are exactly as below.

```bash
# analyze — directory (default data/) or a single track
python -m src.cli analyze                          # analyze data/
python -m src.cli analyze --data-dir "path/to/dir" # custom directory
python -m src.cli analyze --track "path/to.mp3"    # single track (persists to --db, same as a scan of just this file)
python -m src.cli analyze --workers 8              # parallel analysis with 8 worker processes
#   also: --db PATH   --skip-existing   --workers N (default: os.cpu_count(), min 1; workers<=1
#         is the old sequential path; ignored/no-op with --track)

# list-tracks — includes a "Camelot (Open Key)" column, e.g. 12A (5m)
python -m src.cli list-tracks [--limit N] [--db PATH]      # --limit default 100

# find-similar (track_id positional; no bpm-tolerance flag)
python -m src.cli find-similar <track_id> [--top-k 5] [--db PATH]

# generate-playlist (start_id end_id positional; steps positional, default 5)
python -m src.cli generate-playlist <start_id> <end_id> [steps] [--db PATH]
#   e.g. generate-playlist 1 10 5   → 5-step path from track 1 → 10

# generate-setlist — data-driven 5-phase set (warm-up→build→peak→breakdown→comeback)
python -m src.cli generate-setlist [--tracks 28] [--output results/setlist_5phase.md] [--db PATH]
#   writes a markdown phase plan + per-transition mix sheets (element-onset mix points)
#   --skip-mix-sheets: skip the audio loads (fast; transitions lose the deck timings)
#   mix points are cached in results/mix_points_cache.json — first run is slow, reruns instant

# cluster-library — group tracks into crates from the multi-block feature embedding
python -m src.cli cluster-library [--n-clusters N | --distance-threshold D] [--algorithm kmeans|agglomerative|hdbscan]
                                  [--min-cluster-size M] [--stability] [--db PATH]
#   default: k-means, k about sqrt(n)/3 (max 12). --distance-threshold selects agglomerative (cosine
#   distance); hdbscan marks unclustered tracks as cluster 0. --stability adds a resampling ARI score.
#   Prints the blocks used, then a per-cluster table (size, BPM, modal key, sub, vocal and — when
#   essentia_* tables are populated — happy/relaxed/aggressive/approachability means)

# anchored-playlist — fixed anchor tracks, rest filled from the whole library
python -m src.cli anchored-playlist ID [ID ...] [-n 20] [--free-order] [--min-link S] [--max-bpm-step B]
                                    [--exclude ID ...] [--pool-size 80] [--no-cache] [--output out.csv] [--db PATH]
#   anchors keep their given order (--free-order lets the optimizer reorder them). Maximizes the sum of
#   adjacent similarity. Score = cosine over three equal-weight blocks (base features without BPM,
#   bassline/sub columns, Essentia mood/voice/onsets) x Camelot key penalty x BPM penalty on Essentia BPM
#   (falls back to features.bpm). --min-link / --max-bpm-step are soft: violating links are avoided where
#   possible and flagged with "!" otherwise. Near-duplicate files (similarity >= 0.98, the same audio saved
#   twice) are never both used. The full matrix is cached in db/similarity_cache.npz (rebuilt when the DB
#   changes; ~0.6 s cold, ~0.2 s warm for 1,273 tracks).

# recommend — one pick per need for a track (ID, or words from artist/title/file name)
python -m src.cli recommend QUERY [--limit 10] [--db PATH]
#   e.g. recommend andomat 3000   → one table per matching track; recommend 766 → just that one
#   Needs: same bassline (bassline/sub columns only), bassline + mood (adds Essentia, 50/50), overall (bass,
#   Essentia, timbre, rhythm, mood, structure x key x BPM), compromise (best on both bassline and overall).
#   "Stabilita" = share of 500 random block weightings (+/-50%) that keep the track in the overall top 10;
#   the overall pick is the best score among those at 90% or more. Uses tagging-app corrections; read-only on the DB.
python -m src.cli recommend --all [--output results/tracce_consigliate.xlsx] [--db PATH]
#   whole library to Excel: picks, scores and set phase (warm up/build/peak) of every track.
#   The phase comes from measured data only, never from manual tags (src/ai/phase_classifier.py);
#   The "Tool" sheet ranks every track as a DJ tool, measured data only (src/matching/tool_score.py).
#   "Fase dai tag" is a second phase learned from the tagging-app energy tags (src/ai/phase_learner.py);
#   the "Confronto tag" sheet compares both with the energy tags of the tagging app.

# bridge — tracks that connect two others (from A to C through B)
python -m src.cli bridge A C [--limit 10] [--db PATH]     # A, C: ID, or quoted words matching one track
python -m src.cli bridge --from A1 A2 ... --to C1 C2 ...  # between two blocks of a set
#   e.g. bridge 766 405. For a block, a link is the mean over its tracks. Ranked by the weaker of the two links (sound similarity x key x BPM, all blocks and
#   every Essentia output); also prints the direct A-C link and which traits come from A, from C or from both.

# bassline — score bassline types for tracks already in the DB (no full re-analysis)
python -m src.cli bassline [--track-id ID [ID ...]] [--only-missing] [--workers N] [--db PATH]
#   writes bassline_rolling/deep_sub/offbeat/staccato/drone onto the features row. ~15 s/track,
#   each worker loads a full track — keep --workers low (default 1). New `analyze` runs score it automatically.
#   <=25 tracks prints a per-track table with tags (score >= 0.5); more prints a count per type.

# dj-set (alias: aperitivo) - build a ~2 h set with two energy peaks, export an Excel tracklist
python -m src.cli dj-set [--profile aperitivo|latenight] [--minutes 120] [--max-rms X] [--min-rms X] [--vocal-weight W] [--beam 40] [--out results/<profile>_set.xlsx] [--db PATH]
#   aperitivo: rms_mean <= 0.15, BPM 108-126, soft peaks, vocals favoured, BPM step <= 4.
#   latenight: rms_mean >= 0.20, BPM 120-132, hotter curve, vocals penalised, dark/hypnotic/industrial
#              rewarded, one tempo jump (<= 6.5 BPM) allowed, tight energy fit.
#   Pool also needs >= 4 min and drops duplicate artist+title. Beam search over energy-vs-curve, Camelot
#   key moves, BPM step, bassline variety, vocal/mood terms. 32-beat blends. Profiles: src/ai/aperitivo_set.py
#   (needs bassline scores in the DB - run `bassline` first). `aperitivo` with no flags = the aperitivo profile.

# export-traktor (output nml_path positional, default djia_export.nml)
python -m src.cli export-traktor [out.nml] [--traktor-input Collection.nml] [--db PATH]

# export-rekordbox (standalone Rekordbox XML: BPM, key, hot cues A/B/D = drop/breakdown/outro,
# memory cues for every segment; default results/djia_rekordbox.xml)
python -m src.cli export-rekordbox [out.xml] [--db PATH] [--playlist NAME]
#   --traktor-input: existing Traktor Collection.nml to source hot cues from

# spectrogram (track_id positional) — regenerate the .npy spectrogram for an already-analyzed track
python -m src.cli spectrogram <track_id> [--db PATH] [--spectrogram-dir data/spectrograms]
#   e.g. spectrogram 1   → loads the track's audio and saves data/spectrograms/1.npy

# plot (track_id positional, optional) — generate all 8 diagnostic plots for a track
python -m src.cli plot <track_id> [--db PATH] [--out-dir results/plots] [--show]
python -m src.cli plot --track "path/to.mp3" [--out-dir results/plots] [--show]
#   waveform, beat grid, novelty, chromagram, spectrogram, energy, mood radar, structure bars —
#   all dual-labeled with beat count + bar number. Looks up file_path from --db when track_id
#   is given, or bypasses the DB entirely with --track. Writes to
#   <out-dir>/<track_id or filename stem>/ so different tracks don't overwrite each other.
#   --show also opens plot windows (in addition to saving).

# crosscheck-djuced — compare DJIA's detected keys against the keys DJUCED has stored
python -m src.cli crosscheck-djuced [--db PATH] [--djuced-input DJUCED.db] [--output report.md]
#   --djuced-input: path to DJUCED.db (default ~/Documents/DJUCED/DJUCED.db); read-only
#   matches tracks by normalized filename, normalizes both keys to Camelot (DJUCED's Open
#   Key "5m" == Camelot "12A"), and flags match / DIFFERS / unreadable / not-in-DJUCED
#   --output: also write a Markdown report (diffs highlighted)
```

## Direct DSP (no DB)

```bash
# Analyze one file straight through the DSP orchestrator
python -m src.dsp.extractor "path/to.mp3"
```

## Standalone analysis scripts (repo root)

Two self-contained scripts run the real DSP/AI code without the DB or CLI (a third, `clean_tracklist.py`,
is a text-cleaning utility — see below). They write to `results/`
(gitignored) and the two analysis scripts are headless-safe (plots saved as PNGs; nothing opens a window unless `--show`).

```bash
# detect_structure.py — breakdown/drop structure reported in BAR numbers
python detect_structure.py [track.mp3] [--phrase 8] [--min-bars 4] [--thresh 0.4] [--pads 4] [--no-plot]
#   --phrase N : snap reported bars to an N-bar phrase grid (0 = raw)
#   --min-bars : merge sections shorter than N bars
#   --thresh   : kick-on threshold as a fraction of peak low-band energy
#   --pads N   : also print an N-pad hot-cue mapping (intro, main drop, outro always kept)
#   writes results/structure_bars.txt + results/plots/structure_bars.png
#   Uses src.dsp.phrasing_engine (same code as the Traktor hot-cue export) — single source of truth.

# demo_capabilities.py — end-to-end tour of all 5 phases on one track
python demo_capabilities.py [track.mp3] [--show]
#   ingestion → 4 DSP engines → mood classifier → SQLite + similarity + Traktor NML → transitions/playlist
#   mirrors console output to results/demo_report.txt; plots to results/plots/*.png
```

### clean_tracklist.py — tracklist text cleaner (OpenAI Batch API)

Turns a dirty one-track-per-line text file (`tracklist.txt`: file names / playlist dumps like
`04[1] James Venturi ~ People (Microdinamic Rmx)`) into structured rows. Uses `kitai.batch`
(`pip install git+https://github.com/laceto/kitai.git`; NOT in `requirements.txt`) and needs
`OPENAI_API_KEY` in `.env`. Batch = 50% cheaper, async (up to 24 h). Not part of the audio pipeline.

> Installing kitai pulls `langchain 0.3.x`, which downgrades `langchain-core` and breaks `langgraph`
> (Track Tuner). Re-pin afterwards: `pip install "langchain-core==1.4.8"` (`pip check` will still
> complain about `langchain`; nothing in the project uses it).

```bash
python clean_tracklist.py submit         # one gpt-4.1-mini request per line; job id -> results/tracklist_clean_job.txt
python clean_tracklist.py fetch [JOB_ID] # polls (30 s), downloads, parses; JOB_ID defaults to the saved one
#   writes results/tracklist_clean.json + .csv: dirty, clean, artist, title, remixer, year, label, error
#   `dirty` is always the source line; year/label are only filled if literally in the line (else null)
```

Key functions (all in `clean_tracklist.py`):

| Function | Role |
|---|---|
| `CleanTrack` | Pydantic output schema (strict mode via `response_format()` / `_strict()`) |
| `read_lines()` / `build_tasks(lines)` | non-empty lines → `/v1/chat/completions` batch tasks, `custom_id = t<index>` |
| `submit()` / `fetch(job_id)` | kitai `submit_batch_job` / `poll_until_complete` + `download_batch_results` |
| `parse(results, lines)` | merge model output with the dirty line; per-item failures land in `error`, not raised |
| `normalize_feat(row)` | featured artists always `Main feat. Guest` (feat/ft/featuring/con; never `&`), rebuilds `clean` |
| `OVERRIDES` / `apply_overrides(rows)` | hand corrections keyed by the dirty line, applied last — **re-running `fetch` keeps them** |

Known model artefacts handled in code: title echoed as artist when the line has no artist (artist set to
null); remixer echoed as a `feat.` guest; version names (e.g. `(Refreshed)`) taken as remixer. Fix any
further bad rows by adding an `OVERRIDES` entry rather than editing the output files.

### score_essentia_moods.py + import_essentia_moods.py — real Essentia mood scores

Scores tracks with Essentia's pretrained Discogs-EffNet heads (danceability, happy, sad, relaxed,
aggressive, engagement, approachability; 0..1) into the `essentia_mood` table. Two steps because
`essentia-tensorflow` has **no Windows build** — scoring runs in WSL/Linux, the import runs on Windows.

```bash
# 1. WSL one-time setup (no sudo): virtualenv + essentia-tensorflow + models in ~/essentia-models
python3 -m pip install --user --break-system-packages virtualenv
~/.local/bin/virtualenv ~/essentia-env && ~/essentia-env/bin/pip install essentia-tensorflow
#    models from https://essentia.upf.edu/models/ : feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb
#    + classification-heads/{danceability,mood_happy,mood_sad,mood_relaxed,mood_aggressive}/*-discogs-effnet-1.pb
#    + approachability_regression / engagement_regression heads (each .pb with its .json)

# 2. score (inside WSL). TRACKS.tsv = track_id<TAB>file_name<TAB>/mnt/c/... path, one per line
~/essentia-env/bin/python score_essentia_moods.py TRACKS.tsv essentia.csv [track_id ...]
#    resumable (ids already in the CSV are skipped); per-track failures are printed and skipped; ~4 s/track on CPU

# 3. load into the DB (Windows, repo root) — idempotent upsert, creates the table if the DB predates it
python import_essentia_moods.py essentia.csv [--db db/djia.db]
```

Validated against Essentia's web demo on 15 tracks: mean abs. difference 0.004–0.028 per target, correlation
≥0.94 where the target varies. Under `wsl -- bash`, run long jobs via the shell's own background mode (a `nohup … &`
inside a one-shot `wsl` call dies when the call returns).

### score_essentia_voice_rhythm.py + import_essentia_voice_rhythm.py — voice, beats, onsets

Same two-step pattern as the moods (score in WSL, import on Windows). Adds Essentia's voice/instrumental and
gender heads plus beat tracking and onset detection into `essentia_voice` and `essentia_rhythm`.
Needs two extra models in `~/essentia-models` (`classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1`
and `classification-heads/gender/gender-discogs-effnet-1`, each `.pb` + `.json`).

```bash
# inside WSL — multiprocess (default 8 workers), resumable, ~32 tracks/min with 12 workers
~/essentia-env/bin/python score_essentia_voice_rhythm.py TRACKS.tsv vr.csv [--workers 12] [--ids ID ...]
# on Windows, repo root — idempotent upsert; beats/onsets stored as float32 BLOBs
python import_essentia_voice_rhythm.py vr.csv [--db db/djia.db]
```

## Tagging app (`src/tagging/`)

```bash
pip install -e ".[dashboard]"
python -m streamlit run src/tagging/app.py     # from repo root
```

Listen to each track, see its Essentia values and Beatport row, and set genre, texture, energy,
role and context (values and meanings in `src/tagging/vocab.py`). Every click is saved to the
`track_tags` table in `db/djia.db`. Essentia values can be corrected too: corrections go to
`essentia_override` and the model scores in `essentia_*` stay untouched (clustering and other
scripts still read the model scores). Free-text comments go to `track_comments`.
Artist or title corrections go to `name_override` (the `tracks` table and the file are unchanged).
The sidebar exports tags, corrections and comments to CSV. Override the inputs with
`DJIA_DB` and `DJIA_BEATPORT_XLSX` (default: `../youtube/data/beatport/beatport_combined.xlsx`).

## Tests / lint

See `testing-rules.md`:

```bash
pytest tests/ -v
ruff check src/
ruff format src/
```

## External config (`.env`)

```
OPENAI_API_KEY=sk-...     # optional, for OpenAI audio embeddings
DEMUCS_MODEL=htdemucs     # stem separation model
```

Read via `os.getenv()`. Never commit secrets.
