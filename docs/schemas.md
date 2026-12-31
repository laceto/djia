# Schemas

## `Track` dataclass — the data contract (`src/features/schema.py`)

`Track` is the object every part of the pipeline produces or consumes.

```python
Track(
    file_path: str,
    duration: float,                    # seconds
    phrasing: PhrasingResult,           # Phase 2 DSP
    groove: GrooveResult,
    mood: MoodResult,
    curation: CurationResult,
    sample_rate: int = 22050,
    analysis_timestamp: Optional[str] = None,   # ISO; auto-set in __post_init__
)
```

Component results:

- **`PhrasingResult`** — `segment_boundaries: List[float]`, `segments: List[Segment]`,
  `cue_points: List[CuePoint]`, `structure_confidence: float`,
  `element_onsets: List[ElementOnset]` (empty unless element detection was run).
- **`GrooveResult`** — `bpm: float`, `beat_grid: np.ndarray`, `beat_times: List[float]`,
  `swing_score: float` (0=stiff, 1=groovy), `tempo_stability: bool`, `stability_variance: float`,
  `onset_strength_mean/std: float` (transient hardness — how punchy/dominant the kick is),
  `beat_strength: float` (0-1, how dominant the detected tempo's periodicity is vs. any other
  in the track — from a tempogram).
- **`MoodResult`** — `key: str` (e.g. "A minor"), `camelot_key: str` (e.g. "7A"),
  `brightness: float` (0=dark, 1=bright), `key_confidence: float`,
  `zero_crossing_rate: float` (waveform sign-change rate; higher = noisier/acid-ish),
  `roughness: float` (0-1, Plomp-Levelt-style timbral roughness — smooth/consonant vs.
  rough/dissonant), `key_source: str` — which backend produced the key: `"skey"` (the
  optional S-KEY deep-learning model; `key_confidence` is then a real softmax probability)
  or `"chroma"` (the built-in Krumhansl template; `key_confidence` is its legacy
  near-constant correlation score). Interpret `key_confidence` according to `key_source`.
- **`CurationResult`** — `danceability: float`, `energy_curve: np.ndarray`, `energy_type: str`
  ("flat"|"dynamic"|"gradual"), `semantic_tags: List[str]`, `complexity_score: float`,
  `spectral_flatness: float` (0=tonal/clean, 1=noise-like/saturated — Wiener entropy),
  `crest_factor: float` (peak-to-average RMS ratio; high = punchy/dynamic, near 1 = compressed).

Building blocks:

- **`Segment`** — `start_time`, `end_time` (seconds), `label` (intro/build/drop/breakdown/outro),
  `confidence`.
- **`CuePoint`** — `time` (seconds), `label` (e.g. "Pad 1"), `type` (default "hotcue").
- **`ElementOnset`** — the moment a new sound element enters: `time` (seconds, bar-snapped),
  `band` (frequency-band index, 0 = lowest), `freq_low`/`freq_high` (Hz), `confidence` (0-1),
  `label` (DJ-EQ band hint: "sub"/"low"/"low-mid"/"mid"/"high-mid"/"high").

Wrappers / helpers:

- **`AnalysisResult`** — `track: Track`, `status: str` ("success"|"error"), `error_message`.
- **`create_test_track(file_path, duration)`** — builds a minimal valid `Track` for tests.

## SQLite schema (`src/database/schema.py`)

Default DB: `db/djia.db`. Foreign keys ON; `ON DELETE CASCADE` from `tracks`.

- **`tracks`** — `id` PK, `file_path` UNIQUE, `file_name`, `format`, `artist`, `title`, `album`,
  `duration`, `analysis_date`, `created_at`, `updated_at`.
- **`features`** — `track_id` UNIQUE FK, `bpm`, spectral stats (`spectral_centroid_mean/std`,
  `spectral_rolloff_mean`, `spectral_flux_mean`), `harmonic_ratio`, `percussive_ratio`, MFCC stats
  (`mfcc_mean/std/delta_mean`, `mfcc_vector` as TEXT), chroma (`chroma_variance`, `chroma_entropy` — the latter
  follows track length, so matching does not use it),
  RMS (`rms_mean/std/peak`), `key`/`camelot_key`/`key_confidence`, `swing_score`
  (0=straight, 1=swung, from the groove engine), `spectral_flatness` (curation engine),
  `crest_factor` (curation engine — derivable from `rms_mean`/`rms_peak`, so backfillable without
  re-analysis), `onset_strength_mean`/`onset_strength_std`/`beat_strength` (groove engine),
  `zero_crossing_rate`/`roughness` (mood engine), and the model-free stem-proxy columns
  `sub_ratio`/`bass_ratio` (STFT power share in 20-60 Hz / 60-250 Hz),
  `kick_rate`/`perc_rate`/`hat_rate` (onsets-per-second in the low/mid/high transient bands) and
  `vocal_presence` (HPSS-harmonic share in the 200-3500 Hz vocal band), all from `dsp/stem_profile.py`.
  Sub-bass *character* columns come from `dsp/sub_engine.py`: `sub_presence` (mean-square share of
  20-75 Hz), `sub_f0_hz`/`sub_note` (the sub fundamental and its note name),
  `sub_f0_jitter_cents`/`sub_flatness`/`sub_peak_share`/`sub_peak_crest_db` (how tonal that low end
  is), `rumble_score` (0-1 noisy-wash blend of the three), `pump_depth`/`pump_phase`/
  `sub_peak_phase`/`sub_gap_ratio` (the beat-folded sub envelope — how far it moves and where it
  peaks/bottoms out, phase 0 = kick) and `sub_character` (TEXT: `none`/`rumble`/`pumped` = ducks
  at the kick/`onbeat` = loudest on the kick, sub and kick fused into one element/`offbeat`/
  `syncopated`/`sustained` = barely moves across the beat).
  Bassline-type scores, each 0-1 and multi-label (`src/dsp/bassline_engine.py`, from the mix, no stems):
  `bassline_rolling` (continuous 16th-note motion between kicks), `bassline_deep_sub` (clean low sub
  dominating the 75-250 Hz body), `bassline_offbeat` (quiet after the kick, energy late in the beat),
  `bassline_staccato` (short notes separated by silence), `bassline_drone` (held, barely articulated).
  There is no acid/303 score: mid-band descriptors did not separate known acid tracks from the rest.
  Heuristic anchors — compare tracks against each other, don't read 0.5 as a hard threshold.
  These later columns are NULL on tracks analyzed before a given feature shipped — see
  `debugging-rules.md`.
- **`mood`** — `track_id` UNIQUE FK + 6 mood dimensions: `dark`, `hypnotic`, `euphoric`,
  `aggressive`, `industrial`, `minimal`.
- **`essentia_mood`** — `track_id` PK/FK + 7 real Essentia model outputs (averaged over the
  track; classifier heads 0..1, but the regression heads `engagement`/`approachability` are unclipped and
  range about -0.07..1.06 in this library): `danceability`, `happy`, `sad`, `relaxed`, `aggressive`, `engagement`, `approachability`;
  `model` (`discogs-effnet-bs64-1`). Separate from the rule-based `mood` table. Produced by
  `score_essentia_moods.py` (run in WSL/Linux — essentia-tensorflow has no Windows build) and loaded
  with `import_essentia_moods.py` (idempotent upsert). `danceability`/`engagement` saturate near 1.0 on
  techno/house and `sad` barely varies, so `happy`/`relaxed`/`aggressive`/`approachability` carry the signal.
- **`essentia_voice`** — `track_id` PK/FK, `voice_prob` = P(voice) (instrumental = 1 − voice_prob),
  `female_prob` = P(female) — only meaningful when `voice_prob` is high. Essentia Discogs-EffNet
  voice/instrumental and gender heads.
- **`essentia_rhythm`** — `track_id` PK/FK, `bpm`, `beat_confidence` (> ~1.5 = reliable beat track),
  `n_beats`, `onset_rate` (onsets/s), and `beats` / `onsets` as little-endian float32 BLOBs of times in
  seconds (`numpy.frombuffer(blob, dtype="<f4")`). Essentia `RhythmExtractor2013` (multifeature) + `OnsetRate`
  at 44.1 kHz. Independent of the `features.bpm` from our own DSP — the two can disagree (see
  `docs/scripts-reference.md`).
- **`segments`** — `track_id` FK, `segment_type`, `start_time`, `end_time`, `confidence`,
  `method` (`'spectral'` = the detected drop/breakdown structure from `analyze_structure`, now driven
  by low-band kick+bass energy with the orchestrator's preset, default `minimal` — the column name is
  historical; `'phrase<N>'` = fixed N-bar phrase grid, default `phrase16`). `analyze` writes both
  sets per track via `TrackStore.replace_segments` (idempotent per method).

Indices exist on `tracks(file_path/artist/title)`, `features(track_id)`, `mood(track_id)`,
`segments(track_id/segment_type)`.

`init_db(db_path)` creates the schema; `get_connection(db_path)` returns a connection with
`row_factory = sqlite3.Row`.
