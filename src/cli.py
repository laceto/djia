"""Command-line interface for DJIA."""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import List
from tabulate import tabulate

from .orchestrator import Orchestrator
from .database.store import TrackStore
from .traktor.exporter import export_all_tracks
from .ai import generate_playlist, playlist_summary
from .ingestion.loader import AudioLoader
from .dsp.spectrogram import compute_and_save_spectrogram, DEFAULT_SPECTROGRAM_DIR
from .matching.similarity import find_similar_tracks
from .dsp.mood_engine import camelot_to_open_key


def format_camelot(camelot) -> str:
    """Render a Camelot code with its DJUCED/Open Key equivalent, e.g. '12A (5m)'."""
    if not camelot or camelot == "N/A":
        return "N/A"
    try:
        return f"{camelot} ({camelot_to_open_key(camelot)})"
    except (ValueError, IndexError):
        return str(camelot)


def print_section(title: str):
    """Print a formatted section header."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}\n")


def format_features_table(tracks_data: List[dict]) -> str:
    """Format track features for display."""
    headers = ['ID', 'File', 'BPM', 'Key', 'Camelot (Open Key)', 'Duration', 'Mood']
    rows = []

    for track in tracks_data:
        track_id = track.get('id')
        file_name = track.get('file_name', 'Unknown')[:20]
        bpm = track.get('tempo', 'N/A')
        if isinstance(bpm, float):
            bpm = f"{bpm:.1f}"
        key = track.get('key', 'N/A')
        camelot = format_camelot(track.get('camelot'))
        duration = track.get('duration', 0)
        if isinstance(duration, (int, float)):
            duration = f"{duration:.0f}s"
        mood = track.get('mood', {})
        if mood:
            top_mood = max(mood, key=mood.get)
            mood_str = f"{top_mood} ({mood[top_mood]:.2f})"
        else:
            mood_str = "N/A"

        rows.append([track_id, file_name, bpm, key, camelot, duration, mood_str])

    return tabulate(rows, headers=headers, tablefmt='grid')


def format_sub_line(features) -> str:
    """One-line summary of the low end: character, fundamental, rumble/pump numbers."""
    character = features.get('sub_character')
    if not character:
        return "Sub: N/A"
    if character == 'none':
        return "Sub: none"

    parts = [f"Sub: {character}"]
    if features.get('sub_note'):
        parts.append(f"{features['sub_note']} ({features['sub_f0_hz']:.1f} Hz)")
    if features.get('rumble_score') is not None:
        parts.append(f"rumble {features['rumble_score']:.2f}")
    if features.get('pump_depth') is not None:
        phase = features.get('sub_peak_phase')
        phase_str = f" @ peak {phase:.2f}" if phase is not None else ""
        parts.append(f"pump {features['pump_depth']:.2f}{phase_str}")
    return "  |  ".join(parts)


def cmd_analyze(args):
    """Analyze a directory or single track."""
    print_section("DJIA Track Analysis")

    if args.track:
        # Analyze single track (persists to the DB, same as a library scan of one file)
        db_path = args.db or "db/djia.db"
        print(f"Analyzing single track: {args.track}\n")
        orchestrator = Orchestrator(db_path=db_path)
        result = orchestrator.analyze_single_track(args.track)

        if result:
            print(f"Track: {result['file_name']}")
            print(f"  Duration: {result['duration']:.1f}s")
            print(f"  BPM: {result.get('tempo', 'N/A')}")
            key = result.get('key', 'N/A')
            camelot = format_camelot(result.get('camelot_key'))
            source = result.get('key_source', 'chroma')
            conf = result.get('key_confidence')
            conf_str = f", conf {conf:.2f}" if isinstance(conf, (int, float)) else ""
            print(f"  Key: {key}  |  Camelot: {camelot}  |  via {source}{conf_str}")
            print(f"  RMS Mean: {result.get('rms_mean', 'N/A')}")
            print(f"  {format_sub_line(result)}")
            if result.get('mood'):
                print(f"  Mood: {result['mood']}")
            print(f"  Saved as track_id {result['track_id']} in {db_path}")
        else:
            print("Failed to analyze track.")
            return 1

    else:
        # Analyze directory
        data_dir = args.data_dir or "data"
        print(f"Analyzing audio library: {data_dir}\n")

        orchestrator = Orchestrator(db_path=args.db or "db/djia.db")
        workers = max(1, args.workers)
        results = orchestrator.analyze_library(
            data_dir, skip_existing=args.skip_existing, workers=workers
        )

        print_section("Analysis Complete")
        print(f"Tracks analyzed: {results['analyzed']}")
        print(f"Tracks skipped: {results['skipped']}")
        print(f"Errors: {results['errors']}")
        print(f"Database: {results['db_path']}")

    return 0


def cmd_list_tracks(args):
    """List all analyzed tracks."""
    print_section("Analyzed Tracks")

    store = TrackStore(args.db or "db/djia.db")
    tracks = store.get_all_tracks()[:args.limit]

    if not tracks:
        print("No tracks found in database.")
        return 0

    # Format and display
    table_data = []
    for track in tracks:
        features = store.get_track_features(track['id'])
        mood = store.get_track_mood(track['id'])

        table_data.append({
            'id': track['id'],
            'file_name': Path(track['file_name']).name,
            'duration': track.get('duration', 0),
            'tempo': features.get('bpm') if features else 'N/A',
            'key': features.get('key') if features else 'N/A',
            'camelot': features.get('camelot_key') if features else 'N/A',
            'mood': mood if mood else {},
        })

    print(format_features_table(table_data))
    print(f"\nTotal: {len(table_data)} track(s)")

    return 0


def cmd_find_similar(args):
    """Find similar tracks."""
    print_section("Similar Tracks")

    db_path = args.db or "db/djia.db"
    store = TrackStore(db_path)
    track = store.get_track(args.track_id)

    if not track:
        print(f"Track {args.track_id} not found.")
        return 1

    print(f"Finding tracks similar to: {track['file_name']}\n")

    matches = find_similar_tracks(args.track_id, top_k=args.top_k, db_path=db_path)

    if matches:
        headers = ['ID', 'File', 'BPM', 'Key', 'Similarity']
        rows = [
            [
                track_dict['id'],
                Path(track_dict['file_name']).name[:20],
                f"{track_dict['bpm']:.1f}" if track_dict.get('bpm') else 'N/A',
                track_dict.get('camelot_key') or 'N/A',
                f"{score:.3f}",
            ]
            for track_dict, score in matches
        ]
        print(tabulate(rows, headers=headers, tablefmt='grid'))
    else:
        print("No similar tracks found.")

    return 0


def cmd_generate_playlist(args):
    """Generate a DJ playlist."""
    print_section("Playlist Generator")

    store = TrackStore(args.db or "db/djia.db")

    # Verify start and end tracks exist
    start_track = store.get_track(args.start_id)
    end_track = store.get_track(args.end_id)

    if not start_track or not end_track:
        print("Track not found. Check IDs.")
        return 1

    print(f"Start: {start_track['file_name']}")
    print(f"End: {end_track['file_name']}")
    print(f"Steps: {args.steps}\n")

    # Get all tracks with features
    all_tracks_db = store.get_all_tracks()
    all_tracks = {}

    for track in all_tracks_db:
        features = store.get_features(track['id'])
        if features:
            features.update({
                'id': track['id'],
                'file_name': track['file_name'],
                'duration': track.get('duration', 0),
            })
            all_tracks[track['id']] = features

    if not all_tracks:
        print("No tracks with features in database.")
        return 1

    # Generate playlist
    playlist = generate_playlist(
        all_tracks, args.start_id, args.end_id, num_steps=args.steps
    )

    if not playlist:
        print("Could not generate playlist.")
        return 1

    # Display playlist
    print_section("Generated Playlist")

    headers = ['Step', 'ID', 'File', 'BPM', 'Key']
    rows = []

    for i, track_id in enumerate(playlist, 1):
        if track_id in all_tracks:
            track = all_tracks[track_id]
            rows.append([
                i,
                track_id,
                Path(track.get('file_name', '')).name[:25],
                f"{track.get('tempo', 'N/A'):.1f}" if isinstance(track.get('tempo'), (int, float)) else 'N/A',
                track.get('key', 'N/A'),
            ])

    print(tabulate(rows, headers=headers, tablefmt='grid'))

    # Summary
    summary = playlist_summary(playlist, all_tracks)
    print("\nSummary:")
    print(f"  BPM Arc: {summary.get('start_bpm', 0):.1f} → {summary.get('end_bpm', 0):.1f}")
    print(f"  Avg Transition: {summary.get('avg_transition_score', 0):.3f}")

    return 0


def cmd_generate_setlist(args):
    """Generate a data-driven 5-phase setlist with mix sheets."""
    print_section("5-Phase Setlist Generator")

    from .ai.setlist_generator import generate_setlist, load_library

    db_path = args.db or "db/djia.db"
    tracks = load_library(db_path)
    print(f"Library: {len(tracks)} analyzed tracks")
    if len(tracks) < args.tracks:
        print(f"✗ Need {args.tracks} tracks but only {len(tracks)} are analyzed.")
        return 1

    if not args.skip_mix_sheets:
        print(f"Computing element-onset mix points for {args.tracks} tracks "
              "(loads each MP3 once, cached afterwards)...")

    output = generate_setlist(
        db_path=db_path,
        n_tracks=args.tracks,
        output_path=args.output,
        with_mix_sheets=not args.skip_mix_sheets,
    )
    print(f"✓ Setlist written to: {output}")
    return 0


def cmd_spectrogram(args):
    """Regenerate and save the .npy spectrogram for an already-analyzed track, on demand."""
    print_section("Spectrogram")

    db_path = args.db or "db/djia.db"
    store = TrackStore(db_path)
    track = store.get_track(args.track_id)

    if not track:
        print(f"Track {args.track_id} not found.")
        return 1

    file_path = Path(track['file_path'])
    print(f"Loading: {file_path}")

    loader = AudioLoader()
    audio_data = loader.load_audio(file_path)
    if not audio_data:
        print(f"Failed to load audio: {file_path}")
        return 1

    out_path = compute_and_save_spectrogram(
        audio_data['audio_array'],
        audio_data['sample_rate'],
        args.track_id,
        base_dir=args.spectrogram_dir,
    )
    print(f"✓ Saved spectrogram to: {out_path}")
    return 0


def cmd_crosscheck_djuced(args):
    """Compare DJIA's detected keys against the keys DJUCED has stored."""
    from .djuced.exporter import DEFAULT_DJUCED_DB, crosscheck_keys, load_djuced_keys

    print_section("DJUCED Key Cross-Check")

    store = TrackStore(args.db or "db/djia.db")
    djia_tracks = store.get_all_tracks_with_features()
    if not djia_tracks:
        print("No analyzed tracks in the DJIA database.")
        return 1

    djuced_path = args.djuced_input or DEFAULT_DJUCED_DB
    try:
        library = load_djuced_keys(djuced_path)
    except Exception as e:
        print(f"Could not read DJUCED database at {djuced_path}: {e}")
        print("Pass the path with --djuced-input (close DJUCED first isn't needed for read-only).")
        return 1

    rows = crosscheck_keys(djia_tracks, library)

    # Diffs first, then unmatched, then matches — the diffs are the point.
    order = {"diff": 0, "unreadable": 1, "no_djia_key": 2,
             "no_djuced_key": 3, "no_djuced_match": 4, "match": 5}
    rows.sort(key=lambda r: (order.get(r["status"], 9), r["file_name"]))

    label = {
        "match": "✓ match", "diff": "✗ DIFFERS", "unreadable": "? DJUCED key format",
        "no_djia_key": "? no DJIA key", "no_djuced_key": "– no DJUCED key",
        "no_djuced_match": "– not in DJUCED",
    }

    def cam(c):
        return format_camelot(c) if c else "—"

    table = [
        [
            Path(r["file_name"]).name[:32],
            cam(r["djia_camelot"]),
            (f"{r['djuced_key_raw']} -> {cam(r['djuced_camelot'])}"
             if r["djuced_key_raw"] else "—"),
            label.get(r["status"], r["status"]),
        ]
        for r in rows
    ]
    print(tabulate(table, headers=["File", "DJIA", "DJUCED", "Status"], tablefmt="grid"))

    counts = Counter(r["status"] for r in rows)
    print(
        f"\n{counts.get('match', 0)} match · {counts.get('diff', 0)} differ · "
        f"{counts.get('no_djuced_match', 0)} not in DJUCED · "
        f"{counts.get('unreadable', 0)} unreadable DJUCED key"
    )

    if args.output:
        _write_crosscheck_report(args.output, rows, label, djuced_path)
        print(f"\nReport written to: {args.output}")

    return 0


def _write_crosscheck_report(path: str, rows: List[dict], label: dict, djuced_path: str):
    """Write the cross-check as a Markdown table (diffs highlighted)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    diffs = [r for r in rows if r["status"] == "diff"]
    with open(path, "w") as f:
        f.write("# DJIA ↔ DJUCED key cross-check\n\n")
        f.write(f"DJUCED database: `{djuced_path}`\n\n")
        f.write(f"**{len(diffs)} disagreement(s)** out of {len(rows)} track(s).\n\n")
        f.write("| File | DJIA (Camelot / Open Key) | DJUCED (raw → Camelot) | Status |\n")
        f.write("|---|---|---|---|\n")
        for r in rows:
            djia = format_camelot(r["djia_camelot"]) if r["djia_camelot"] else "—"
            duc = (f"{r['djuced_key_raw']} → {r['djuced_camelot'] or '?'}"
                   if r["djuced_key_raw"] else "—")
            f.write(f"| {Path(r['file_name']).name} | {djia} | {duc} "
                    f"| {label.get(r['status'], r['status'])} |\n")


def cmd_export_traktor(args):
    """Export to Traktor NML format."""
    print_section("Traktor Export")

    db_path = args.db or "db/djia.db"
    store = TrackStore(db_path)
    all_tracks = store.get_all_tracks()

    if not all_tracks:
        print("No tracks in database to export.")
        return 1

    print(f"Exporting {len(all_tracks)} tracks to Traktor format...\n")

    # Check if input Traktor NML exists
    traktor_nml = args.traktor_input
    if not Path(traktor_nml).exists():
        print(f"Note: Original Traktor collection.nml not found at: {traktor_nml}")
        print("Creating analysis-only export instead (no hot cues).")
        print("To add hot cues, provide path to your Collection.nml with --traktor-input")
        traktor_nml = None

    output_path = args.nml_path or "djia_export.nml"

    try:
        if traktor_nml:
            result = export_all_tracks(
                traktor_nml_path=traktor_nml,
                db_path=db_path,
                output_path=output_path
            )
            print(f"✓ Exported to: {result}")
        else:
            # Simple export without hot cues
            print(f"✓ Would export {len(all_tracks)} tracks to: {output_path}")
            print("  (Feature requires Traktor collection.nml as input)")

        return 0
    except FileNotFoundError as e:
        print(f"✗ Traktor collection not found: {e}")
        print("  Use --traktor-input to specify path to Collection.nml")
        return 1
    except Exception as e:
        print(f"✗ Export failed: {e}")
        return 1


def cmd_export_rekordbox(args):
    """Export to Rekordbox XML (BPM, key, hot/memory cues)."""
    from .rekordbox.exporter import export_rekordbox_xml

    print_section("Rekordbox Export")
    db_path = args.db or "db/djia.db"
    if not TrackStore(db_path).get_all_tracks():
        print("No tracks in database to export.")
        return 1
    try:
        result = export_rekordbox_xml(db_path, args.xml_path, args.playlist)
    except Exception as e:
        print(f"Export failed: {e}")
        return 1
    print(f"Exported to: {result}")
    print("  Rekordbox: Preferences > Advanced > Database > 'rekordbox xml' -> select this file,")
    print("  then drag tracks from the 'rekordbox xml' tree into your Collection.")
    return 0


def cmd_bassline(args):
    """Score bassline types for tracks already in the DB (no re-analysis)."""
    from .dsp.bassline_backfill import backfill_bassline
    from .dsp.bassline_engine import BASSLINE_KEYS, bassline_tags

    print_section("Bassline Types")
    db_path = args.db or "db/djia.db"
    result = backfill_bassline(
        db_path, track_ids=args.track_id, only_missing=args.only_missing,
        workers=max(1, args.workers),
    )
    print(f"Scored: {result['scored']}  Skipped: {result['skipped']}  Errors: {result['errors']}")

    profiles = result['results']
    if not profiles:
        return 1 if result['errors'] else 0

    store = TrackStore(db_path)
    names = {t['id']: t['file_name'] for t in store.get_all_tracks()}
    short = [k.replace('bassline_', '') for k in BASSLINE_KEYS]
    if len(profiles) <= 25:
        rows = [
            [tid, names.get(tid, '')[:44]]
            + ['-' if p.get(k) is None else f"{p[k]:.2f}" for k in BASSLINE_KEYS]
            + [', '.join(bassline_tags(p))]
            for tid, p in sorted(profiles.items())
        ]
        print(tabulate(rows, headers=['ID', 'File'] + short + ['Tags'], tablefmt='grid'))
    else:
        counts = [
            sum(1 for p in profiles.values() if (p.get(k) or 0) >= 0.6) for k in BASSLINE_KEYS
        ]
        print("\nTracks scoring >= 0.6 per type:")
        print(tabulate([counts], headers=short, tablefmt='grid'))
    return 1 if result['errors'] and not result['scored'] else 0


def cmd_dj_set(args):
    """Build a two-peak DJ set from the library (profiles: aperitivo, latenight)."""
    from dataclasses import replace
    from .ai.aperitivo_set import PROFILES, export_set_xlsx, make_set

    profile = PROFILES[args.profile]
    if args.max_rms is not None:
        profile = replace(profile, max_rms=args.max_rms)
    if args.min_rms is not None:
        profile = replace(profile, min_rms=args.min_rms)
    out = args.out or f"results/{profile.name}_set.xlsx"

    print_section(profile.title)
    db_path = args.db or "db/djia.db"
    rows = make_set(db_path, profile, minutes=args.minutes,
                    vocal_weight=args.vocal_weight, beam_width=args.beam)
    if not rows:
        print("No tracks matched the pool filters.")
        return 1

    def clock(s):
        return f"{int(s) // 3600}:{(int(s) % 3600) // 60:02d}"

    table = [[r['position'], clock(r['start']), r['id'],
              ((r.get('artist') or '') + ' - ' + (r.get('title') or r['file_name']))[:52],
              f"{r['bpm']:.1f}", r['camelot_key'], f"{r['energy']:.2f}", f"{r['target']:.2f}",
              f"{r['vocal']:.2f}", r['bassline']] for r in rows]
    print(tabulate(table, headers=['#', 'Start', 'ID', 'Track', 'BPM', 'Key', 'Energy',
                                   'Target', 'Vocal', 'Bassline'], tablefmt='grid'))
    print(f"{len(rows)} tracks, {clock(rows[-1]['end'])} total")
    export_set_xlsx(rows, out, args.minutes, profile)
    print(f"Saved: {out}")
    return 0


def cmd_anchored_playlist(args):
    """Build a playlist that keeps the given anchor tracks and fills the rest from the library."""
    print_section("Anchored Playlist")

    from .matching.anchored_playlist import build_anchored_playlist

    db_path = args.db or "db/djia.db"
    try:
        result = build_anchored_playlist(
            db_path,
            anchors=args.anchors,
            n_tracks=args.n_tracks,
            keep_anchor_order=not args.free_order,
            min_link=args.min_link,
            max_bpm_step=args.max_bpm_step,
            exclude=args.exclude or [],
            pool_size=args.pool_size,
            use_cache=not args.no_cache,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}")
        return 1

    print(f"Similarity blocks: {', '.join(result['blocks'])}")
    print(f"{'#':>3}  {'ID':>5}  {'Link':>5}  {'BPM':>6}  {'Key':>4}  Track")
    anchor_pos = set(result["anchor_positions"])
    for k, (tid, label) in enumerate(zip(result["ids"], result["labels"])):
        link = "" if k == 0 else f"{result['links'][k - 1]:.2f}"
        bpm = "" if result["bpm"][k] is None else f"{result['bpm'][k]:.1f}"
        flag = "*" if k in anchor_pos else " "
        weak = "!" if k > 0 and (k - 1) in result["weak_links"] else " "
        print(f"{k + 1:>3}{flag} {tid:>5}  {link:>5}{weak} {bpm:>6}  {result['keys'][k] or '':>4}  {label[:60]}")
    print(f"\nTotal {result['total']:.2f}, mean link {result['mean_link']:.3f}, "
          f"{len(result['weak_links'])} weak link(s)  (* anchor, ! breaks --min-link/--max-bpm-step)")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write("track_id,position,link_from_previous,bpm,key,name,is_anchor\n")
            for k, tid in enumerate(result["ids"]):
                link = "" if k == 0 else f"{result['links'][k - 1]:.4f}"
                name = result["labels"][k].replace('"', "'")
                bpm = "" if result["bpm"][k] is None else f"{result['bpm'][k]:.2f}"
                fh.write(f'{tid},{k + 1},{link},{bpm},{result["keys"][k] or ""},"{name}",{int(k in anchor_pos)}\n')
        print(f"Wrote {args.output}")
    return 0


def cmd_recommend(args):
    """Print the "what you are after -> track" table for every track matching the query."""
    print_section("Recommend")

    from .matching.recommend import NEEDS, TrackRecommender

    db_path = args.db or "db/djia.db"
    if not Path(db_path).exists():
        print(f"Error: database {db_path} not found")
        return 1
    if bool(args.query) == args.all:
        print("Error: give a track, or --all for the whole library")
        return 1
    if args.all:
        from .matching.recommend_export import export_recommendations_xlsx
        try:
            count = export_recommendations_xlsx(db_path, args.output)
        except (ValueError, PermissionError) as exc:  # PermissionError: the file is open in Excel
            print(f"Error: {exc}")
            return 1
        print(f"Wrote {count} tracks to {args.output}")
        return 0
    try:
        recommender = TrackRecommender(db_path)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    track_ids = recommender.find(" ".join(args.query))
    if not track_ids:
        print(f"No analyzed track matches: {' '.join(args.query)}")
        return 1

    def bpm(value):
        return "N/A" if value is None else f"{value:.0f}"

    for track_id in track_ids[:args.limit]:
        track = recommender.info(track_id)
        print(f"\n{track['label']} (ID {track_id}, {bpm(track['bpm'])} BPM, {track['key'] or 'N/A'})")
        rows = [
            [NEEDS[p["need"]], p["label"][:60], p["id"], bpm(p["bpm"]), p["key"] or "N/A",
             f"{p['bassline']:.2f}", f"{p['overall']:.2f}", f"{p['stability']:.0%}"]
            for p in recommender.recommend(track_id)
        ]
        print(tabulate(rows, headers=["Cosa cerchi", "Traccia", "ID", "BPM", "Key", "Bassline", "Complesso",
                                      "Stabilita"], tablefmt="github", disable_numparse=True))
    if len(track_ids) > args.limit:
        print(f"\n{len(track_ids) - args.limit} more match(es) not shown - narrow the text or raise --limit")
    return 0


def cmd_bridge(args):
    """Print the tracks that best connect two others."""
    print_section("Bridge")

    from .matching.bridge import TRAITS, find_bridges
    from .matching.recommend import TrackRecommender

    pair = [q for q in (args.start, args.end) if q is not None]
    block = args.from_tracks is not None and args.to_tracks is not None
    if len(pair) == 2 and args.from_tracks is None and args.to_tracks is None:
        starts, stops = [args.start], [args.end]
    elif block and not pair:
        starts, stops = args.from_tracks, args.to_tracks
    else:
        print("Error: give two tracks (bridge A C) or two blocks (bridge --from A1 A2 --to C1 C2)")
        return 1
    db_path = args.db or "db/djia.db"
    if not Path(db_path).exists():
        print(f"Error: database {db_path} not found")
        return 1
    try:
        recommender = TrackRecommender(db_path)
        ends = []
        for queries in (starts, stops):
            ends.append([])
            for query in queries:
                found = recommender.find(query)
                if len(found) != 1:
                    print(f"'{query}' matches {len(found)} tracks - use one ID" + (":" if found else ""))
                    for track_id in found[:15]:
                        print(f"  {track_id:>5}  {recommender.labels[track_id]}")
                    return 1
                ends[-1].append(found[0])
        result = find_bridges(recommender, *ends, top_n=args.limit)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    def bpm(value):
        return "N/A" if value is None else f"{value:.0f}"

    for name, track_id in [("A", i) for i in ends[0]] + [("C", i) for i in ends[1]]:
        track = recommender.info(track_id)
        print(f"{name}: {track['label']} (ID {track_id}, {bpm(track['bpm'])} BPM, {track['key'] or 'N/A'})")
    print(f"Passaggio diretto A-C: {result['direct']:.2f}\n")

    def names(traits):
        return ", ".join(TRAITS[t] for t in traits) or "-"

    rows = [[b["label"][:50], b["id"], bpm(b["bpm"]), b["key"] or "N/A", f"{b['link_start']:.2f}",
             f"{b['link_end']:.2f}", names(b["from_start"]), names(b["from_end"]), names(b["both"])]
            for b in result["bridges"]]
    print(tabulate(rows, headers=["Bridge", "ID", "BPM", "Key", "Con A", "Con C", "Solo da A", "Solo da C",
                                  "In comune"], tablefmt="github", disable_numparse=True))
    if not result["bridges"] or result["bridges"][0]["score"] <= result["direct"]:
        print("\nNessuna bridge migliora il passaggio diretto: puoi andare da A a C senza ponte.")
    return 0


def cmd_cluster_library(args):
    """Group tracks into clusters (crates) from the multi-block feature embedding."""
    print_section("Track Clustering")

    from .matching.clustering import cluster_library, cluster_stability, describe_clusters, embed_library

    db_path = args.db or "db/djia.db"

    try:
        cut = dict(
            n_clusters=args.n_clusters,
            distance_threshold=args.distance_threshold,
            algorithm=args.algorithm,
            min_cluster_size=args.min_cluster_size,
        )
        labels = cluster_library(db_path=db_path, **cut)
        _, _, used = embed_library(db_path)
    except FileNotFoundError:
        print(f"Database not found: {db_path}")
        return 1
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    if not labels:
        print("No analyzed tracks to cluster.")
        return 1

    summaries = describe_clusters(labels, db_path=db_path)
    n_real = len([s for s in summaries if s['cluster'] != 0])
    print(f"{len(labels)} tracks grouped into {n_real} cluster(s) "
          f"from blocks: {', '.join(f'{b}({d})' for b, d in used.items())}")
    noise = [s for s in summaries if s['cluster'] == 0]
    if noise:
        print(f"Cluster 0 = {noise[0]['size']} unclustered tracks (HDBSCAN noise)")
    print()

    def fmt(value, spec):
        return format(value, spec) if value is not None else 'N/A'

    have_essentia = any(s['happy_mean'] is not None for s in summaries)
    headers = ['Cluster', 'Size', 'BPM', 'Key', 'Sub', 'Vocal']
    if have_essentia:
        headers += ['Happy', 'Relax', 'Aggr', 'Appr']
    headers.append('Examples')
    rows = []
    for s in summaries:
        # Essentia's tempo is more reliable than ours when it has been imported
        bpm_mean = s['essentia_bpm_mean'] if s['essentia_bpm_mean'] is not None else s['bpm_mean']
        row = [
            s['cluster'],
            s['size'],
            fmt(bpm_mean, '.0f'),
            s['camelot_key'] or 'N/A',
            fmt(s['sub_ratio_mean'], '.2f'),
            fmt(s['vocal_presence_mean'], '.2f'),
        ]
        if have_essentia:
            row += [fmt(s['happy_mean'], '.2f'), fmt(s['relaxed_mean'], '.2f'),
                    fmt(s['aggressive_mean'], '.2f'), fmt(s['approachability_mean'], '.2f')]
        row.append(', '.join(str(e)[:18] for e in s['examples']))
        rows.append(row)
    print(tabulate(rows, headers=headers, tablefmt='grid'))

    if args.stability:
        stab =cluster_stability(db_path=db_path, **{k: v for k, v in cut.items() if v is not None})
        print(f"\nStability over 80% resamples: ARI {stab['mean_ari']:.2f} ± {stab['std_ari']:.2f} "
              "(1 = identical groupings)")
    return 0


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='DJIA: DJ Mixing Analytics',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python -m src.cli analyze                    # Analyze data/ directory
  python -m src.cli analyze --data-dir /path   # Analyze custom directory
  python -m src.cli analyze --workers 4        # Analyze using 4 parallel workers
  python -m src.cli list-tracks                # Show all tracks
  python -m src.cli find-similar 1 --top-k 5   # Find tracks similar to ID 1
  python -m src.cli generate-playlist 1 10 5   # Create 5-track playlist from 1→10
  python -m src.cli cluster-library --n-clusters 8   # Group similar tracks into 8 clusters
  python -m src.cli anchored-playlist 878 1080 1120 -n 20 --min-link 0.2   # Keep 3 anchors, fill to 20
  python -m src.cli export-traktor out.nml     # Export to Traktor
  python -m src.cli spectrogram 1              # Save spectrogram .npy for track ID 1
        '''
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze audio library or track')
    analyze_parser.add_argument('--data-dir', help='Data directory (default: data/)')
    analyze_parser.add_argument('--track', help='Analyze single track by path')
    analyze_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    analyze_parser.add_argument('--skip-existing', action='store_true',
                                help='Skip already-analyzed tracks')
    analyze_parser.add_argument('--workers', type=int, default=os.cpu_count(),
                                help='Number of parallel worker processes for library analysis '
                                     '(default: CPU count; use 1 for the old sequential behavior). '
                                     'Ignored when --track is used.')
    analyze_parser.set_defaults(func=cmd_analyze)

    # List tracks command
    list_parser = subparsers.add_parser('list-tracks', help='List all analyzed tracks')
    list_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    list_parser.add_argument('--limit', type=int, default=100, help='Max tracks to show')
    list_parser.set_defaults(func=cmd_list_tracks)

    # Find similar command
    similar_parser = subparsers.add_parser('find-similar', help='Find similar tracks')
    similar_parser.add_argument('track_id', type=int, help='Track ID to find matches for')
    similar_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    similar_parser.add_argument('--top-k', type=int, default=5, help='Number of results')
    similar_parser.set_defaults(func=cmd_find_similar)

    # Generate playlist command
    playlist_parser = subparsers.add_parser('generate-playlist', help='Generate a DJ playlist')
    playlist_parser.add_argument('start_id', type=int, help='Starting track ID')
    playlist_parser.add_argument('end_id', type=int, help='Ending track ID')
    playlist_parser.add_argument('steps', type=int, nargs='?', default=5, help='Number of steps')
    playlist_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    playlist_parser.set_defaults(func=cmd_generate_playlist)

    # Generate setlist command
    setlist_parser = subparsers.add_parser(
        'generate-setlist', help='Generate a data-driven 5-phase setlist with mix sheets')
    setlist_parser.add_argument('--tracks', type=int, default=28,
                                help='Number of tracks in the set (default: 28)')
    setlist_parser.add_argument('--output', default='results/setlist_5phase.md',
                                help='Output markdown path')
    setlist_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    setlist_parser.add_argument('--skip-mix-sheets', action='store_true',
                                help='Skip audio-based mix points (much faster)')
    setlist_parser.set_defaults(func=cmd_generate_setlist)

    # Spectrogram command
    spectrogram_parser = subparsers.add_parser(
        'spectrogram', help='Regenerate the .npy spectrogram for an already-analyzed track')
    spectrogram_parser.add_argument('track_id', type=int, help='Track ID to compute a spectrogram for')
    spectrogram_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    spectrogram_parser.add_argument('--spectrogram-dir', default=DEFAULT_SPECTROGRAM_DIR,
                                    help=f'Output directory (default: {DEFAULT_SPECTROGRAM_DIR})')
    spectrogram_parser.set_defaults(func=cmd_spectrogram)

    # Bassline types command
    bassline_parser = subparsers.add_parser(
        'bassline', help='Score bassline types (rolling/deep-sub/offbeat/acid/staccato/drone) '
                         'for tracks already in the DB')
    bassline_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    bassline_parser.add_argument('--track-id', type=int, nargs='+',
                                 help='Only these track ids (default: every analyzed track)')
    bassline_parser.add_argument('--only-missing', action='store_true',
                                 help='Skip tracks that already have all six scores')
    bassline_parser.add_argument('--workers', type=int, default=1,
                                 help='Worker processes (default: 1; each loads a full track)')
    bassline_parser.set_defaults(func=cmd_bassline)

    # DJ set command (profiles)
    djset_parser = subparsers.add_parser(
        'dj-set', aliases=['aperitivo'],
        help='Build a two-peak DJ set (profiles: aperitivo, latenight) and export an Excel tracklist')
    djset_parser.add_argument('--profile', choices=['aperitivo', 'latenight'], default='aperitivo',
                              help='Set style (default: aperitivo)')
    djset_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    djset_parser.add_argument('--minutes', type=float, default=120.0, help='Set length (default: 120)')
    djset_parser.add_argument('--max-rms', type=float, default=None,
                              help='Override the profile loudness ceiling for the pool')
    djset_parser.add_argument('--min-rms', type=float, default=None,
                              help='Override the profile loudness floor for the pool')
    djset_parser.add_argument('--vocal-weight', type=float, default=None,
                              help='Override vocal bonus (>0 favours vocals, <0 avoids them)')
    djset_parser.add_argument('--beam', type=int, default=40, help='Beam width (default: 40)')
    djset_parser.add_argument('--out', default=None,
                              help='Excel output path (default: results/<profile>_set.xlsx)')
    djset_parser.set_defaults(func=cmd_dj_set)

    # Anchored playlist command
    anchored_parser = subparsers.add_parser(
        'anchored-playlist',
        help='Build an optimized playlist around fixed anchor tracks from the whole library')
    anchored_parser.add_argument('anchors', type=int, nargs='+', help='Anchor track IDs (kept in this order)')
    anchored_parser.add_argument('-n', '--n-tracks', type=int, default=20, help='Playlist length (default: 20)')
    anchored_parser.add_argument('--free-order', action='store_true',
                                 help='Let the optimizer choose the order of the anchors')
    anchored_parser.add_argument('--min-link', type=float, default=0.0,
                                 help='Avoid links with similarity below this (soft constraint)')
    anchored_parser.add_argument('--max-bpm-step', type=float, default=None,
                                 help='Avoid BPM jumps larger than this between neighbours (soft constraint)')
    anchored_parser.add_argument('--exclude', type=int, nargs='*', help='Track IDs never to use as fillers')
    anchored_parser.add_argument('--pool-size', type=int, default=80,
                                 help='Candidate neighbours kept per anchor (default: 80)')
    anchored_parser.add_argument('--no-cache', action='store_true', help='Do not read/write db/similarity_cache.npz')
    anchored_parser.add_argument('--output', help='Also write the playlist to this CSV')
    anchored_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    anchored_parser.set_defaults(func=cmd_anchored_playlist)

    # Recommend command
    recommend_parser = subparsers.add_parser(
        'recommend', help='One pick per need for a track: same bassline, bassline + mood, overall, compromise')
    recommend_parser.add_argument('query', nargs='*', help='Track ID, or words from artist/title/file name')
    recommend_parser.add_argument('--all', action='store_true',
                                  help='Whole library to Excel, with the set phase of every track')
    recommend_parser.add_argument('--output', default='results/tracce_consigliate.xlsx',
                                  help='Excel file for --all (default: results/tracce_consigliate.xlsx)')
    recommend_parser.add_argument('--limit', type=int, default=10, help='Max matching tracks to show (default: 10)')
    recommend_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    recommend_parser.set_defaults(func=cmd_recommend)

    # Bridge command
    bridge_parser = subparsers.add_parser('bridge', help='Tracks that connect two others (from A to C through B)')
    bridge_parser.add_argument('start', nargs='?', help='Track A: ID, or quoted words from artist/title/file name')
    bridge_parser.add_argument('end', nargs='?', help='Track C: ID, or quoted words from artist/title/file name')
    bridge_parser.add_argument('--from', dest='from_tracks', nargs='+', metavar='TRACK',
                               help='Block A: several tracks, instead of a single one')
    bridge_parser.add_argument('--to', dest='to_tracks', nargs='+', metavar='TRACK', help='Block C')
    bridge_parser.add_argument('--limit', type=int, default=10, help='Number of bridges to show (default: 10)')
    bridge_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    bridge_parser.set_defaults(func=cmd_bridge)

    # Cluster library command
    cluster_parser = subparsers.add_parser(
        'cluster-library', help='Group tracks into clusters from the multi-block feature embedding')
    cluster_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    cluster_group = cluster_parser.add_mutually_exclusive_group()
    cluster_group.add_argument('--n-clusters', type=int, default=None,
                               help='Number of clusters (default: about sqrt(n)/3, max 12)')
    cluster_group.add_argument('--distance-threshold', type=float, default=None,
                               help='Cut an agglomerative tree at this cosine-distance level')
    cluster_parser.add_argument('--algorithm', choices=['kmeans', 'agglomerative', 'hdbscan'],
                                default=None,
                                help='kmeans (default; most stable), agglomerative, or hdbscan')
    cluster_parser.add_argument('--min-cluster-size', type=int, default=None,
                                help='HDBSCAN minimum cluster size')
    cluster_parser.add_argument('--stability', action='store_true',
                                help='Also report resampling stability (adjusted Rand index)')
    cluster_parser.set_defaults(func=cmd_cluster_library)

    # Export Traktor command
    traktor_parser = subparsers.add_parser('export-traktor', help='Export to Traktor NML')
    traktor_parser.add_argument('nml_path', nargs='?', default='djia_export.nml',
                                help='Output NML file path')
    traktor_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    traktor_parser.add_argument('--traktor-input', default='Collection.nml',
                                help='Path to Traktor Collection.nml (optional, for hot cues)')
    traktor_parser.set_defaults(func=cmd_export_traktor)

    # Export Rekordbox command
    rb_parser = subparsers.add_parser('export-rekordbox', help='Export to Rekordbox XML')
    rb_parser.add_argument('xml_path', nargs='?', default='results/djia_rekordbox.xml',
                           help='Output XML path (default: results/djia_rekordbox.xml)')
    rb_parser.add_argument('--db', help='Database path (default: db/djia.db)')
    rb_parser.add_argument('--playlist', default='DJIA', help='Playlist name (default: DJIA)')
    rb_parser.set_defaults(func=cmd_export_rekordbox)

    # DJUCED key cross-check command
    crosscheck_parser = subparsers.add_parser(
        'crosscheck-djuced',
        help="Compare DJIA's detected keys against the keys DJUCED has stored")
    crosscheck_parser.add_argument('--db', help='DJIA database path (default: db/djia.db)')
    crosscheck_parser.add_argument('--djuced-input',
                                   help='Path to DJUCED.db (default: ~/Documents/DJUCED/DJUCED.db)')
    crosscheck_parser.add_argument('--output',
                                   help='Optional Markdown report path (e.g. results/key_crosscheck.md)')
    crosscheck_parser.set_defaults(func=cmd_crosscheck_djuced)

    # Parse and execute
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 0

    if hasattr(args, 'func'):
        return args.func(args)

    parser.print_help()
    return 0


if __name__ == '__main__':
    sys.exit(main())
