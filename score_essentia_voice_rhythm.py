"""
Score tracks with Essentia: voice/instrumental + gender (Discogs-EffNet heads), beat tracking
(RhythmExtractor2013 multifeature) and onset detection (OnsetRate). Writes ONE combined CSV.

Runs inside WSL/Linux (essentia-tensorflow has no Windows build); see score_essentia_moods.py for the
one-time setup. Extra models needed in ~/essentia-models (each .pb with its .json):
    classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1
    classification-heads/gender/gender-discogs-effnet-1

Usage:
    ~/essentia-env/bin/python score_essentia_voice_rhythm.py TRACKS.tsv OUT.csv [--workers N] [--ids ID ...]
    ~/essentia-env/bin/python score_essentia_voice_rhythm.py TRACKS.tsv OUT.csv --onsets-only   # repair onsets

TRACKS.tsv: track_id<TAB>file_name<TAB>absolute WSL path. Resumable (ids already in OUT.csv are skipped);
per-track failures are printed and skipped. Load the CSV into the DB with import_essentia_voice_rhythm.py.

CSV columns:
    voice_prob   P(voice) from the voice/instrumental head (instrumental = 1 - voice_prob)
    female_prob  P(female) from the gender head. Only meaningful when voice_prob is high.
    bpm, beat_confidence, n_beats   RhythmExtractor2013 (multifeature, 44.1 kHz). Confidence > ~1.5 is good.
    onset_rate   onsets per second (OnsetRate)
    beats_json / onsets_json   JSON lists of times in seconds, rounded to milliseconds
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool

# keep each worker light: N workers x TF threads would oversubscribe the CPU
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

MODEL_DIR = os.path.expanduser("~/essentia-models/")
HEADS = {  # name: (graph file, positive-class index)
    "voice_prob": ("voice_instrumental-discogs-effnet-1.pb", 1),  # classes: instrumental, voice
    "female_prob": ("gender-discogs-effnet-1.pb", 0),  # classes: female, male
}
COLUMNS = ["id", "name", "voice_prob", "female_prob", "bpm", "beat_confidence", "n_beats",
           "onset_rate", "beats_json", "onsets_json"]

_state = {}


def _init() -> None:
    import essentia.standard as es

    _state["es"] = es
    _state["embed"] = es.TensorflowPredictEffnetDiscogs(
        graphFilename=MODEL_DIR + "discogs-effnet-bs64-1.pb", output="PartitionedCall:1")
    _state["heads"] = {
        k: (es.TensorflowPredict2D(graphFilename=MODEL_DIR + f, output="model/Softmax"), pos)
        for k, (f, pos) in HEADS.items()
    }
    # NOTE: OnsetRate (and, to be safe, RhythmExtractor2013) must be created per track: a reused
    # OnsetRate instance returns no onsets after its first call.


def _score(job):
    tid, name, path = job
    try:
        es = _state["es"]
        a16 = es.MonoLoader(filename=path, sampleRate=16000, resampleQuality=4)()
        emb = _state["embed"](a16)
        voice = {k: float(m(emb).mean(0)[pos]) for k, (m, pos) in _state["heads"].items()}
        a44 = es.MonoLoader(filename=path, sampleRate=44100)()
        bpm, beats, conf, _, _ = es.RhythmExtractor2013(method="multifeature")(a44)
        onsets, rate = es.OnsetRate()(a44)
        return [tid, name, f"{voice['voice_prob']:.4f}", f"{voice['female_prob']:.4f}", f"{bpm:.3f}",
                f"{conf:.3f}", len(beats), f"{rate:.3f}",
                json.dumps([round(float(x), 3) for x in beats], separators=(",", ":")),
                json.dumps([round(float(x), 3) for x in onsets], separators=(",", ":"))]
    except Exception as exc:  # keep going; failures are reported, not fatal
        return ("FAIL", tid, name, str(exc))


def _redo_onsets(job):
    """Recompute only the onsets for one existing CSV row (see --onsets-only)."""
    tid, path = job
    try:
        es = _state["es"]
        a44 = es.MonoLoader(filename=path, sampleRate=44100)()
        onsets, rate = es.OnsetRate()(a44)
        return tid, f"{rate:.3f}", json.dumps([round(float(x), 3) for x in onsets], separators=(",", ":"))
    except Exception as exc:
        return ("FAIL", tid, str(exc))


def _run_onsets_only(args) -> None:
    """Rewrite onset_rate/onsets_json in OUT.csv, keeping every other column as is."""
    csv.field_size_limit(2**31 - 1)
    paths = {l.split("\t")[0]: l.rstrip("\n").split("\t")[2] for l in open(args.tsv, encoding="utf-8") if l.strip()}
    with open(args.out, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_id = {r["id"]: r for r in rows}
    jobs = [(r["id"], paths[r["id"]]) for r in rows if r["id"] in paths]
    print(f"recomputing onsets for {len(jobs)} tracks, {args.workers} workers", flush=True)
    with Pool(args.workers, initializer=_init) as pool:
        for n, res in enumerate(pool.imap_unordered(_redo_onsets, jobs), 1):
            if res[0] == "FAIL":
                print(f"FAIL {res[1]}: {res[2]}", flush=True)
                continue
            by_id[res[0]]["onset_rate"], by_id[res[0]]["onsets_json"] = res[1], res[2]
            if n % 100 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)}", flush=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, args.out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tsv")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--onsets-only", action="store_true",
                    help="recompute only onset_rate/onsets_json of the rows already in OUT.csv")
    args = ap.parse_args()
    if args.onsets_only:
        return _run_onsets_only(args)

    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="", encoding="utf-8") as fh:
            done = {r["id"] for r in csv.DictReader(fh)}
    jobs = [l.rstrip("\n").split("\t") for l in open(args.tsv, encoding="utf-8") if l.strip()]
    jobs = [j for j in jobs if j[0] not in done and (not args.ids or j[0] in set(args.ids))]
    print(f"{len(done)} already done, {len(jobs)} to score, {args.workers} workers", flush=True)

    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as fo, \
            Pool(args.workers, initializer=_init) as pool:
        w = csv.writer(fo)
        if new_file:
            w.writerow(COLUMNS)
        for n, res in enumerate(pool.imap_unordered(_score, jobs), 1):
            if res[0] == "FAIL":
                print(f"FAIL {res[1]} {res[2]}: {res[3]}", flush=True)
                continue
            w.writerow(res)
            fo.flush()
            if n % 25 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
