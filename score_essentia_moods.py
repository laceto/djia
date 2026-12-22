"""
Score tracks with Essentia's pretrained Discogs-EffNet mood heads and write a CSV.

Runs inside WSL/Linux (essentia-tensorflow has no Windows build). The CSV is then loaded
into the DB on the Windows side with import_essentia_moods.py.

Setup (inside WSL, no sudo needed):
    python3 -m pip install --user --break-system-packages virtualenv
    ~/.local/bin/virtualenv ~/essentia-env && ~/essentia-env/bin/pip install essentia-tensorflow
    # models -> ~/essentia-models  (discogs-effnet-bs64-1.pb + the seven *-discogs-effnet-1.pb heads
    # and their .json, from https://essentia.upf.edu/models/)

Usage:
    ~/essentia-env/bin/python score_essentia_moods.py TRACKS.tsv OUT.csv [track_id ...]

TRACKS.tsv: one track per line, tab-separated: track_id, file_name, absolute WSL path.
Resumable: ids already present in OUT.csv are skipped; failures are logged and skipped.
"""
import csv
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import essentia.standard as es  # noqa: E402

MODEL_DIR = os.path.expanduser("~/essentia-models/")
SAMPLE_RATE = 16000  # the Discogs-EffNet models expect 16 kHz mono

# name: (graph file, output node, index of the positive class; None = regression, single output)
HEADS = {
    "danceability": ("danceability-discogs-effnet-1.pb", "model/Softmax", 0),
    "happy": ("mood_happy-discogs-effnet-1.pb", "model/Softmax", 0),
    "sad": ("mood_sad-discogs-effnet-1.pb", "model/Softmax", 1),
    "relaxed": ("mood_relaxed-discogs-effnet-1.pb", "model/Softmax", 1),
    "aggressive": ("mood_aggressive-discogs-effnet-1.pb", "model/Softmax", 0),
    "engagement": ("engagement_regression-discogs-effnet-1.pb", "model/Identity", None),
    "approachability": ("approachability_regression-discogs-effnet-1.pb", "model/Identity", None),
}


def main(tsv: str, out: str, only: set) -> None:
    embed = es.TensorflowPredictEffnetDiscogs(
        graphFilename=MODEL_DIR + "discogs-effnet-bs64-1.pb", output="PartitionedCall:1"
    )
    models = {
        k: es.TensorflowPredict2D(graphFilename=MODEL_DIR + f, output=node)
        for k, (f, node, _) in HEADS.items()
    }

    done = set()
    if os.path.exists(out):
        with open(out, newline="", encoding="utf-8") as fh:
            done = {row["id"] for row in csv.DictReader(fh)}
    rows = [l.rstrip("\n").split("\t") for l in open(tsv, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r[0] not in done and (not only or r[0] in only)]
    print(f"{len(done)} already done, {len(rows)} to score", flush=True)

    new_file = not os.path.exists(out)
    with open(out, "a", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo)
        if new_file:
            w.writerow(["id", "name"] + list(HEADS))
        for n, (tid, name, path) in enumerate(rows, 1):
            try:
                audio = es.MonoLoader(filename=path, sampleRate=SAMPLE_RATE, resampleQuality=4)()
                emb = embed(audio)
                vals = []
                for k, (_, _, pos) in HEADS.items():
                    pred = models[k](emb)  # (frames, n_outputs)
                    vals.append(float(pred.mean(0)[pos if pos is not None else 0]))
            except Exception as exc:  # keep going; failures are reported at the end
                print(f"FAIL {tid} {name}: {exc}", flush=True)
                continue
            w.writerow([tid, name] + [f"{v:.4f}" for v in vals])
            fo.flush()
            if n % 25 == 0 or n == len(rows):
                print(f"{n}/{len(rows)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], set(sys.argv[3:]))
