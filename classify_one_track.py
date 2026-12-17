#!/usr/bin/env python3
from __future__ import annotations

import importlib.metadata as importlib_metadata
import os
import sys
import types
from pathlib import Path


MODEL_ID = "dima806/music_genres_classification"
TRACKS_DIR = Path("data/tracks")


def _prepare_hf_cache() -> None:
    """Use a project-local writable Hugging Face cache path."""
    hf_home = Path(".cache/hf").resolve()
    hf_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_home))


def _import_pipeline():
    """
    Import transformers.pipeline with a fallback for broken local installations.

    Some locked environments have incompatible optional dependency versions in
    user-site packages. We bypass strict checks only when normal import fails.
    """
    try:
        from transformers.pipelines import pipeline  # type: ignore

        return pipeline
    except Exception:
        # Disable accelerate detection to avoid importing unrelated/broken extras.
        real_version = importlib_metadata.version

        def patched_version(name: str) -> str:
            if name == "accelerate":
                raise importlib_metadata.PackageNotFoundError(name)
            return real_version(name)

        importlib_metadata.version = patched_version  # type: ignore[assignment]

        dep_mod = types.ModuleType("transformers.dependency_versions_check")

        def dep_version_check(*_args, **_kwargs):
            return None

        dep_mod.dep_version_check = dep_version_check  # type: ignore[attr-defined]
        sys.modules["transformers.dependency_versions_check"] = dep_mod

        # Remove partial imports from the failed first attempt.
        for name in list(sys.modules):
            if name == "transformers" or name.startswith("transformers."):
                del sys.modules[name]
        sys.modules["transformers.dependency_versions_check"] = dep_mod

        from transformers.pipelines import pipeline  # type: ignore

        return pipeline


def _pick_track() -> Path:
    tracks = sorted(TRACKS_DIR.glob("*.mp3"))
    if not tracks:
        raise FileNotFoundError(f"No mp3 files found in {TRACKS_DIR}")
    return tracks[0]


def main() -> int:
    _prepare_hf_cache()
    track = Path(sys.argv[1]) if len(sys.argv) > 1 else _pick_track()
    if not track.exists():
        raise FileNotFoundError(f"Track not found: {track}")
    print(f"Using track: {track}")

    try:
        pipeline = _import_pipeline()
        classifier = pipeline("audio-classification", model=MODEL_ID)
        result = classifier(str(track), top_k=5)
        print(result)
        return 0
    except Exception as exc:
        print(f"Classification failed: {exc}", file=sys.stderr)
        print(
            "If this machine is offline, pre-download the model or run with network access.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
