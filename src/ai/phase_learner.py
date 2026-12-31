"""Set phase learned from the energy tags of the tagging app (warm up, build, peak).

A small logistic regression on Essentia mood and tempo. Unlike ``phase_classifier`` it depends on the
user's own tags. There is no breakdown class because no energy tag means one. Tagged tracks get a
prediction from a model that did not see their tag, so comparing it with the tag is fair.
"""

import sqlite3
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TAG_PHASE = {"E1_Aperitivo_Lounge": "warmup", "E2_Warmup": "warmup", "E3_Mid_Groove": "build", "E4_Peak_Time": "peak"}
FEATURES = ("aggressive", "relaxed", "approachability", "happy", "bpm")
FOLDS = 5
MIN_PER_PHASE = 10
REGULARIZATION = 0.3  # stronger than the default 1.0: about a hundred tags only


def _load(db_path: str) -> tuple[dict[int, tuple], dict[int, str]]:
    """Return (features per track, phase per tagged track); empty when a table is missing."""
    conn = sqlite3.connect(db_path)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not {"track_tags", "essentia_mood", "essentia_rhythm"} <= tables:
            return {}, {}
        rows = conn.execute("SELECT m.track_id, m.aggressive, m.relaxed, m.approachability, m.happy, r.bpm "
                            "FROM essentia_mood m JOIN essentia_rhythm r USING (track_id) ORDER BY m.track_id")
        feats = {r[0]: r[1:] for r in rows if None not in r}
        tags = conn.execute("SELECT track_id, energy FROM track_tags ORDER BY track_id")
        return feats, {i: TAG_PHASE[e] for i, e in tags if e in TAG_PHASE and i in feats}
    finally:
        conn.close()


def learn_phases(db_path: str = "db/djia.db") -> dict[str, Any] | None:
    """
    Learn the phase of every track from the energy tags.

    Returns ``tracks`` ({id: {"phase", "probability"}}), ``accuracy`` (cross-validated), ``baseline``
    (always answering the most common tag) and ``n_tags``; None with fewer than MIN_PER_PHASE tags in a phase.
    """
    feats, tagged = _load(db_path)
    counts = {p: list(tagged.values()).count(p) for p in set(TAG_PHASE.values())}
    if min(counts.values()) < MIN_PER_PHASE:
        return None

    model = make_pipeline(StandardScaler(), LogisticRegression(C=REGULARIZATION))
    x_tag = np.array([feats[i] for i in tagged], dtype=float)
    y_tag = np.array(list(tagged.values()))
    accuracy = cross_val_score(model, x_tag, y_tag,
                               cv=RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=10, random_state=0)).mean()
    held_out = cross_val_predict(model, x_tag, y_tag, method="predict_proba",
                                 cv=StratifiedKFold(FOLDS, shuffle=True, random_state=0))
    model.fit(x_tag, y_tag)
    probabilities = dict(zip(feats, model.predict_proba(np.array(list(feats.values()), dtype=float)), strict=True))
    probabilities.update(zip(tagged, held_out, strict=True))
    return {
        "tracks": {i: {"phase": str(model.classes_[p.argmax()]), "probability": float(p.max())}
                   for i, p in probabilities.items()},
        "accuracy": float(accuracy),
        "baseline": max(counts.values()) / len(tagged),
        "n_tags": len(tagged),
    }
