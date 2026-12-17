"""Recursive nearest-neighbor similarity chain from an analysis workbook."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _resolve_start_index(df: pd.DataFrame, start_track: str) -> int:
    """Resolve start track by exact match first, then case-insensitive contains."""
    if "file_name" not in df.columns:
        raise ValueError("Sheet must contain a 'file_name' column")

    exact = df.index[df["file_name"] == start_track].tolist()
    if len(exact) == 1:
        return int(exact[0])
    if len(exact) > 1:
        raise ValueError(
            f"Start track '{start_track}' is ambiguous: {len(exact)} exact matches"
        )

    lower = str(start_track).strip().lower()
    ci_exact = df.index[df["file_name"].str.lower() == lower].tolist()
    if len(ci_exact) == 1:
        return int(ci_exact[0])
    if len(ci_exact) > 1:
        raise ValueError(
            f"Start track '{start_track}' is ambiguous: {len(ci_exact)} case-insensitive exact matches"
        )

    contains = df.index[
        df["file_name"].str.contains(start_track, case=False, na=False, regex=False)
    ].tolist()
    if len(contains) == 1:
        return int(contains[0])
    if len(contains) > 1:
        preview = ", ".join(str(df.loc[i, "file_name"]) for i in contains[:5])
        raise ValueError(
            f"Start track '{start_track}' is ambiguous ({len(contains)} contains matches). "
            f"Examples: {preview}"
        )

    raise ValueError(f"Start track not found: {start_track}")


def _zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score normalize each column with population std; zero-variance cols stay 0."""
    means = df.mean()
    stds = df.std(ddof=0).replace(0, 1.0)
    return (df - means) / stds


def compute_recursive_similarity_chain(
    input_xlsx: str,
    start_track: str,
    count: int,
    *,
    sheet_name: str = "tracks",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Build a recursive nearest-neighbor chain in workbook feature space.

    Each hop chooses the nearest unvisited track to the current one.
    """
    if count < 1:
        raise ValueError("count must be >= 1")

    if not Path(input_xlsx).exists():
        raise FileNotFoundError(f"Workbook not found: {input_xlsx}")

    df = pd.read_excel(input_xlsx, sheet_name=sheet_name).copy()
    if df.empty:
        raise ValueError(f"Sheet '{sheet_name}' is empty")

    start_idx = _resolve_start_index(df, start_track)

    numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != "track_id"]
    feature_cols = [c for c in numeric_cols if pd.notna(df.loc[start_idx, c])]
    if not feature_cols:
        raise ValueError("No numeric non-null features available for the start track")

    candidates = df[df[feature_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    if candidates.empty:
        raise ValueError("No candidate tracks with complete feature rows")

    start_matches = candidates.index[candidates["file_name"] == df.loc[start_idx, "file_name"]]
    if len(start_matches) == 0:
        raise ValueError("Start track has missing values in selected feature columns")
    if len(start_matches) > 1:
        raise ValueError("Start track name is duplicated in candidate set")

    start_pos = int(start_matches[0])
    normalized = _zscore(candidates[feature_cols])
    matrix = normalized.to_numpy(dtype=np.float64)

    max_hops = min(int(count), len(candidates) - 1)
    visited = {start_pos}
    chain_positions = [start_pos]
    hop_distances = [0.0]
    current = start_pos

    for _ in range(max_hops):
        diffs = matrix - matrix[current]
        dists = np.sqrt(np.sum(diffs * diffs, axis=1))
        for v in visited:
            dists[v] = np.inf
        nxt = int(np.argmin(dists))
        if not np.isfinite(dists[nxt]):
            break
        chain_positions.append(nxt)
        hop_distances.append(float(dists[nxt]))
        visited.add(nxt)
        current = nxt

    chain = candidates.iloc[chain_positions].copy().reset_index(drop=True)
    chain.insert(0, "step", range(len(chain)))
    chain["distance_from_previous"] = hop_distances
    chain["source_workbook"] = str(input_xlsx)
    chain["source_sheet"] = sheet_name

    meta = {
        "input_xlsx": str(input_xlsx),
        "sheet_name": sheet_name,
        "start_track_resolved": str(chain.loc[0, "file_name"]),
        "requested_count": int(count),
        "returned_similar_count": int(max(0, len(chain) - 1)),
        "candidate_pool_size": int(len(candidates)),
        "feature_count": int(len(feature_cols)),
        "feature_columns": ", ".join(feature_cols),
    }
    return chain, meta


def export_recursive_similarity_chain(
    input_xlsx: str,
    start_track: str,
    count: int,
    *,
    output_xlsx: str = "results/recursive_similarity_chain.xlsx",
    sheet_name: str = "tracks",
) -> Tuple[pd.DataFrame, Dict[str, object], str]:
    """Compute recursive chain and save it to an Excel workbook."""
    chain, meta = compute_recursive_similarity_chain(
        input_xlsx=input_xlsx,
        start_track=start_track,
        count=count,
        sheet_name=sheet_name,
    )

    out = Path(output_xlsx)
    out.parent.mkdir(parents=True, exist_ok=True)

    meta_df = pd.DataFrame(
        [{"key": key, "value": value} for key, value in meta.items()]
    )
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        chain.to_excel(writer, sheet_name="recursive_chain", index=False)
        meta_df.to_excel(writer, sheet_name="meta", index=False)

    return chain, meta, str(out)
