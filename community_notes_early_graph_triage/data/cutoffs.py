"""Turn the 48-hour rating archive into one cutoff's graph.

Keep-last runs only after ratings later than the cutoff are removed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from community_notes_early_graph_triage.config import HOUR_MS
from community_notes_early_graph_triage.data.graph import rating_millis, write_graph
from community_notes_early_graph_triage.data.labels import assign_pool
from community_notes_early_graph_triage.data.stream_ratings import dedup_later


def ratings_at_cutoff(ratings: pd.DataFrame, notes: pd.DataFrame, cutoff_h: int) -> pd.DataFrame:
    frame = ratings.copy()
    frame["note_id"] = frame["note_id"].astype(str)
    created = notes.set_index(notes["note_id"].astype(str))["created_ms"]
    frame["created_ms"] = frame["note_id"].map(created)
    frame = frame.loc[frame["created_ms"].notna()].copy()
    frame["rating_ms"] = rating_millis(frame["rating_ms"])
    limit = frame["created_ms"].astype("int64") + cutoff_h * HOUR_MS
    kept = frame.loc[frame["rating_ms"] <= limit]
    return dedup_later(kept.drop(columns=["created_ms"]))


def pool_at_cutoff(status: pd.DataFrame, cutoff_h: int, holdout_start: str) -> pd.DataFrame:
    pool = assign_pool(status, cutoff_h)
    pool["note_id"] = pool["note_id"].astype(str)
    pool["created_ms"] = pool["created_ms"].astype("int64")
    holdout_ms = int(pd.Timestamp(holdout_start, tz="UTC").value // 10**6)
    pool["split"] = ["train" if created < holdout_ms else "holdout" for created in pool["created_ms"]]
    return pool.reset_index(drop=True)


def write_cutoff(ratings: pd.DataFrame, status: pd.DataFrame, cutoff_h: int, holdout_start: str, out_dir: Path) -> dict:
    notes = pd.DataFrame(
        {
            "note_id": status["noteId"].astype(str),
            "created_ms": status["createdAtMillis"].astype("int64"),
        }
    ).drop_duplicates("note_id")
    notes["cutoff_ms"] = notes["created_ms"] + cutoff_h * HOUR_MS
    pool = pool_at_cutoff(status, cutoff_h, holdout_start)
    censored = ratings_at_cutoff(ratings, notes, cutoff_h)
    out_dir.mkdir(parents=True, exist_ok=True)
    notes.to_parquet(out_dir / "window_notes.parquet", index=False)
    pool.to_parquet(out_dir / "pool.parquet", index=False)
    report = write_graph(censored, notes, pool, out_dir)
    report["cutoff_h"] = cutoff_h
    report["n_ratings"] = int(len(censored))
    return report
