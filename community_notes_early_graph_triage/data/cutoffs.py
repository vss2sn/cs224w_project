"""Turn the 48-hour rating archive into one cutoff's graph.

Keep-last runs only after ratings later than the cutoff are removed.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import is_zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from community_notes_early_graph_triage.config import HOUR_MS
from community_notes_early_graph_triage.data.build_windows import october_remap_pending
from community_notes_early_graph_triage.data.graph import rating_millis, write_graph
from community_notes_early_graph_triage.data.identity import CUTOFF_RECORD, cutoff_files, read_record, write_record
from community_notes_early_graph_triage.data.labels import CRH, assign_pool
from community_notes_early_graph_triage.data.stream_ratings import dedup_later

_GRAPH = "hetero_graph.pt"
_POOL = "pool.parquet"
_POOL_COLUMNS = {
    "note_id", "created_ms", "outcome", "locked_helpful", "hours_to_resolution", "split", "hours_to_latest_helpful",
}
_GRAPH_TABLES = {
    "window_notes.parquet": {"note_id", "created_ms", "cutoff_ms"},
    "note_id_map.parquet": {"note_id"},
    "rater_id_map.parquet": {"rater_id"},
}


def cutoff_complete(out_dir: Path, *, inputs: dict | None = None) -> bool:
    """Recognize complete window bundles, including those written before atomic publication."""
    if october_remap_pending(out_dir):
        return False
    try:
        # Read only footers. The enrichment column distinguishes the old
        # intermediate pool from a finished one, even when it is all null.
        if not _POOL_COLUMNS.issubset(pq.read_schema(out_dir / _POOL).names):
            return False
        for name, columns in _GRAPH_TABLES.items():
            if not columns.issubset(pq.read_schema(out_dir / name).names):
                return False
    except (OSError, pa.ArrowInvalid):
        return False
    # torch.save uses ZIP. Check its footer without loading the graph.
    if not is_zipfile(out_dir / _GRAPH):
        return False
    if inputs is None:
        return True
    record = read_record(out_dir / CUTOFF_RECORD)
    return (
        record is not None
        and record.get("inputs") == inputs
        and record.get("files") == cutoff_files(out_dir)
    )


def ratings_at_cutoff(ratings: pd.DataFrame, notes: pd.DataFrame, cutoff_h: int) -> pd.DataFrame:
    frame = ratings.copy()
    frame["note_id"] = frame["note_id"].astype(str)
    created = notes.set_index(notes["note_id"].astype(str))["created_ms"]
    frame["created_ms"] = frame["note_id"].map(created)
    frame = frame.loc[frame["created_ms"].notna()].copy()
    frame["rating_ms"] = rating_millis(frame["rating_ms"])
    created_ms = frame["created_ms"].astype("int64")
    limit = created_ms + cutoff_h * HOUR_MS
    kept = frame.loc[(frame["rating_ms"] > created_ms) & (frame["rating_ms"] <= limit)]
    return dedup_later(kept.drop(columns=["created_ms"]))


def pool_at_cutoff(status: pd.DataFrame, cutoff_h: int, holdout_start: str) -> pd.DataFrame:
    pool = assign_pool(status, cutoff_h)
    pool["note_id"] = pool["note_id"].astype(str)
    pool["created_ms"] = pool["created_ms"].astype("int64")
    holdout_ms = int(pd.Timestamp(holdout_start, tz="UTC").value // 10**6)
    pool["split"] = ["train" if created < holdout_ms else "holdout" for created in pool["created_ms"]]
    return pool.reset_index(drop=True)


def _attach_latest_hours(pool: pd.DataFrame, status: pd.DataFrame, cutoff_h: int) -> pd.DataFrame:
    if "timestampMillisOfLatestNonNMRStatus" not in status.columns:
        pool["hours_to_latest_helpful"] = pd.NA
        return pool
    latest = status[["noteId", "timestampMillisOfLatestNonNMRStatus", "latestNonNMRStatus", "createdAtMillis"]].copy()
    latest["note_id"] = latest["noteId"].astype(str)
    cutoff_ms = latest["createdAtMillis"] + cutoff_h * HOUR_MS
    ok = (
        (latest["latestNonNMRStatus"] == CRH)
        & latest["timestampMillisOfLatestNonNMRStatus"].notna()
        & (latest["timestampMillisOfLatestNonNMRStatus"] > latest["createdAtMillis"])
        & (latest["timestampMillisOfLatestNonNMRStatus"] > cutoff_ms)
    )
    hours = (latest["timestampMillisOfLatestNonNMRStatus"] - latest["createdAtMillis"]) / HOUR_MS
    latest["hours_to_latest_helpful"] = hours.where(ok)
    return pool.merge(latest[["note_id", "hours_to_latest_helpful"]], on="note_id", how="left")


def write_cutoff(
    ratings: pd.DataFrame,
    status: pd.DataFrame,
    cutoff_h: int,
    holdout_start: str,
    out_dir: Path,
    *,
    include_latest_hours: bool = False,
    inputs: dict | None = None,
) -> dict:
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
    with TemporaryDirectory(dir=out_dir, prefix=".cutoff-") as tmp:
        staged = Path(tmp)
        notes.to_parquet(staged / "window_notes.parquet", index=False)
        report = write_graph(censored, notes, pool, staged)
        if include_latest_hours:
            pool = _attach_latest_hours(pool, status, cutoff_h)
        pool.to_parquet(staged / _POOL, index=False)

        # An old pool must not certify a partly published replacement bundle.
        # Publish the new pool only after every other artifact is in place.
        (out_dir / CUTOFF_RECORD).unlink(missing_ok=True)
        (out_dir / _POOL).unlink(missing_ok=True)
        for name in (_GRAPH, *_GRAPH_TABLES):
            (staged / name).replace(out_dir / name)
        (staged / _POOL).replace(out_dir / _POOL)
        if inputs is not None:
            write_record(out_dir / CUTOFF_RECORD, {
                "inputs": inputs,
                "files": cutoff_files(out_dir),
            })
    report["cutoff_h"] = cutoff_h
    report["n_ratings"] = int(len(censored))
    return report
