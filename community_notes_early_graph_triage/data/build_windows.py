"""Build per-window cutoff graphs from the 48-hour ratings archive.

Notes with no first exit and a current status other than Needs More Ratings are
written to status_inconsistent.parquet and left out of every window. The status
check still raises on the unfiltered file.
"""

from __future__ import annotations

import sys

import pandas as pd

from community_notes_early_graph_triage.config import HOUR_MS, data_root, results_root
from community_notes_early_graph_triage.data.cutoffs import write_cutoff
from community_notes_early_graph_triage.data.labels import CRH, check_status_rows, inconsistent_status_mask, load_status
from community_notes_early_graph_triage.metrics import write_json

SNAPSHOT = data_root() / "communitynotes" / "2026-12-05"
STATUS = SNAPSHOT / "noteStatusHistory-00000.zip"
RATINGS = SNAPSHOT / "ratings_pre_cutoff_48h.parquet"

WINDOWS = {
    "2026-07-01": ("2026-07-01", "2026-10-01", "2026-09-01", (6, 12, 24, 48)),
    "2026-10-01": ("2026-10-01", "2026-11-01", "2026-10-01", (12,)),
    "2026-04-01": ("2026-04-01", "2026-07-01", "2026-06-01", (12,)),
    "2026-01-01": ("2026-01-01", "2026-04-01", "2026-03-01", (12,)),
}


def usable_status(frame: pd.DataFrame) -> pd.DataFrame:
    """List inconsistent rows, drop them, and check the remaining frame."""
    mask = inconsistent_status_mask(frame)
    bad = frame.loc[mask, ["noteId", "currentStatus", "timestampMillisOfFirstNonNMRStatus"]].copy()
    bad["noteId"] = bad["noteId"].astype(str)
    out = results_root() / "status_inconsistent.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    bad.to_parquet(out, index=False)
    kept = frame.loc[~mask].copy()
    vocab = check_status_rows(kept)
    vocab["n_excluded_no_first_exit"] = int(mask.sum())
    vocab["excluded_current_status"] = bad["currentStatus"].astype(str).value_counts().to_dict()
    write_json(results_root() / "status_vocab.json", vocab)
    if "latestNonNMRStatus" not in kept.columns and "mostRecentNonNMRStatus" in kept.columns:
        kept["latestNonNMRStatus"] = kept["mostRecentNonNMRStatus"]
    print(f"excluded {int(mask.sum())} inconsistent notes", flush=True)
    return kept


def _slice(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    return frame.loc[(frame["created"] >= start_ts) & (frame["created"] < end_ts)].copy()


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


def build(names: list[str]) -> None:
    print("loading status", flush=True)
    status = usable_status(load_status(STATUS))
    print("loading ratings", flush=True)
    ratings = pd.read_parquet(RATINGS, columns=["note_id", "rater_id", "rating_ms", "helpfulness"])
    ratings["note_id"] = ratings["note_id"].astype(str)
    ratings["rater_id"] = ratings["rater_id"].astype(str)
    print(f"ratings {len(ratings)}", flush=True)
    for name in names:
        start, end, holdout, cutoffs = WINDOWS[name]
        window_status = _slice(status, start, end)
        note_ids = set(window_status["noteId"].astype(str))
        window_ratings = ratings.loc[ratings["note_id"].isin(note_ids)].copy()
        print(f"{name} notes {len(window_status)} ratings {len(window_ratings)}", flush=True)
        for cutoff in cutoffs:
            out = SNAPSHOT / name / f"cutoff_{cutoff}"
            if (out / "hetero_graph.pt").exists() and (out / "pool.parquet").exists():
                print(f"skip {out}", flush=True)
                continue
            report = write_cutoff(window_ratings, window_status, cutoff, holdout, out)
            pool = pd.read_parquet(out / "pool.parquet")
            pool = _attach_latest_hours(pool, window_status, cutoff)
            pool.to_parquet(out / "pool.parquet", index=False)
            print(f"wrote {out} edges {report.get('edges_per_type')} pool_degree0 {report.get('pool_notes_degree_0')}", flush=True)


def main() -> None:
    build(sys.argv[1:] or ["2026-07-01"])


if __name__ == "__main__":
    main()
