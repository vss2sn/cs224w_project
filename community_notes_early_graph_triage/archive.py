"""Build the 5 December 2026 48-hour ratings archive.

The status zip is already on disk. This command does not rewrite it. Ratings
shards are hashed into shards.json before the zip is deleted. The parquet
keeps every distinct rating time; keep-last happens later, per cutoff.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from community_notes_early_graph_triage.build_windows import usable_status
from community_notes_early_graph_triage.config import HOUR_MS, data_root, results_root
from community_notes_early_graph_triage.labels import load_status
from community_notes_early_graph_triage.metrics import write_json
from community_notes_early_graph_triage.stream_ratings import stream_ratings

SNAPSHOT = "2026-12-05"
RATINGS_URL = (
    "https://ton.twimg.com/birdwatch-public-data/2026/12/05/noteRatings/ratings-{shard:05d}.zip"
)


def window_48h(status_zip: Path) -> pd.DataFrame:
    frame = usable_status(load_status(status_zip))
    start = pd.Timestamp("2026-01-01", tz="UTC")
    end = pd.Timestamp("2026-11-01", tz="UTC")
    chosen = frame.loc[(frame["created"] >= start) & (frame["created"] < end)].copy()
    notes = pd.DataFrame(
        {
            "note_id": chosen["noteId"].astype(str),
            "created_ms": chosen["createdAtMillis"].astype("int64"),
        }
    ).drop_duplicates("note_id")
    notes["cutoff_ms"] = notes["created_ms"] + 48 * HOUR_MS
    return notes.reset_index(drop=True)


def main() -> None:
    root = data_root() / "communitynotes" / SNAPSHOT
    status_zip = root / "noteStatusHistory-00000.zip"
    if not status_zip.exists():
        raise SystemExit(f"missing {status_zip}")
    notes = window_48h(status_zip)
    notes_path = root / "window_notes_48h.parquet"
    notes.to_parquet(notes_path, index=False)
    print(f"wrote {notes_path} rows {len(notes)}")
    report = stream_ratings(
        notes,
        root / "ratings_pre_cutoff_48h.parquet",
        root,
        dedup=False,
        manifest_path=results_root() / "shards.json",
        error_path=results_root() / "clock_errors.parquet",
        ratings_url=RATINGS_URL,
    )
    write_json(results_root() / "ratings_stream.json", report)
    print(f"clock gate {report['clock_gate']} rows {report['rows']}", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
