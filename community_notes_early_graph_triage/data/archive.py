"""Build the 5 December 2026 48-hour ratings archive.

The status zip is already on disk. This command does not rewrite it. Each
processed ratings shard is hashed before its zip is deleted. The manifest,
ratings, and report are published together after release validation. The
parquet keeps every distinct rating time per note and rater, retaining the
last source row at a tied time. Each cutoff then selects the latest rating.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from community_notes_early_graph_triage.data.build_windows import usable_status
from community_notes_early_graph_triage.config import DECEMBER_SNAPSHOT, HOUR_MS, data_root, results_root
from community_notes_early_graph_triage.data.labels import load_status
from community_notes_early_graph_triage.metrics import write_json
from community_notes_early_graph_triage.data.stream_ratings import archive_publication, stream_ratings
from community_notes_early_graph_triage.paths import snapshot_dir

RATINGS_URL = (
    f"https://ton.twimg.com/birdwatch-public-data/{DECEMBER_SNAPSHOT.replace('-', '/')}"
    "/noteRatings/ratings-{shard:05d}.zip"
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
    root = snapshot_dir(data_root())
    status_zip = root / "noteStatusHistory-00000.zip"
    if not status_zip.exists():
        raise SystemExit(f"missing {status_zip}")
    notes_path = root / "window_notes_48h.parquet"
    ratings_path = root / "ratings_pre_cutoff_48h.parquet"
    results = results_root()
    with archive_publication(ratings_path) as publication:
        notes = window_48h(status_zip)
        notes.to_parquet(publication.stage(notes_path), index=False)
        report = stream_ratings(
            notes,
            ratings_path,
            root,
            dedup=False,
            manifest_path=results / "shards.json",
            error_path=results / "clock_errors.parquet",
            ratings_url=RATINGS_URL,
            _publication=publication,
        )
        write_json(publication.stage(results / "ratings_stream.json"), report)
    print(f"wrote {notes_path} rows {len(notes)}")
    print(f"clock gate {report['clock_gate']} rows {report['rows']}", flush=True)


if __name__ == "__main__":
    main()
