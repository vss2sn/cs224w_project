import json

import pandas as pd
import pyarrow.parquet as pq

from community_notes_early_graph_triage.config import (
    HELPFUL,
    HELPFULNESS_COL,
    HOUR_MS,
    NOTE_ID_COL,
    NOT_HELPFUL,
    RATER_COL,
    SOMEWHAT_HELPFUL,
    TAG_COLUMNS,
    ratings_schema,
)
from community_notes_early_graph_triage.data import stream_ratings as ratings
from community_notes_early_graph_triage.data.cutoffs import ratings_at_cutoff
from community_notes_early_graph_triage.test_archive_full_release_clock import _chunk

CREATED = 1_800_000_000_000
EARLY = CREATED + 6 * HOUR_MS
MID = CREATED + 15 * HOUR_MS
LATE = CREATED + 23 * HOUR_MS
WINDOW = pd.DataFrame(
    {"note_id": ["n", "other"], "created_ms": [CREATED] * 2, "cutoff_ms": [CREATED + 48 * HOUR_MS] * 2}
)


def _records(*rows):
    chunk = _chunk([row[2] for row in rows])
    chunk[NOTE_ID_COL] = [row[0] for row in rows]
    chunk[RATER_COL] = [row[1] for row in rows]
    chunk[HELPFULNESS_COL] = [row[3] for row in rows]
    chunk[TAG_COLUMNS[0]] = [row[4] for row in rows]
    return chunk


def _stream(tmp_path, monkeypatch, shards, *, dedup):
    monkeypatch.setattr(ratings, "_DISTINCT_BATCH_SIZE", 2)
    monkeypatch.setattr(ratings, "shard_status", lambda url: 200 if int(url) < len(shards) else 404)
    monkeypatch.setattr(ratings, "download_shard", lambda url, path: path.write_text(url))
    monkeypatch.setattr(
        ratings, "read_rating_chunks", lambda path: iter((chunk, 0) for chunk in shards[int(path.read_text())])
    )
    out = tmp_path / "ratings.parquet"
    manifest = tmp_path / "shards.json"
    report = ratings.stream_ratings(
        WINDOW, out, tmp_path, dedup=dedup, manifest_path=manifest, ratings_url="{shard}"
    )
    assert json.loads(manifest.read_text())["shards"] == report["shards"]
    return out, report


def test_distinct_times_are_global_and_keep_the_last_equal_time_payload(tmp_path, monkeypatch):
    chunks = [
        [
            _records(
                ("n", "r", EARLY, HELPFUL, 1),
                ("n", "only", EARLY, HELPFUL, 2),
                ("n", "r", EARLY, SOMEWHAT_HELPFUL, 3),
                ("other", "r", EARLY, HELPFUL, 4),
            ),
            _records(
                ("n", "r", LATE, HELPFUL, 5),
                ("n", "only", EARLY, SOMEWHAT_HELPFUL, 6),
            ),
        ],
        [
            _records(
                ("n", "r", EARLY, NOT_HELPFUL, 7),
                ("n", "r", LATE, NOT_HELPFUL, 8),
                ("other", "r", EARLY, SOMEWHAT_HELPFUL, 9),
                ("n", "r", MID, SOMEWHAT_HELPFUL, 10),
            ),
            _chunk([CREATED + 49 * HOUR_MS] * 1000),
        ],
    ]

    def reject_full_parquet_read(*args, **kwargs):
        raise AssertionError("December dedup must stream the candidate")

    with monkeypatch.context() as limited:
        limited.setattr(pq, "read_table", reject_full_parquet_read)
        out, report = _stream(tmp_path, limited, chunks, dedup=False)

    frame = pd.read_parquet(out)
    assert report["matched_for_gate"] == 1010
    assert report["rows"] == len(frame) == 5
    assert [shard["kept_rows"] for shard in report["shards"]] == [1, 4]
    assert frame[TAG_COLUMNS[0]].tolist() == [6, 7, 8, 9, 10]
    assert not frame.duplicated(["note_id", "rater_id", "rating_ms"]).any()
    before_12h = ratings_at_cutoff(frame, WINDOW, 12).query("note_id == 'n' and rater_id == 'r'")
    before_48h = ratings_at_cutoff(frame, WINDOW, 48).query("note_id == 'n' and rater_id == 'r'")
    assert before_12h[TAG_COLUMNS[0]].tolist() == [7]
    assert before_48h[TAG_COLUMNS[0]].tolist() == [8]
    assert not list(tmp_path.glob(".*.archive-*"))


def test_unique_triples_leave_the_original_candidate_unchanged(tmp_path, monkeypatch):
    chunks = [
        _records(("n", "z", LATE, HELPFUL, 1), ("n", "a", MID, HELPFUL, 2)),
        _records(("n", "z", EARLY, SOMEWHAT_HELPFUL, 3)),
        _chunk([CREATED + 49 * HOUR_MS] * 1000),
    ]
    expected = tmp_path / "candidate.parquet"
    with pq.ParquetWriter(expected, ratings_schema()) as writer:
        for chunk in chunks[:2]:
            kept, _ = ratings.prepare_chunk(chunk, WINDOW)
            writer.write_table(ratings._table(kept))
    out, report = _stream(tmp_path, monkeypatch, [chunks], dedup=False)

    assert out.read_bytes() == expected.read_bytes()
    assert report["rows"] == report["shards"][0]["kept_rows"] == 3


def test_milestone_still_keeps_only_the_latest_rating_per_pair(tmp_path, monkeypatch):
    chunks = [
        _records(("n", "r", LATE, HELPFUL, 1), ("n", "r", EARLY, HELPFUL, 2)),
        _records(("n", "r", LATE, SOMEWHAT_HELPFUL, 3), ("n", "other", EARLY, HELPFUL, 4)),
        _chunk([CREATED + 49 * HOUR_MS] * 1000),
    ]
    out, report = _stream(tmp_path, monkeypatch, [chunks], dedup=True)

    assert report["rows"] == 2
    assert report["shards"][0]["kept_rows"] == 4
    assert pd.read_parquet(out)[TAG_COLUMNS[0]].tolist() == [4, 3]
