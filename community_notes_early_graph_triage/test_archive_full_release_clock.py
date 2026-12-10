import pandas as pd
import pytest

from community_notes_early_graph_triage.config import (
    CLOCK_COL,
    HELPFUL,
    HELPFULNESS_COL,
    NOTE_ID_COL,
    RATER_COL,
    TAG_COLUMNS,
)
from community_notes_early_graph_triage.data import stream_ratings as ratings


def _chunk(times):
    return pd.DataFrame(
        {
            NOTE_ID_COL: ["n"] * len(times),
            RATER_COL: [str(i) for i in range(len(times))],
            CLOCK_COL: times,
            HELPFULNESS_COL: [HELPFUL] * len(times),
            **dict.fromkeys(TAG_COLUMNS, 0),
        }
    )


def _stream(tmp_path, monkeypatch, shards, stop=404):
    monkeypatch.setattr(ratings, "shard_status", lambda url: 200 if int(url) < len(shards) else stop)
    monkeypatch.setattr(ratings, "download_shard", lambda url, path: path.write_bytes(url.encode()))
    monkeypatch.setattr(
        ratings, "read_rating_chunks", lambda path: iter((chunk, 0) for chunk in shards[int(path.read_text())])
    )
    return ratings.stream_ratings(
        pd.DataFrame({"note_id": ["n"], "created_ms": [100], "cutoff_ms": [200]}),
        tmp_path / "ratings.parquet",
        tmp_path,
        error_path=tmp_path / "errors.parquet",
        ratings_url="{shard}",
    )


def test_full_release_clock_rejects_late_errors_after_early_pass(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match=r"stop_not_later: matched 1021, later 1000, equal 10, earlier 10, invalid 1"):
        _stream(tmp_path, monkeypatch, [[_chunk([101] * 1000)], [_chunk([100] * 10), _chunk([99] * 10 + ["bad"])]])

    assert not (tmp_path / "ratings.parquet").exists()
    errors = pd.read_parquet(tmp_path / "errors.parquet")
    assert errors["rating_ms_raw"].tolist() == ["100"] * 10 + ["99"] * 10 + ["bad"]
    assert pd.isna(errors["rating_ms"].iloc[-1])


def test_full_release_clock_can_recover_after_early_failure(tmp_path, monkeypatch):
    report = _stream(
        tmp_path,
        monkeypatch,
        [[_chunk(["bad"] * 11 + [101] * 989)], [_chunk([201] * 100)]],
    )

    # All joins count, including ratings after the note cutoff.
    assert report["matched_for_gate"] == 1100
    assert report["strictly_later"] == 1089
    assert report["clock_errors_dropped"] == report["invalid"] == 11
    assert report["rows"] == 989
    assert report["clock_gate"] == "proceed"
    assert pd.read_parquet(tmp_path / "errors.parquet")["rating_ms"].isna().all()


def test_unknown_helpfulness_is_counted_without_changing_clock_validation(tmp_path, monkeypatch):
    unknown = _chunk([99, 150, 201])
    unknown[HELPFULNESS_COL] = "UNKNOWN_VOTE"
    report = _stream(tmp_path, monkeypatch, [[_chunk([101] * 1000), unknown]])
    assert report["matched_for_gate"] == 1003
    assert report["unknown_helpfulness_joined"] == 3
    assert report["unknown_helpfulness_dropped"] == 1
    assert report["rows"] == 1000


@pytest.mark.parametrize(("size", "stop", "message"), [(999, 404, "stop_small_sample"), (1000, 403, "HTTP 403")])
def test_full_release_clock_requires_minimum_and_release_end(tmp_path, monkeypatch, size, stop, message):
    with pytest.raises(SystemExit, match=message):
        _stream(tmp_path, monkeypatch, [[_chunk([101] * size)]], stop=stop)
    assert not (tmp_path / "ratings.parquet").exists()
