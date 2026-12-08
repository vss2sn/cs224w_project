import pandas as pd
import pytest

from community_notes_early_graph_triage.config import HELPFUL, HOUR_MS, TAG_COLUMNS
from community_notes_early_graph_triage.data.cutoffs import ratings_at_cutoff
from community_notes_early_graph_triage.data.graph import rating_millis, write_graph
from community_notes_early_graph_triage.paths import graph_dir, snapshot_dir
from community_notes_early_graph_triage.study.feature_heads import tag_rates


@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
def test_cutoff_uses_timestamp_units_and_both_bounds(unit):
    start = 1_780_000_000_000
    amounts = [start - 1, start, start + 1, start + HOUR_MS, start + HOUR_MS + 1]
    ratings = pd.DataFrame({
        "note_id": "n",
        "rater_id": ["before", "equal", "early", "boundary", "late"],
        "rating_ms": pd.to_datetime(amounts, unit="ms", utc=True).as_unit(unit),
    })
    notes = pd.DataFrame({"note_id": ["n"], "created_ms": [start]})
    kept = ratings_at_cutoff(ratings, notes, 1)
    assert kept.set_index("rater_id")["rating_ms"].to_dict() == {
        "early": start + 1,
        "boundary": start + HOUR_MS,
    }


def test_missing_rating_time_does_not_turn_into_an_early_vote():
    with pytest.raises(ValueError, match="missing"):
        rating_millis(pd.Series([pd.NaT], dtype="datetime64[ms]"))


def test_tag_cutoff_uses_same_clock_bounds_as_graph(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    created = 1_780_000_000_000
    ratings = pd.DataFrame({
        "note_id": "n",
        "rater_id": ["at-creation", "r", "r"],
        "rating_ms": pd.to_datetime(
            [created, created + 12 * HOUR_MS, created + 12 * HOUR_MS + 1], unit="ms", utc=True,
        ).as_unit("us"),
        "helpfulness": HELPFUL,
        **{tag: [0, 1, 0] for tag in TAG_COLUMNS},
    })
    notes = pd.DataFrame({"note_id": ["n"], "created_ms": [created], "cutoff_ms": [created + 12 * HOUR_MS]})
    write_graph(ratings_at_cutoff(ratings, notes, 12), notes, notes, graph_dir("2026-07-01", 12))
    ratings.to_parquet(snapshot_dir() / "ratings_pre_cutoff_48h.parquet", index=False)
    assert tag_rates().tolist() == [[1.0] * len(TAG_COLUMNS)]
