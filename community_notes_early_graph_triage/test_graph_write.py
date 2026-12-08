import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData

from community_notes_early_graph_triage.config import HELPFUL, NOT_HELPFUL
from community_notes_early_graph_triage.data import graph


@pytest.mark.parametrize("with_ratings", [True, False])
def test_write_graph_reuses_degrees_and_preserves_artifacts(tmp_path, monkeypatch, with_ratings):
    window = pd.DataFrame(
        {"note_id": ["b", "c", "a", "b"], "created_ms": [0, 1, 2, 3], "cutoff_ms": [10, 11, 12, 13]}
    )
    ratings = pd.DataFrame(
        {
            "note_id": ["a", "b", "a", "outside"],
            "rater_id": ["z", "z", "u", "ignored"],
            "rating_ms": [12, 7, 8, 9],
            "helpfulness": [NOT_HELPFUL, HELPFUL, NOT_HELPFUL, HELPFUL],
        }
    )
    if not with_ratings:
        ratings = ratings.iloc[:0]
    pool = pd.DataFrame({"note_id": ["a", "c", "c"]})

    data, maps, build_report = graph.build_graph(ratings, window)
    assert maps == {"note_ids": ["b", "c", "a"], "rater_ids": ["u", "z"] if with_ratings else []}
    assert build_report == {
        "n_raters": 2 if with_ratings else 0,
        "n_notes": 3,
        "edges_per_type": {"not_helpful": 2, "helpful": 1} if with_ratings else {},
        "notes_degree_0": 1 if with_ratings else 3,
        "pool_notes_degree_0": None,
    }

    calls = 0
    forward_degrees = graph.forward_degrees

    def count_degrees(data):
        nonlocal calls
        calls += 1
        return forward_degrees(data)

    monkeypatch.setattr(graph, "forward_degrees", count_degrees)
    report = graph.write_graph(ratings, window, pool, tmp_path)
    assert calls == 1
    assert report == {**build_report, "pool_notes_degree_0": 2 if with_ratings else 3}
    assert list(report["edges_per_type"]) == (["not_helpful", "helpful"] if with_ratings else [])

    assert {path.name for path in tmp_path.iterdir()} == {
        "hetero_graph.pt",
        "note_id_map.parquet",
        "rater_id_map.parquet",
    }
    saved = torch.load(tmp_path / "hetero_graph.pt", weights_only=False)
    assert list(saved) == ["graph", "note_ids", "rater_ids"]
    assert saved["note_ids"] == maps["note_ids"]
    assert saved["rater_ids"] == maps["rater_ids"]
    assert pd.read_parquet(tmp_path / "note_id_map.parquet").to_dict("list") == {"note_id": maps["note_ids"]}
    assert pd.read_parquet(tmp_path / "rater_id_map.parquet").to_dict("list") == {"rater_id": maps["rater_ids"]}
    stored = saved["graph"]
    assert type(stored) is HeteroData
    assert stored.metadata() == data.metadata()
    for stored_store, expected_store in zip(stored.stores, data.stores, strict=True):
        assert list(stored_store) == list(expected_store)
        for key, expected in expected_store.items():
            if isinstance(expected, torch.Tensor):
                torch.testing.assert_close(stored_store[key], expected, rtol=0, atol=0)
            else:
                assert stored_store[key] == expected
