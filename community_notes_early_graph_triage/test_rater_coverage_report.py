import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData

from community_notes_early_graph_triage.config import HOUR_MS
from community_notes_early_graph_triage.data.labels import CRH, CRNH, DROPPED, POSITIVE
from community_notes_early_graph_triage.report import rater_coverage as coverage
from community_notes_early_graph_triage.study import run_queue


def test_coverage_counts_only_encoder_eligible_raters():
    data = HeteroData()
    data["note"].num_nodes = 3
    data["rater"].num_nodes = 3
    data["rater", "helpful", "note"].edge_index = torch.tensor([[0, 1, 2], [0, 0, 1]])
    data["rater", "somewhat_helpful", "note"].edge_index = torch.tensor([[1], [1]])
    data["rater", "not_helpful", "note"].edge_index = torch.empty((2, 0), dtype=torch.long)

    total, trained = coverage.edge_coverage(data, np.array([True, False, True]))
    assert total.tolist() == [2, 2, 0]
    assert trained.tolist() == [1, 1, 0]


def test_sparse_coverage_uses_local_budget_and_expected_boundary_ties():
    total = np.array([0, 2, 3, 4, 4, 12])
    trained = np.array([0, 0, 1, 4, 4, 12])
    positive = np.array([False, True, True, True, False, True])
    scores = {"G_mlp2": {0: np.ones(6)}, "H_mlp2": {0: positive.astype(float)}}

    groups = coverage._sparse_coverage(total, trained, positive, scores)
    assert [group["n_pool"] for group in groups.values()] == [1, 1, 1, 2]
    assert groups["all_trained"]["k"] == 1
    assert groups["all_trained"]["methods"]["G_mlp2"]["mean_recall"] == 0.5
    assert groups["all_trained"]["methods"]["H_mlp2"]["mean_recall"] == 1.0
    assert groups["unrated"]["methods"]["G_mlp2"]["mean_recall"] is None


def test_first_helpful_waits_include_later_drops(tmp_path):
    holdout = pd.DataFrame({
        "note_id": ["a", "b", "c"], "created_ms": [HOUR_MS] * 3,
        "outcome": [POSITIVE, DROPPED, DROPPED], "hours_to_resolution": [18.0, np.nan, np.nan],
    })
    status = pd.DataFrame({
        "noteId": ["c", "b", "a"], "firstNonNMRStatus": [CRNH, CRH, CRH],
        "timestampMillisOfFirstNonNMRStatus": [16 * HOUR_MS, 38 * HOUR_MS, 19 * HOUR_MS],
    })
    path = tmp_path / "status.tsv"
    status.to_csv(path, sep="\t", index=False)

    assert coverage.first_helpful_waits(path, holdout, 12) == pytest.approx([6.0, 25.0, np.nan], nan_ok=True)
    holdout.loc[0, "hours_to_resolution"] = 20.0
    with pytest.raises(ValueError, match="saved Helpful timings"):
        coverage.first_helpful_waits(path, holdout, 12)


def test_timing_attributes_net_gain_at_same_global_budget():
    total = np.array([12, 16, 3])
    trained = np.array([6, 16, 0])
    positive = np.array([True, True, False])
    waits = np.array([6.0, 24.0, np.nan])
    scores = {"G_mlp1": {0: np.array([0.2, 0.2, 0.9])}, "G_mlp2": {0: np.array([0.8, 0.8, 0.1])}}

    report = coverage._shortlist_timing(total, trained, positive, waits, scores)
    assert report["k"] == 1
    assert report["mean_depth2_minus_depth1"]["expected_snapshot_helpful_10_plus"] == 1.0
    assert report["mean_depth2_minus_depth1"]["expected_snapshot_helpful_10_plus_within_horizon"] == 0.5
    assert report["methods"]["G_mlp2"][0]["mean_trained_edge_fraction"] == 0.75


def test_queue_dispatches_rater_coverage(monkeypatch):
    called = []
    monkeypatch.setattr(coverage, "write_rater_coverage", lambda: called.append(True))
    monkeypatch.setattr(sys, "argv", ["run_queue", "rater-coverage"])
    run_queue.main()
    assert called == [True]
