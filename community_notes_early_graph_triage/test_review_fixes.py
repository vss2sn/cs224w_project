"""Regression tests for sparse-triage review fixes."""

from pathlib import Path

import numpy as np
import pytest
import torch

from community_notes_early_graph_triage.metrics import note_tie_break, recall_at_k, tie_capture
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.study import archive_map
from community_notes_early_graph_triage.study.archive_map import (
    assert_checkpoint_depth,
    mlp_depth_from_state_dict,
    update_run_manifest,
)
from community_notes_early_graph_triage.study.seed_overlap import _top_set


def test_wrong_checkpoint_depth_fails():
    model = TypedEncoder(2, mlp_depth=2)
    with pytest.raises(ValueError, match="does not match"):
        assert_checkpoint_depth(model.state_dict(), 1)


def test_manifest_merge_preserves_downstream(tmp_path, monkeypatch):
    path = tmp_path / "run_manifest.json"
    monkeypatch.setattr(archive_map, "OUTPUT_ROOT", tmp_path)
    update_run_manifest(
        {
            "verify_status": "ok",
            "matched_summary": "matched.json",
            "subgroup_summary": "subgroup.json",
            "october_depth_transfer": True,
            "source_fingerprint": {"G_mlp1": "a"},
        },
        path=path,
    )
    update_run_manifest({"verify_status": "ok", "verify_path": "v.json"}, path=path)
    payload = archive_map.load_run_manifest(path)
    assert payload["matched_summary"] == "matched.json"
    assert payload["subgroup_summary"] == "subgroup.json"
    assert payload["october_depth_transfer"] is True
    assert payload["verify_path"] == "v.json"


def test_manifest_invalidates_dependents_on_failure(tmp_path):
    path = tmp_path / "run_manifest.json"
    update_run_manifest(
        {
            "verify_status": "ok",
            "matched_summary": "matched.json",
            "october_depth_transfer": True,
        },
        path=path,
    )
    update_run_manifest(
        {"verify_status": "failed"},
        path=path,
        clear_dependents_if=True,
    )
    payload = archive_map.load_run_manifest(path)
    assert payload["verify_status"] == "failed"
    assert "matched_summary" not in payload
    assert "october_depth_transfer" not in payload


def test_shortlist_jaccard_invariant_to_row_shuffle():
    scores = np.array([1.0, 1.0, 1.0, 0.0], dtype=float)
    note_ids = np.array(["a", "b", "c", "d"])
    tie_break = note_tie_break(__import__("pandas").Series(note_ids))
    base = _top_set(scores, note_ids, k=2, tie_break=tie_break)
    order = np.array([3, 1, 0, 2])
    shuffled = _top_set(scores[order], note_ids[order], k=2, tie_break=tie_break[order])
    assert base == shuffled
    y = np.array([1, 0, 1, 0], dtype=np.int8)
    assert recall_at_k(y, scores, 2) == pytest.approx(recall_at_k(y[order], scores[order], 2))
    assert tie_capture(scores, y, 2)["positives_expected"] == pytest.approx(
        tie_capture(scores[order], y[order], 2)["positives_expected"]
    )


def test_legacy_depth_inference_matches_family():
    d1 = TypedEncoder(2, mlp_depth=1).state_dict()
    d2 = TypedEncoder(2, mlp_depth=2).state_dict()
    assert mlp_depth_from_state_dict(d1) == 1
    assert mlp_depth_from_state_dict(d2) == 2
