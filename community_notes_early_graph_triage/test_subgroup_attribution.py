"""Subgroup attribution, sparse mask, and mean-only feature selection."""

import numpy as np
import pytest
import torch

from community_notes_early_graph_triage.metrics import (
    attribute_captures_by_bin,
    evaluate_group_ranking,
    rating_count_bin,
    sparse_rating_mask,
    tie_capture,
)
from community_notes_early_graph_triage.models.encoder import TypedEncoder, build_score_mlp
from community_notes_early_graph_triage.models.heads import CountMeanHead
from community_notes_early_graph_triage.study.archive_map import (
    assert_checkpoint_depth,
    mlp_depth_from_state_dict,
    require_five_seeds,
)


def test_attribution_sums_to_full_queue_with_ties():
    scores = np.array([3.0, 2.0, 2.0, 2.0, 1.0])
    y = np.array([1, 1, 0, 1, 0], dtype=np.int8)
    strata = np.array(["10+", "0", "0", "1", "1"])
    k = 3
    full = tie_capture(scores, y, k)
    attributed = attribute_captures_by_bin(scores, y, strata, k)
    parts = sum(row["positives_expected"] for row in attributed["by_bin"].values())
    assert attributed["positives_expected"] == pytest.approx(full["positives_expected"])
    assert parts == pytest.approx(full["positives_expected"])
    # One note strictly above (positive in 10+); two slots from a three-way tie with two positives.
    assert attributed["by_bin"]["10+"]["positives_expected"] == pytest.approx(1.0)
    assert attributed["by_bin"]["0"]["positives_expected"] == pytest.approx(2 * (1 / 3))
    assert attributed["by_bin"]["1"]["positives_expected"] == pytest.approx(2 * (1 / 3))


def test_sparse_mask_and_group_budget():
    strata = rating_count_bin(np.array([0, 1, 3, 7, 12]))
    mask = sparse_rating_mask(strata)
    assert mask.tolist() == [True, True, True, True, False]
    y = np.array([1, 0, 1, 0, 1], dtype=np.int8)
    labeled = np.array([1, 0, 1, 0, 1], dtype=np.int8)
    scores = np.array([5, 4, 3, 2, 1], dtype=float)
    hours = np.array([10.0, np.nan, 12.0, np.nan, 20.0])
    report = evaluate_group_ranking(
        y, labeled, scores, hours, mask, fractions=(0.5,), note_ids=np.array(["a", "b", "c", "d", "e"]),
    )
    assert report["n_pool"] == 4
    assert report["at_frac"]["0.50"]["k"] == 2


def test_mean_only_feature_selection_keeps_graph_path():
    model = TypedEncoder(3, mlp_depth=2, feature_indices=(1,))
    assert model.feature_indices == (1,)
    assert model.mlp[0].in_features == 16 + 1
    assert model.mlp_depth == 2


def test_count_mean_head_depth_two_shapes():
    head = CountMeanHead(mlp_depth=2)
    assert head.mlp_depth == 2
    assert isinstance(head.mlp[0], torch.nn.Linear)
    assert head.mlp[0].in_features == 2
    # Linear, ReLU, Linear, ReLU, Linear
    assert len(list(head.mlp.children())) == 5


def test_checkpoint_depth_from_weights():
    model = TypedEncoder(2, mlp_depth=2)
    depth = mlp_depth_from_state_dict(model.state_dict())
    assert depth == 2
    assert_checkpoint_depth(model.state_dict(), 2)
    with pytest.raises(ValueError, match="does not match"):
        assert_checkpoint_depth(model.state_dict(), 1)
    legacy = TypedEncoder(2, mlp_depth=1)
    assert mlp_depth_from_state_dict(legacy.state_dict()) == 1


def test_build_score_mlp_depth_one_matches_legacy_head_width():
    mlp = build_score_mlp(2, 16, 1)
    assert mlp[0].in_features == 2
    assert mlp[0].out_features == 16
    assert mlp[2].out_features == 1
