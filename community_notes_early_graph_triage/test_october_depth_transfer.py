"""October loader reconstructs depth-1 and depth-2 heads from verified depth."""

import torch

from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.models.heads import CountMeanHead
from community_notes_early_graph_triage.study.october import _october_encoder, _october_head


def test_october_encoder_transfers_depth_two_shapes():
    source = TypedEncoder(4, mlp_depth=2)
    state = source.state_dict()
    rows = [0, 2, 3]
    model = _october_encoder(state, rows, mlp_depth=2)
    assert model.mlp_depth == 2
    assert model.rater.num_embeddings == len(rows) + 1
    assert model.mlp[0].in_features == 16 + 2


def test_october_encoder_supports_legacy_depth_one():
    source = TypedEncoder(3, mlp_depth=1)
    model = _october_encoder(source.state_dict(), [0, 1], mlp_depth=1)
    assert model.mlp_depth == 1
    # Depth-1 MLP is Linear, ReLU, Linear — no hidden Linear at index 2 with width->width.
    assert len(list(model.mlp.children())) == 3


def test_october_head_depth_two():
    source = CountMeanHead(mlp_depth=2)
    model = _october_head(source.state_dict(), mlp_depth=2)
    assert model.mlp_depth == 2
    note = type("Note", (), {"x": torch.zeros(2, 2)})()
    scores = model({"note": note})
    assert scores.shape == (2,)
