import pytest
import torch

from community_notes_early_graph_triage.models.heads import ExtraFeatures
from community_notes_early_graph_triage.models.relational import RelationalEncoder, frozen_training_raters
from community_notes_early_graph_triage.test_final import _one_rater_graph


def test_unbound_two_hop_eval_requires_a_training_source():
    model = RelationalEncoder(1, width=4, hops=2).eval()
    scored = _one_rater_graph(1, [("not_helpful", 0)])
    with pytest.raises(RuntimeError, match="two-hop evaluation requires an explicit training graph"):
        model(scored)
    assert RelationalEncoder(1, width=4, hops=1).eval()(scored).shape == (1,)


def test_scoring_context_freezes_wrapped_raters_once_and_clears_after_error(monkeypatch):
    train = _one_rater_graph(1, [("helpful", 0)])
    scored = _one_rater_graph(1, [("not_helpful", 0)])
    inner = RelationalEncoder(1, width=4, hops=2, n_features=3)
    model = ExtraFeatures(inner, torch.zeros((1, 1))).eval()
    real = inner.frozen_raters
    calls = []

    def freeze(source, detach=None):
        calls.append((source, detach))
        assert not torch.is_grad_enabled()
        return real(source, detach)

    monkeypatch.setattr(inner, "frozen_raters", freeze)
    with pytest.raises(ValueError, match="stop"):
        with frozen_training_raters(model, train):
            torch.testing.assert_close(model(scored), model(scored))
            raise ValueError("stop")
    assert calls == [(train, True)]
    with pytest.raises(RuntimeError, match="two-hop evaluation"):
        model(scored)
