from copy import deepcopy

import pandas as pd
import pytest
import torch

from community_notes_early_graph_triage.models.heads import CountMeanHead, ExtraFeatures
from community_notes_early_graph_triage.models.relational import RelationalEncoder
from community_notes_early_graph_triage.study import fit
from community_notes_early_graph_triage.study.graph_training import (
    compact_note_view, hop2_training_view, view_for_notes,
)
from community_notes_early_graph_triage.config import HELPFUL, NOT_HELPFUL, SOMEWHAT_HELPFUL
from community_notes_early_graph_triage.data.graph import build_graph


CPU = torch.device("cpu")


def _graph():
    notes = ["loss-a", "loss-b", "neighbor", "distant", "validation", "holdout", "empty"]
    dates = [1, 2, 1, 2, 3, 4, 4]
    window = pd.DataFrame({"note_id": notes, "created_ms": dates, "cutoff_ms": 10})
    ratings = pd.DataFrame(
        [
            ("loss-a", "a", HELPFUL),
            ("loss-b", "b", HELPFUL),
            ("neighbor", "a", SOMEWHAT_HELPFUL),
            ("neighbor", "b", NOT_HELPFUL),
            ("neighbor", "context", NOT_HELPFUL),
            ("distant", "b", HELPFUL),
            ("validation", "a", HELPFUL),
            ("holdout", "a", NOT_HELPFUL),
            ("holdout", "sentinel", HELPFUL),
        ],
        columns=["note_id", "rater_id", "helpfulness"],
    ).assign(rating_ms=5)
    graph, maps, _report = build_graph(ratings, window)
    pool = window.assign(
        split=["train"] * 5 + ["holdout"] * 2,
        outcome=["positive", "negative", "unresolved", "unresolved", "positive", "positive", "negative"],
        hours_to_resolution=20.0,
    )
    return graph, maps["note_ids"], pool


def test_two_hop_batches_preserve_full_training_predictions_and_gradients():
    data, names, pool = _graph()
    mask, fit_degree, loss_degree, _, _ = fit._prepare(data, pool, names, 3)
    torch.manual_seed(7)
    full = ExtraFeatures(RelationalEncoder(4, width=4, hops=2, n_features=3), torch.arange(7.0)[:, None])
    compact = deepcopy(full)
    train_view = view_for_notes(data, mask, fit_degree, loss_degree)
    full.inner.bind_training_graph(train_view)
    chosen = torch.tensor([6, 0])
    query = compact_note_view(data, chosen, fit_degree, loss_degree)
    neighbor = hop2_training_view(data, query, mask, fit_degree, loss_degree)
    assert neighbor["note"].num_nodes == 2  # loss-a and neighbor, not loss-b or distant
    assert neighbor["note"].degree.tolist() == [1.0, 3.0]
    assert neighbor["rater"].fit_degree.tolist() == fit_degree.tolist()
    assert neighbor["rater"].reverse_rows.tolist() == [0]
    query_full = view_for_notes(data, torch.isin(torch.arange(len(names)), chosen), fit_degree, loss_degree)
    full_layers = full.inner.note_layers(query_full, *full.inner.frozen_raters(train_view))
    compact_layers = compact.inner.note_layers(query, *compact.inner.frozen_raters(neighbor))
    for local, global_ in zip(compact_layers, full_layers):
        torch.testing.assert_close(local, global_[chosen], atol=0, rtol=0)
    actual = fit._batch_forward(compact, data, chosen, mask, fit_degree, loss_degree, CPU)
    expected = full(query_full)[chosen]
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    expected.sum().backward()
    for (name, small), (_, large) in zip(compact.named_parameters(), full.named_parameters()):
        torch.testing.assert_close(small.grad, large.grad, msg=name)


def test_batched_holdout_scores_match_full_view_and_freeze_once(tmp_path, monkeypatch):
    data, names, pool = _graph()
    # Reverse the held-out pool rows to exercise ID alignment across batches.
    pool = pool.iloc[::-1].reset_index(drop=True)
    mask, fit_degree, loss_degree, _, _ = fit._prepare(data, pool, names, 3)
    model = RelationalEncoder(4, width=4, hops=2).eval()
    model.bind_training_graph(view_for_notes(data, mask, fit_degree, loss_degree))
    expected = model(view_for_notes(data, data["note"].created_ms >= 4, fit_degree, loss_degree))[[6, 5]]
    frozen = model.frozen_raters
    calls = []

    def freeze(view, detach=None):
        calls.append(view)
        return frozen(view, detach)

    monkeypatch.setattr(model, "frozen_raters", freeze)
    fit.score_holdout(
        {
            "data": data, "note_ids": names, "pool": pool, "device": CPU, "model": model,
            "fit_degree": fit_degree, "loss_degree": loss_degree, "batch_size": 1, "steps": 1,
            "train_before_ms": 3, "seed": 0, "wall_seconds": 0, "peak_rss_kb": 0, "peak_gpu_bytes": 0,
            "state_dict": model.state_dict(),
        }, 4, tmp_path / "seed_0.json",
    )
    assert len(calls) == 1
    saved = pd.read_parquet(tmp_path / "seed_0.parquet")
    assert saved["note_id"].tolist() == ["empty", "holdout"]
    torch.testing.assert_close(torch.tensor(saved["score"], dtype=torch.float32), expected)


@pytest.mark.parametrize("batch_size", [None, 1])
def test_fit_runs_each_regime_on_a_small_graph(monkeypatch, batch_size):
    monkeypatch.setattr(fit, "_load", lambda _: _graph())
    fitted = fit.fit_steps(
        None, CountMeanHead, 1, 2, 3, batch_size, eval_from_ms=3, eval_before_ms=4, eval_every=1,
    )
    assert [record["step"] for record in fitted["dev_loss"]] == [1, 2]
    assert fitted["batch_size"] == batch_size
    assert fitted["step_unit"] == ("optimizer_step" if batch_size is None else "epoch")


def test_oom_probe_uses_compact_training_neighbors_after_full_attempt(monkeypatch):
    data, names, pool = _graph()
    mask, fit_degree, loss_degree, rows, labels = fit._prepare(data, pool, names, 3)
    seen = []

    class ProbeEncoder(RelationalEncoder):
        def forward(self, query):
            source = self._training_graph
            seen.append((query["note"].num_nodes, source["note"].num_nodes, source["rater"].get("reverse_rows")))
            if len(seen) == 1:
                raise torch.cuda.OutOfMemoryError("forced probe failure")
            return super().forward(query)

    result = fit.choose_batch_size(
        lambda: ProbeEncoder(4, width=4, hops=2), data, mask, fit_degree, loss_degree, rows, labels, CPU,
    )
    assert result == 2
    assert seen[0] == (7, 7, None)
    assert seen[1][:2] == (2, 4)
    assert seen[1][2].tolist() == [0, 1]


def test_holdout_oom_reduces_query_and_training_neighborhood_without_refitting(tmp_path, monkeypatch):
    data, names, pool = _graph()
    mask, fit_degree, loss_degree, _, _ = fit._prepare(data, pool, names, 3)
    model = RelationalEncoder(4, width=4, hops=2).eval()
    model.bind_training_graph(view_for_notes(data, mask, fit_degree, loss_degree))
    expected = model(view_for_notes(data, data["note"].created_ms >= 4, fit_degree, loss_degree))[[5, 6]]
    frozen, forward = model.frozen_raters, model.forward
    sizes = []

    def bounded_forward(view):
        sizes.append(view["note"].num_nodes)
        if view["note"].num_nodes > 1:
            raise torch.cuda.OutOfMemoryError("forced oversized query")
        return forward(view)

    def bounded_raters(view, detach=None):
        if view["rater"].get("reverse_rows") is None:
            raise torch.cuda.OutOfMemoryError("forced full training-state failure")
        return frozen(view, detach)

    monkeypatch.setattr(fit.train, "NOTE_BATCH", 2)
    monkeypatch.setattr(model, "forward", bounded_forward)
    monkeypatch.setattr(model, "frozen_raters", bounded_raters)
    fit.score_holdout(
        {
            "data": data, "note_ids": names, "pool": pool, "device": CPU, "model": model,
            "fit_degree": fit_degree, "loss_degree": loss_degree, "batch_size": None, "steps": 1,
            "train_before_ms": 3, "seed": 0, "wall_seconds": 0, "peak_rss_kb": 0, "peak_gpu_bytes": 0,
            "state_dict": model.state_dict(),
        }, 4, tmp_path / "seed_0.json",
    )
    assert sizes == [7, 2, 1, 1]
    saved = pd.read_parquet(tmp_path / "seed_0.parquet")
    torch.testing.assert_close(torch.tensor(saved["score"], dtype=torch.float32), expected)
