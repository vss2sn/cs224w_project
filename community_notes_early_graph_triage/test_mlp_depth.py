import json

import pandas as pd
import pytest
import torch
from torch import nn

from community_notes_early_graph_triage.config import ENCODER_WIDTH, HELPFUL, NOT_HELPFUL
from community_notes_early_graph_triage.data.graph import build_graph
from community_notes_early_graph_triage.models.encoder import TypedEncoder, build_score_mlp
from community_notes_early_graph_triage.study import mlp_depth
from community_notes_early_graph_triage.study.artifacts import publish_scored_result
from community_notes_early_graph_triage.study.signatures import MLP_SELECTION_CAP


def test_build_score_mlp_depth_one_matches_legacy_shapes():
    mlp = build_score_mlp(ENCODER_WIDTH + 2, ENCODER_WIDTH, 1)
    assert [type(module) for module in mlp] == [nn.Linear, nn.ReLU, nn.Linear]
    assert mlp[0].in_features == ENCODER_WIDTH + 2
    assert mlp[0].out_features == ENCODER_WIDTH
    assert mlp[2].in_features == ENCODER_WIDTH
    assert mlp[2].out_features == 1


@pytest.mark.parametrize("depth", [2, 3, 5, 10])
def test_build_score_mlp_deeper_stacks_preserve_width(depth):
    mlp = build_score_mlp(ENCODER_WIDTH + 2, ENCODER_WIDTH, depth)
    linears = [module for module in mlp if isinstance(module, nn.Linear)]
    assert len(linears) == depth + 1
    assert linears[0].out_features == ENCODER_WIDTH
    for hidden in linears[1:-1]:
        assert (hidden.in_features, hidden.out_features) == (ENCODER_WIDTH, ENCODER_WIDTH)
    assert linears[-1].out_features == 1


def test_typed_encoder_default_depth_matches_primary_constructor():
    model = TypedEncoder(4)
    assert model.mlp_depth == 1
    assert len([module for module in model.mlp if isinstance(module, nn.Linear)]) == 2


def test_typed_encoder_initialize_resets_deep_mlp():
    model = TypedEncoder(3, mlp_depth=3)
    with torch.no_grad():
        for module in model.mlp:
            if isinstance(module, nn.Linear):
                module.weight.fill_(3.0)
                module.bias.fill_(3.0)
    model.initialize()
    for module in model.mlp:
        if isinstance(module, nn.Linear):
            assert not torch.equal(module.weight, torch.full_like(module.weight, 3.0))


def test_mlp_selection_cap_scales_batch_epochs():
    assert mlp_depth.mlp_selection_cap(None) == MLP_SELECTION_CAP
    assert mlp_depth.mlp_selection_cap(128) == (50 * MLP_SELECTION_CAP) // 2000


def _tiny_cutoff(tmp_path):
    notes = ["train-a", "train-b", "aug-a", "hold-a", "hold-b"]
    created = [0, 0, 100, 200, 200]
    window = pd.DataFrame({"note_id": notes, "created_ms": created, "cutoff_ms": 300})
    ratings = pd.DataFrame(
        [
            ("train-a", "r0", HELPFUL, 10),
            ("train-b", "r1", NOT_HELPFUL, 10),
            ("aug-a", "r0", HELPFUL, 110),
            ("hold-a", "r0", HELPFUL, 210),
            ("hold-b", "r1", NOT_HELPFUL, 210),
        ],
        columns=["note_id", "rater_id", "helpfulness", "rating_ms"],
    )
    graph, maps, _report = build_graph(ratings, window)
    pool = window.assign(
        split=["train", "train", "train", "holdout", "holdout"],
        outcome=["positive", "negative", "positive", "positive", "negative"],
        hours_to_resolution=12.0,
    )
    data_dir = tmp_path / "graph"
    data_dir.mkdir()
    torch.save({"graph": graph, "note_ids": maps["note_ids"]}, data_dir / "hetero_graph.pt")
    pool.to_parquet(data_dir / "note_pool.parquet")
    return data_dir, maps["note_ids"], pool


@pytest.mark.parametrize("interrupted", [None, "selection", "refit"])
def test_run_typed_mlp_depth_smoke_writes_per_depth_bundles(tmp_path, monkeypatch, interrupted):
    data_dir, note_ids, pool = _tiny_cutoff(tmp_path)
    graph = torch.load(data_dir / "hetero_graph.pt", weights_only=False)["graph"]
    results = tmp_path / "results"
    out = results / "2026-07-01" / "cutoff_12"
    monkeypatch.setattr(mlp_depth, "results_root", lambda: results)
    monkeypatch.setattr(mlp_depth, "graph_dir", lambda *_: data_dir)
    monkeypatch.setattr(mlp_depth, "result_dir", lambda *_: out)
    monkeypatch.setattr(mlp_depth, "load_cutoff", lambda _: (graph, note_ids, pool))
    monkeypatch.setattr(mlp_depth, "MLP_DEPTHS", (1, 2))
    monkeypatch.setattr(mlp_depth, "MLP_SELECTION_CAP", 2)
    monkeypatch.setattr(mlp_depth, "mlp_selection_cap", lambda batch: 2)
    monkeypatch.setattr(mlp_depth, "AUG", 100)
    monkeypatch.setattr(mlp_depth, "SEP", 200)
    monkeypatch.setattr(mlp_depth, "choose_batch_size", lambda *args, **kwargs: None)
    monkeypatch.setattr(mlp_depth, "graph_signature", lambda *_: "synthetic-mlp-graph")

    fits = []

    def fake_fit(_data_dir, factory, seed, steps, _fit_before_ms, batch, **kwargs):
        model = factory()
        phase = "selection" if kwargs else "refit"
        entry = (phase, model.mlp_depth, seed)
        if phase == interrupted and model.mlp_depth == 2 and seed == 1 and entry not in fits:
            fits.append(entry)
            raise KeyboardInterrupt
        fits.append(entry)
        return {
            "model": model,
            "steps": steps,
            "batch_size": batch,
            "dev_loss": (
                [{"step": step, "loss": 1.0 / (step + seed + 1)} for step in range(1, steps + 1)]
                if kwargs.get("eval_from_ms") is not None
                else []
            ),
            "seed": seed,
        }

    def fake_score(fitted, _score_from, destination):
        report = {
            "seed": fitted["seed"],
            "steps": fitted["steps"],
            "batch_size": fitted["batch_size"],
            "holdout": {"at_frac": {"0.01": {"recall": 0.1 * fitted["seed"] + 0.02}}},
        }
        publish_scored_result(
            destination,
            report,
            pd.Series(["hold-a", "hold-b"]),
            [0.9, 0.1],
            (destination.with_suffix(".pt"), lambda path: torch.save({"state_dict": {}}, path)),
            signature=fitted.get("run_signature"),
            graph=fitted.get("graph_signature"),
        )
        return report

    monkeypatch.setattr(mlp_depth, "fit_steps", fake_fit)
    monkeypatch.setattr(mlp_depth, "score_holdout", fake_score)

    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            mlp_depth.run_typed_mlp_depth()
        assert not (results / "selection_G_mlp.json").exists()
        assert not (out / "G_mlp1" / "seed_0.json").exists()
    mlp_depth.run_typed_mlp_depth()
    assert fits.count(("selection", 1, 0)) == 1
    assert fits.count(("refit", 1, 0)) == 1
    assert fits.count(("refit", 2, 0)) == 1
    assert not list((results / ".memory-resume").rglob("*.json"))

    selection = json.loads((results / "selection_G_mlp.json").read_text())
    assert selection["status"] == "done"
    assert set(selection["depths"]) == {"1", "2"}
    for depth in (1, 2):
        name = f"G_mlp{depth}"
        summary = json.loads((out / name / "summary.json").read_text())
        assert summary["status"] == "done"
        assert summary["mlp_depth"] == depth
        assert summary["frozen_steps"] == selection["depths"][str(depth)]["frozen_steps"]
        for seed in range(5):
            assert (out / name / f"seed_{seed}.json").is_file()
            assert (out / name / f"seed_{seed}.pt").is_file()
            assert (out / name / f"seed_{seed}.parquet").is_file()
