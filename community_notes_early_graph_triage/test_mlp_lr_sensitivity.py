import json

import pandas as pd
import torch

from community_notes_early_graph_triage.config import HELPFUL, NOT_HELPFUL
from community_notes_early_graph_triage.data.graph import build_graph
from community_notes_early_graph_triage.study import mlp_lr_sensitivity


def test_lr_tag_and_family_names_are_stable():
    assert mlp_lr_sensitivity.lr_tag(3e-4) == "lr3e4"
    assert mlp_lr_sensitivity.lr_tag(1e-4) == "lr1e4"
    assert mlp_lr_sensitivity.family_name(5, 3e-4) == "G_mlp5_lr3e4"
    assert mlp_lr_sensitivity.config_key(10, 1e-4) == "10@lr1e4"


def test_run_mlp_lr_sensitivity_smoke(tmp_path, monkeypatch):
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
    pool.to_parquet(data_dir / "pool.parquet", index=False)
    results = tmp_path / "results"
    out = results / "2026-07-01" / "cutoff_12"

    monkeypatch.setattr(mlp_lr_sensitivity, "results_root", lambda: results)
    monkeypatch.setattr(mlp_lr_sensitivity, "graph_dir", lambda *_: data_dir)
    monkeypatch.setattr(mlp_lr_sensitivity, "result_dir", lambda *_: out)
    monkeypatch.setattr(mlp_lr_sensitivity, "load_cutoff", lambda _: (graph, maps["note_ids"], pool))
    monkeypatch.setattr(mlp_lr_sensitivity, "MLP_LR_SENSITIVITY", ((5, 3e-4), (10, 1e-4)))
    monkeypatch.setattr(mlp_lr_sensitivity, "mlp_selection_cap", lambda batch: 2)
    monkeypatch.setattr(mlp_lr_sensitivity, "AUG", 100)
    monkeypatch.setattr(mlp_lr_sensitivity, "SEP", 200)
    monkeypatch.setattr(mlp_lr_sensitivity, "choose_batch_size", lambda *args, **kwargs: None)
    monkeypatch.setattr(mlp_lr_sensitivity, "graph_signature", lambda *_: "synthetic-mlp-lr")

    seen_lrs = []
    fit_steps = mlp_lr_sensitivity.fit_steps

    def record_fit(*args, lr, **kwargs):
        seen_lrs.append(lr)
        return fit_steps(*args, lr=lr, eval_every=1, **kwargs)

    monkeypatch.setattr(mlp_lr_sensitivity, "fit_steps", record_fit)
    mlp_lr_sensitivity.run_mlp_lr_sensitivity()

    selection = json.loads((results / "selection_G_mlp_lr.json").read_text())
    assert selection["status"] == "done"
    assert "adam_lr" not in selection["provenance"]
    assert set(selection["configs"]) == {"5@lr3e4", "10@lr1e4"}
    assert {lr for lr in seen_lrs if lr is not None} == {3e-4, 1e-4}
    for depth, lr in ((5, 3e-4), (10, 1e-4)):
        name = mlp_lr_sensitivity.family_name(depth, lr)
        summary = json.loads((out / name / "summary.json").read_text())
        assert summary["status"] == "done"
        assert summary["mlp_depth"] == depth
        assert summary["lr"] == lr
        report = json.loads((out / name / "seed_0.json").read_text())
        checkpoint = torch.load(out / name / "seed_0.pt", weights_only=True)
        assert report["provenance"]["adam_lr"] == report["lr"] == checkpoint["lr"] == lr
        assert report["mlp_depth"] == checkpoint["mlp_depth"] == depth
