import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from community_notes_early_graph_triage.study import feature_heads
from community_notes_early_graph_triage.study.artifacts import publish_scored_result
from community_notes_early_graph_triage.study.signatures import (
    RELATIONAL_CONFIGS, graph_signature, publish_selection, run_signature,
)


@pytest.mark.parametrize("coverage_oom", [False, True])
def test_missing_factor_or_inherited_oom_omits_only_affected_heads(tmp_path, monkeypatch, coverage_oom):
    root = tmp_path / "output"
    monkeypatch.setattr(feature_heads, "results_root", lambda: tmp_path)
    monkeypatch.setattr(feature_heads, "_out", lambda *args: root)
    monkeypatch.setattr(feature_heads, "_data", lambda *args: tmp_path)
    monkeypatch.setattr(feature_heads, "snapshot_dir", lambda: tmp_path)
    (tmp_path / "ratings_pre_cutoff_48h.parquet").touch()
    monkeypatch.setattr(feature_heads, "_load", lambda path: ({"rater": SimpleNamespace(num_nodes=1)}, None, None))
    graph = graph_signature(tmp_path)
    publish_selection(tmp_path / "selection_R.json", {
        "hops": 1, "width": 16, "frozen_steps": 1, "batch_size": None,
    }, run_signature(graph, "relational-selection", configs=RELATIONAL_CONFIGS))
    for rank, seeds in [(1, [1, 2]), (2, [0, 2])]:
        directory = root / f"rank{rank}"
        directory.mkdir(parents=True)
        for seed in seeds:
            publish_scored_result(
                directory / f"seed_{seed}.json", {"seed": seed}, pd.Series(["n"]), [0.0],
                (directory / f"seed_{seed}_factors.npz", lambda path: np.savez(path, seed=[seed])),
                graph=graph,
            )
    monkeypatch.setattr(feature_heads, "tag_rates", lambda: np.zeros((1, 2)))
    keys = ("rank1", "rank2", "coverage_min", "coverage_defined")
    monkeypatch.setattr(feature_heads, "note_features", lambda *args, **kwargs: {key: np.zeros(1) for key in keys})
    fitted = []

    def fake_fit(name, factory, steps, batch, seed, data_dir, out_dir, **artifact):
        fitted.append((name, seed))
        if coverage_oom and name == "R_coverage":
            raise torch.cuda.OutOfMemoryError("forced coverage OOM")
        return 0.1, False

    monkeypatch.setattr(feature_heads, "_fit_head", fake_fit)
    feature_heads.run_heads()
    expected = [("R_coverage", 0), ("R_intercept", 2)]
    assert fitted == (expected if coverage_oom else [*expected, ("R_coverage", 2)])
    for head, values in [("R_coverage", [0.1, None, 0.1, None, None]), ("R_intercept", [None, None, 0.1, None, None])]:
        summary = json.loads((root / head / "summary.json").read_text())
        if coverage_oom and head == "R_coverage":
            assert summary["status"] == "not run" and "inherited R regime" in summary["blocker"]
        else:
            assert summary["values"] == values and summary["status"] == "incomplete"
