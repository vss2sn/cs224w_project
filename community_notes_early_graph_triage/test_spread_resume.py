import json

import numpy as np
import pandas as pd
import pytest

from community_notes_early_graph_triage.config import HELPFUL, NOT_HELPFUL
from community_notes_early_graph_triage.data.graph import write_graph
from community_notes_early_graph_triage.paths import graph_dir, ms, result_dir
from community_notes_early_graph_triage.study import factor_runs
from community_notes_early_graph_triage.study.factor_runs import run_factors


@pytest.fixture
def cutoff_fixture(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path / "results"))
    window, cutoff, holdout_day = "2026-07-01", 12, "2026-09-01"
    sep = ms(holdout_day)
    dates = [0, 0, sep]
    ids = ["train-a", "train-b", "test"]
    notes = pd.DataFrame({"note_id": ids, "created_ms": dates, "cutoff_ms": [t + 10 for t in dates]})
    pool = pd.DataFrame({
        "note_id": ids, "created_ms": dates, "split": ["train", "train", "holdout"],
        "outcome": ["positive", "negative", "positive"], "hours_to_resolution": [24.0, np.nan, 36.0],
    })
    ratings = pd.DataFrame(
        [
            (note, f"r{i}", created + 1, HELPFUL if (i + j) % 2 else NOT_HELPFUL)
            for j, (note, created) in enumerate(zip(ids, dates)) for i in range(8)
        ],
        columns=["note_id", "rater_id", "rating_ms", "helpfulness"],
    )
    graph = graph_dir(window, cutoff)
    write_graph(ratings, notes, pool, graph)
    pool.to_parquet(graph / "pool.parquet", index=False)
    return window, cutoff, holdout_day


def test_missing_rank2_spread_is_recovered_from_saved_factors(cutoff_fixture, monkeypatch):
    window, cutoff, holdout_day = cutoff_fixture
    run_factors(window, cutoff, holdout_day, seeds=range(1))

    root = result_dir(window, cutoff)
    path = root / "rank2_spread" / "seed_0.json"
    scores = path.with_suffix(".parquet")
    expected_report, expected_scores = path.read_text(), pd.read_parquet(scores)
    scores.unlink()

    def no_refit(*args, **kwargs):
        raise AssertionError("saved factors should be reused")

    monkeypatch.setattr("community_notes_early_graph_triage.study.factor_runs.fit_factors_indexed", no_refit)
    run_factors(window, cutoff, holdout_day, seeds=range(1))
    assert path.read_text() == expected_report
    pd.testing.assert_frame_equal(pd.read_parquet(scores), expected_scores, check_exact=True)


@pytest.mark.parametrize("passes_gate", [True, False])
def test_rank3_publishes_queue_metrics_only_if_it_passes_the_gate(cutoff_fixture, monkeypatch, passes_gate):
    window, cutoff, holdout_day = cutoff_fixture

    def rmse(_u, _n, _values, fit, *_):
        rank = fit["f_u"].shape[1]
        return (0.1 if rank == 3 and passes_gate else 0.5), 0, 0

    monkeypatch.setattr(factor_runs, "_rmse_indexed", rmse)
    monkeypatch.setattr(factor_runs, "_run_qsmf", lambda *args, **kwargs: None)
    monkeypatch.setattr(factor_runs, "_run_ordinal", lambda *args, **kwargs: None)
    run_factors(window, cutoff, holdout_day, extras=True)
    root = result_dir(window, cutoff) / "rank3"
    assert json.loads((root / "summary.json").read_text())["queue_ranking"] is passes_gate
    for seed in range(5):
        report = json.loads((root / f"seed_{seed}.json").read_text())
        assert report["scores_the_queue"] is passes_gate
        assert ("holdout" in report) is passes_gate
        assert ("holdout_by_rating_count" in report) is passes_gate
