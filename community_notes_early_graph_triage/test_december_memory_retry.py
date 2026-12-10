import json

import pandas as pd
import pytest
import torch

from community_notes_early_graph_triage.study import fit, neural_runs, primary
from community_notes_early_graph_triage.study.artifacts import publish_scored_result
from community_notes_early_graph_triage.test_december_compact import _graph


def _saved_score(fitted, _score_from, destination):
    seed, steps, batch = fitted["seed"], fitted["steps"], fitted["batch_size"]
    report = {
        "seed": seed, "steps": steps, "batch_size": batch,
        "holdout": {"at_frac": {"0.01": {"recall": 0.5}}},
    }
    publish_scored_result(
        destination, report, pd.Series(["x"]), [0.5],
        (destination.with_suffix(".pt"), lambda path: torch.save(report, path)),
        signature=fitted.get("run_signature"), graph=fitted.get("graph_signature"),
    )
    return report


def _dated_graph():
    data, names, pool = _graph()
    dates = {1: primary.AUG - 2, 2: primary.AUG - 1, 3: primary.AUG, 4: primary.SEP}
    data["note"].created_ms = torch.tensor([dates[i] for i in data["note"].created_ms.tolist()])
    return data, names, pool.assign(created_ms=pool["created_ms"].map(dates))


@pytest.mark.parametrize("fail_during", [None, "selection", "scoring", "probe"])
def test_primary_restart_reselects_and_restarts_every_seed(tmp_path, monkeypatch, fail_during):
    data_dir = tmp_path / "input"
    data_dir.mkdir()
    (data_dir / "hetero_graph.pt").touch()
    root = tmp_path / "output"
    out = root / "result"
    monkeypatch.setattr(primary, "results_root", lambda: root)
    monkeypatch.setattr(primary, "graph_dir", lambda *_: data_dir)
    monkeypatch.setattr(primary, "result_dir", lambda *_: out)
    monkeypatch.setattr(primary, "load_cutoff", lambda _: _dated_graph())
    probes = []

    def probe(*_):
        probes.append(True)
        if fail_during == "probe" and len(probes) == 1:
            raise fit.NoFittingBatch(fit.MEMORY_BLOCKER)
        return None

    monkeypatch.setattr(primary, "choose_batch_size", probe)
    monkeypatch.setattr(primary, "_factories", lambda _: {name: name for name in ("G", "H", "C")})
    fits = []

    def run_fit(_data, model, seed, steps, _before, batch, **kwargs):
        selecting = bool(kwargs)
        fits.append((model, seed, steps, batch, selecting))
        if selecting and seed == 1 and batch is None and fail_during == "selection":
            raise torch.cuda.OutOfMemoryError("forced selection failure")
        return {
            "dev_loss": [{"step": 20 if batch is None else 2, "loss": 0.25}],
            "seed": seed, "batch_size": batch, "steps": steps, "model": model,
        }

    def score(fitted, score_from, destination):
        assert not (out / "G" / "seed_0.json").exists(), "no failed-generation score may escape staging"
        assert list(root.glob(".memory-attempt-*/0/selection.json"))
        if fitted["batch_size"] is None and fitted["model"] == "H" and fitted["seed"] == 2 and fail_during == "scoring":
            raise RuntimeError("CUDA error: out of memory")
        return _saved_score(fitted, score_from, destination)

    monkeypatch.setattr(primary, "fit_steps", run_fit)
    monkeypatch.setattr(primary, "score_holdout", score)
    if fail_during == "probe":
        primary.main()
        assert json.loads((root / "selection.json").read_text())["status"] == "not run"
        assert fits == []
    primary.main()
    batch = 3 if fail_during in ("selection", "scoring") else None
    expected_steps, cap = (20, 2000) if batch is None else (2, 50)
    selection = json.loads((root / "selection.json").read_text())
    assert selection["batch_size"] == batch and selection["frozen_steps"] == expected_steps
    expected_fits = [("G", seed, cap, batch, True) for seed in range(3)]
    expected_fits.extend((model, seed, expected_steps, batch, False) for model in ("G", "H", "C") for seed in range(5))
    assert [entry for entry in fits if entry[3] == batch] == expected_fits
    for model in ("G", "H", "C"):
        for seed in range(5):
            report = json.loads((out / model / f"seed_{seed}.json").read_text())
            assert report["batch_size"] == batch and report["steps"] == expected_steps
    fits.clear()
    primary.main()
    assert fits == []
    assert not list(root.glob(".memory-attempt-*"))


def test_relational_refit_oom_restarts_grid_and_both_heads(tmp_path, monkeypatch):
    monkeypatch.setattr(neural_runs, "results_root", lambda: tmp_path)
    monkeypatch.setattr(neural_runs, "_data", lambda *_: tmp_path / "input")
    monkeypatch.setattr(neural_runs, "_out", lambda *_: tmp_path / "out")
    monkeypatch.setattr(neural_runs, "_load", lambda _: _dated_graph())
    monkeypatch.setattr(neural_runs, "choose_batch_size", lambda *_: 3)
    runs = []

    def run_fit(_data, factory, seed, steps, _before, batch, **kwargs):
        model = factory()
        runs.append((model.hops, model.rater.embedding_dim, model.shared_positive_alpha, seed, batch, bool(kwargs)))
        if batch == 3 and model.shared_positive_alpha and seed == 1:
            raise torch.cuda.OutOfMemoryError("forced untyped refit failure")
        return {
            "dev_loss": [{"step": 2, "loss": 0.25 if model.hops == 2 else 0.5}],
            "seed": seed, "batch_size": batch, "steps": steps,
        }

    monkeypatch.setattr(neural_runs, "fit_steps", run_fit)
    monkeypatch.setattr(neural_runs, "score_holdout", _saved_score)
    neural_runs.run_relational()
    assert [run for run in runs if run[4] == 1] == [
        (hops, width, False, seed, 1, True) for hops, width in [(1, 16), (1, 32), (2, 16)] for seed in range(3)
    ] + [(2, 16, shared, seed, 1, False) for shared in (False, True) for seed in range(5)]
    selection = json.loads((tmp_path / "selection_R.json").read_text())
    assert selection["batch_size"] == 1
    for name in ("R", "untyped"):
        assert json.loads((tmp_path / "out" / name / "summary.json").read_text())["batch_size"] == 1


def test_one_note_oom_discards_outputs_and_non_cuda_errors_propagate(tmp_path):
    output = tmp_path / "selection.json"
    tried = []

    def run(batch, attempt):
        tried.append(batch)
        attempt.write_json(output, {"batch_size": batch})
        raise torch.cuda.OutOfMemoryError("forced")

    with pytest.raises(fit.NoFittingBatch, match="one loss note"):
        fit.retry_family(tmp_path, None, 4, run)
    assert tried == [None, 4, 2, 1]
    assert not list(tmp_path.iterdir())

    def cpu_failure(_batch, _attempt):
        raise RuntimeError("CPU out of memory")

    with pytest.raises(RuntimeError, match="CPU out of memory"):
        fit.retry_family(tmp_path, None, 4, cpu_failure)
