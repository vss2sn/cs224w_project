import numpy as np
import pandas as pd
import pytest
import torch

from community_notes_early_graph_triage.study import neural_runs
from community_notes_early_graph_triage.study.artifacts import publish_scored_result, scored_result


@pytest.mark.parametrize("suffix", [".pt", "_params.npz"])
def test_result_is_only_reusable_after_all_artifacts_are_published(tmp_path, suffix):
    report = tmp_path / "seed_0.json"
    companion = report.with_name(report.stem + suffix)
    ids = pd.Series(["big-id", "next"])
    scores = [0.25, 0.75]
    report.write_text('{"seed": 0}')
    assert scored_result(report, companion) is None

    def interrupt(path):
        assert not report.exists()
        path.write_bytes(b"partial output")
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        publish_scored_result(report, {"seed": 0}, ids, scores, (companion, interrupt))
    assert scored_result(report, companion) is None
    assert list(tmp_path.iterdir()) == [report.with_suffix(".parquet")]

    def finish(path):
        if suffix == ".pt":
            torch.save({"seed": 0}, path)
        else:
            np.savez_compressed(path, seed=[0])

    publish_scored_result(report, {"seed": 0}, ids, scores, (companion, finish))
    assert scored_result(report, companion) == {"seed": 0}
    pd.testing.assert_frame_equal(
        pd.read_parquet(report.with_suffix(".parquet")), pd.DataFrame({"note_id": ids, "score": scores}),
    )
    report.with_suffix(".parquet").write_bytes(b"partial parquet")
    assert scored_result(report, companion) is None


def test_refit_resumes_a_partial_seed_without_changing_the_timing_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_ROOT", str(tmp_path))
    destination = tmp_path / "G"
    destination.mkdir()
    report = {"holdout": {"at_frac": {"0.01": {"recall": 0.5}}}}
    (destination / "seed_0.json").write_text('{"partial": true}')
    fit_seeds = []

    def fit(_path, _factory, seed, *_args):
        fit_seeds.append(seed)
        return {"seed": seed}

    def score(fitted, _holdout_ms, path):
        seed = fitted["seed"]
        publish_scored_result(
            path, report, pd.Series(["one"]), [float(seed)],
            (path.with_suffix(".pt"), lambda output: torch.save({"seed": seed}, output)),
            signature=fitted["run_signature"], graph=fitted["graph_signature"],
        )
        return report

    monkeypatch.setattr(neural_runs, "fit_steps", fit)
    monkeypatch.setattr(neural_runs, "score_holdout", score)
    clock = iter([0.0, 0.1, 0.1, 2.0])
    monkeypatch.setattr(neural_runs.time, "perf_counter", lambda: next(clock))
    neural_runs._refit_family(tmp_path, destination, object, 1, 1, 2, None, range(3), "G", 1.0)
    assert fit_seeds == [0, 1]
    assert scored_result(destination / "seed_0.json", destination / "seed_0.pt") == report
    assert not (destination / "seed_2.json").exists()
    assert (tmp_path / "timing.json").is_file()


def test_refit_never_combines_generations_after_graph_or_setting_change(tmp_path, monkeypatch):
    graph = tmp_path / "graph"
    graph.mkdir()
    graph_file = graph / "hetero_graph.pt"
    graph_file.write_bytes(b"same IDs, helpful rating")
    destination = tmp_path / "G"
    fits = []

    def fit(_path, _factory, seed, steps, *_args):
        fits.append((seed, steps))
        return {"seed": seed}

    def score(fitted, _holdout_ms, path):
        report = {"holdout": {"at_frac": {"0.01": {"recall": 0.5}}}}
        publish_scored_result(
            path, report, pd.Series(["same-id"]), [0.5],
            (path.with_suffix(".pt"), lambda output: torch.save({}, output)),
            signature=fitted["run_signature"], graph=fitted["graph_signature"],
        )
        return report

    monkeypatch.setattr(neural_runs, "fit_steps", fit)
    monkeypatch.setattr(neural_runs, "score_holdout", score)

    def refit(steps):
        neural_runs._refit_family(graph, destination, object, steps, 1, 2, None, range(3), "G", float("inf"))

    refit(1)
    fits.clear()
    (destination / "seed_1.json").unlink()
    refit(1)
    assert fits == [(1, 1)]

    fits.clear()
    graph_file.write_bytes(b"same IDs, changed rating")
    (destination / "seed_2.json").unlink()
    refit(1)
    assert fits == [(0, 1), (1, 1), (2, 1)]

    fits.clear()
    refit(2)
    assert fits == [(0, 2), (1, 2), (2, 2)]
