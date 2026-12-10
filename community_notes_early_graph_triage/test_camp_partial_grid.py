import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from community_notes_early_graph_triage.report import camps

NOTE_IDS = ["a", "b", "c", "d"]
WINDOW = "2026-07-01"


@pytest.fixture
def camp_output(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHIVE_RESULTS_ROOT", str(tmp_path))
    root = tmp_path / WINDOW / "cutoff_12"
    monkeypatch.setattr(camps, "result_dir", lambda window, cutoff: tmp_path / window / f"cutoff_{cutoff}")
    pool = pd.DataFrame({
        "note_id": NOTE_IDS,
        "split": "holdout",
        "outcome": ["positive", "positive", "negative", "negative"],
        "hours_to_resolution": [24.0, 24.0, np.nan, np.nan],
    })
    data = {"rater": SimpleNamespace(num_nodes=0), "note": SimpleNamespace(num_nodes=4)}
    monkeypatch.setattr(camps, "load_cutoff", lambda _: (data, NOTE_IDS, pool))
    empty = np.array([], dtype=np.int64)
    monkeypatch.setattr(camps, "rating_edges", lambda _: (empty, empty, empty))

    def assign(u, n, values, fit, n_raters, n_graph_notes, wanted, map_to_factor):
        labels = ["mixed", "one_camp", "mixed", "one_camp"]
        if fit["mu"] == 3:
            labels = ["one_camp", "mixed", "one_camp", "mixed"]
        return np.array(labels), np.zeros(4), np.zeros(4)

    monkeypatch.setattr(camps, "_assign", assign)
    return root


def _report(root, method, seed=None):
    folder = root / method
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("metrics.json" if seed is None else f"seed_{seed}.json")
    path.write_text("{}")
    return path


def _factor(root, seed):
    report = _report(root, "rank2", seed)
    np.savez(report.with_name(f"seed_{seed}_factors.npz"), mu=[seed])


def _score(root, method, scores, seed=None, *, mark=True, checkpoint=False):
    report = _report(root, method, seed)
    if not mark:
        report.unlink()
    path = report.with_name("scores.parquet") if seed is None else report.with_suffix(".parquet")
    pd.DataFrame({"note_id": NOTE_IDS, "score": scores}).to_parquet(path, index=False)
    if checkpoint:
        torch.save({"state_dict": {}}, report.with_suffix(".pt"))


def _run(root):
    camps.camps(dev_start=None, dev_end=None, allow_unsigned=True)
    return json.loads((root / "camps" / "summary.json").read_text())


def test_partial_camp_grid_uses_seed_identity_on_both_axes(camp_output):
    root = camp_output
    for seed in (1, 3, 4):
        _factor(root, seed)
    # Equal row/column counts but unequal seed sets. Only 3 and 4 are on the diagonal.
    for seed, scores in {0: [0, 0, 2, 1], 3: [0, 2, 2, 1], 4: [2, 0, 1, 2]}.items():
        _score(root, "G", scores, seed, checkpoint=True)
    # Scores with no checkpoint or report must not supply a row.
    _score(root, "G", [1, 2, 3, 4], 1)
    _score(root, "G", [1, 2, 3, 4], 2, mark=False, checkpoint=True)
    _score(root, "H", [1, 2, 3, 4], 0, checkpoint=True)  # No diagonal overlap.
    _score(root, "rank2", [1, 2, 3, 4], 0)  # Missing pair of factors.
    _score(root, "rank2", [1, 2, 3, 4], 4)  # Seed 1 has factors and no parquet.
    _score(root, "count", [1, 1, 1, 1])
    _score(root, "newest", [1, 2, 3, 4], mark=False)

    summary = _run(root)
    assert list(summary["population"]["holdout"]) == list(summary["coverage"]) == ["seed_1", "seed_3", "seed_4"]
    methods = summary["methods"]
    g = methods["G"]
    assert g["status"] == "incomplete"
    assert g["method_seeds"] == [0, 3, 4]
    assert g["partition_seeds"] == [1, 3, 4]
    assert g["diagonal_seeds"] == [3, 4]
    mixed = g["by_camp"]["mixed"]
    assert mixed["cells"] == [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]
    assert mixed["diagonal"]["values"] == [1.0, 1.0]
    assert mixed["range_across_partitions_at_fixed_seed"][0]["max"] == 0.0
    assert mixed["range_across_seeds_at_fixed_partition"][0]["values"] == [0.0, 0.0, 1.0]
    assert [row["mixed"]["0.01"]["expected"] for row in g["expected_helpful_diagonal"]] == [1.0, 1.0]
    assert methods["H"]["by_camp"]["mixed"]["diagonal"] is None
    assert methods["H"]["expected_helpful_diagonal"] == []
    assert methods["rank2"]["method_seeds"] == [4]
    assert methods["rank2"]["partition_seeds"] == [1, 3, 4]
    assert methods["count"]["method_seeds"] == [None]
    assert methods["count"]["by_camp"]["mixed"]["diagonal"] is None
    assert methods["newest"] == {"status": "not run", "n_present": 0}


def test_one_partition_still_distinguishes_deterministic_row_from_seed(camp_output):
    root = camp_output
    _factor(root, 3)
    _score(root, "G", [1, 2, 3, 4], 3, checkpoint=True)
    _score(root, "count", [1, 1, 1, 1])
    methods = _run(root)["methods"]
    assert methods["G"]["diagonal_seeds"] == [3]
    assert methods["G"]["by_camp"]["mixed"]["diagonal"]["values"] == [0.0]
    assert methods["count"]["by_camp"]["mixed"]["diagonal"] is None
    assert len(methods["count"]["expected_helpful_by_partition"]["mixed"]) == 1


def test_full_camp_grid_does_not_add_partial_metadata(camp_output):
    root = camp_output
    for seed in range(5):
        _factor(root, seed)
        _score(root, "G", [1, 2, 3, 4], seed, checkpoint=True)
    _score(root, "count", [1, 1, 1, 1])
    methods = _run(root)["methods"]
    shared = {"status", "n_rows", "n_partitions", "by_camp"}
    assert methods["G"].keys() == shared | {"expected_helpful_diagonal"}
    assert methods["count"].keys() == shared | {"expected_helpful_by_partition"}
    assert methods["G"]["status"] == methods["count"]["status"] == "done"


def test_no_published_partitions_does_not_leave_a_stale_grid(camp_output):
    root = camp_output
    dest = root / "camps" / "summary.json"
    dest.parent.mkdir(parents=True)
    dest.write_text('{"status": "done"}')
    _factor(root, 3)
    (root / "rank2" / "seed_3.json").unlink()  # An interrupted publication.
    summary = _run(root)
    assert summary["status"] == "not run"
    assert summary["population"]["holdout"] == {}
