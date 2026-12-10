import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from community_notes_early_graph_triage.report import camps


@pytest.mark.parametrize("fitted", [[], [2]])
def test_fewer_than_two_fitted_raters_cannot_assign_a_camp(fitted):
    fitted_graph = np.array(fitted, dtype=np.int64)
    fit = {
        "rater_graph": fitted_graph,
        "f_u": np.ones((len(fitted), 2)),
        "n_train": np.full(len(fitted), 10),
    }
    mapping = np.array([3, -1, 2])
    u = np.array([0, 1, 2])
    compact = camps._compact_on_edges(u, 3, fit, mapping)
    np.testing.assert_array_equal(compact, [-1, -1, 0 if fitted else -1])

    labels, minima, defined = camps._assign(
        u, np.array([0, 0, 1]), np.ones(3), fit, 3, 2, np.array([0, 1]), mapping
    )
    np.testing.assert_array_equal(labels, ["unassigned", "unassigned"])
    np.testing.assert_array_equal(minima, [0.0, 0.0])
    np.testing.assert_array_equal(defined, [0.0, 0.0])


def test_october_camps_ignore_unfitted_july_raters_and_accept_transferred_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHIVE_RESULTS_ROOT", str(tmp_path))
    july, october = "2026-07-01", "2026-10-01"
    monkeypatch.setattr(camps, "result_dir", lambda window, cutoff: tmp_path / "results" / window)
    monkeypatch.setattr(camps, "graph_dir", lambda window, cutoff: tmp_path / "data" / window)
    for window, raters in (
        (july, ["pos", "middle", "neg", "after"]),
        (october, ["after", "neg", "__sentinel__", "pos", "middle"]),
    ):
        dest = camps.graph_dir(window, 12)
        dest.mkdir(parents=True)
        pd.DataFrame({"rater_id": raters}).to_parquet(dest / "rater_id_map.parquet")
    notes = ["mixed", "unknown"]
    pool = pd.DataFrame({
        "note_id": notes,
        "split": "holdout",
        "outcome": "positive",
        "hours_to_resolution": 24.0,
    })
    data = {"rater": SimpleNamespace(num_nodes=5), "note": SimpleNamespace(num_nodes=2)}
    monkeypatch.setattr(camps, "load_cutoff", lambda _: (data, notes, pool))
    monkeypatch.setattr(camps, "rating_edges", lambda _: (
        np.array([1, 3, 0, 2, 4]),
        np.array([0, 0, 1, 1, 1]),
        np.ones(5),
    ))

    source = camps.result_dir(july, 12) / "rank2"
    source.mkdir(parents=True)
    (source / "seed_3.json").write_text("{}")
    np.savez(
        source / "seed_3_factors.npz",
        mu=[0.0], rater_graph=[0, 2], f_u=[[1.0, 2.0], [-1.0, -2.0]], n_train=[10, 10],
    )
    root = camps.result_dir(october, 12)
    for name in ("rank1", "rank2", "qsmf"):
        dest = root / name
        dest.mkdir(parents=True)
        (dest / "seed_3.json").write_text('{"source": "2026-07-01 cutoff_12"}')
        pd.DataFrame({"note_id": notes, "score": [0.9, 0.1]}).to_parquet(dest / "seed_3.parquet")

    camps.camps(october, dev_start=None, dev_end=None, factor_window=july, allow_unsigned=True)
    result = json.loads((root / "camps" / "summary.json").read_text())
    assert result["population"]["holdout"]["seed_3"] == {
        "mixed": {"n": 1, "n_positive": 1},
        "one_camp": {"n": 0, "n_positive": 0},
        "unassigned": {"n": 1, "n_positive": 1},
    }
    for name in ("rank1", "rank2", "qsmf"):
        assert result["methods"][name]["diagonal_seeds"] == [3]
        assert result["methods"][name]["by_camp"]["mixed"]["diagonal"]["values"] == [1.0]
