import json

import numpy as np
import pandas as pd
import pytest
import torch

from community_notes_early_graph_triage.report import assemble


@pytest.mark.parametrize(
    ("name", "window", "companion"),
    [
        ("count", "2026-07-01", None),
        ("rank1", "2026-07-01", "seed_2_factors.npz"),
        ("rank2", "2026-07-01", "seed_2_factors.npz"),
        ("qsmf", "2026-07-01", "seed_2_params.npz"),
        ("G", "2026-07-01", "seed_2.pt"),
        ("R", "2026-07-01", "seed_2.pt"),
        ("G", "2026-10-01", "seed_2.pt"),
        ("rank1", "2026-10-01", None),
        ("rank2", "2026-10-01", None),
        ("qsmf", "2026-10-01", None),
        ("rank2_spread", "2026-07-01", None),
    ],
)
def test_score_reader_follows_each_publishers_bundle(tmp_path, monkeypatch, name, window, companion):
    monkeypatch.setattr(assemble, "graph_dir", lambda *_: tmp_path / "data")
    dest = tmp_path / name
    dest.mkdir()
    baseline = name == "count"
    report = dest / ("metrics.json" if baseline else "seed_2.json")
    score = dest / ("scores.parquet" if baseline else "seed_2.parquet")
    read = lambda: assemble._completed_scores(tmp_path, name, window, 12)
    pd.DataFrame({"note_id": ["1"], "score": [0.5]}).to_parquet(score)
    assert read() == {}
    report.write_text("{")
    assert read() == {}
    report.write_text("{}")  # Legacy reports need no new provenance or status fields.
    if companion is not None:
        assert read() == {}
        path = dest / companion
        path.write_bytes(b"unfinished")
        assert read() == {}
        if path.suffix == ".npz":
            np.savez(path, example=np.array([1]))
        else:
            torch.save({"state_dict": {}}, path)
    assert read() == {None if baseline else 2: score}
    report.write_text('{"graph_signature": "stale"}')
    assert read() == {}
    report.write_text("{}")
    pd.DataFrame({"note_id": ["1"]}).to_parquet(score)
    assert read() == {}


def test_matched_dropped_and_replay_ignore_orphan_scores(tmp_path, monkeypatch):
    ids = [str(i) for i in range(20)]
    pool = pd.DataFrame({
        "note_id": ids,
        "split": "holdout",
        "outcome": ["positive", "dropped"] + ["negative"] * 18,
        "hours_to_resolution": 24.0,
        "created_ms": 0,
    })
    monkeypatch.setattr(assemble, "load_pool", lambda _: pool)
    monkeypatch.setattr(assemble, "graph_dir", lambda *_: tmp_path / "data")
    monkeypatch.setattr(assemble, "_out", lambda *_: tmp_path)
    monkeypatch.setattr(assemble, "snapshot_dir", lambda: tmp_path)
    monkeypatch.setattr(assemble, "_graph_keys", lambda *_: (np.repeat("2:1", len(ids)), np.arange(20) == 0))
    monkeypatch.setattr(assemble, "load_status", lambda _: pd.DataFrame({
        "noteId": ids,
        "timestampMillisOfFirstNonNMRStatus": np.nan,
    }))
    pd.DataFrame({"note_id": ids, "rating_ms": 13 * assemble.HOUR_MS}).to_parquet(
        tmp_path / "ratings_pre_cutoff_48h.parquet"
    )
    scores = pd.DataFrame({"note_id": ids, "score": 1.0})
    for name in ("count", "mean", "G", "rank1"):
        dest = tmp_path / name
        dest.mkdir()
        if name in ("count", "mean"):
            scores.to_parquet(dest / "scores.parquet")
            if name == "mean":
                (dest / "metrics.json").write_text("{}")
            continue
        for seed in range(5):  # All score files present; only one complete model bundle.
            scores.to_parquet(dest / f"seed_{seed}.parquet")
            (dest / f"seed_{seed}.json").write_text("{}")
        if name == "G":
            torch.save({"state_dict": {}}, dest / "seed_2.pt")

    assemble.matched()
    matched = json.loads((tmp_path / "matched" / "summary.json").read_text())["methods"]
    assert matched["count"]["status"] == matched["rank1"]["status"] == "not run"
    assert matched["mean"]["status"] == "done"
    assert matched["G"]["status"] == "incomplete"
    assert matched["G"]["n_seeds"] == 1

    assemble.dropped_counts()
    dropped = json.loads((tmp_path / "dropped.json").read_text())["methods"]
    assert set(dropped) == {"mean", "G"}
    assert len(dropped["G"]) == 1

    assemble.replay()
    replay = json.loads((tmp_path / "replay.json").read_text())["methods"]
    assert replay["count"]["status"] == replay["rank1"]["status"] == "not run"
    assert replay["mean"]["status"] == "done"
    assert replay["G"] == {"status": "incomplete"}
