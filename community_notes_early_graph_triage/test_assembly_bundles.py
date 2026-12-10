import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pandas as pd
import pytest
import torch

from community_notes_early_graph_triage.report import assemble
from community_notes_early_graph_triage.data.identity import file_digest
from community_notes_early_graph_triage.study.artifacts import publish_scored_result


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
    monkeypatch.setenv("ARCHIVE_RESULTS_ROOT", str(tmp_path))
    monkeypatch.setattr(assemble, "graph_dir", lambda *_: tmp_path / "data")
    dest = tmp_path / name
    dest.mkdir()
    baseline = name == "count"
    report = dest / ("metrics.json" if baseline else "seed_2.json")
    score = dest / ("scores.parquet" if baseline else "seed_2.parquet")
    def read(*, allow_unsigned=True):
        return assemble._completed_scores(tmp_path, name, window, 12, pd.Series(["1"]), allow_unsigned=allow_unsigned)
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
    with pytest.raises(SystemExit, match="no graph signature"):
        read(allow_unsigned=False)
    present = read()
    assert list(present) == [None if baseline else 2]
    np.testing.assert_array_equal(next(iter(present.values())), [0.5])
    report.write_text('{"graph_signature": "stale"}')
    assert read() == {}
    report.write_text("{}")
    pd.DataFrame({"note_id": ["1"]}).to_parquet(score)
    assert read() == {}


def test_matched_dropped_and_replay_ignore_orphan_scores(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHIVE_RESULTS_ROOT", str(tmp_path))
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

    assemble.matched(allow_unsigned=True)
    matched = json.loads((tmp_path / "matched" / "summary.json").read_text())["methods"]
    assert matched["count"]["status"] == matched["rank1"]["status"] == "not run"
    assert matched["mean"]["status"] == "done"
    assert matched["G"]["status"] == "incomplete"
    assert matched["G"]["n_seeds"] == 1

    assemble.dropped_counts(allow_unsigned=True)
    dropped = json.loads((tmp_path / "dropped.json").read_text())
    assert set(dropped["methods"]) == {"mean", "G"}
    assert len(dropped["methods"]["G"]) == 1
    assert dropped["completion"]["G"] == {"status": "incomplete", "seeds": [2], "n_expected": 5}
    assert dropped["completion"]["mean"] == {"status": "done", "seeds": [None], "n_expected": 1}
    assert dropped["completion"]["qsmf"]["status"] == "not run"
    assert dropped["allow_unsigned_inputs"] is True

    assemble.replay(allow_unsigned=True)
    replay = json.loads((tmp_path / "replay.json").read_text())["methods"]
    assert replay["count"]["status"] == replay["rank1"]["status"] == "not run"
    assert replay["mean"]["status"] == "done"
    assert replay["G"] == {"status": "incomplete"}


@pytest.mark.parametrize("name,suffix", [("G", ".pt"), ("rank1", "_factors.npz")])
def test_signed_october_score_requires_its_current_july_source(tmp_path, monkeypatch, name, suffix):
    monkeypatch.setattr(assemble, "graph_dir", lambda window, _: tmp_path / "data" / window)
    monkeypatch.setattr(assemble, "_out", lambda window, _: tmp_path / "results" / window)
    july, october = "2026-07-01", "2026-10-01"
    july_root, october_root = assemble._out(july, 12), assemble._out(october, 12)
    source = july_root / name / "seed_0.json"
    companion = source.with_name(source.stem + suffix)
    destination = october_root / name / "seed_0.json"
    ids = pd.Series(["one"])

    def write_source(value):
        def write(path):
            if suffix == ".pt":
                torch.save({"value": value}, path)
            else:
                np.savez(path, value=[value])

        publish_scored_result(
            source, {}, ids, [0.1], (companion, write), graph=assemble.graph_signature(assemble.graph_dir(july, 12)),
        )

    write_source(1)
    october_checkpoint = (
        (destination.with_suffix(".pt"), lambda path: torch.save({"value": 1}, path)),
    ) if name == "G" else ()
    publish_scored_result(
        destination, {}, ids, [0.8], *october_checkpoint, dependency=file_digest(companion),
        graph=assemble.graph_signature(assemble.graph_dir(october, 12)),
    )
    read = lambda: assemble._completed_scores(october_root, name, october, 12, ids)
    assert read()[0].tolist() == [0.8]
    write_source(2)
    assert read() == {}
    source.unlink()
    assert read() == {}


@pytest.mark.parametrize("name,upstream", [("rank2_spread", "rank2"), ("qsmf", "rank1"), ("october_qsmf", "rank1")])
def test_assembly_rejects_stale_factor_dependencies(tmp_path, monkeypatch, name, upstream):
    july, october = "2026-07-01", "2026-10-01"
    monkeypatch.setattr(assemble, "graph_dir", lambda window, _: tmp_path / "data" / window)
    monkeypatch.setattr(assemble, "_out", lambda window, _: tmp_path / "results" / window)
    july_root = assemble._out(july, 12)
    ids = pd.Series(["note"])
    graph = assemble.graph_signature(assemble.graph_dir(july, 12))
    source = july_root / upstream / "seed_0.json"
    companion = source.with_name("seed_0_factors.npz")

    def write_source(value):
        publish_scored_result(source, {}, ids, [0.1], (companion, lambda p: np.savez(p, value=[value])), graph=graph)

    write_source(1)
    target = "qsmf" if name == "october_qsmf" else name
    july_target = july_root / target / "seed_0.json"
    qsmf_params = july_target.with_name("seed_0_params.npz")
    parts = ((qsmf_params, lambda p: np.savez(p, value=[0.8])),) if target == "qsmf" else ()
    publish_scored_result(july_target, {}, ids, [0.8], *parts, graph=graph, dependency=file_digest(companion))
    window = july
    if name == "october_qsmf":
        window = october
        october_score = assemble._out(october, 12) / target / "seed_0.json"
        publish_scored_result(
            october_score, {}, ids, [0.8], graph=assemble.graph_signature(assemble.graph_dir(october, 12)),
            dependency=file_digest(qsmf_params),
        )

    def read():
        return assemble._completed_scores(assemble._out(window, 12), target, window, 12, ids)

    assert read()[0].tolist() == [0.8]
    write_source(2)
    assert read() == {}


def test_assembly_holds_the_report_lock_until_scores_are_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "graph_dir", lambda *_: tmp_path / "data")
    graph = assemble.graph_signature(tmp_path / "data")
    ids = pd.Series(["one"])
    report = tmp_path / "count" / "metrics.json"
    scores = report.with_name("scores.parquet")
    publish_scored_result(report, {}, ids, [0.1], graph=graph, score_path=scores)
    reading, writer_started, writer_finished, finish_read = (Event() for _ in range(4))
    aligned = assemble._aligned

    def load(*args):
        reading.set()
        assert finish_read.wait(timeout=5)
        return aligned(*args)

    def replace():
        writer_started.set()
        publish_scored_result(report, {}, ids, [0.9], graph=graph, score_path=scores)
        writer_finished.set()

    monkeypatch.setattr(assemble, "_aligned", load)
    with ThreadPoolExecutor(max_workers=2) as workers:
        reader = workers.submit(assemble._completed_scores, tmp_path, "count", "2026-07-01", 12, ids)
        assert reading.wait(timeout=5)
        writer = workers.submit(replace)
        try:
            assert writer_started.wait(timeout=5)
            assert not writer_finished.wait(timeout=0.1)
        finally:
            finish_read.set()
        assert reader.result(timeout=5)[None].tolist() == [0.1]
        writer.result(timeout=5)
    assert aligned(scores, ids).tolist() == [0.9]
