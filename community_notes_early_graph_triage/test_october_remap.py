"""October's shared graph/map transaction is recoverable without its old results root."""

import json

import pandas as pd
import pytest
import torch

from community_notes_early_graph_triage.config import HELPFUL, HOUR_MS, NOT_HELPFUL, SOMEWHAT_HELPFUL
from community_notes_early_graph_triage.data.build_windows import (
    OCTOBER, OCTOBER_GRAPH_STAGE, OCTOBER_JOURNAL, OCTOBER_MAP_STAGE, check_october_remap,
)
from community_notes_early_graph_triage.data.cutoffs import write_cutoff
from community_notes_early_graph_triage.data.graph_files import load_pool
from community_notes_early_graph_triage.data.identity import CUTOFF_RECORD, cutoff_files, read_record, write_record
from community_notes_early_graph_triage.data.labels import NMR
from community_notes_early_graph_triage.paths import graph_dir, ms
from community_notes_early_graph_triage.study import october

GRAPH = "hetero_graph.pt"
MAP = "rater_id_map.parquet"
COVERAGE = {
    "july_august_rater_fraction": 1 / 3,
    "n_edges": 3,
    "n_known_rater_edges": 1,
    "n_july_august_raters": 2,
    "sentinel": 2,
    "remap_status": "complete",
}


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    results = tmp_path / "first-results"
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("RESULTS_ROOT", str(results))
    for window, notes, ratings in (
        ("2026-07-01", [("early", "2026-07-02"), ("late", "2026-09-02")], [
            ("early", "a", HELPFUL), ("early", "b", HELPFUL), ("late", "z", HELPFUL),
        ]),
        (OCTOBER, [("oct", OCTOBER)], [
            ("oct", "b", HELPFUL), ("oct", "unknown", SOMEWHAT_HELPFUL), ("oct", "z", NOT_HELPFUL),
        ]),
    ):
        times = {note: ms(day) for note, day in notes}
        status = pd.DataFrame({
            "noteId": list(times),
            "createdAtMillis": list(times.values()),
            "timestampMillisOfFirstNonNMRStatus": [None] * len(times),
            "firstNonNMRStatus": [""] * len(times),
            "currentStatus": [NMR] * len(times),
        })
        frame = pd.DataFrame([
            (note, rater, times[note] + HOUR_MS, helpfulness) for note, rater, helpfulness in ratings
        ], columns=["note_id", "rater_id", "rating_ms", "helpfulness"])
        write_cutoff(frame, status, 12, window, graph_dir(window, 12), include_latest_hours=True)
    return graph_dir(OCTOBER, 12), results / OCTOBER / "rater_coverage.json"


def _assert_remapped(directory):
    blob = torch.load(directory / GRAPH, weights_only=False)
    assert pd.read_parquet(directory / MAP)["rater_id"].tolist() == blob["rater_ids"] == ["a", "b", "__sentinel__"]
    graph = blob["graph"]
    assert graph["rater"].num_nodes == 3
    for relation, rater_index in (("helpful", 1), ("somewhat_helpful", 2), ("not_helpful", 2)):
        assert graph["rater", relation, "note"].edge_index.tolist() == [[rater_index], [0]]
        assert graph["note", f"rev_{relation}", "rater"].edge_index.tolist() == [[0], [rater_index]]
    assert json.loads((directory / OCTOBER_JOURNAL).read_text()) == COVERAGE
    assert not (directory / OCTOBER_GRAPH_STAGE).exists()
    assert not (directory / OCTOBER_MAP_STAGE).exists()


@pytest.mark.parametrize("filename", [GRAPH, MAP])
@pytest.mark.parametrize("signed", [False, True])
def test_restart_after_either_replace_from_a_new_results_root(snapshot, tmp_path, monkeypatch, filename, signed):
    directory, original_marker = snapshot
    before = cutoff_files(directory)
    receipt = directory / CUTOFF_RECORD
    if signed:
        write_record(receipt, {"inputs": {"status_sha256": "original"}, "files": before})
    replace = october.os.replace

    def interrupt_after_replace(src, dst):
        replace(src, dst)
        if dst == directory / filename:
            raise InterruptedError(f"after {filename}")

    with monkeypatch.context() as patch:
        patch.setattr(october.os, "replace", interrupt_after_replace)
        with pytest.raises(InterruptedError, match="after " + filename):
            october.remap_october()

    assert json.loads((directory / OCTOBER_JOURNAL).read_text())["remap_status"] == "pending"
    assert not original_marker.exists()
    with pytest.raises(RuntimeError, match="Finish the pending October rater remap"):
        check_october_remap(directory)
    installed_graph = (directory / GRAPH).read_bytes()
    (graph_dir("2026-07-01", 12) / GRAPH).unlink()
    fresh_root = tmp_path / "fresh-results"
    monkeypatch.setenv("RESULTS_ROOT", str(fresh_root))
    assert october.remap_october() == COVERAGE
    _assert_remapped(directory)
    assert (directory / GRAPH).read_bytes() == installed_graph
    assert json.loads((fresh_root / OCTOBER / "rater_coverage.json").read_text()) == COVERAGE
    assert not original_marker.exists()
    if signed:
        record = read_record(receipt)
        assert record["inputs"] == {"status_sha256": "original"}
        assert record["files"] == cutoff_files(directory)
        assert record["files"]["pool.parquet"] == before["pool.parquet"]
        assert load_pool(directory)["outcome"].tolist() == ["unresolved"]


@pytest.mark.parametrize("during_remap", [False, True])
def test_remap_refuses_to_certify_a_changed_pool(snapshot, monkeypatch, during_remap):
    directory, marker = snapshot
    receipt = directory / CUTOFF_RECORD
    before = {"inputs": {"status_sha256": "original"}, "files": cutoff_files(directory)}
    write_record(receipt, before)
    if during_remap:
        replace = october.os.replace

        def interrupt_after_graph(source, destination):
            replace(source, destination)
            if destination == directory / GRAPH:
                raise InterruptedError("after replacing graph")

        with monkeypatch.context() as patch:
            patch.setattr(october.os, "replace", interrupt_after_graph)
            with pytest.raises(InterruptedError):
                october.remap_october()
    path = directory / "pool.parquet"
    pool = pd.read_parquet(path)
    pool.loc[0, "outcome"] = "positive"
    pool.to_parquet(path, index=False)
    with pytest.raises(RuntimeError, match="do not match their receipt"):
        october.remap_october()
    assert read_record(receipt) == before
    assert not marker.exists()


@pytest.mark.parametrize(("graph_state", "map_state"), [
    ("staged", "staged"),
    ("staged", "active"),
    ("active", "staged"),
    ("active", "missing"),
    ("active", "absent"),
    ("active", "torn"),
    ("active", "active"),
])
def test_legacy_recovery_without_trusting_corrupt_coverage(snapshot, graph_state, map_state):
    directory, marker = snapshot
    original = {name: (directory / name).read_bytes() for name in (GRAPH, MAP)}
    assert october.remap_october() == COVERAGE
    remapped_graph = (directory / GRAPH).read_bytes()
    (directory / OCTOBER_JOURNAL).unlink()
    if graph_state == "staged":
        (directory / GRAPH).rename(directory / OCTOBER_GRAPH_STAGE)
        (directory / GRAPH).write_bytes(original[GRAPH])
    if map_state == "staged":
        (directory / MAP).rename(directory / OCTOBER_MAP_STAGE)
    elif map_state == "absent":
        (directory / MAP).unlink()
    elif map_state == "torn":
        (directory / OCTOBER_MAP_STAGE).write_bytes(b"unfinished parquet")
    if map_state not in ("active", "absent"):
        (directory / MAP).write_bytes(original[MAP])
    marker.write_text("{corrupt")
    (graph_dir("2026-07-01", 12) / GRAPH).unlink()

    assert october.remap_october() == COVERAGE
    _assert_remapped(directory)
    assert (directory / GRAPH).read_bytes() == remapped_graph
    assert json.loads(marker.read_text()) == COVERAGE


def test_legacy_map_already_replaced_without_a_staged_graph(snapshot):
    directory, _ = snapshot
    pd.DataFrame({"rater_id": ["a", "b", "__sentinel__"]}).to_parquet(directory / MAP, index=False)
    with pytest.raises(RuntimeError, match="Finish the pending October rater remap"):
        check_october_remap(directory, blob=torch.load(directory / GRAPH, weights_only=False))
    assert october.remap_october() == COVERAGE
    _assert_remapped(directory)


def test_torn_staging_and_journal_are_recovered_from_the_base_graph(snapshot):
    directory, marker = snapshot
    directory.joinpath(OCTOBER_GRAPH_STAGE).write_bytes(b"unfinished graph")
    pd.DataFrame({"rater_id": ["stale", "__sentinel__"]}).to_parquet(directory / OCTOBER_MAP_STAGE, index=False)
    directory.joinpath(OCTOBER_JOURNAL).write_text('{"remap_status":')
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({**COVERAGE, "n_edges": 999, "remap_status": "pending"}))

    assert october.remap_october() == COVERAGE
    _assert_remapped(directory)
    assert json.loads(marker.read_text()) == COVERAGE


def test_legacy_completed_pair_is_adopted_without_rewriting_it(snapshot):
    directory, marker = snapshot
    assert october.remap_october() == COVERAGE
    (directory / OCTOBER_JOURNAL).unlink()
    legacy_report = {key: value for key, value in COVERAGE.items() if key != "remap_status"}
    marker.write_text(json.dumps(legacy_report))
    before = {path: path.stat().st_ino for path in (directory / GRAPH, directory / MAP, marker)}
    (graph_dir("2026-07-01", 12) / GRAPH).unlink()

    assert october.remap_october() == legacy_report
    assert {path: path.stat().st_ino for path in before} == before
    _assert_remapped(directory)


def test_result_publication_can_be_retried_without_rewriting_the_pair(snapshot, monkeypatch):
    directory, marker = snapshot
    replace = october.os.replace

    def interrupt_coverage(src, dst):
        if dst == marker:
            raise InterruptedError("before coverage publication")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(october.os, "replace", interrupt_coverage)
        with pytest.raises(InterruptedError, match="before coverage publication"):
            october.remap_october()
    assert not marker.exists()
    _assert_remapped(directory)
    before = {path: path.stat().st_ino for path in (directory / GRAPH, directory / MAP, directory / OCTOBER_JOURNAL)}
    (graph_dir("2026-07-01", 12) / GRAPH).unlink()
    assert october.remap_october() == COVERAGE
    assert {path: path.stat().st_ino for path in before} == before
