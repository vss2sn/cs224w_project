"""Synthetic regression tests for resuming interrupted cutoff builds."""

from pathlib import Path

import pandas as pd
import pytest
import torch

from community_notes_early_graph_triage.config import HELPFUL, HOUR_MS, NOT_HELPFUL
from community_notes_early_graph_triage.data import build_windows
from community_notes_early_graph_triage.data.cutoffs import cutoff_complete, write_cutoff
from community_notes_early_graph_triage.data.identity import CUTOFF_RECORD, read_record
from community_notes_early_graph_triage.data.labels import CRH, NMR


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    root = tmp_path / "snapshot"
    root.mkdir()
    status_path = root / "noteStatusHistory-00000.zip"
    status_path.write_bytes(b"synthetic status fixture")
    ratings_path = root / "ratings_pre_cutoff_48h.parquet"
    results = tmp_path / "results"
    monkeypatch.setattr(build_windows, "SNAPSHOT", root)
    monkeypatch.setattr(build_windows, "STATUS", status_path)
    monkeypatch.setattr(build_windows, "RATINGS", ratings_path)
    monkeypatch.setattr(build_windows, "results_root", lambda: results)

    def seed(window="2026-04-01", *, enriched=True):
        created = pd.Timestamp(window, tz="UTC")
        ms = created.value // 10**6
        status = pd.DataFrame({
            "noteId": ["helpful", "unresolved"],
            "created": [created, created],
            "createdAtMillis": [ms, ms],
            "timestampMillisOfFirstNonNMRStatus": [ms + 24 * HOUR_MS, None],
            "timestampMillisOfLatestNonNMRStatus": [ms + 30 * HOUR_MS, None],
            "firstNonNMRStatus": [CRH, ""],
            "latestNonNMRStatus": [CRH, ""],
            "currentStatus": [CRH, NMR],
        })
        ratings = pd.DataFrame({
            "note_id": ["helpful"],
            "rater_id": ["rater"],
            "rating_ms": [ms + HOUR_MS],
            "helpfulness": [HELPFUL],
        })
        monkeypatch.setattr(build_windows, "load_status", lambda _: status)
        ratings.to_parquet(ratings_path, index=False)
        out = root / window / "cutoff_12"
        write_cutoff(ratings, status, 12, build_windows.WINDOWS[window][2], out)
        if enriched:
            # Reproduce the legacy, marker-free completion step.
            pool = pd.read_parquet(out / "pool.parquet")
            pool["hours_to_latest_helpful"] = pool["note_id"].map({"helpful": 30.0})
            pool.to_parquet(out / "pool.parquet", index=False)
        return window, out, results

    return seed


def _assert_finished(out):
    assert cutoff_complete(out)
    pool = pd.read_parquet(out / "pool.parquet").set_index("note_id")
    assert pool.loc["helpful", "hours_to_latest_helpful"] == 30
    assert pd.isna(pool.loc["unresolved", "hours_to_latest_helpful"])


@pytest.mark.parametrize(("filename", "damage"), [
    ("window_notes.parquet", "missing"),
    ("note_id_map.parquet", "missing"),
    ("rater_id_map.parquet", "missing"),
    ("hetero_graph.pt", "truncated"),
    ("pool.parquet", "unenriched"),
    ("pool.parquet", "truncated"),
    ("pool.parquet", "wrong_columns"),
    ("window_notes.parquet", "wrong_columns"),
    ("note_id_map.parquet", "wrong_columns"),
    ("rater_id_map.parquet", "wrong_columns"),
])
def test_rebuilds_an_incomplete_old_bundle(snapshot, filename, damage):
    window, out, _ = snapshot(enriched=damage != "unenriched")
    artifact = out / filename
    if damage == "missing":
        artifact.unlink()
    elif damage == "truncated":
        artifact.write_bytes(artifact.read_bytes()[:32])
    elif damage == "wrong_columns":
        pd.DataFrame({"hours_to_latest_helpful": [30.0]}).to_parquet(artifact, index=False)

    assert not cutoff_complete(out)
    build_windows.build([window])
    _assert_finished(out)


def test_skips_certified_bundles_without_loading_cached_rows(snapshot, monkeypatch):
    window, out, results = snapshot()
    # An unsigned legacy bundle is rebuilt once to bind it to actual inputs.
    build_windows.build([window])
    assert (out / CUTOFF_RECORD).is_file()
    read_parquet = pd.read_parquet

    def forbid_read(*args, **kwargs):
        pytest.fail("a complete bundle should only need footer reads")

    def read_archive(path, *args, **kwargs):
        assert path == build_windows.RATINGS
        return read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_archive)
    monkeypatch.setattr(torch, "load", forbid_read)
    before = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in out.iterdir()}
    build_windows.build([window])
    assert {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in out.iterdir()} == before
    assert (results / "status_vocab.json").is_file()


def test_fresh_results_root_does_not_hide_changed_archive(snapshot, monkeypatch, tmp_path):
    window, out, _ = snapshot()
    build_windows.build([window])
    before = read_record(out / CUTOFF_RECORD)
    assert before is not None
    ratings = pd.read_parquet(build_windows.RATINGS)
    ratings["helpfulness"] = NOT_HELPFUL
    ratings.to_parquet(build_windows.RATINGS, index=False)
    monkeypatch.setattr(build_windows, "results_root", lambda: tmp_path / "new-results")

    build_windows.build([window])
    after = read_record(out / CUTOFF_RECORD)
    assert after["inputs"]["ratings_sha256"] != before["inputs"]["ratings_sha256"]
    assert after["files"]["hetero_graph.pt"] != before["files"]["hetero_graph.pt"]
    graph = torch.load(out / "hetero_graph.pt", weights_only=False)["graph"]
    assert graph["rater", "not_helpful", "note"].edge_index.shape[1] == 1


def test_retry_when_interrupted_before_final_pool_replace(snapshot, monkeypatch):
    window, out, _ = snapshot()
    (out / "note_id_map.parquet").unlink()
    replace = Path.replace

    def interrupt_pool(source, target):
        if target == out / "pool.parquet":
            assert source.is_file()
            assert not target.exists()
            assert (out / "note_id_map.parquet").is_file()
            assert pd.read_parquet(source)["hours_to_latest_helpful"].iloc[0] == 30
            raise InterruptedError("before final pool replace")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt_pool)
        with pytest.raises(InterruptedError, match="before final pool replace"):
            build_windows.build([window])

    assert not cutoff_complete(out)
    build_windows.build([window])
    _assert_finished(out)


@pytest.mark.parametrize("base_complete", [True, False])
def test_build_leaves_pending_october_swap_intact(snapshot, base_complete):
    window, out, results = snapshot("2026-10-01")
    marker = results / window / "rater_coverage.json"
    marker.parent.mkdir(parents=True)
    marker.write_text("{corrupt")
    # The graph was already swapped in; the remapped rater map is still staged.
    graph_path = out / "hetero_graph.pt"
    remapped = torch.load(graph_path, weights_only=False)
    remapped["rater_ids"].append("__sentinel__")
    remapped["graph"]["rater"].num_nodes += 1
    torch.save(remapped, graph_path)
    staged_map = out / "rater_id_map.remapping.parquet"
    pd.DataFrame({"rater_id": remapped["rater_ids"]}).to_parquet(staged_map, index=False)
    if not base_complete:
        (out / "window_notes.parquet").unlink()
    before = {p: p.read_bytes() for p in [marker, *out.iterdir()]}

    assert not cutoff_complete(out)
    with pytest.raises(RuntimeError, match="Finish the pending October rater remap"):
        build_windows.build([window])

    assert {p: p.read_bytes() for p in before} == before
