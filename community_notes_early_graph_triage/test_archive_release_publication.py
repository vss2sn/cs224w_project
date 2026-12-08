import hashlib
import json
import subprocess
import sys

import pandas as pd
import pytest

from community_notes_early_graph_triage.data import archive, stream_ratings as ratings
from community_notes_early_graph_triage.test_archive_full_release_clock import _chunk


@pytest.fixture
def release(tmp_path, monkeypatch):
    root = tmp_path / "data" / "communitynotes" / "2026-12-05"
    results = tmp_path / "results"
    for directory in (root, results):
        directory.mkdir(parents=True)
    (root / "noteStatusHistory-00000.zip").write_bytes(b"status")
    old = {
        root / "ratings_pre_cutoff_48h.parquet": b"old ratings",
        root / "window_notes_48h.parquet": b"old notes",
        results / "shards.json": b'{"shards": ["old"]}\n',
        results / "ratings_stream.json": b'{"rows": "old"}\n',
        results / "clock_errors.parquet": b"old errors",
    }
    for path, content in old.items():
        path.write_bytes(content)
    monkeypatch.setattr(archive, "data_root", lambda: tmp_path / "data")
    monkeypatch.setattr(archive, "results_root", lambda: results)
    monkeypatch.setattr(archive, "window_48h", lambda _: pd.DataFrame(
        {"note_id": ["n"], "created_ms": [100], "cutoff_ms": [200]}
    ))
    monkeypatch.setattr(archive, "RATINGS_URL", "{shard}")
    monkeypatch.setattr(ratings, "shard_status", lambda url: 200 if int(url) < 2 else 404)
    monkeypatch.setattr(
        ratings, "read_rating_chunks", lambda path: iter([(_chunk([int(path.read_text()) + 101] * 500), 0)])
    )
    return root, results, old


def test_failed_second_download_preserves_publication_then_retry_replaces_it(release, monkeypatch):
    root, results, old = release
    outside_zip = root / "ratings-00001.zip"
    outside_zip.write_bytes(b"historical")

    def download(url, path):
        assert {file: file.read_bytes() for file in old} == old
        path.write_text(url)
        if url == "1":
            raise OSError("broken transfer")

    monkeypatch.setattr(ratings, "download_shard", download)
    with pytest.raises(OSError, match="broken transfer"):
        archive.main()

    assert {file: file.read_bytes() for file in old} == old
    assert not list(root.glob(".ratings-download-*/ratings-00000.zip"))
    failed_zip, = root.glob(".ratings-download-*/ratings-00001.zip")
    assert failed_zip.read_bytes() == b"1"
    assert outside_zip.read_bytes() == b"historical"

    monkeypatch.setattr(ratings, "download_shard", lambda url, path: path.write_text(url))
    archive.main()
    report = json.loads((results / "ratings_stream.json").read_text())
    manifest = json.loads((results / "shards.json").read_text())
    assert report["shards"] == manifest["shards"]
    assert [shard["sha256"] for shard in manifest["shards"]] == [
        hashlib.sha256(item).hexdigest() for item in (b"0", b"1")
    ]
    assert len(pd.read_parquet(root / "ratings_pre_cutoff_48h.parquet")) == report["rows"] == 1000
    assert pd.read_parquet(root / "window_notes_48h.parquet")["note_id"].tolist() == ["n"]
    assert not (results / "clock_errors.parquet").exists()
    assert (root / "noteStatusHistory-00000.zip").read_bytes() == b"status"
    assert list(root.glob(".ratings-download-*/ratings-*.zip")) == [failed_zip]


def test_failed_report_write_does_not_publish_staged_artifacts(release, monkeypatch):
    _, _, old = release
    monkeypatch.setattr(ratings, "download_shard", lambda url, path: path.write_text(url))

    def fail_report(path, _):
        path.write_text("partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(archive, "write_json", fail_report)
    with pytest.raises(KeyboardInterrupt):
        archive.main()
    assert {file: file.read_bytes() for file in old} == old


def test_clock_rejection_keeps_errors_separate_from_previous_release(release, monkeypatch):
    _, results, old = release
    monkeypatch.setattr(ratings, "download_shard", lambda url, path: path.write_text(url))
    monkeypatch.setattr(
        ratings, "read_rating_chunks", lambda _: iter([(_chunk([101] * 490 + [100] * 10), 0)])
    )

    with pytest.raises(SystemExit, match="stop_not_later"):
        archive.main()
    assert {file: file.read_bytes() for file in old} == old
    assert len(pd.read_parquet(results / "clock_errors.rejected.parquet")) == 20


def test_next_run_rolls_back_after_process_dies_during_publication(tmp_path):
    ratings_path = tmp_path / "ratings.parquet"
    manifest_path = tmp_path / "shards.json"
    ratings_path.write_text("old ratings")
    program = """
import os
import sys
from pathlib import Path
from community_notes_early_graph_triage.data.stream_ratings import archive_publication

ratings, manifest = map(Path, sys.argv[1:])
replace = os.replace
with archive_publication(ratings) as publication:
    publication.stage(manifest).write_text("new manifest")
    publication.stage(ratings).write_text("new ratings")
    def exit_after_replacing(source, target):
        replace(source, target)
        if target == ratings:
            os._exit(51)
    os.replace = exit_after_replacing
"""
    proc = subprocess.run([sys.executable, "-c", program, str(ratings_path), str(manifest_path)], check=False)
    assert proc.returncode == 51
    assert ratings_path.read_text() == "new ratings"
    assert manifest_path.exists()

    with pytest.raises(RuntimeError, match="new run failed"):
        with ratings.archive_publication(ratings_path):
            assert ratings_path.read_text() == "old ratings"
            assert not manifest_path.exists()
            raise RuntimeError("new run failed")
    assert not list(tmp_path.glob(".*.publication.json"))
    assert not list(tmp_path.glob(".*.archive-*"))
