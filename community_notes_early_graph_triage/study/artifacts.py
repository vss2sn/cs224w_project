"""Publish queue scores and their companions before the completion report."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable
from zipfile import is_zipfile

import pandas as pd
import pyarrow.parquet as pq

from community_notes_early_graph_triage.data.identity import file_digest, read_record, write_record
from community_notes_early_graph_triage.metrics import write_json


@contextmanager
def artifact_lock(directory: Path, *, shared: bool = False):
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _activate_run(directory: Path, signature: str) -> None:
    path = directory / "active_run.json"
    record = {"run_signature": signature}
    if read_record(path) != record:
        (directory / "summary.json").unlink(missing_ok=True)
        write_record(path, record)


def activate_run(directory: Path, signature: str, *, summary: dict | None = None) -> None:
    """Make earlier generations invisible during an interrupted replacement."""
    directory.mkdir(parents=True, exist_ok=True)
    with artifact_lock(directory):
        _activate_run(directory, signature)
        if summary is not None:
            write_json(directory / "summary.json", summary)


def _readable(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        if path.suffix == ".parquet":
            return {"note_id", "score"}.issubset(pq.read_schema(path).names)
        if path.suffix in {".npz", ".pt"}:
            return is_zipfile(path)
    except (OSError, ValueError):
        return False
    return True


def completed_result(
    path: Path, *companions: Path, signature: str | None = None, dependency: str | None = None,
    graph: str | None = None,
) -> dict | None:
    """Read a completed report, or return None for an interrupted write."""
    if not path.parent.is_dir():
        return None
    with artifact_lock(path.parent, shared=True):
        return _completed_result(path, *companions, signature=signature, dependency=dependency, graph=graph)


def _completed_result(path, *companions, signature=None, dependency=None, graph=None, allow_unsigned=False):
    report = read_record(path)
    if report is None or not all(_readable(part) for part in companions):
        return None
    hashes = report.get("artifact_sha256")
    if hashes is not None and (
        not isinstance(hashes, dict)
        or any(hashes.get(part.name) != file_digest(part) for part in companions)
    ):
        return None
    active_path = path.parent / "active_run.json"
    if active_path.exists():
        active = read_record(active_path)
        if not active or not active.get("run_signature") or report.get("run_signature") != active["run_signature"]:
            return None
    if signature is not None and report.get("run_signature") != signature:
        return None
    if dependency is not None and report.get("dependency_signature") != dependency:
        return None
    if graph is not None and report.get("graph_signature", graph if allow_unsigned else None) != graph:
        return None
    return report


def scored_result(
    path: Path, *companions: Path, signature: str | None = None, dependency: str | None = None,
    graph: str | None = None,
) -> dict | None:
    return completed_result(
        path, path.with_suffix(".parquet"), *companions, signature=signature, dependency=dependency, graph=graph,
    )


@dataclass(frozen=True)
class FitSource:
    report: Path
    companion: Path
    graph: str
    upstream: FitSource | None = None

    def read(self, reader: Callable):
        return read_result(
            self.report, self.report.with_suffix(".parquet"), self.companion,
            graph=self.graph, source=self.upstream, reader=lambda _: reader(self.companion),
        )

    def digest(self) -> str | None:
        return self.read(file_digest)


FACTOR_COMPANIONS = {"rank1": "_factors.npz", "rank2": "_factors.npz", "qsmf": "_params.npz"}


def factor_source(root: Path, name: str, seed: int, graph: str) -> FitSource:
    report = root / name / f"seed_{seed}.json"
    companion = report.with_name(report.stem + FACTOR_COMPANIONS[name])
    upstream = factor_source(root, "rank1", seed, graph) if name == "qsmf" else None
    return FitSource(report, companion, graph, upstream)


def read_result(
    path: Path, *companions: Path, graph: str, reader: Callable,
    source: FitSource | None = None, allow_unsigned: bool = False,
):
    """Validate inputs and read their contents while the method directory is locked."""
    if not path.parent.is_dir():
        return None
    with artifact_lock(path.parent, shared=True):
        report = _completed_result(path, *companions, graph=graph, allow_unsigned=allow_unsigned)
        if report is None:
            return None
        if source is not None:
            dependency = report.get("dependency_signature")
            legacy = allow_unsigned and "graph_signature" not in report and dependency is None
            if not legacy and (dependency is None or dependency != source.digest()):
                return None
        return reader(report)


def invalidate_result(path: Path, signature: str) -> None:
    with artifact_lock(path.parent):
        if read_record(path.parent / "active_run.json") == {"run_signature": signature}:
            path.unlink(missing_ok=True)


def replace_report(path: Path, previous: dict, updated: dict) -> bool:
    """Backfill a report only if another publisher has not replaced it."""
    with artifact_lock(path.parent):
        if _completed_result(path) != previous:
            return False
        write_json(path, updated)
    return True


def write_run_summary(directory: Path, summary: dict, signature: str) -> None:
    with artifact_lock(directory):
        if read_record(directory / "active_run.json") != {"run_signature": signature}:
            raise RuntimeError(f"another generation is active in {directory}")
        write_json(directory / "summary.json", summary)


def _atomic_write(path: Path, write: Callable[[Path], None]) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", suffix=path.suffix, delete=False) as file:
        temporary = Path(file.name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_scored_result(
    path: Path,
    report: dict,
    note_ids: pd.Series,
    scores,
    *companions: tuple[Path, Callable[[Path], None]],
    signature: str | None = None,
    graph: str | None = None,
    dependency: str | None = None,
    score_path: Path | None = None,
) -> None:
    """Replace a bundle without letting interrupted runs reuse an old report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"note_id": note_ids.astype(str), "score": scores})
    score_path = score_path or path.with_suffix(".parquet")
    destinations = (score_path, *(destination for destination, _ in companions))
    with artifact_lock(path.parent):
        active_path = path.parent / "active_run.json"
        if active_path.exists() and read_record(active_path) != {"run_signature": signature}:
            raise RuntimeError(f"another generation is active in {path.parent}")
        path.unlink(missing_ok=True)
        _atomic_write(score_path, lambda output: frame.to_parquet(output, index=False))
        for destination, write in companions:
            _atomic_write(destination, write)
        if signature is not None:
            report["run_signature"] = signature
        if graph is not None:
            report["graph_signature"] = graph
        if dependency is not None:
            report["dependency_signature"] = dependency
        report["artifact_sha256"] = {destination.name: file_digest(destination) for destination in destinations}
        write_json(path, report)
