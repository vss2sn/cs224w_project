"""Publish queue scores and their companions before the completion report."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable
from zipfile import is_zipfile

import pandas as pd
import pyarrow.parquet as pq

from community_notes_early_graph_triage.data.identity import read_record, write_record
from community_notes_early_graph_triage.metrics import write_json


def activate_run(directory: Path, signature: str) -> None:
    """Make earlier generations invisible during an interrupted replacement."""
    path = directory / "active_run.json"
    record = {"run_signature": signature}
    if read_record(path) != record:
        (directory / "summary.json").unlink(missing_ok=True)
        write_record(path, record)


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
    try:
        report = json.loads(path.read_text())
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(report, dict) or not all(_readable(part) for part in companions):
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
    if graph is not None and report.get("graph_signature", graph) != graph:
        return None
    return report


def scored_result(
    path: Path, *companions: Path, signature: str | None = None, dependency: str | None = None,
    graph: str | None = None,
) -> dict | None:
    return completed_result(
        path, path.with_suffix(".parquet"), *companions, signature=signature, dependency=dependency, graph=graph,
    )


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
    path.unlink(missing_ok=True)
    frame = pd.DataFrame({"note_id": note_ids.astype(str), "score": scores})
    _atomic_write(score_path or path.with_suffix(".parquet"), lambda output: frame.to_parquet(output, index=False))
    for destination, write in companions:
        _atomic_write(destination, write)
    if signature is not None:
        report["run_signature"] = signature
    if graph is not None:
        report["graph_signature"] = graph
    if dependency is not None:
        report["dependency_signature"] = dependency
    _atomic_write(path, lambda output: write_json(output, report))
