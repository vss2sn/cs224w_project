"""UTC milliseconds and the December window directories."""

from __future__ import annotations

from pathlib import Path

from community_notes_early_graph_triage.config import DECEMBER_SNAPSHOT, data_root, results_root


def ms(day: str) -> int:
    import pandas as pd

    return int(pd.Timestamp(day, tz="UTC").value // 10**6)


def snapshot_dir(root: Path | None = None) -> Path:
    return (data_root() if root is None else root) / "communitynotes" / DECEMBER_SNAPSHOT


def graph_dir(window: str, cutoff: int) -> Path:
    return snapshot_dir() / window / f"cutoff_{cutoff}"


def result_dir(window: str, cutoff: int) -> Path:
    return results_root() / window / f"cutoff_{cutoff}"
