"""UTC milliseconds and the December window directories."""

from __future__ import annotations

from pathlib import Path


def ms(day: str) -> int:
    import pandas as pd

    return int(pd.Timestamp(day, tz="UTC").value // 10**6)


def graph_dir(window: str, cutoff: int) -> Path:
    from community_notes_early_graph_triage.config import data_root

    return data_root() / "communitynotes" / "2026-12-05" / window / f"cutoff_{cutoff}"


def result_dir(window: str, cutoff: int) -> Path:
    from community_notes_early_graph_triage.config import results_root

    return results_root() / window / f"cutoff_{cutoff}"
