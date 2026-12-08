"""Build per-window cutoff graphs from the 48-hour ratings archive.

Notes with no first exit and a current status other than Needs More Ratings are
written to status_inconsistent.parquet and left out of every window. The status
check still raises on the unfiltered file.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from contextlib import contextmanager
from pathlib import Path
from zipfile import is_zipfile

import pandas as pd
import pyarrow as pa
import torch

from community_notes_early_graph_triage.config import results_root
from community_notes_early_graph_triage.data.labels import check_status_rows, inconsistent_status_mask, load_status
from community_notes_early_graph_triage.data.identity import CUTOFF_RECORD, file_digest, identity, read_record
from community_notes_early_graph_triage.data.stream_ratings import ArchivePublication
from community_notes_early_graph_triage.metrics import write_json
from community_notes_early_graph_triage.paths import snapshot_dir

SNAPSHOT = snapshot_dir()
STATUS = SNAPSHOT / "noteStatusHistory-00000.zip"
RATINGS = SNAPSHOT / "ratings_pre_cutoff_48h.parquet"

OCTOBER = "2026-10-01"
OCTOBER_SENTINEL = "__sentinel__"
OCTOBER_JOURNAL = "rater_remap.json"
OCTOBER_GRAPH_STAGE = "hetero_graph.remapping.pt"
OCTOBER_MAP_STAGE = "rater_id_map.remapping.parquet"

WINDOWS = {
    "2026-07-01": ("2026-07-01", "2026-10-01", "2026-09-01", (6, 12, 24, 48)),
    OCTOBER: (OCTOBER, "2026-11-01", OCTOBER, (12,)),
    "2026-04-01": ("2026-04-01", "2026-07-01", "2026-06-01", (12,)),
    "2026-01-01": ("2026-01-01", "2026-04-01", "2026-03-01", (12,)),
}


def usable_status(frame: pd.DataFrame) -> pd.DataFrame:
    """List inconsistent rows, drop them, and check the remaining frame."""
    mask = inconsistent_status_mask(frame)
    bad = frame.loc[mask, ["noteId", "currentStatus", "timestampMillisOfFirstNonNMRStatus"]].copy()
    bad["noteId"] = bad["noteId"].astype(str)
    out = results_root() / "status_inconsistent.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    bad.to_parquet(out, index=False)
    kept = frame.loc[~mask].copy()
    vocab = check_status_rows(kept)
    vocab["n_excluded_no_first_exit"] = int(mask.sum())
    vocab["excluded_current_status"] = bad["currentStatus"].astype(str).value_counts().to_dict()
    write_json(results_root() / "status_vocab.json", vocab)
    if "latestNonNMRStatus" not in kept.columns and "mostRecentNonNMRStatus" in kept.columns:
        kept["latestNonNMRStatus"] = kept["mostRecentNonNMRStatus"]
    print(f"excluded {int(mask.sum())} inconsistent notes", flush=True)
    return kept


def _slice(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    return frame.loc[(frame["created"] >= start_ts) & (frame["created"] < end_ts)].copy()


def is_october_cutoff(directory: Path) -> bool:
    return directory.name == "cutoff_12" and directory.parent.name == OCTOBER


def read_remap_report(path: Path) -> dict | None:
    try:
        report = json.loads(path.read_text())
    except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
        return None
    return report if isinstance(report, dict) else None


def read_rater_map(path: Path) -> list[str] | None:
    """Return no IDs for a missing or unusable map, including a torn legacy stage."""
    try:
        return pd.read_parquet(path, columns=["rater_id"])["rater_id"].astype(str).tolist()
    except (FileNotFoundError, pa.ArrowInvalid, pa.ArrowTypeError):
        return None


def october_remap_pending(directory: Path) -> bool:
    """Check for a new journal or the fixed staging names used by older runs."""
    if not is_october_cutoff(directory):
        return False
    if any((directory / name).exists() for name in (OCTOBER_GRAPH_STAGE, OCTOBER_MAP_STAGE)):
        return True
    journal = directory / OCTOBER_JOURNAL
    return journal.exists() and (read_remap_report(journal) or {}).get("remap_status") != "complete"


def check_october_remap(directory: Path, *, blob: dict | None = None) -> None:
    """Refuse a pending publication, including legacy mixed pairs without stages."""
    if not is_october_cutoff(directory):
        return
    pending = october_remap_pending(directory)
    if not pending and blob is not None:
        graph_ids = blob.get("rater_ids", [])
        map_ids = read_rater_map(directory / "rater_id_map.parquet")
        pending = graph_ids != map_ids and (OCTOBER_SENTINEL in graph_ids or OCTOBER_SENTINEL in (map_ids or ()))
    if pending:
        raise RuntimeError(f"Finish the pending October rater remap with the `october-graph` command ({directory})")


@contextmanager
def october_remap_lock(directory: Path):
    """Serialize October bundle writers on the shared data directory inode."""
    import fcntl

    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _check_october_before_build(directory: Path) -> None:
    check_october_remap(directory)
    graph_path = directory / "hetero_graph.pt"
    if is_zipfile(graph_path):
        try:
            blob = torch.load(graph_path, weights_only=False)
        except (OSError, EOFError, RuntimeError, pickle.UnpicklingError):
            pass
        else:
            check_october_remap(directory, blob=blob)
            return
    # A legacy map may have reached disk even if the corresponding graph is
    # missing or damaged; rebuilding here would erase the remap's staging.
    check_october_remap(directory, blob={})


def _build_cutoff(
    window_ratings: pd.DataFrame, window_status: pd.DataFrame, cutoff: int, holdout: str, out: Path,
    inputs: dict,
) -> None:
    from community_notes_early_graph_triage.data.cutoffs import cutoff_complete, write_cutoff

    remap_current = True
    if is_october_cutoff(out):
        record = read_record(out / CUTOFF_RECORD) or {}
        july = out.parents[1] / "2026-07-01" / "cutoff_12" / "hetero_graph.pt"
        previous = record.get("october_july_graph_sha256")
        if previous is not None:
            remap_current = july.is_file() and previous == file_digest(july)
    if remap_current and cutoff_complete(out, inputs=inputs):
        print(f"skip {out}", flush=True)
        return
    report = write_cutoff(window_ratings, window_status, cutoff, holdout, out, include_latest_hours=True, inputs=inputs)
    if is_october_cutoff(out):
        (out / OCTOBER_JOURNAL).unlink(missing_ok=True)
    print(f"wrote {out} edges {report.get('edges_per_type')} pool_degree0 {report.get('pool_notes_degree_0')}", flush=True)


def build(names: list[str]) -> None:
    publication = ArchivePublication(RATINGS)
    if publication.journal.exists():
        raise RuntimeError("ratings publication was interrupted; rerun archive before building windows")
    sources = {"status_sha256": file_digest(STATUS), "ratings_sha256": file_digest(RATINGS)}
    root = Path(__file__).resolve().parents[1]
    recipe = identity({
        path: file_digest(root / path) for path in (
            "config.py", "data/build_windows.py", "data/cutoffs.py", "data/graph.py",
            "data/labels.py", "study/early_features.py",
        )
    })
    print("loading status", flush=True)
    status = usable_status(load_status(STATUS))
    print("loading ratings", flush=True)
    ratings = pd.read_parquet(RATINGS, columns=["note_id", "rater_id", "rating_ms", "helpfulness"])
    if publication.journal.exists() or sources != {
        "status_sha256": file_digest(STATUS), "ratings_sha256": file_digest(RATINGS),
    }:
        raise RuntimeError("rating or status inputs changed during the read; rerun build_windows")
    ratings["note_id"] = ratings["note_id"].astype(str)
    ratings["rater_id"] = ratings["rater_id"].astype(str)
    print(f"ratings {len(ratings)}", flush=True)
    for name in names:
        start, end, holdout, cutoffs = WINDOWS[name]
        window_status = _slice(status, start, end)
        note_ids = set(window_status["noteId"].astype(str))
        window_ratings = ratings.loc[ratings["note_id"].isin(note_ids)].copy()
        print(f"{name} notes {len(window_status)} ratings {len(window_ratings)}", flush=True)
        for cutoff in cutoffs:
            out = SNAPSHOT / name / f"cutoff_{cutoff}"
            inputs = {**sources, "recipe": recipe, "window": [start, end, holdout], "cutoff_hours": cutoff}
            if is_october_cutoff(out):
                out.mkdir(parents=True, exist_ok=True)
                with october_remap_lock(out):
                    _check_october_before_build(out)
                    _build_cutoff(window_ratings, window_status, cutoff, holdout, out, inputs)
            else:
                _build_cutoff(window_ratings, window_status, cutoff, holdout, out, inputs)


def main() -> None:
    build(sys.argv[1:] or ["2026-07-01"])


if __name__ == "__main__":
    main()
