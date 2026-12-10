"""Trained-rater coverage and historical Helpful timing for the September queue."""

from pathlib import Path

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.config import HOUR_MS, PRIMARY
from community_notes_early_graph_triage.data.graph_files import holdout_frame, load_cutoff, rating_edges
from community_notes_early_graph_triage.data.identity import file_digest
from community_notes_early_graph_triage.data.labels import CRH, POSITIVE
from community_notes_early_graph_triage.metrics import _k_for, tie_capture, write_json
from community_notes_early_graph_triage.paths import graph_dir, ms, snapshot_dir
from community_notes_early_graph_triage.study.archive_map import (
    cutoff_dir, default_method_map, load_run_manifest, load_validated_method_scores,
    output_root, prepare_report, study_writer, update_run_manifest,
)
from community_notes_early_graph_triage.study.fit import _prepare
from community_notes_early_graph_triage.study.signatures import graph_signature

GRAPH_METHODS = ("G_mlp1", "G_mlp2")
SPARSE_METHODS = ("G_mlp2", "H_mlp2")
METHODS = (*GRAPH_METHODS, "H_mlp2")
FRACTION = 0.01
SPARSE_LIMIT = 10
HORIZON_HOURS = 12
REPORT_KEY = "rater_coverage_summary"


def edge_coverage(data, trained_raters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Count all and trained-rater forward edges for each note."""
    eligible = np.asarray(trained_raters, dtype=bool)
    if eligible.shape != (int(data["rater"].num_nodes),):
        raise ValueError("trained-rater mask does not match the graph")
    rater, note, _ = rating_edges(data)
    n_notes = int(data["note"].num_nodes)
    return (
        np.bincount(note, minlength=n_notes),
        np.bincount(note[eligible[rater]], minlength=n_notes),
    )


def first_helpful_waits(path: Path, holdout: pd.DataFrame, cutoff: int) -> np.ndarray:
    """Hours from cutoff to a first recorded exit as Helpful, including later drops."""
    ids = pd.Index(holdout["note_id"].astype(str))
    if not ids.is_unique:
        raise ValueError("holdout note IDs must be unique")
    created = holdout["created_ms"].to_numpy(dtype=np.int64)
    waits = np.full(len(ids), np.nan)
    seen = np.zeros(len(ids), dtype=bool)
    timestamp = "timestampMillisOfFirstNonNMRStatus"
    for chunk in pd.read_csv(
        path, sep="\t", usecols=["noteId", "firstNonNMRStatus", timestamp],
        dtype={"noteId": str}, chunksize=250_000,
    ):
        positions = ids.get_indexer(chunk["noteId"])
        in_pool = positions >= 0
        matched = positions[in_pool]
        if seen[matched].any() or len(np.unique(matched)) != len(matched):
            raise ValueError("duplicate holdout note in status history")
        seen[matched] = True
        helpful = in_pool & chunk["firstNonNMRStatus"].eq(CRH).to_numpy()
        rows = positions[helpful]
        first = pd.to_numeric(chunk.loc[helpful, timestamp], errors="coerce").to_numpy()
        wait = (first - created[rows]) / HOUR_MS - cutoff
        if not np.all(np.isfinite(wait) & (wait > 0)):
            raise ValueError("status history disagrees with the unresolved cutoff cohort")
        waits[rows] = wait
    if not seen.all():
        raise ValueError("status history is missing holdout notes")
    positive = holdout["outcome"].eq(POSITIVE).to_numpy()
    saved = holdout.loc[positive, "hours_to_resolution"].to_numpy(dtype=float) - cutoff
    if not np.allclose(waits[positive], saved, rtol=0, atol=1e-9, equal_nan=True):
        raise ValueError("status history disagrees with the saved Helpful timings")
    return waits


def _sparse_coverage(total, trained, positive, scores_by_method) -> dict:
    sparse = total < SPARSE_LIMIT
    groups = {
        "unrated": total == 0,
        "none_trained": (total > 0) & (trained == 0),
        "some_trained": (trained > 0) & (trained < total),
        "all_trained": (total > 0) & (trained == total),
    }
    out = {}
    for name, group in groups.items():
        mask = sparse & group
        n_notes = int(mask.sum())
        y = positive[mask]
        n_positive = int(y.sum())
        k = _k_for(n_notes, FRACTION) if n_notes else 0
        methods = {}
        for method in SPARSE_METHODS:
            captures = [
                tie_capture(scores[mask], y, k)["positives_expected"]
                for _, scores in sorted(scores_by_method[method].items())
            ]
            methods[method] = {
                "expected_captures_by_seed": captures,
                "mean_recall": float(np.mean(captures)) / n_positive if n_positive else None,
            }
        out[name] = {"n_pool": n_notes, "n_positive": n_positive, "k": k, "methods": methods}
    return out


def _shortlist_timing(total, trained, positive, waits, scores_by_method) -> dict:
    dense_positive = (total >= SPARSE_LIMIT) & positive
    soon_positive = dense_positive & (waits <= HORIZON_HOURS)
    coverage = np.divide(trained, total, out=np.zeros(len(total)), where=total > 0)
    k = _k_for(len(total), FRACTION)
    methods = {}
    for name in GRAPH_METHODS:
        rows = []
        for seed, scores in sorted(scores_by_method[name].items()):
            capture = tie_capture(scores, positive, k)
            boundary = capture["boundary_score"]
            weights = (scores > boundary) + (scores == boundary) * (
                capture["slots_from_tie"] / capture["n_tied"]
            )
            rows.append({
                "seed": seed,
                "expected_snapshot_helpful": capture["positives_expected"],
                "expected_snapshot_helpful_10_plus": float(weights[dense_positive].sum()),
                "expected_snapshot_helpful_10_plus_within_horizon": float(weights[soon_positive].sum()),
                "mean_trained_edge_fraction": float(weights @ coverage / k),
            })
        methods[name] = rows
    delta = {
        field: float(np.mean([row[field] for row in methods["G_mlp2"]]))
        - float(np.mean([row[field] for row in methods["G_mlp1"]]))
        for field in (
            "expected_snapshot_helpful", "expected_snapshot_helpful_10_plus",
            "expected_snapshot_helpful_10_plus_within_horizon",
        )
    }
    return {"k": k, "methods": methods, "mean_depth2_minus_depth1": delta}


@study_writer
def write_rater_coverage() -> dict:
    """Compare the selected models using archived September scores and statuses."""
    window, cutoff = PRIMARY.name, 12
    manifest = load_run_manifest() or {}
    update_run_manifest({}, invalidate=(REPORT_KEY,))
    if manifest.get("verify_status") not in (None, "ok"):
        raise SystemExit("verify_status is not ok; refuse trained-rater coverage publication")
    method_map = default_method_map(methods=METHODS, window=window, cutoff=cutoff)
    method_map.update(manifest.get("method_map") or {})
    data_dir = graph_dir(window, cutoff)
    graph = graph_signature(data_dir)
    check_inputs = prepare_report(method_map, METHODS, data_dir, graph, report_keys=(REPORT_KEY,))
    data, note_ids, pool = load_cutoff(data_dir)
    holdout = holdout_frame(pool)
    rows = pd.Index(note_ids).get_indexer(holdout["note_id"].astype(str))
    if (rows < 0).any() or not len(rows):
        raise ValueError("holdout does not match the September graph")
    _, fit, loss, _, _ = _prepare(data, pool, note_ids, ms(PRIMARY.refit_end))
    total, trained = edge_coverage(data, ((fit > 0) & (loss > 0)).cpu().numpy())
    total, trained = total[rows], trained[rows]
    del data, pool

    status_path = snapshot_dir() / "noteStatusHistory-00000.zip"
    status_digest = file_digest(status_path)
    waits = first_helpful_waits(status_path, holdout, cutoff)
    scores = {
        name: load_validated_method_scores(
            name, Path(method_map[name]), holdout["note_id"], graph=graph, require_checkpoint=True,
        )
        for name in METHODS
    }
    positive = holdout["outcome"].eq(POSITIVE).to_numpy()
    soon = waits <= HORIZON_HOURS
    cohort_timing = {}
    for label, group in (("under_10", total < SPARSE_LIMIT), ("10_plus", total >= SPARSE_LIMIT)):
        n_pool = int(group.sum())
        finite = waits[group & positive & np.isfinite(waits)]
        cohort_timing[label] = {
            "n_pool": n_pool,
            "n_first_exit_helpful_within_horizon": int((group & soon).sum()),
            "n_snapshot_helpful": int((group & positive).sum()),
            "median_wait_hours_among_snapshot_helpful": float(np.median(finite)) if len(finite) else None,
        }
    report = {
        "window": window, "cutoff_hours": cutoff, "fit_before": PRIMARY.refit_end,
        "graph_signature": graph, "status_history_sha256": status_digest,
        "review_fraction": FRACTION, "timing_horizon_hours_after_cutoff": HORIZON_HOURS,
        "interpretation": (
            "A trained rater has positive fit and loss degree in the July–August graph. "
            "Sparse coverage groups use separate review budgets. The timing horizon measures "
            "historical first exits as Helpful. It does not measure the effect of changing the queue."
        ),
        "cohort_timing": cohort_timing,
        "sparse_rater_coverage": _sparse_coverage(total, trained, positive, scores),
        "global_shortlist_timing": _shortlist_timing(total, trained, positive, waits, scores),
    }
    if file_digest(status_path) != status_digest:
        raise SystemExit("status history changed during the coverage analysis; rerun the report")
    check_inputs()
    destination = cutoff_dir(output_root(), window, cutoff) / "rater_coverage" / "summary.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, report)
    update_run_manifest({"method_map": method_map, REPORT_KEY: str(destination)})
    print(f"wrote {destination}", flush=True)
    return report
