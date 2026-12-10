"""Deterministic queue baselines and saved-score strata."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.config import results_root
from community_notes_early_graph_triage.data.graph_files import holdout_frame as _holdout_frame, load_graph, load_pool
from community_notes_early_graph_triage.metrics import (
    SCORER_STATUS, evaluate_by_stratum, evaluate_scores, outcome_targets, rating_count_bin,
)
from community_notes_early_graph_triage.paths import graph_dir as _data, result_dir as _out
from community_notes_early_graph_triage.study.artifacts import (
    activate_run, completed_result, publish_scored_result, read_result, replace_report,
)
from community_notes_early_graph_triage.study.baselines import mean_helpfulness_scores, newest_first_scores, rating_count_scores
from community_notes_early_graph_triage.study.signatures import graph_signature, run_signature


def _bin_context(data_dir: Path, graph: str, cache: dict) -> tuple[pd.DataFrame, dict[str, float]] | None:
    key = (data_dir, graph)
    if key not in cache:
        graph_path = data_dir / "hetero_graph.pt"
        pool_path = data_dir / "pool.parquet"
        if not graph_path.exists() or not pool_path.exists():
            cache[key] = None
        else:
            blob = load_graph(data_dir)
            counts = blob["graph"]["note"].x[:, 0].detach().cpu().numpy()
            mapping = {str(note_id): float(counts[i]) for i, note_id in enumerate(blob["note_ids"])}
            cache[key] = (_holdout_frame(load_pool(data_dir)), mapping)
    return cache[key]


def _bins_from_scores(holdout: pd.DataFrame, score_path: Path, counts: dict[str, float]) -> dict | None:
    frame = pd.read_parquet(score_path)
    score_of = dict(zip(frame["note_id"].astype(str), frame["score"].astype(float)))
    ids = holdout["note_id"].astype(str).to_numpy()
    if any(note_id not in score_of or note_id not in counts for note_id in ids):
        return None
    scores = np.array([score_of[note_id] for note_id in ids], dtype=np.float64)
    early = np.array([counts[note_id] for note_id in ids], dtype=np.float64)
    y_positive, y_labeled, hours = outcome_targets(holdout)
    return evaluate_by_stratum(y_positive, y_labeled, scores, hours, rating_count_bin(early), note_ids=ids)


def ensure_saved_score_bins(
    path: Path, score_path: Path, key: str, window: str, cutoff: int, cache: dict, *, allow_unsigned: bool = False,
) -> bool:
    """Add rating-count bins from a saved score file. Leave the stored recall block in place."""
    data_dir = _data(window, cutoff)
    graph = graph_signature(data_dir)

    def read_bins(report):
        if key in report or (key == "holdout_by_rating_count" and "holdout" not in report):
            return None
        context = _bin_context(data_dir, graph, cache)
        if context is None:
            return None
        block = _bins_from_scores(context[0], score_path, context[1])
        if block is None:
            print(f"skip bins {path}", flush=True)
            return None
        return report, block

    result = read_result(path, score_path, graph=graph, allow_unsigned=allow_unsigned, reader=read_bins)
    if result is None:
        return False
    if graph_signature(data_dir) != graph:
        cache.pop((data_dir, graph), None)
        return False
    report, block = result
    updated = {**report, key: block}
    if "graph_signature" not in report:
        updated["allow_unsigned_inputs"] = True
    if not replace_report(path, report, updated):
        return False
    print(f"bins {path}", flush=True)
    return True


def fill_saved_score_bins(root: Path | None = None, *, allow_unsigned: bool = False) -> int:
    """Fill bins for count, mean, newest, rank 1, rank 2, and scored seed files."""
    root = results_root() if root is None else root
    cache: dict = {}
    updated = 0
    for path in sorted(root.glob("2026-*/cutoff_*/*/*.json")):
        if path.name == "summary.json":
            continue
        window = path.parents[2].name
        cutoff = int(path.parents[1].name.split("_")[1])
        if path.parent.name in ("count", "mean", "newest") and path.name == "metrics.json":
            key = "by_rating_count"
            scores = path.parent / "scores.parquet"
        elif path.name.startswith("seed_") and path.suffix == ".json" and path.parent.name not in ("rank3", "ordinal"):
            key = "holdout_by_rating_count"
            scores = path.with_suffix(".parquet")
        else:
            continue
        if ensure_saved_score_bins(path, scores, key, window, cutoff, cache, allow_unsigned=allow_unsigned):
            updated += 1
    return updated


def score_baselines(window: str, cutoff: int, *, out: Path | None = None, methods: tuple[str, ...] | None = None) -> None:
    data_dir = _data(window, cutoff)
    graph = graph_signature(data_dir)
    blob = load_graph(data_dir)
    pool = load_pool(data_dir)
    holdout = _holdout_frame(pool)
    index = {note_id: i for i, note_id in enumerate(blob["note_ids"])}
    rows = np.array([index[note_id] for note_id in holdout["note_id"]], dtype=np.int64)
    features = blob["graph"]["note"].x.numpy()
    count = features[rows, 0].astype(np.float64)
    mean = features[rows, 1].astype(np.float64)
    mean_score = np.where(count > 0, mean, -1.0)
    y_positive, y_labeled, hours = outcome_targets(holdout)
    note_ids = holdout["note_id"].to_numpy()
    out = _out(window, cutoff) if out is None else out
    strata = rating_count_bin(count)
    cache: dict = {}
    for name, scores in (
        ("count", rating_count_scores(count)),
        ("mean", mean_helpfulness_scores(mean_score)),
        ("newest", newest_first_scores(holdout["created_ms"].to_numpy())),
    ):
        if methods is not None and name not in methods:
            continue
        destination = out / name
        signature = run_signature(graph, name)
        activate_run(destination, signature)
        metrics_path = destination / "metrics.json"
        scores_path = destination / "scores.parquet"
        if completed_result(metrics_path, scores_path, signature=signature) is not None:
            ensure_saved_score_bins(metrics_path, scores_path, "by_rating_count", window, cutoff, cache)
            print(f"{window} cutoff {cutoff} {name} kept", flush=True)
            continue
        report = evaluate_scores(y_positive, y_labeled, scores, hours, note_ids=note_ids)
        report["interpretation"] = SCORER_STATUS
        report["by_rating_count"] = evaluate_by_stratum(
            y_positive, y_labeled, scores, hours, strata, note_ids=note_ids
        )
        publish_scored_result(
            metrics_path, report, holdout["note_id"], scores, signature=signature, graph=graph, score_path=scores_path,
        )
        print(f"{window} cutoff {cutoff} {name} recall@1% {report['at_frac']['0.01']['recall']}", flush=True)
