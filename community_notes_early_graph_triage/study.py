"""Score a cutoff directory. Refuses the milestone tree and the 8 November extract."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from community_notes_early_graph_triage.baselines import mean_helpfulness_scores, rating_count_scores
from community_notes_early_graph_triage.early_features import aggregate_counts, score_frame
from community_notes_early_graph_triage.matrix_factorization import write_rank1_metrics
from community_notes_early_graph_triage.metrics import evaluate_scores, note_tie_break, outcome_targets, write_json


def _guard(path: Path) -> Path:
    text = str(path)
    if "project/milestone" in text or "2026-11-08" in text:
        raise SystemExit(f"refusing to write {path}")
    return path


def score_deterministic(pool: pd.DataFrame, ratings: pd.DataFrame, out_dir: Path) -> dict:
    out_dir = _guard(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scored = score_frame(pool, aggregate_counts(ratings))
    y_positive, y_labeled, hours = outcome_targets(pool)
    tie = note_tie_break(pool["note_id"])
    reports = {}
    for name, values in (
        ("count", rating_count_scores(scored["early_count"].to_numpy())),
        ("mean", mean_helpfulness_scores(scored["mean_score"].to_numpy())),
    ):
        frame = pd.DataFrame({"note_id": pool["note_id"].astype(str), "score": values})
        destination = out_dir / name
        destination.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(destination / "scores.parquet", index=False)
        report = evaluate_scores(
            y_positive, y_labeled, values, hours, tie_break=tie, note_ids=pool["note_id"].to_numpy()
        )
        write_json(destination / "metrics.json", report)
        reports[name] = report
    return reports


def score_rank1(ratings: pd.DataFrame, window: pd.DataFrame, pool: pd.DataFrame, out_dir: Path, seeds: range = range(5)) -> None:
    out_dir = _guard(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        write_rank1_metrics(ratings, window, pool, out_dir / f"seed_{seed}.json", seed=seed)


def main() -> None:
    raise SystemExit("pass a cutoff directory to score_deterministic; the December parquet is the input")
