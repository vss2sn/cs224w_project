"""Matched groups, camp grid, replay, and October transfer scores.

These commands read finished score files. They do not refit a model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from community_notes_early_graph_triage.config import HOUR_MS, data_root, results_root
from community_notes_early_graph_triage.data.labels import DROPPED, load_status
from community_notes_early_graph_triage.report.matched import kept_groups, method_group_stats, pooled, size_weighted, tie_statistics
from community_notes_early_graph_triage.metrics import draw_tie_keys, evaluate_scores, outcome_targets, tie_capture, write_json
from community_notes_early_graph_triage.study.run_queue import REL_VALUE, _edges, _holdout_frame, _load, _ms, _out


def _graph_keys(data_dir: Path, holdout: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    blob = torch.load(data_dir / "hetero_graph.pt", weights_only=False)
    data = blob["graph"]
    note_ids = [str(note_id) for note_id in blob["note_ids"]]
    index = {note_id: i for i, note_id in enumerate(note_ids)}
    rows = np.array([index[note_id] for note_id in holdout["note_id"]], dtype=np.int64)
    _u, n, values = _edges(data)
    contrib = np.where(values == 1.0, 2.0, np.where(values == 0.5, 1.0, 0.0))
    twice = np.bincount(n, weights=contrib, minlength=int(data["note"].num_nodes)).astype(np.int64)
    count = data["note"].x[:, 0].cpu().numpy()
    keys = np.array([f"{int(round(count[i]))}:{int(twice[i])}" for i in rows])
    y_positive, _y_labeled, _hours = outcome_targets(holdout)
    return keys, y_positive


def _aligned(path: Path, note_ids: pd.Series) -> np.ndarray:
    frame = pd.read_parquet(path)
    scores = frame.set_index(frame["note_id"].astype(str))["score"]
    return note_ids.astype(str).map(scores).to_numpy(dtype=np.float64)


def _four(keys: np.ndarray, y: np.ndarray, scores: np.ndarray, groups: list[str]) -> dict:
    rows = []
    for key in groups:
        mask = keys == key
        rows.append(method_group_stats(y[mask], scores[mask]))
    return {
        "n_groups": len(rows),
        "size_weighted_recall": size_weighted(rows, "recall"),
        "size_weighted_precision": size_weighted(rows, "precision"),
        "pooled_recall": pooled(rows, "expected_positives", "positives"),
        "pooled_precision": pooled(rows, "expected_positives", "k"),
    }


def matched(window: str = "2026-07-01", cutoff: int = 12) -> None:
    data_dir = data_root() / "communitynotes" / "2026-12-05" / window / f"cutoff_{cutoff}"
    pool = pd.read_parquet(data_dir / "pool.parquet")
    pool["note_id"] = pool["note_id"].astype(str)
    holdout = _holdout_frame(pool)
    keys, y = _graph_keys(data_dir, holdout)
    groups = kept_groups(keys, y)
    out = _out(window, cutoff) / "matched"
    out.mkdir(parents=True, exist_ok=True)
    random_rows = []
    for key in groups:
        random_rows.append(tie_statistics(y[keys == key]))
    random_summary = {
        "size_weighted_recall": size_weighted(random_rows, "recall"),
        "size_weighted_precision": size_weighted(random_rows, "precision"),
        "pooled_recall": pooled(random_rows, "expected_positives", "positives"),
        "pooled_precision": pooled(random_rows, "expected_positives", "k"),
    }
    methods = {
        "count": [out.parent / "count" / "scores.parquet"],
        "mean": [out.parent / "mean" / "scores.parquet"],
        "G": [out.parent / "G" / f"seed_{seed}.parquet" for seed in range(5)],
        "H": [out.parent / "H" / f"seed_{seed}.parquet" for seed in range(5)],
        "C": [out.parent / "C" / f"seed_{seed}.parquet" for seed in range(5)],
        "R": [out.parent / "R" / f"seed_{seed}.parquet" for seed in range(5)],
        "rank1": [out.parent / "rank1" / f"seed_{seed}.parquet" for seed in range(5)],
        "rank2": [out.parent / "rank2" / f"seed_{seed}.parquet" for seed in range(5)],
    }
    report = {"n_groups": len(groups), "random_tie": random_summary, "methods": {}}
    for name, paths in methods.items():
        present = [path for path in paths if path.exists()]
        if not present:
            report["methods"][name] = {"status": "not run"}
            continue
        stats = [_four(keys, y, _aligned(path, holdout["note_id"]), groups) for path in present]
        fields = ("size_weighted_recall", "size_weighted_precision", "pooled_recall", "pooled_precision")
        summary = {"n_seeds": len(stats), "status": "done" if len(stats) == len(paths) else "incomplete"}
        for field in fields:
            values = [item[field] for item in stats]
            summary[field] = {"values": values}
            if len(values) == len(paths) and len(paths) > 1:
                arr = np.asarray(values, dtype=float)
                summary[field].update({"mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "min": float(arr.min()), "max": float(arr.max())})
            elif len(paths) == 1:
                summary[field]["value"] = values[0]
        if name in ("count", "mean", "H") and summary["status"] == "done":
            summary["matches_random_tie"] = all(
                abs(summary[field]["values"][i] - random_summary[field]) < 1e-8
                for field in fields
                for i in range(len(summary[field]["values"]))
            )
        report["methods"][name] = summary
        print(f"matched {name} {summary['status']}", flush=True)
    write_json(out / "summary.json", report)


def dropped_counts(window: str = "2026-07-01", cutoff: int = 12) -> None:
    data_dir = data_root() / "communitynotes" / "2026-12-05" / window / f"cutoff_{cutoff}"
    pool = pd.read_parquet(data_dir / "pool.parquet")
    holdout = _holdout_frame(pool)
    y = (holdout["outcome"].to_numpy() == DROPPED).astype(np.int8)
    n = len(holdout)
    out = {}
    root = _out(window, cutoff)
    for name in ("newest", "count", "mean", "G", "H", "C", "R", "rank1", "rank2", "qsmf"):
        paths = [root / name / "scores.parquet"] if name in ("newest", "count", "mean") else [root / name / f"seed_{i}.parquet" for i in range(5)]
        present = [path for path in paths if path.exists()]
        if not present:
            continue
        rows = []
        for path in present:
            scores = _aligned(path, holdout["note_id"])
            rows.append({f"{frac:.2f}": tie_capture(scores, y, max(1, int(round(frac * n))))["positives_expected"] for frac in (0.01, 0.05, 0.10)})
        out[name] = rows
    write_json(root / "dropped.json", {"interpretation": "Expected dropped notes in the top slice. A dropped note is not a positive.", "methods": out})


def replay(window: str = "2026-07-01", cutoff: int = 12) -> None:
    """Descriptive reordering of ratings that were observed inside 48 hours.

    This does not show that a policy would have caused an earlier resolution.
    The raters chose which notes to rate.
    """
    data_dir = data_root() / "communitynotes" / "2026-12-05" / window / f"cutoff_{cutoff}"
    pool = pd.read_parquet(data_dir / "pool.parquet")
    pool["note_id"] = pool["note_id"].astype(str)
    holdout = _holdout_frame(pool)
    status = load_status(data_root() / "communitynotes" / "2026-12-05" / "noteStatusHistory-00000.zip")
    status["note_id"] = status["noteId"].astype(str)
    status = status.loc[status["note_id"].isin(set(holdout["note_id"]))]
    first = status.set_index("note_id")["timestampMillisOfFirstNonNMRStatus"]
    created = holdout["created_ms"].to_numpy(dtype=np.int64)
    first_ts = holdout["note_id"].map(first).to_numpy(dtype=np.float64)
    horizon = created + 48 * HOUR_MS
    cutoff_ms = created + cutoff * HOUR_MS
    ratings = pd.read_parquet(
        data_root() / "communitynotes" / "2026-12-05" / "ratings_pre_cutoff_48h.parquet",
        columns=["note_id", "rating_ms"],
    )
    ratings["note_id"] = ratings["note_id"].astype(str)
    ratings = ratings.loc[ratings["note_id"].isin(set(holdout["note_id"]))].copy()
    from community_notes_early_graph_triage.data.graph import rating_millis

    ratings["rating_ms"] = rating_millis(ratings["rating_ms"])
    position = {note_id: i for i, note_id in enumerate(holdout["note_id"])}
    ratings["row"] = ratings["note_id"].map(position)
    row = ratings["row"].to_numpy(dtype=np.int64)
    when = ratings["rating_ms"].to_numpy(dtype=np.int64)
    after = when > cutoff_ms[row]
    before_horizon = when <= horizon[row]
    has_exit = np.isfinite(first_ts[row])
    before_exit = np.where(has_exit, when < first_ts[row], True)
    keep = after & before_horizon & before_exit
    eligible = pd.DataFrame({"row": row[keep], "when": when[keep]}).sort_values(["row", "when"])
    counts = np.bincount(eligible["row"].to_numpy(), minlength=len(holdout)).astype(np.int64)
    n_post = int(counts.sum())
    y_positive, _labeled, hours = outcome_targets(holdout)
    success = (y_positive == 1) & np.isfinite(hours) & (hours <= 48) & (counts > 0)
    root = _out(window, cutoff)
    methods = ["newest", "count", "mean", "rank1", "rank2", "G", "R"]
    report = {
        "interpretation": (
            "Replay spends observed post-cutoff ratings in score order. "
            "It does not show that a different queue would have made raters act sooner."
        ),
        "n_post": n_post,
        "n_snapshot_positives": int(y_positive.sum()),
        "methods": {},
    }
    keys = draw_tie_keys(holdout["note_id"].to_numpy())
    for name in methods:
        paths = [root / name / "scores.parquet"] if name in ("newest", "count", "mean") else [root / name / f"seed_{i}.parquet" for i in range(5)]
        if not all(path.exists() for path in paths):
            report["methods"][name] = {"status": "not run" if not any(path.exists() for path in paths) else "incomplete"}
            continue
        seed_rows = []
        for path in paths:
            scores = _aligned(path, holdout["note_id"])
            fractions = {}
            for frac in (0.01, 0.05, 0.10):
                budget = int(round(frac * n_post))
                counted = []
                medians = []
                for draw in range(keys.shape[0]):
                    order = np.lexsort((keys[draw], -scores))
                    remaining = budget
                    got = []
                    for note in order:
                        need = int(counts[note])
                        if need == 0 or remaining <= 0:
                            continue
                        if remaining < need:
                            break
                        remaining -= need
                        if success[note]:
                            got.append(note)
                    counted.append(len(got))
                    finite = [hours[note] for note in got if np.isfinite(hours[note])]
                    if finite:
                        medians.append(float(np.median(finite)))
                mean_count = float(np.mean(counted)) if counted else 0.0
                fractions[f"{frac:.2f}"] = {
                    "budget": budget,
                    "mean_notes_that_count": mean_count,
                    "fraction_of_snapshot_positives": mean_count / int(y_positive.sum()) if y_positive.sum() else None,
                    "n_paths_defined": len(medians),
                    "mean_of_path_medians_hours": float(np.mean(medians)) if medians else None,
                }
            seed_rows.append(fractions)
        report["methods"][name] = {"status": "done", "seeds": seed_rows}
        print(f"replay {name}", flush=True)
    write_json(root / "replay.json", report)


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "matched"
    if command == "matched":
        matched()
    elif command == "dropped":
        dropped_counts()
    elif command == "replay":
        replay()
    elif command == "camps":
        from community_notes_early_graph_triage.report.camps import camps

        camps()
    else:
        raise SystemExit(f"unknown command {command}")


if __name__ == "__main__":
    main()
