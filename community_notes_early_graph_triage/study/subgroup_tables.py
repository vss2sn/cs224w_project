"""Full-queue bin attribution, within-bin ranking, and sparse filter/rerank."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.data.graph_files import holdout_frame, load_graph, load_pool
from community_notes_early_graph_triage.data.identity import read_record
from community_notes_early_graph_triage.data.labels import POSITIVE
from community_notes_early_graph_triage.metrics import (
    RATING_COUNT_BINS,
    SPARSE_LABEL,
    SUBGROUP_BUDGETS,
    _k_for,
    attribute_captures_by_bin,
    evaluate_group_ranking,
    outcome_targets,
    rating_count_bin,
    sparse_rating_mask,
    write_json,
)
from community_notes_early_graph_triage.paths import graph_dir
from community_notes_early_graph_triage.study.archive_map import (
    output_root,
    prepare_report,
    study_writer,
    SEEDS,
    default_method_map,
    load_run_manifest,
    load_validated_method_scores,
    require_mapped_seeds,
    update_run_manifest,
)
from community_notes_early_graph_triage.study.signatures import graph_signature

SEPTEMBER_CHECKS = {
    "n_pool": 102_229,
    "n_positive": 3_305,
    "k_01": 1_022,
    "sparse_n_pool": 59_626,
    "sparse_n_positive": 428,
    "sparse_k_01": 596,
}


def early_counts_for_holdout(data_dir: Path, holdout: pd.DataFrame) -> np.ndarray:
    blob = load_graph(data_dir)
    note_ids = [str(note_id) for note_id in blob["note_ids"]]
    index = {note_id: i for i, note_id in enumerate(note_ids)}
    rows = np.array([index[note_id] for note_id in holdout["note_id"].astype(str)], dtype=np.int64)
    return blob["graph"]["note"].x[:, 0].cpu().numpy()[rows]


def _load_method_scores(
    name: str,
    directory: Path,
    note_ids: pd.Series,
    *,
    graph: str,
) -> dict[int | None, np.ndarray]:
    neural = name not in ("count", "mean", "newest")
    return load_validated_method_scores(
        name,
        directory,
        note_ids,
        graph=graph,
        require_checkpoint=neural and name.startswith(("G_mlp", "H_mlp", "C_mlp", "G_mean")),
    )


def _seed_rows(
    method: str,
    scores_by_seed: dict[int | None, np.ndarray],
    y_positive: np.ndarray,
    y_labeled: np.ndarray,
    hours: np.ndarray,
    strata: np.ndarray,
    note_ids: np.ndarray,
) -> dict:
    sparse = sparse_rating_mask(strata)
    attribution = {}
    within = {}
    sparse_eval = {}
    for seed, scores in scores_by_seed.items():
        attr = {
            f"{frac:.2f}": attribute_captures_by_bin(
                scores, y_positive, strata, _k_for(len(y_positive), frac),
            )
            for frac in SUBGROUP_BUDGETS
        }
        for frac_key, block in attr.items():
            total = block["positives_expected"]
            parts = sum(bin_row["positives_expected"] for bin_row in block["by_bin"].values())
            if abs(total - parts) > 1e-6:
                raise RuntimeError(f"{method} seed {seed} attribution does not sum at {frac_key}")
        groups = {
            name: evaluate_group_ranking(
                y_positive, y_labeled, scores, hours, strata == name,
                note_ids=note_ids, group=name,
            )
            for name in RATING_COUNT_BINS
        }
        groups[SPARSE_LABEL] = evaluate_group_ranking(
            y_positive, y_labeled, scores, hours, sparse,
            note_ids=note_ids, group=SPARSE_LABEL,
        )
        attribution[str(seed)] = attr
        within[str(seed)] = {
            name: {
                "n_pool": groups[name]["n_pool"],
                "n_positive": groups[name]["n_positive"],
                "at_frac": {
                    key: {
                        "k": value["k"],
                        "positives_captured": value["positives_captured"],
                        "recall": value["recall"],
                    }
                    for key, value in groups[name]["at_frac"].items()
                },
            }
            for name in list(RATING_COUNT_BINS) + [SPARSE_LABEL]
        }
        sparse_eval[str(seed)] = within[str(seed)][SPARSE_LABEL]
    return {
        "method": method,
        "attribution": attribution,
        "within_group": within,
        "sparse": sparse_eval,
    }


def _mean_over_seeds(rows: dict, path: tuple[str, ...]) -> float | None:
    values = []
    for seed_payload in rows.values():
        cursor = seed_payload
        for key in path:
            cursor = cursor[key]
        if cursor is not None:
            values.append(float(cursor))
    if not values:
        return None
    return float(np.mean(values))


def _paired_depth_diff(depth1: dict, depth2: dict) -> dict:
    paired = {}
    for frac in SUBGROUP_BUDGETS:
        key = f"{frac:.2f}"
        diffs = []
        for seed in map(str, SEEDS):
            a = depth1["attribution"][seed][key]["positives_expected"]
            b = depth2["attribution"][seed][key]["positives_expected"]
            diffs.append(b - a)
        by_bin = {}
        for bin_name in RATING_COUNT_BINS:
            bin_diffs = []
            for seed in map(str, SEEDS):
                a = depth1["attribution"][seed][key]["by_bin"][bin_name]["positives_expected"]
                b = depth2["attribution"][seed][key]["by_bin"][bin_name]["positives_expected"]
                bin_diffs.append(b - a)
            by_bin[bin_name] = {
                "per_seed": bin_diffs,
                "mean": float(np.mean(bin_diffs)),
            }
        paired[key] = {
            "full_queue_per_seed": diffs,
            "full_queue_mean": float(np.mean(diffs)),
            "by_bin": by_bin,
        }
    sparse = {}
    for frac in SUBGROUP_BUDGETS:
        key = f"{frac:.2f}"
        diffs = []
        for seed in map(str, SEEDS):
            a = depth1["sparse"][seed]["at_frac"][key]["positives_captured"]
            b = depth2["sparse"][seed]["at_frac"][key]["positives_captured"]
            diffs.append(b - a)
        sparse[key] = {"per_seed": diffs, "mean": float(np.mean(diffs))}
    return {"full_queue_attribution": paired, "sparse_within": sparse}


def helpful_wait_from_cutoff(
    holdout: pd.DataFrame,
    strata: np.ndarray,
    *,
    cutoff_hours: float = 12.0,
) -> dict:
    """Median observed hours from cutoff to first Helpful among snapshot-Helpful notes."""
    positive = holdout["outcome"].to_numpy() == POSITIVE
    hours = holdout["hours_to_resolution"].to_numpy(dtype=np.float64)
    wait = hours - cutoff_hours
    out = {}
    groups = {name: strata == name for name in RATING_COUNT_BINS}
    groups[SPARSE_LABEL] = sparse_rating_mask(strata)
    for name, mask in groups.items():
        eligible = positive & mask
        finite = eligible & np.isfinite(wait)
        values = wait[finite]
        out[name] = {
            "n_snapshot_helpful": int(eligible.sum()),
            "n_with_wait": int(finite.sum()),
            "n_missing_wait": int(eligible.sum() - finite.sum()),
            "median_hours_after_cutoff": None if len(values) == 0 else float(np.median(values)),
        }
    return out


DEFAULT_SUBGROUP_METHODS = (
    "G_mlp1", "G_mlp2", "H_mlp2", "C_mlp2", "G_mean_mlp2",
    "count", "mean", "newest", "rank1", "rank2",
)


@study_writer
def build_subgroup_tables(
    *,
    window: str = "2026-07-01",
    cutoff: int = 12,
    methods: tuple[str, ...] = DEFAULT_SUBGROUP_METHODS,
) -> dict:
    data_dir = graph_dir(window, cutoff)
    graph = graph_signature(data_dir)
    holdout = holdout_frame(load_pool(data_dir))
    y_positive, y_labeled, hours = outcome_targets(holdout)
    note_ids = holdout["note_id"].astype(str).to_numpy()
    strata = rating_count_bin(early_counts_for_holdout(data_dir, holdout))
    sparse = sparse_rating_mask(strata)
    checks = {
        "n_pool": int(len(holdout)),
        "n_positive": int(y_positive.sum()),
        "k_01": _k_for(len(holdout), 0.01),
        "sparse_n_pool": int(sparse.sum()),
        "sparse_n_positive": int(y_positive[sparse].sum()),
        "sparse_k_01": _k_for(int(sparse.sum()), 0.01),
    }
    check_ok = all(checks[key] == SEPTEMBER_CHECKS[key] for key in SEPTEMBER_CHECKS)
    if window == "2026-07-01" and cutoff == 12 and not check_ok:
        raise SystemExit(f"September cohort checks failed: {checks} != {SEPTEMBER_CHECKS}")

    manifest = load_run_manifest() or {}
    if manifest.get("verify_status") not in (None, "ok"):
        raise SystemExit("verify_status is not ok; refuse subgroup publication")
    method_map = manifest.get("method_map") or default_method_map(methods=methods, window=window, cutoff=cutoff)
    require_mapped_seeds(method_map, methods)
    check_inputs = prepare_report(method_map, methods, data_dir, graph, report_keys=("subgroup_summary", "september_checks_ok"))

    # Validate every method before publishing any report files.
    scored = {}
    for name in methods:
        directory = Path(method_map[name])
        try:
            scored[name] = _load_method_scores(name, directory, holdout["note_id"], graph=graph)
        except ValueError as exc:
            raise SystemExit(f"subgroup refused {name}: {exc}") from exc

    method_tables = {}
    for name in methods:
        method_tables[name] = _seed_rows(
            name, scored[name], y_positive, y_labeled, hours, strata, note_ids,
        )

    paired = None
    if "G_mlp1" in method_tables and "G_mlp2" in method_tables:
        paired = _paired_depth_diff(method_tables["G_mlp1"], method_tables["G_mlp2"])

    summary = {
        "window": window,
        "cutoff": cutoff,
        "graph_signature": graph,
        "checks": checks,
        "checks_ok": check_ok,
        "september_reference": SEPTEMBER_CHECKS,
        "helpful_wait_from_cutoff": helpful_wait_from_cutoff(holdout, strata),
        "methods": method_tables,
        "paired_G_mlp2_minus_G_mlp1": paired,
        "means": {
            name: {
                "sparse_positives@1%": _mean_over_seeds(
                    method_tables[name]["sparse"], ("at_frac", "0.01", "positives_captured"),
                ),
                "full_queue_recall@1%": _mean_over_seeds(
                    {
                        seed: {
                            "value": method_tables[name]["attribution"][seed]["0.01"]["positives_expected"]
                            / max(method_tables[name]["attribution"][seed]["0.01"]["n_positive"], 1)
                        }
                        for seed in method_tables[name]["attribution"]
                    },
                    ("value",),
                ),
            }
            for name in methods
        },
    }
    check_inputs()
    out_dir = output_root() / window / f"cutoff_{cutoff}" / "subgroup"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "summary.json", summary)
    # Compact per-seed tables for the report
    for name, table in method_tables.items():
        write_json(out_dir / f"{name}.json", table)
    if paired is not None:
        write_json(out_dir / "paired_depth.json", paired)

    update_run_manifest(
        {
            "method_map": method_map,
            "subgroup_summary": str(out_dir / "summary.json"),
            "september_checks_ok": check_ok,
        },
    )
    return summary


def main() -> None:
    summary = build_subgroup_tables()
    print(f"checks_ok={summary['checks_ok']} {summary['checks']}", flush=True)
    if summary.get("paired_G_mlp2_minus_G_mlp1"):
        gain = summary["paired_G_mlp2_minus_G_mlp1"]["full_queue_attribution"]["0.01"]
        print(f"depth2-depth1 full@1% mean gain {gain['full_queue_mean']:.3f}", flush=True)
        for bin_name, row in gain["by_bin"].items():
            print(f"  bin {bin_name} mean gain {row['mean']:.3f}", flush=True)
        sparse = summary["paired_G_mlp2_minus_G_mlp1"]["sparse_within"]["0.01"]
        print(
            f"sparse@1% mean positives d1 "
            f"{summary['means']['G_mlp1']['sparse_positives@1%']:.1f} "
            f"d2 {summary['means']['G_mlp2']['sparse_positives@1%']:.1f} "
            f"diff {sparse['mean']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
