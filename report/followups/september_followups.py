"""Evaluate vote mixes, later Helpful captures, and slot allocation without refitting.

Run with the pinned code repository on PYTHONPATH and with DATA_ROOT,
ARCHIVE_RESULTS_ROOT, and RESULTS_ROOT pointing to the saved study inputs.
Only the companion JSON report is written.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.config import CODE_ROOT, PRIMARY, RELATIONS
from community_notes_early_graph_triage.data.graph_files import holdout_frame, load_cutoff
from community_notes_early_graph_triage.data.identity import file_digest, read_record
from community_notes_early_graph_triage.data.labels import POSITIVE
from community_notes_early_graph_triage.metrics import SUBGROUP_BUDGETS, _k_for, tie_capture, write_json
from community_notes_early_graph_triage.paths import graph_dir, snapshot_dir
from community_notes_early_graph_triage.report.matched import kept_groups, method_group_stats, tie_statistics
from community_notes_early_graph_triage.report.rater_coverage import first_helpful_waits
from community_notes_early_graph_triage.study.archive_map import (
    default_method_map, load_validated_method_scores, sources_fingerprint,
)
from community_notes_early_graph_triage.study.signatures import graph_signature

MATCH_METHODS = ("G_mlp1", "G_mlp2", "H_mlp2", "C_mlp2", "rank1", "rank2")
TIMING_METHODS = ("newest", "G_mlp1", "G_mlp2", "H_mlp2", "rank2")
METHODS = tuple(dict.fromkeys((*MATCH_METHODS, *TIMING_METHODS)))
CUTOFF = 12
LATE_HOUR = 24


def vote_counts(data, note_ids, holdout):
    """Count the three deduplicated early rating types for each queued note."""
    rows = pd.Index(note_ids, dtype=str).get_indexer(holdout["note_id"])
    if (rows < 0).any():
        raise ValueError("holdout has notes missing from the cutoff graph")

    n_notes = data["note"].num_nodes
    counts = np.column_stack([
        np.bincount(data["rater", relation, "note"].edge_index[1].cpu().numpy(), minlength=n_notes)[rows]
        for relation in RELATIONS
    ])
    totals = counts.sum(axis=1)
    early_features = data["note"].x[rows].cpu().numpy()
    if not np.array_equal(totals, early_features[:, 0]):
        raise ValueError("typed edge counts disagree with the saved early rating totals")
    vote_totals = counts @ np.array([1.0, 0.5, 0.0])
    mean = np.divide(vote_totals, totals, out=np.zeros_like(vote_totals), where=totals > 0)
    if not np.array_equal(mean.astype(early_features.dtype), early_features[:, 1]):
        raise ValueError("typed edge counts disagree with the saved early rating means")
    return counts


def exact_vote_mix(counts, positive, scores):
    # Prefix the mix with its total so the shared eligibility rules can read it.
    keys = np.array([f"{h + s + n}:{h}:{s}:{n}" for h, s, n in counts])
    groups = [np.flatnonzero(keys == key) for key in kept_groups(keys, positive)]
    labels = [positive[rows] for rows in groups]
    random_rows = [tie_statistics(y) for y in labels]
    n_positive = sum(row["positives"] for row in random_rows)
    n_slots = sum(row["k"] for row in random_rows)
    if not n_slots or not n_positive:
        raise ValueError("exact vote mix has no eligible groups")

    random_expected = sum(row["expected_positives"] for row in random_rows)
    methods = {}
    for name in MATCH_METHODS:
        expected = {
            str(seed): sum(
                method_group_stats(y, values[rows])["expected_positives"]
                for rows, y in zip(groups, labels, strict=True)
            )
            for seed, values in scores[name].items()
        }
        mean = float(np.mean(list(expected.values())))
        methods[name] = {
            "expected_captures_by_seed": expected,
            "mean_expected_captures": mean,
            "mean_pooled_recall": mean / n_positive,
            "min_pooled_recall": min(expected.values()) / n_positive,
            "max_pooled_recall": max(expected.values()) / n_positive,
        }
    return {
        "group_fields": list(RELATIONS),
        "min_group_size": 20,
        "within_group_fraction": 0.10,
        "n_groups": len(groups),
        "n_notes": sum(row["n"] for row in random_rows),
        "n_positive": n_positive,
        "n_slots": n_slots,
        "uniform_tie": {
            "expected_captures": random_expected,
            "pooled_recall": random_expected / n_positive,
        },
        "methods": methods,
    }


def later_helpful(positive, waits, scores):
    late = positive & np.isfinite(waits) & (waits > LATE_HOUR - CUTOFF)
    soon = positive & np.isfinite(waits) & ~late
    unknown = positive & ~np.isfinite(waits)
    n_late = int(late.sum())
    if not n_late:
        raise ValueError("no snapshot-Helpful notes first exited as Helpful after the timing boundary")

    targets = {"late": late, "soon": soon, "unknown_first_helpful_exit": unknown}
    budgets = {}
    for fraction in SUBGROUP_BUDGETS:
        slots = _k_for(len(positive), fraction)
        methods = {}
        for name in TIMING_METHODS:
            expected = {
                "deterministic" if seed is None else str(seed): {
                    label: tie_capture(values, mask, slots)["positives_expected"]
                    for label, mask in targets.items()
                }
                for seed, values in scores[name].items()
            }
            means = {label: float(np.mean([row[label] for row in expected.values()])) for label in targets}
            methods[name] = {
                "expected_captures_by_seed": expected,
                "mean_expected_captures": means,
                "mean_recall_among_late": means["late"] / n_late,
            }
        budgets[f"{fraction:.2f}"] = {"n_slots": slots, "methods": methods}
    return {
        "after_note_hour": LATE_HOUR,
        "n_pool": len(positive),
        "n_positive_by_timing": {label: int(mask.sum()) for label, mask in targets.items()},
        "fixed_full_queue_budgets": budgets,
    }


def capture_at_split(values, positive, dense, slots, dense_slots):
    """Rank each group separately while holding its share of the budget fixed."""
    def capture(dense_budget):
        return (
            tie_capture(values[dense], positive[dense], dense_budget)["positives_expected"]
            + tie_capture(values[~dense], positive[~dense], slots - dense_budget)["positives_expected"]
        )

    floor = math.floor(dense_slots)
    fraction = dense_slots - floor
    lower = capture(floor)
    # A fractional quota from a global tie is an expectation over adjacent slot counts.
    return (1 - fraction) * lower + fraction * capture(floor + 1) if fraction else lower


def allocation_analysis(counts, positive, scores):
    """Decompose the observed H–G capture gap using both models' group allocations."""
    dense = counts.sum(axis=1) >= 10
    budgets = {}
    for fraction in SUBGROUP_BUDGETS:
        slots = _k_for(len(positive), fraction)
        rows = {}
        for seed, graph in scores["G_mlp2"].items():
            aggregate = scores["H_mlp2"][seed]
            results = [tie_capture(v, positive, slots) for v in (graph, aggregate)]
            quotas = []
            for values, result in zip((graph, aggregate), results, strict=True):
                boundary = result["boundary_score"]
                dense_scores = values[dense]
                above = int((dense_scores > boundary).sum())
                tied = int((dense_scores == boundary).sum())
                quotas.append(above + tied * result["slots_from_tie"] / result["n_tied"])
            graph_at_graph, graph_at_aggregate = [capture_at_split(graph, positive, dense, slots, q) for q in quotas]
            aggregate_at_graph, aggregate_at_aggregate = [
                capture_at_split(aggregate, positive, dense, slots, q) for q in quotas
            ]
            original = [r["positives_expected"] for r in results]
            if not np.allclose([graph_at_graph, aggregate_at_aggregate], original, rtol=0, atol=1e-9):
                raise ValueError("split scoring did not reconstruct the original shortlist")
            # Average both orders of switching allocations and within-group rankings.
            allocation_change = (aggregate_at_aggregate - aggregate_at_graph) + (graph_at_aggregate - graph_at_graph)
            ranking_change = (aggregate_at_aggregate - graph_at_aggregate) + (aggregate_at_graph - graph_at_graph)
            rows[str(seed)] = {
                "count_mean_minus_graph": aggregate_at_aggregate - graph_at_graph,
                "allocation_component": allocation_change / 2,
                "within_group_component": ranking_change / 2,
                "graph_dense_slots": quotas[0],
                "count_mean_dense_slots": quotas[1],
            }
        means = {key: float(np.mean([row[key] for row in rows.values()])) for key in next(iter(rows.values()))}
        budgets[f"{fraction:.2f}"] = {"n_slots": slots, "by_seed": rows, "means": means}
    return {"dense_min_early_ratings": 10, "budgets": budgets}


def verify_headline_captures(reference, positive, scores):
    """Check the cohort totals, budgets, and per-seed September captures."""
    checks = reference["checks"]
    if checks["n_pool"] != len(positive) or checks["n_positive"] != int(positive.sum()):
        raise ValueError("holdout size or Helpful count disagrees with the September report")
    methods = reference["methods"]
    for name, by_seed in scores.items():
        for seed, values in by_seed.items():
            saved = methods[name]["attribution"][str(seed)]
            for fraction in SUBGROUP_BUDGETS:
                k = _k_for(len(positive), fraction)
                expected = tie_capture(values, positive, k)["positives_expected"]
                row = saved[f"{fraction:.2f}"]
                if k != row["k"] or not np.isclose(expected, row["positives_expected"], rtol=0, atol=1e-9):
                    raise ValueError(f"{name}, seed {seed} disagrees with the September report at {fraction:.0%}")


def check_output(path, report_keys=("exact_vote_mix", "later_helpful")):
    """Allow fresh files and regeneration of existing follow-up results."""
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"output must be a regular file: {path}")
    if path.is_file() and path.stat().st_size:
        current = read_record(path)
        if current is None or not set(report_keys).issubset(current):
            raise ValueError(f"output already contains an unrelated file: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    check_output(args.output)

    data_dir = graph_dir(PRIMARY.name, CUTOFF)
    graph = graph_signature(data_dir)
    status = snapshot_dir() / "noteStatusHistory-00000.zip"
    status_digest = file_digest(status)
    reference_path = CODE_ROOT / "report" / "depth2" / "september-subgroup.json"
    reference_bytes = reference_path.read_bytes()
    reference_digest = hashlib.sha256(reference_bytes).hexdigest()
    reference = json.loads(reference_bytes)
    if (reference["window"], reference["cutoff"], reference["graph_signature"]) != (PRIMARY.name, CUTOFF, graph):
        raise ValueError("cutoff graph or cohort differs from the September report")
    snapshot = json.loads((CODE_ROOT / "report" / "results" / "snapshot.json").read_text())
    if snapshot["sha256"] != status_digest:
        raise ValueError("status history differs from the archived December snapshot")
    method_map = default_method_map(methods=METHODS, window=PRIMARY.name, cutoff=CUTOFF)
    fingerprint = sources_fingerprint(method_map, METHODS)

    data, note_ids, pool = load_cutoff(data_dir)
    holdout = holdout_frame(pool)
    counts = vote_counts(data, note_ids, holdout)
    del data, pool
    positive = holdout["outcome"].eq(POSITIVE).to_numpy()
    waits = first_helpful_waits(status, holdout, CUTOFF)
    scores = {
        name: load_validated_method_scores(name, Path(method_map[name]), holdout["note_id"], graph=graph)
        for name in METHODS
    }
    verify_headline_captures(reference, positive, scores)
    report = {
        "window": PRIMARY.name,
        "cutoff_hours": CUTOFF,
        "graph_signature": graph,
        "status_history_sha256": status_digest,
        "score_source_fingerprints": fingerprint,
        "headline_reference_sha256": reference_digest,
        "exact_vote_mix": exact_vote_mix(counts, positive, scores),
        "later_helpful": later_helpful(positive, waits, scores),
        "allocation_analysis": allocation_analysis(counts, positive, scores),
    }
    if graph_signature(data_dir) != graph or file_digest(status) != status_digest:
        raise ValueError("a data input changed during the analysis")
    if sources_fingerprint(method_map, METHODS) != fingerprint:
        raise ValueError("a score input changed during the analysis")
    if file_digest(reference_path) != reference_digest:
        raise ValueError("the September reference changed during the analysis")
    check_output(args.output)
    write_json(args.output, report)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
