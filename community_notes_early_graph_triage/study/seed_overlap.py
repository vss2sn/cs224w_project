"""Paired seed recall and top-1% shortlist overlap for depth comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.data.graph_files import holdout_frame, load_pool
from community_notes_early_graph_triage.metrics import (
    _k_for,
    _order,
    note_tie_break,
    outcome_targets,
    rating_count_bin,
    recall_at_k,
    tie_capture,
    write_json,
)
from community_notes_early_graph_triage.paths import graph_dir
from community_notes_early_graph_triage.study.archive_map import (
    output_root,
    prepare_report,
    study_writer,
    SEEDS,
    load_run_manifest,
    load_validated_method_scores,
    method_source_dir,
    require_mapped_seeds,
    update_run_manifest,
)
from community_notes_early_graph_triage.study.signatures import graph_signature
from community_notes_early_graph_triage.study.subgroup_tables import early_counts_for_holdout


def _top_set(scores: np.ndarray, note_ids: np.ndarray, k: int, tie_break: np.ndarray) -> set[str]:
    """Exact shortlist using the shared note-id tie-break."""
    order = _order(scores, tie_break)[:k]
    return set(note_ids[order].astype(str))


def _bin_share(note_set: set[str], note_ids: np.ndarray, strata: np.ndarray) -> dict[str, int]:
    index = {note_id: i for i, note_id in enumerate(note_ids.astype(str))}
    counts: dict[str, int] = {}
    for note_id in note_set:
        name = str(strata[index[note_id]])
        counts[name] = counts.get(name, 0) + 1
    return counts


@study_writer
def write_seed_overlap(
    *,
    window: str = "2026-07-01",
    cutoff: int = 12,
    methods: tuple[str, ...] = ("G_mlp1", "G_mlp2"),
) -> dict:
    data_dir = graph_dir(window, cutoff)
    graph = graph_signature(data_dir)
    holdout = holdout_frame(load_pool(data_dir))
    y_positive, _y_labeled, _hours = outcome_targets(holdout)
    note_ids = holdout["note_id"].astype(str).to_numpy()
    tie_break = note_tie_break(holdout["note_id"])
    strata = rating_count_bin(early_counts_for_holdout(data_dir, holdout))
    k = _k_for(len(holdout), 0.01)
    manifest = load_run_manifest() or {}
    if manifest.get("verify_status") not in (None, "ok"):
        raise SystemExit("verify_status is not ok; refuse seed-overlap publication")
    method_map = {
        name: str(method_source_dir(name, window=window, cutoff=cutoff)) for name in methods
    }
    method_map.update(manifest.get("method_map") or {})
    require_mapped_seeds(method_map, methods)
    check_inputs = prepare_report(method_map, methods, data_dir, graph, report_keys=("seed_overlap",))

    scored = {}
    for name in methods:
        try:
            scored[name] = load_validated_method_scores(
                name, Path(method_map[name]), holdout["note_id"],
                graph=graph, require_checkpoint=True,
            )
        except ValueError as exc:
            raise SystemExit(f"seed-overlap refused {name}: {exc}") from exc

    shortlists = {}
    expected_captures = {}
    expected_recalls = {}
    for name in methods:
        shortlists[name] = {}
        expected_captures[name] = {}
        expected_recalls[name] = {}
        for seed in SEEDS:
            scores = scored[name][seed]
            top = _top_set(scores, note_ids, k, tie_break)
            shortlists[name][seed] = top
            captured = tie_capture(scores, y_positive, k)
            expected_captures[name][seed] = float(captured["positives_expected"])
            expected_recalls[name][seed] = float(recall_at_k(y_positive, scores, k))

    pairs = []
    for seed in SEEDS:
        a = shortlists[methods[0]][seed]
        b = shortlists[methods[1]][seed]
        inter = len(a & b)
        union = len(a | b)
        pairs.append({
            "seed": seed,
            f"{methods[0]}_expected_captures": expected_captures[methods[0]][seed],
            f"{methods[1]}_expected_captures": expected_captures[methods[1]][seed],
            f"{methods[0]}_expected_recall": expected_recalls[methods[0]][seed],
            f"{methods[1]}_expected_recall": expected_recalls[methods[1]][seed],
            "jaccard": inter / union if union else None,
            "intersection": inter,
            "only_depth1": len(a - b),
            "only_depth2": len(b - a),
            "bin_share_depth1": _bin_share(a, note_ids, strata),
            "bin_share_depth2": _bin_share(b, note_ids, strata),
        })

    within = {}
    for name in methods:
        jaccards = []
        for i in SEEDS:
            for j in SEEDS:
                if j <= i:
                    continue
                a = shortlists[name][i]
                b = shortlists[name][j]
                union = len(a | b)
                jaccards.append(len(a & b) / union if union else None)
        captures = [value for value in expected_captures[name].values()]
        recalls = [value for value in expected_recalls[name].values()]
        within[name] = {
            "expected_capture_values": captures,
            "expected_capture_mean": float(np.mean(captures)),
            "expected_capture_std": float(np.std(captures, ddof=1)),
            "expected_recall_values": recalls,
            "expected_recall_mean": float(np.mean(recalls)),
            "expected_recall_std": float(np.std(recalls, ddof=1)),
            "pairwise_jaccard_mean": float(np.mean(jaccards)) if jaccards else None,
        }

    payload = {
        "k": k,
        "methods": list(methods),
        "paired_seeds": pairs,
        "within_method": within,
    }
    check_inputs()
    out = output_root() / window / f"cutoff_{cutoff}" / "seed_overlap.json"
    write_json(out, payload)
    update_run_manifest({"method_map": method_map, "seed_overlap": str(out)})
    return payload


def main() -> None:
    payload = write_seed_overlap()
    for row in payload["paired_seeds"]:
        print(
            f"seed {row['seed']} jaccard {row['jaccard']:.3f} "
            f"d1_captures {row['G_mlp1_expected_captures']:.1f} "
            f"d2_captures {row['G_mlp2_expected_captures']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
