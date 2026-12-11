"""Compare 1% shortlists among notes with few early ratings, using saved scores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.config import CODE_ROOT, PRIMARY
from community_notes_early_graph_triage.data.graph_files import holdout_frame, load_graph, load_pool
from community_notes_early_graph_triage.data.identity import file_digest
from community_notes_early_graph_triage.data.labels import POSITIVE
from community_notes_early_graph_triage.metrics import _k_for, tie_capture, write_json
from community_notes_early_graph_triage.paths import graph_dir
from community_notes_early_graph_triage.study.archive_map import (
    cutoff_dir, default_method_map, load_validated_method_scores, output_root, sources_fingerprint,
)
from community_notes_early_graph_triage.study.signatures import graph_signature

from september_followups import CUTOFF, check_output


METHODS = ("newest", "G_mlp1", "G_mlp2", "H_mlp2")
OCTOBER = "2026-10-01"
FRACTION = 0.01


def check_full_queue(reference, october, positive, scores):
    """Reproduce the original full-queue budget before rescoring any subgroup."""
    k = _k_for(len(positive), FRACTION)
    for name, seeds in scores.items():
        for seed, values in seeds.items():
            actual = tie_capture(values, positive, k)["positives_expected"]
            if not october:
                row = reference["methods"][name]["attribution"][str(seed)]["0.01"]
                expected = row["positives_expected"]
                if k != row["k"]:
                    raise ValueError("September review budget disagrees with the archived result")
            elif seed is None:
                row = reference["newest_first"]["0.01"]
                expected = row["positives_captured"]
                if k != row["k"]:
                    raise ValueError("October review budget disagrees with the archived result")
            else:
                expected = reference["methods"][name]["values"][seed] * positive.sum()
            if not np.isclose(actual, expected, atol=1e-9, rtol=0):
                raise ValueError(f"full-queue recall disagrees with the archived result for {name}, seed {seed}")


def evaluate_sparse(counts, positive, scores):
    """Filter first, then rank each cohort with its own 1% budget."""
    bands = {
        "under_10": counts < 10,
        "0_to_4": counts <= 4,
        "1_to_4": (counts >= 1) & (counts <= 4),
        "5_to_9": (counts >= 5) & (counts <= 9),
        "0": counts == 0,
        "1": counts == 1,
        "2_to_4": (counts >= 2) & (counts <= 4),
    }
    summaries = {}
    for label, mask in bands.items():
        n_notes = int(mask.sum())
        n_positive = int(positive[mask].sum())
        k = _k_for(n_notes, FRACTION) if n_notes else 0
        methods = {}
        for name, seeds in scores.items():
            values = {
                "deterministic" if seed is None else str(seed): tie_capture(
                    full_scores[mask], positive[mask], k,
                )["positives_expected"]
                for seed, full_scores in seeds.items()
            }
            mean = float(np.mean(list(values.values())))
            methods[name] = {
                "mean_expected_captures": mean,
                "mean_recall": mean / n_positive if n_positive else None,
                "expected_captures_by_seed": values,
            }
        summaries[label] = {"n_notes": n_notes, "n_positive": n_positive, "n_slots": k, "methods": methods}
    return summaries


def read_window_scores(window):
    october = window == OCTOBER
    relative = "october-transfer.json" if october else "september-subgroup.json"
    reference_path = CODE_ROOT / "report" / "depth2" / relative
    raw = reference_path.read_bytes()
    reference = json.loads(raw)
    reference_digest = hashlib.sha256(raw).hexdigest()
    data_dir = graph_dir(window, CUTOFF)
    graph = graph_signature(data_dir)
    if not october and graph != reference["graph_signature"]:
        raise ValueError("cutoff graph differs from the September reference")
    method_map = (
        {name: str(cutoff_dir(output_root(), window, CUTOFF) / name) for name in METHODS}
        if october else default_method_map(methods=METHODS, window=window, cutoff=CUTOFF)
    )
    fingerprint = sources_fingerprint(method_map, METHODS)
    holdout = holdout_frame(load_pool(data_dir))
    positive = holdout["outcome"].eq(POSITIVE).to_numpy()
    scores = {
        name: load_validated_method_scores(
            name, Path(method_map[name]), holdout["note_id"], graph=graph, allow_unsigned=not october,
        )
        for name in METHODS
    }
    check_full_queue(reference, october, positive, scores)
    if graph_signature(data_dir) != graph or sources_fingerprint(method_map, METHODS) != fingerprint:
        raise ValueError("a data or score input changed during the analysis")
    if file_digest(reference_path) != reference_digest:
        raise ValueError("the full-queue reference changed during the analysis")
    provenance = {
        "graph_signature": graph,
        "score_source_fingerprints": fingerprint,
        "headline_reference_sha256": reference_digest,
    }
    return holdout, positive, scores, provenance


def read_window(window):
    holdout, positive, scores, provenance = read_window_scores(window)
    data_dir = graph_dir(window, CUTOFF)
    blob = load_graph(data_dir)
    rows = pd.Index(blob["note_ids"], dtype=str).get_indexer(holdout["note_id"])
    if (rows < 0).any():
        raise ValueError("holdout contains notes missing from the cutoff graph")
    counts = blob["graph"]["note"].x[rows, 0].cpu().numpy()
    if graph_signature(data_dir) != provenance["graph_signature"]:
        raise ValueError("cutoff graph changed while reading rating counts")
    return {**provenance, "bands": evaluate_sparse(counts, positive, scores)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    report_keys = ("early_rating_cutoff_hours", "review_fraction", "windows")
    check_output(args.output, report_keys)
    report = {
        "early_rating_cutoff_hours": CUTOFF,
        "review_fraction": FRACTION,
        "windows": {window: read_window(window) for window in (PRIMARY.name, OCTOBER)},
    }
    check_output(args.output, report_keys)
    write_json(args.output, report)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
