"""Rerank frozen July–August scores on calendar and shifted holdout queues."""

import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.config import DECEMBER_SNAPSHOT, PRIMARY
from community_notes_early_graph_triage.metrics import SUBGROUP_BUDGETS, _k_for, tie_capture, write_json
from community_notes_early_graph_triage.paths import ms
from community_notes_early_graph_triage.study.archive_map import (
    cutoff_dir, default_method_map, output_root, sources_fingerprint,
)
from community_notes_early_graph_triage.study.october import validate_october_outputs

from september_followups import check_output
from sparse_shortlists import CUTOFF, METHODS, OCTOBER, read_window_scores


# All dates are UTC and stop before the second date.
WINDOWS = {
    "september": ("2026-09-01", "2026-10-01"),
    "october": ("2026-10-01", "2026-11-01"),
    "shifted": ("2026-09-16", "2026-10-16"),
}
TRANSFER_MODELS = (("G_mlp1", 1, "encoder"), ("G_mlp2", 2, "encoder"), ("H_mlp2", 2, "head"))


def evaluate(positive, scores):
    n_positive = int(positive.sum())
    if not n_positive:
        raise ValueError("temporal cohort has no snapshot-Helpful notes")
    budgets = {}
    for fraction in SUBGROUP_BUDGETS:
        k = _k_for(len(positive), fraction)
        methods = {}
        for name, seeds in scores.items():
            captures = {
                "deterministic" if seed is None else str(seed): tie_capture(values, positive, k)["positives_expected"]
                for seed, values in seeds.items()
            }
            values = list(captures.values())
            methods[name] = {
                "expected_captures_by_seed": captures,
                "mean_expected_captures": mean(values),
                "mean_recall": mean(values) / n_positive,
                "recall_sample_std": stdev(values) / n_positive if len(values) > 1 else None,
            }
        budgets[f"{fraction:.2f}"] = {"slots": k, "methods": methods}
    return {"n_pool": len(positive), "n_positive": n_positive, "budgets": budgets}


def run():
    source_methods = default_method_map(methods=METHODS)
    frozen_methods = tuple(name for name, _, _ in TRANSFER_MODELS)
    checkpoints = sources_fingerprint(source_methods, frozen_methods, kind="checkpoints")
    september = read_window_scores(PRIMARY.name)
    october = read_window_scores(OCTOBER)
    october_out = cutoff_dir(output_root(), OCTOBER, CUTOFF)
    validation = validate_october_outputs(
        TRANSFER_MODELS, source_methods, out=october_out,
        july_graph=september[3]["graph_signature"], graph=october[3]["graph_signature"],
        note_ids=october[0]["note_id"],
    )
    if not validation["complete"]:
        raise ValueError("October scores must match the same complete frozen checkpoints as September")
    october_methods = {name: str(october_out / name) for name in METHODS}
    for method_map, source in ((source_methods, september), (october_methods, october)):
        if sources_fingerprint(method_map, METHODS) != source[3]["score_source_fingerprints"]:
            raise ValueError("source scores changed while validating the transfer")
    if sources_fingerprint(source_methods, frozen_methods, kind="checkpoints") != checkpoints:
        raise ValueError("source checkpoints changed while validating the transfer")

    for month, source in zip(("september", "october"), (september, october), strict=True):
        start, end = map(ms, WINDOWS[month])
        dates = source[0]["created_ms"].to_numpy()
        if not np.all((dates >= start) & (dates < end)) or not np.array_equal(dates, source[2]["newest"][None]):
            raise ValueError(f"{month} inputs have misaligned creation dates or recency scores")

    notes = pd.concat([september[0], october[0]], ignore_index=True)
    if not notes["note_id"].is_unique:
        raise ValueError("the September and October scores overlap in note IDs")
    positive = np.concatenate((september[1], october[1]))
    scores = {
        name: {seed: np.concatenate((values, october[2][name][seed])) for seed, values in seeds.items()}
        for name, seeds in september[2].items()
    }
    created = notes["created_ms"].to_numpy()
    cohorts = {}
    for cohort, (start, end) in WINDOWS.items():
        keep = (created >= ms(start)) & (created < ms(end))
        restricted_scores = {name: {seed: values[keep] for seed, values in seeds.items()} for name, seeds in scores.items()}
        cohorts[cohort] = {"start_utc": start, "end_utc_exclusive": end, **evaluate(positive[keep], restricted_scores)}
    return {
        "status_snapshot": DECEMBER_SNAPSHOT,
        "early_rating_cutoff_hours": CUTOFF,
        "checkpoint_fingerprints": checkpoints,
        "source_windows": {"september": september[3], "october": october[3]},
        "cohorts": cohorts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    report_keys = ("status_snapshot", "source_windows", "cohorts")
    check_output(args.output, report_keys)
    report = run()
    check_output(args.output, report_keys)
    write_json(args.output, report)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
