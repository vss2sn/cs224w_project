"""Score September queues at different note ages with the frozen 12-hour models.

Run with the pinned repository on PYTHONPATH and the original DATA_ROOT,
ARCHIVE_RESULTS_ROOT, and RESULTS_ROOT. Only the follow-up JSON is written.
"""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from community_notes_early_graph_triage.config import DECEMBER_SNAPSHOT, HOUR_MS, PRIMARY, RELATIONS
from community_notes_early_graph_triage.data.cutoffs import pool_at_cutoff, ratings_at_cutoff
from community_notes_early_graph_triage.data.graph import build_graph, forward_degrees
from community_notes_early_graph_triage.data.graph_files import holdout_frame, load_graph, load_pool, rating_edges
from community_notes_early_graph_triage.data.identity import file_digest
from community_notes_early_graph_triage.data.labels import POSITIVE, check_status_rows, inconsistent_status_mask, load_status
from community_notes_early_graph_triage.data.stream_ratings import ArchivePublication
from community_notes_early_graph_triage.metrics import _k_for, tie_capture, write_json
from community_notes_early_graph_triage.models.qsmf import solve_notes
from community_notes_early_graph_triage.paths import graph_dir, ms, snapshot_dir
from community_notes_early_graph_triage.study.archive_map import (
    SEEDS, default_method_map, load_validated_method_scores, sources_fingerprint, validate_seed_bundle,
)
from community_notes_early_graph_triage.study.artifacts import FACTOR_COMPANIONS
from community_notes_early_graph_triage.study.baselines import (
    mean_helpfulness_scores, newest_first_scores, rating_count_scores,
)
from community_notes_early_graph_triage.study.feature_heads import _frozen_intercepts, _load_npz, _rater_of
from community_notes_early_graph_triage.study.fit import _prepare
from community_notes_early_graph_triage.study.october import _october_encoder, _october_head
from community_notes_early_graph_triage.study.signatures import graph_signature

from september_followups import check_output


HOURS = (3, 6, 9, 12, 15)
ANCHOR = 12
START, END = "2026-09-01", "2026-10-01"
NEURAL_CONFIGS = {
    "G_mlp1": (1, 780, None),
    "G_mlp2": (2, 480, None),
    "H_mlp2": (2, 7600, None),
    "C_mlp2": (2, 1120, ()),
    "G_mean_mlp2": (2, 600, (1,)),
}
FACTORS = ("rank1", "rank2", "qsmf")
RULES = ("newest", "count", "mean")
METHODS = (*NEURAL_CONFIGS, *FACTORS, *RULES)
RATING_COLUMNS = ["note_id", "rater_id", "rating_ms", "helpfulness"]


def read_ratings(path, note_ids):
    """Keep relevant notes without loading the complete archive into memory."""
    wanted = pa.array(note_ids, type=pa.string())
    parts = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=262_144, columns=RATING_COLUMNS):
        selected = batch.filter(pc.is_in(batch.column(0), value_set=wanted))
        if selected.num_rows:
            parts.append(selected)
    return pa.Table.from_batches(parts).to_pandas()


def load_models(method_map, graph, n_raters):
    models = {}
    digests = {}
    for method, (depth, steps, feature_indices) in NEURAL_CONFIGS.items():
        directory = Path(method_map[method])
        models[method], digests[method] = {}, {}
        for seed in SEEDS:
            verified = validate_seed_bundle(
                directory, seed, graph=graph, expected_depth=depth, expected_steps=steps,
                expected_batch_size=None, expected_step_unit="optimizer_step", legacy=method in ("G_mlp1", "G_mlp2"),
            )
            if not verified["ok"]:
                raise ValueError(f"{method} seed {seed} failed validation: {verified['issues']}")
            checkpoint = directory / f"seed_{seed}.pt"
            digest = verified["observed_digests"][checkpoint.name]
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")["state_dict"]
            if file_digest(checkpoint) != digest:
                raise ValueError(f"checkpoint changed during load: {checkpoint}")
            if method == "H_mlp2":
                model = _october_head(state, mlp_depth=depth)
            else:
                if state["rater.weight"].shape[0] != n_raters:
                    raise ValueError("frozen embedding rows disagree with the 12-hour graph")
                model = _october_encoder(state, list(range(n_raters)), mlp_depth=depth, feature_indices=feature_indices)
            models[method][seed], digests[method][str(seed)] = model.eval(), digest
    return models, digests


def load_factors(method_map):
    """Use the archived rater parameters underlying the validated 12-hour scores."""
    factors = {}
    digests = {}
    for method in FACTORS:
        factors[method], digests[method] = {}, {}
        for seed in SEEDS:
            path = Path(method_map[method]) / f"seed_{seed}{FACTOR_COMPANIONS[method]}"
            digest = file_digest(path)
            factors[method][seed] = _load_npz(path)
            if file_digest(path) != digest:
                raise ValueError(f"factor parameters changed during load: {path}")
            digests[method][str(seed)] = digest
    return factors, digests


def score_factors(query, factors):
    raters, notes, ratings = rating_edges(query)
    n_notes = query["note"].num_nodes
    outputs = {}
    for method, seeds in factors.items():
        outputs[method] = {}
        for seed, fit in seeds.items():
            local_raters = _rater_of(query["rater"].num_nodes, fit["rater_graph"])[raters]
            if method == "qsmf":
                trained = {**fit, "n_edges": int(fit["n_edges"][0]), "n_notes": int(fit["n_notes"][0])}
                values = solve_notes(notes, local_raters, ratings, trained, n_notes)
            else:
                values = _frozen_intercepts(raters, notes, ratings, local_raters, fit, n_notes)
            outputs[method][seed] = values
    return outputs


def compare_anchor(reference, scores, positive, slots):
    """Check rebuilt 12-hour scores and the primary metric against the archive."""
    checks = {}
    for method, seeds in scores.items():
        checks[method] = {}
        for seed, values in seeds.items():
            saved = reference[method][seed]
            error = float(np.max(np.abs(values - saved)))
            captures = tie_capture(values, positive, slots)["positives_expected"]
            saved_captures = tie_capture(saved, positive, slots)["positives_expected"]
            if error > 1e-3 or abs(captures - saved_captures) > 1:
                raise ValueError(
                    f"12-hour replay drift for {method} seed {seed}: "
                    f"max score difference {error:.6g}, capture difference {captures - saved_captures:.2f}"
                )
            label = "deterministic" if seed is None else str(seed)
            checks[method][label] = {
                "max_absolute_score_difference": error,
                "replayed_expected_captures": captures,
                "saved_expected_captures": saved_captures,
            }
    return checks


def summarize(scores, positive, slots):
    methods = {}
    for name, seeds in scores.items():
        rows = {seed: tie_capture(values, positive, slots) for seed, values in seeds.items()}
        captures = {"deterministic" if seed is None else str(seed): row["positives_expected"] for seed, row in rows.items()}
        values = list(captures.values())
        spread = stdev(values) if len(values) > 1 else None
        methods[name] = {
            "expected_captures_by_seed": captures,
            "mean_expected_captures": mean(values),
            "captures_sample_std": spread,
            "mean_precision": mean(values) / slots,
            "mean_recall": mean(values) / int(positive.sum()),
            "recall_sample_std": spread / int(positive.sum()) if spread is not None else None,
        }
        if name in RULES:
            row = rows[None]
            methods[name]["boundary_tie"] = {key: row[key] for key in (
                "n_tied", "slots_from_tie", "positives_min", "positives_max",
            )}
    graph = methods["G_mlp2"]["expected_captures_by_seed"]
    head = methods["H_mlp2"]["expected_captures_by_seed"]
    gain = {seed: graph[seed] - head[seed] for seed in graph}
    return {
        "slots": slots,
        "methods": methods,
        "graph_minus_head_captures_by_seed": gain,
        "mean_graph_minus_head_captures": mean(gain.values()),
        "graph_minus_head_captures_sample_std": stdev(gain.values()),
    }


def budget_stability(scores, positive, slots):
    report = summarize(scores, positive, slots)
    report["paired_precision_difference_sample_sd"] = report["graph_minus_head_captures_sample_std"] / slots
    for method, seeds in scores.items():
        if len(seeds) < 2:
            continue
        shortlists = []
        for values in seeds.values():
            boundary = tie_capture(values, positive, slots)
            threshold = boundary["boundary_score"]
            fraction = boundary["slots_from_tie"] / boundary["n_tied"]
            shortlists.append((values > threshold) + fraction * (values == threshold))
        report["methods"][method]["mean_share_of_slots_in_both_seed_shortlists"] = mean(
            float(first @ second) / slots for first, second in combinations(shortlists, 2)
        )
    return report


def run(*, wider_budgets=False):
    snapshot = snapshot_dir()
    status_path = snapshot / "noteStatusHistory-00000.zip"
    ratings_path = snapshot / "ratings_pre_cutoff_48h.parquet"
    publication = ArchivePublication(ratings_path)
    if publication.journal.exists():
        raise ValueError("the source ratings archive has an unfinished publication")
    input_digests = {path.name: file_digest(path) for path in (status_path, ratings_path)}
    source = graph_dir(PRIMARY.name, ANCHOR)
    graph = graph_signature(source)
    methods = default_method_map(methods=tuple(name for name in METHODS if name != "qsmf"))
    methods["qsmf"] = str(Path(methods["rank1"]).with_name("qsmf"))
    score_fingerprints = sources_fingerprint(methods, METHODS)
    source_pool = load_pool(source)
    anchor_pool = holdout_frame(source_pool)
    slots = _k_for(len(anchor_pool), 0.01)
    budgets = {f"{fraction:.2f}": _k_for(len(anchor_pool), fraction) for fraction in (0.01, 0.05, 0.10)}
    reference = {
        method: load_validated_method_scores(method, Path(methods[method]), anchor_pool["note_id"], graph=graph)
        for method in METHODS
    }
    source_graph = load_graph(source)
    rater_index = pd.Index(source_graph["rater_ids"], dtype=str)
    if not rater_index.is_unique:
        raise ValueError("duplicate rater IDs in the frozen 12-hour graph")
    _, fit, loss, _, _ = _prepare(source_graph["graph"], source_pool, source_graph["note_ids"], ms(START))
    fit = torch.cat((fit, fit.new_zeros(1)))
    loss = torch.cat((loss, loss.new_zeros(1)))
    anchor_rows = pd.Index(source_graph["note_ids"], dtype=str).get_indexer(anchor_pool["note_id"])
    if (anchor_rows < 0).any():
        raise ValueError("saved 12-hour pool contains notes missing from its graph")
    anchor_features = source_graph["graph"]["note"].x[anchor_rows]
    del source_graph, source_pool
    models, checkpoint_digests = load_models(methods, graph, len(rater_index))
    factors, factor_digests = load_factors(methods)

    print("Loading September status and 48-hour ratings archive", flush=True)
    status = load_status(status_path)
    date = status["createdAtMillis"]
    status = status.loc[(date >= ms(START)) & (date < ms(END))].copy()
    status = status.loc[~inconsistent_status_mask(status)]
    check_status_rows(status)
    candidates = pool_at_cutoff(status, min(HOURS), START)
    ratings = read_ratings(ratings_path, candidates["note_id"])
    cutoff_results = {}
    anchor_checks = None
    # Establish parity before interpreting any earlier or later cutoff.
    for hour in (ANCHOR, *(value for value in HOURS if value != ANCHOR)):
        print(f"Scoring hour {hour}", flush=True)
        pool = pool_at_cutoff(status, hour, START)
        notes = pool[["note_id", "created_ms"]].copy()
        notes["cutoff_ms"] = notes["created_ms"] + hour * HOUR_MS
        early = ratings_at_cutoff(ratings, notes, hour)
        query, identity, _ = build_graph(early, notes)
        del early
        if identity["note_ids"] != notes["note_id"].tolist():
            raise ValueError(f"hour {hour} note mapping is not aligned to the pool")
        _, degree = forward_degrees(query)
        if not torch.equal(degree, query["note"].x[:, 0]):
            raise ValueError(f"hour {hour} rating counts disagree with graph degree")
        mapped = rater_index.get_indexer(identity["rater_ids"])
        mapped[mapped < 0] = len(rater_index)
        mapping = torch.from_numpy(mapped)
        trained_edges = 0
        for relation in RELATIONS:
            forward = query["rater", relation, "note"].edge_index
            forward[0] = mapping[forward[0]]
            reverse = query["note", f"rev_{relation}", "rater"].edge_index
            reverse[1] = mapping[reverse[1]]
            trained_edges += int(((fit[forward[0]] > 0) & (loss[forward[0]] > 0)).sum())
        query["rater"].num_nodes = len(fit)
        query["rater"].fit_degree, query["rater"].loss_degree = fit, loss
        query["note"].degree = degree

        positive = pool["outcome"].eq(POSITIVE).to_numpy()
        if not positive.any() or len(positive) < (max(budgets.values()) if wider_budgets else slots):
            raise ValueError(f"hour {hour} cannot support the fixed review budget")
        count, early_mean = query["note"].x.numpy().T
        scores = {
            "newest": {None: newest_first_scores(notes["created_ms"].to_numpy())},
            "count": {None: rating_count_scores(count)},
            "mean": {None: mean_helpfulness_scores(np.where(count > 0, early_mean, -1.0))},
        }
        with torch.inference_mode():
            for name, seeds in models.items():
                scores[name] = {seed: model(query).numpy() for seed, model in seeds.items()}
        scores.update(score_factors(query, factors))
        if hour == ANCHOR:
            if not pool[["note_id", "outcome"]].equals(anchor_pool[["note_id", "outcome"]]):
                raise ValueError("rebuilt 12-hour labels or note order differ from the saved pool")
            if not torch.equal(query["note"].x, anchor_features):
                raise ValueError("rebuilt 12-hour note features differ from the saved graph")
            anchor_checks = compare_anchor(reference, scores, positive, slots)
        cutoff_results[str(hour)] = {
            "n_pool": len(pool),
            "n_snapshot_helpful": int(positive.sum()),
            "n_unrated": int((degree == 0).sum()),
            "mean_early_ratings": float(degree.mean()),
            "fraction_of_edges_from_trained_raters": trained_edges / int(degree.sum()),
            "fixed_budget": summarize(scores, positive, slots),
        }
        if wider_budgets:
            cutoff_results[str(hour)]["budget_stability"] = {
                fraction: budget_stability(scores, positive, size) for fraction, size in budgets.items()
            }
            if hour == ANCHOR:
                cutoff_results[str(hour)]["wider_anchor_replay"] = {
                    fraction: compare_anchor(reference, scores, positive, size)
                    for fraction, size in budgets.items() if size != slots
                }
        if hour == 6:
            six = holdout_frame(load_pool(graph_dir(PRIMARY.name, hour)))
            if not pool[["note_id", "outcome"]].equals(six[["note_id", "outcome"]]):
                raise ValueError("rebuilt six-hour queue differs from the archived cutoff sweep")
        averages = cutoff_results[str(hour)]["fixed_budget"]["methods"]
        print(f"Hour {hour}: " + ", ".join(
            f"{method} {averages[method]['mean_expected_captures']:.1f}"
            for method in METHODS
        ), flush=True)

    if (publication.journal.exists() or graph_signature(source) != graph
            or sources_fingerprint(methods, METHODS) != score_fingerprints
            or {path.name: file_digest(path) for path in (status_path, ratings_path)} != input_digests):
        raise ValueError("source inputs changed during the experiment")
    return {
        "status_snapshot": DECEMBER_SNAPSHOT,
        "holdout_start_utc": START,
        "holdout_end_utc_exclusive": END,
        "training_cutoff_hours": ANCHOR,
        "scoring_cutoffs_hours": list(HOURS),
        "device": "cpu",
        "pytorch_version": str(torch.__version__),
        "input_sha256": input_digests,
        "training_graph_signature": graph,
        "checkpoint_sha256": checkpoint_digests,
        "factor_parameters_sha256": factor_digests,
        "error_bars": "one sample standard deviation across five saved fits; deterministic rules have no seed variation",
        "anchor_replay": anchor_checks,
        "cutoff_results": {str(hour): cutoff_results[str(hour)] for hour in HOURS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wider-budgets", action="store_true", help="Also use fixed 5%% and 10%% anchor budgets.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    name = "cutoff_transfer_wider_budgets.json" if args.wider_budgets else "cutoff_transfer.json"
    output = args.output or Path(__file__).with_name(name)
    keys = ("training_cutoff_hours", "anchor_replay", "cutoff_results")
    check_output(output, keys)
    result = run(wider_budgets=args.wider_budgets)
    check_output(output, keys)
    write_json(output, result)
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
