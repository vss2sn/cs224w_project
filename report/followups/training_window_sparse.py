"""Replay the under-ten-rating queue and ablate rater rows opened by the longer window."""

import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from community_notes_early_graph_triage.data.identity import file_digest, read_record
from community_notes_early_graph_triage.metrics import _k_for, tie_capture, write_json
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.study.archive_map import SEEDS
from community_notes_early_graph_triage.study.october import _october_head

from september_followups import check_output
from training_window_transfer import (
    CODE_ROOT, DATES, MONTHS, POSITIVE, RELATIONS, features_and_operators,
    graph_score, metrics, operators, read_training, snapshot_dir, test_inputs,
)


def shortlist_weights(scores, label, slots):
    capture = tie_capture(scores, label, slots)
    boundary = capture["boundary_score"]
    weights = (scores > boundary).astype(float)
    weights[scores == boundary] = capture["slots_from_tie"] / capture["n_tied"]
    np.testing.assert_allclose(weights[label].sum(), capture["positives_expected"], atol=1e-9)
    return weights


def seed_summary(values):
    return {"by_seed": values, "mean": mean(values), "sample_sd": stdev(values)}


def shortlist_result(label, outcome, keep, scores, groups):
    label = label[keep]
    slots_by_budget = {pct: _k_for(len(label), pct / 100) for pct in (1, 5, 10)}
    results = {}
    for pct, slots in slots_by_budget.items():
        weights = {name: [shortlist_weights(score[keep], label, slots) for score in values]
                   for name, values in scores.items()}
        captures = {name: [float(w[label].sum()) for w in values] for name, values in weights.items()}
        enabled, disabled = weights["G2_march"], weights["G2_march_masked"]
        change = np.asarray(enabled) - np.asarray(disabled)
        added, removed = np.maximum(change, 0), np.maximum(-change, 0)
        np.testing.assert_allclose(added.sum(axis=1), removed.sum(axis=1), atol=1e-8)
        add_helpful, remove_helpful = added[:, label].sum(axis=1), removed[:, label].sum(axis=1)
        net = np.asarray(captures["G2_march"]) - np.asarray(captures["G2_march_masked"])
        np.testing.assert_allclose(add_helpful - remove_helpful, net, atol=1e-8)
        by_outcome = {str(value): {"added_slots": float(added[:, outcome[keep] == value].sum(axis=1).mean()),
                                   "removed_slots": float(removed[:, outcome[keep] == value].sum(axis=1).mean())}
                      for value in np.unique(outcome[keep])}
        results[str(pct)] = {
            "slots": slots,
            "captures": {name: seed_summary(values) for name, values in captures.items()},
            "longer_training_delta": seed_summary((np.asarray(captures["G2_march"]) - captures["G2_july"]).tolist()),
            "additional_rater_delta": seed_summary(net.tolist()),
            "shared_default_delta": seed_summary((np.asarray(captures["G2_march_prior"]) - captures["G2_march"]).tolist()),
            "mean_reallocated_slots": float(added.sum(axis=1).mean()),
            "mean_added_helpful": float(add_helpful.mean()),
            "mean_removed_helpful": float(remove_helpful.mean()),
            "by_outcome": by_outcome,
            "capture_delta_by_group": {name: float(change[:, label & mask[keep]].sum(axis=1).mean())
                                       for name, mask in groups.items()},
        }
    return {"notes": len(label), "positives": int(label.sum()), "budgets": results}


def budget_diagnostics(pool, count, new_counts, label, helpful_72, observable, window_scores):
    short, long = (window_scores[name] for name in DATES)
    scores = {"G2_july": short["G2"], "G2_march": long["G2"], "H2_march": long["H2"],
              "G2_march_masked": long["G2_without_newly_supported_raters"], "G2_march_prior": long["G2_learned_prior"]}
    touched = new_counts > 0
    adjustment = np.asarray(scores["G2_march"]) - np.asarray(scores["G2_march_masked"])
    np.testing.assert_allclose(adjustment[:, ~touched], 0, atol=1e-7)
    bins = {"0–9 ratings": count < 10, "10–19 ratings": (count >= 10) & (count < 20),
            "20–49 ratings": (count >= 20) & (count < 50), "50+ ratings": count >= 50}
    groups = {**bins, "at least one additional rater": touched, "no additional rater": ~touched}
    cohort = {}
    for name, group in bins.items():
        local = group & touched
        positive, other = adjustment[:, local & label], adjustment[:, local & ~label]
        cohort[name] = {"notes": int(group.sum()), "affected_notes": int(local.sum()),
                        "affected_positives": int((local & label).sum()),
                        "unaffected_positives": int((group & ~touched & label).sum()),
                        "affected_fraction_of_ratings": float(new_counts[group].sum() / count[group].sum()),
                        "fraction_of_positive_scores_raised": float((positive > 0).mean()),
                        "fraction_of_other_scores_raised": float((other > 0).mean())}
    outcomes = pool["outcome"].to_numpy()
    return {
        "full_queue": shortlist_result(label, outcomes, np.ones(len(pool), dtype=bool), scores, groups),
        "sparse_queue": shortlist_result(label, outcomes, count < 10, scores, groups),
        "full_queue_first_helpful_by_72h": shortlist_result(helpful_72, helpful_72, observable, scores, groups),
        "affected_cohorts": cohort,
    }


def score_sparse(month, vocabulary, degrees, sources, windows, *, budgets=False):
    analysis_dir = Path(__file__).parent
    cache_dir = CODE_ROOT.parent / "data" / "training_window_followup"
    report = read_record(analysis_dir / f"training_window_{month}.json")
    cold = read_record(analysis_dir / f"cold_start_{month}.json")
    signature = report["checkpoint_run_signature"]
    if sources != report["source_graphs"] or signature != cold["training_checkpoints"]:
        raise ValueError("the sparse replay requires the original training graphs and checkpoints")
    ratings = (snapshot_dir() / "ratings_pre_cutoff_48h.parquet" if month == "october"
               else cache_dir / "november_ratings_12h.parquet")
    if file_digest(ratings) != report["holdout_ratings_sha256"] or cold["ratings_sha256"] != report["holdout_ratings_sha256"]:
        raise ValueError("the sparse replay requires the original holdout ratings")

    pool, features, raters, note, relation, count, helpful_72, observable = test_inputs(month, ratings)
    label = pool["outcome"].eq(POSITIVE).to_numpy()
    mapped = vocabulary.get_indexer(raters)
    mapped[mapped < 0] = len(vocabulary)
    sparse = count < 10
    all_notes = np.ones(len(pool), dtype=bool)
    results, window_scores = {}, {}
    for window, (fit, trained) in windows.items():
        fit, trained = np.append(fit, 0), np.append(trained, False)
        unseen = degrees[window].reindex(raters, fill_value=0).to_numpy() == 0
        ops = operators(mapped, note, relation, count, fit, trained)
        new_rating_counts = np.column_stack([
            np.bincount(note[(relation == i) & unseen], minlength=len(pool)) for i in range(len(RELATIONS))
        ])
        touched = new_rating_counts.sum(axis=1) > 0
        normalizer = np.sqrt(np.maximum(count, 1)).astype(np.float32)
        new_rating_counts = torch.from_numpy(new_rating_counts.astype(np.float32) / normalizer[:, None])
        scores = {"G2": [], "H2": []}
        if window == "march_september":
            scores["G2_learned_prior"] = []
            scores["G2_without_newly_supported_raters"] = []
            short_support = np.append(windows["july_september"][1], False)
            restricted_ops = operators(mapped, note, relation, count, fit, short_support)
            added_rater = trained[mapped] & ~short_support[mapped]
            new_counts = np.bincount(note[added_rater], minlength=len(pool))
        with torch.inference_mode():
            for seed, fit_report in zip(SEEDS, cold["fits"], strict=True):
                if fit_report["seed"] != seed:
                    raise ValueError("cold-start vectors are out of seed order")
                g = torch.load(cache_dir / signature / f"{window}_G2_{seed}.pt", weights_only=True)["state_dict"]
                weights = g["rater.weight"]
                g["rater.weight"] = torch.cat((weights, weights.new_zeros(1, weights.shape[1])), dim=0)
                model = TypedEncoder(len(fit), mlp_depth=2).eval()
                model.load_state_dict(g)
                h = torch.load(cache_dir / signature / f"{window}_H2_{seed}.pt", weights_only=True)["state_dict"]
                scores["G2"].append(graph_score(model, features, ops).numpy())
                scores["H2"].append(_october_head(h, mlp_depth=2).eval().mlp(features).squeeze(-1).sigmoid().numpy())
                if window == "march_september":
                    vector = torch.tensor(fit_report["vector"], dtype=weights.dtype)
                    prior = (new_rating_counts @ model.alpha)[:, None] * vector
                    scores["G2_learned_prior"].append(graph_score(model, features, ops, prior).numpy())
                    scores["G2_without_newly_supported_raters"].append(graph_score(model, features, restricted_ops).numpy())
        original = report["window_results"][window]["snapshot_helpful"]["methods"]
        replay = metrics(label, all_notes, scores)["methods"]
        for name in ("G2", "H2"):
            if replay[name]["captures"] != original[name]["captures"]:
                raise ValueError(f"{month} {window} {name} replay differs from the full-queue report")
        if window == "march_september" and replay["G2_learned_prior"] != cold["full_queue"]["methods"]["G2_learned_prior"]:
            raise ValueError(f"{month} learned prior replay differs from the full-queue report")
        results[window] = {
            "trained_rater_rating_fraction": float(trained[mapped[sparse[note]]].mean()),
            "snapshot_helpful": metrics(label, sparse, scores),
            "first_helpful_by_hour_72": metrics(helpful_72, sparse & observable, scores),
            "any_unseen_rater": metrics(label, sparse & touched, scores),
        }
        if window == "march_september":
            results[window]["full_queue_rater_ablation"] = {
                name: replay[name] for name in ("G2", "G2_without_newly_supported_raters")
            }
        window_scores[window] = scores
    if budgets:
        return {"month": month, "checkpoint_run_signature": signature, "holdout_ratings_sha256": file_digest(ratings),
                **budget_diagnostics(pool, count, new_counts, label, helpful_72, observable, window_scores)}
    return {"month": month, "exclusive_rating_limit": 10, "checkpoint_run_signature": signature,
            "holdout_ratings_sha256": report["holdout_ratings_sha256"], "window_results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", action="store_true", help="write the shortlist diagnostics separately")
    args = parser.parse_args()
    notes, edges, vocabulary, degrees, sources = read_training()
    windows = {name: features_and_operators(notes, edges, vocabulary, degrees[name], start)[-2:]
               for name, start in DATES.items()}
    for month in MONTHS:
        suffix = "budgets" if args.budgets else "sparse"
        output = Path(__file__).with_name(f"training_window_{month}_{suffix}.json")
        keys = ("month", "full_queue", "sparse_queue") if args.budgets else ("month", "window_results")
        check_output(output, keys)
        write_json(output, score_sparse(month, vocabulary, degrees, sources, windows, budgets=args.budgets))
        print(f"Wrote {output}", flush=True)
