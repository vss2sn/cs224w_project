"""December rank-k, QS-MF, and ordinal experiments."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from community_notes_early_graph_triage.data.graph_files import (
    holdout_frame as _holdout_frame, load_cutoff as _load, rating_edges as _edges,
)
from community_notes_early_graph_triage.data.identity import file_digest, write_record
from community_notes_early_graph_triage.data.score_files import load_aligned_scores
from community_notes_early_graph_triage.metrics import (
    SCORER_STATUS, evaluate_by_stratum, evaluate_scores, outcome_targets, rating_count_bin,
)
from community_notes_early_graph_triage.models.factors import align_factors
from community_notes_early_graph_triage.models.ordinal_model import fit_ordinal, heldout_mean_loglik
from community_notes_early_graph_triage.models.qsmf import fit_qsmf, solve_notes
from community_notes_early_graph_triage.models.rankk import fit_factors_indexed, solve_note_terms
from community_notes_early_graph_triage.paths import graph_dir as _data, ms as _ms, result_dir as _out
from community_notes_early_graph_triage.study.artifacts import (
    activate_run, completed_result, publish_scored_result, replace_report, scored_result, write_run_summary,
)
from community_notes_early_graph_triage.study.baseline_runs import ensure_saved_score_bins
from community_notes_early_graph_triage.study.runtime import FACTOR_LIMIT_S, peak_memory, record_timing_stop, summarize_seeds
from community_notes_early_graph_triage.study.signatures import graph_signature, run_signature


def _split(n_rows: int, seed: int) -> np.ndarray:
    chosen = np.random.default_rng(seed).random(n_rows) < 0.1
    if n_rows and bool(chosen.all()):
        chosen = chosen.copy()
        chosen[0] = False
    return chosen


def _compact(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, inverse = np.unique(ids, return_inverse=True)
    return uniq.astype(np.int64), inverse.astype(np.int64)


def _rmse_indexed(u, n, values, fit, rater_of, note_of) -> tuple[float, int, int]:
    rc = rater_of[u]
    nc = note_of[n]
    known_u = rc >= 0
    known_n = nc >= 0
    pred = np.full(len(values), fit["mu"], dtype=np.float64)
    both = known_u & known_n
    pred[known_u] += fit["i_u"][rc[known_u]]
    pred[known_n] += fit["i_n"][nc[known_n]]
    if np.any(both):
        pred[both] += np.sum(fit["f_u"][rc[both]] * fit["f_n"][nc[both]], axis=1)
    return float(np.sqrt(np.mean((values - pred) ** 2))), int((~known_u).sum()), int((~known_n).sum())


def solve_factor_queue(edge_u, edge_n, edge_v, holdout_notes, rater_of, fit) -> tuple[np.ndarray, np.ndarray]:
    """Frozen-rater intercept and factors for holdout notes, in holdout order."""
    if len(edge_u) == 0:
        k = int(fit["f_u"].shape[1])
        return np.zeros(len(holdout_notes)), np.zeros((len(holdout_notes), k))
    note_pos = np.full(int(max(holdout_notes.max(), edge_n.max())) + 1, -1, dtype=np.int64)
    note_pos[holdout_notes] = np.arange(len(holdout_notes))
    keep = note_pos[edge_n] >= 0
    if not np.any(keep):
        k = int(fit["f_u"].shape[1])
        return np.zeros(len(holdout_notes)), np.zeros((len(holdout_notes), k))
    frame = pd.DataFrame(
        {
            "rater_id": rater_of[edge_u[keep]].astype(str),
            "note_id": note_pos[edge_n[keep]].astype(str),
            "helpfulness": np.where(edge_v[keep] == 1.0, "HELPFUL", np.where(edge_v[keep] == 0.5, "SOMEWHAT_HELPFUL", "NOT_HELPFUL")),
        }
    )
    # solve_note_terms keys raters by the fit's rater id strings. Build that fit view.
    view = dict(fit)
    view["rater_ids"] = [str(i) for i in range(len(fit["i_u"]))]
    view["note_ids"] = []
    wanted = pd.Series([str(i) for i in range(len(holdout_notes))])
    # Raters absent from the fit are already -1 and become the string "-1", which is not a fit id.
    return solve_note_terms(frame, view, wanted)


def run_factors(window: str, cutoff: int, holdout_day: str, seeds: range = range(5), extras: bool = False) -> None:
    data_dir = _data(window, cutoff)
    out = _out(window, cutoff)
    data, note_ids, pool = _load(data_dir)
    note_ids = [str(note_id) for note_id in note_ids]
    rater_ids = pd.read_parquet(data_dir / "rater_id_map.parquet")["rater_id"].astype(str).tolist()
    u, n, values = _edges(data)
    created = data["note"].created_ms.cpu().numpy()
    holdout_ms = _ms(holdout_day)
    train_idx = np.flatnonzero(created[n] < holdout_ms)
    holdout = _holdout_frame(pool)
    index = {note_id: i for i, note_id in enumerate(note_ids)}
    holdout_notes = np.array([index[note_id] for note_id in holdout["note_id"]], dtype=np.int64)
    y_positive, y_labeled, hours = outcome_targets(holdout)
    print(f"factors {window} cutoff {cutoff} train edges {len(train_idx)} holdout notes {len(holdout)}", flush=True)
    ranks = (1, 2, 3) if extras else (1, 2)
    graph = graph_signature(data_dir)
    methods = [*(f"rank{k}" for k in ranks), "rank2_spread"]
    if extras:
        methods.extend(("qsmf", "ordinal"))
    signatures = {name: run_signature(graph, name, holdout_day=holdout_day) for name in methods}
    for name in methods:
        activate_run(out / name, signatures[name])
    rank_rmse = {k: [] for k in ranks}
    stopped = {k: False for k in ranks}
    stopped["qsmf"] = False
    stopped["ordinal"] = False
    bin_cache: dict = {}
    early = data["note"].x[:, 0].detach().cpu().numpy()
    holdout_counts = np.array([early[index[note_id]] for note_id in holdout["note_id"]], dtype=np.float64)
    holdout_strata = rating_count_bin(holdout_counts)
    for seed in seeds:
        chosen = _split(len(train_idx), seed)
        fit_idx = train_idx[~chosen]
        held_idx = train_idx[chosen]
        rater_graph, rater_c = _compact(u[fit_idx])
        note_graph, note_c = _compact(n[fit_idx])
        rater_of = np.full(int(data["rater"].num_nodes), -1, dtype=np.int64)
        note_of = np.full(int(data["note"].num_nodes), -1, dtype=np.int64)
        rater_of[rater_graph] = np.arange(len(rater_graph))
        note_of[note_graph] = np.arange(len(note_graph))
        fitted = {}
        for k in ranks:
            if stopped[k]:
                rank_rmse[k].append(None)
                continue
            destination = out / f"rank{k}" / f"seed_{seed}.json"
            npz_path = out / f"rank{k}" / f"seed_{seed}_factors.npz"
            signature = signatures[f"rank{k}"]
            report = scored_result(destination, npz_path, signature=signature)
            if report is not None:
                rank_rmse[k].append(report["fit_check"]["rmse_held_out"])
                with np.load(npz_path) as blob:
                    fitted[k] = {key: blob[key].copy() for key in blob.files}
                fitted[k]["mu"] = float(np.asarray(fitted[k]["mu"]).reshape(-1)[0])
                if k < 3:
                    ensure_saved_score_bins(destination, destination.with_suffix(".parquet"), "holdout_by_rating_count", window, cutoff, bin_cache)
                if k == 2 and report["wall_seconds"] <= FACTOR_LIMIT_S:
                    spread_path = out / "rank2_spread" / f"seed_{seed}.json"
                    spread_run = dict(signature=signatures["rank2_spread"], graph=graph, dependency=file_digest(npz_path))
                    if scored_result(spread_path, signature=spread_run["signature"], dependency=spread_run["dependency"]) is None:
                        cached_raters = fitted[k]["rater_graph"]
                        cached_rater_of = np.full_like(rater_of, -1)
                        cached_rater_of[cached_raters] = np.arange(len(cached_raters))
                        _score_rank2_spread(
                            spread_path, seed, fitted[k], cached_rater_of, u, n, holdout_notes, holdout,
                            y_positive, y_labeled, hours, **spread_run,
                        )
                print(f"rank{k} seed {seed} kept", flush=True)
                continue
            started = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            fit = fit_factors_indexed(
                rater_c, note_c, values[fit_idx], len(rater_graph), len(note_graph), k, seed, max_epochs=50, stop=True
            )
            wall = time.perf_counter() - started
            rmse, unseen_r, unseen_n = _rmse_indexed(u[held_idx], n[held_idx], values[held_idx], fit, rater_of, note_of)
            intercept, _factors = solve_factor_queue(u, n, values, holdout_notes, rater_of, fit)
            payload = {
                "interpretation": (
                    "Rank-k minimizes half the residual sum of squares plus the intercept and factor penalties. "
                    "The queue score is the frozen-rater note intercept. " + SCORER_STATUS
                ),
                "n_factors": k,
                "seed": seed,
                "epochs": fit["epochs"],
                "objective": fit["objective"],
                "wall_seconds": wall,
                **peak_memory(),
                "fit_check": {"rmse_held_out": rmse, "n_held_out": int(len(held_idx)), "n_train": int(len(fit_idx)), "n_unseen_rater_edges": unseen_r, "n_unseen_note_edges": unseen_n},
                "scores_the_queue": k < 3,
            }
            if k < 3:
                payload["holdout"] = evaluate_scores(y_positive, y_labeled, intercept, hours, note_ids=holdout["note_id"].to_numpy())
                payload["holdout_by_rating_count"] = evaluate_by_stratum(
                    y_positive,
                    y_labeled,
                    intercept,
                    hours,
                    holdout_strata,
                    note_ids=holdout["note_id"].to_numpy(),
                )
            factors = dict(
                mu=np.array([fit["mu"]]),
                i_u=fit["i_u"],
                f_u=fit["f_u"],
                i_n=fit["i_n"],
                f_n=fit["f_n"],
                n_train=fit["n_train"],
                rater_graph=rater_graph,
                note_graph=note_graph,
            )
            publish_scored_result(
                destination, payload, holdout["note_id"], intercept,
                (npz_path, lambda path: np.savez_compressed(path, **factors)),
                signature=signature, graph=graph,
            )
            fitted[k] = fit
            fitted[k]["rater_graph"] = rater_graph
            rank_rmse[k].append(rmse)
            print(f"rank{k} seed {seed} rmse {rmse:.4f} epochs {fit['epochs']} wall {wall:.1f}s", flush=True)
            if wall > FACTOR_LIMIT_S:
                record_timing_stop(f"{window}/cutoff_{cutoff}/rank{k}", seed, wall, FACTOR_LIMIT_S, "later seeds of this rank are not started")
                stopped[k] = True
            if k == 2 and not stopped[2]:
                _score_rank2_spread(
                    out / "rank2_spread" / f"seed_{seed}.json", seed, fit, rater_of, u, n, holdout_notes, holdout,
                    y_positive, y_labeled, hours,
                    signature=signatures["rank2_spread"], graph=graph, dependency=file_digest(npz_path),
                )
        if extras and 1 in fitted:
            dependency = file_digest(out / "rank1" / f"seed_{seed}_factors.npz")
        if extras and 1 in fitted and not stopped["qsmf"]:
            _run_qsmf(out, seed, fitted[1], rater_c, note_c, values[fit_idx], u, n, values, holdout_notes, rater_of, holdout, y_positive, y_labeled, hours, stopped, signature=signatures["qsmf"], graph=graph, dependency=dependency)
        if extras and 1 in fitted and not stopped["ordinal"]:
            _run_ordinal(out, seed, fitted[1], rater_c, note_c, values[fit_idx], u[held_idx], n[held_idx], values[held_idx], rater_of, note_of, stopped, signature=signatures["ordinal"], graph=graph, dependency=dependency)
        del fitted
    for k in ranks:
        values_k = rank_rmse[k]
        present = [value for value in values_k if value is not None]
        summary = summarize_seeds(present, metric="rmse_held_out", n_factors=k)
        summary["fit_complete"] = summary.get("status") == "done"
        if k == 3 and len(rank_rmse[2]) == 5 and all(v is not None for v in rank_rmse[2]) and len(present) == 5:
            base = np.asarray(rank_rmse[2], dtype=float)
            summary["queue_ranking"] = bool(base.mean() - np.mean(present) > base.std(ddof=1))
            summary["queue_ranking_rule"] = (
                "true only when rank-3 held-out RMSE is lower than rank 2 by more than rank 2's seed standard deviation"
            )
        elif k == 3:
            summary["queue_ranking"] = False
            summary["queue_ranking_rule"] = (
                "true only when rank-3 held-out RMSE is lower than rank 2 by more than rank 2's seed standard deviation"
            )
        else:
            summary["queue_ranking"] = bool(summary["fit_complete"])
            summary["queue_ranking_rule"] = (
                "true when the five seeds finish and this rank scores the queue; it is not an RMSE comparison against another rank"
            )
        if k == 3:
            for seed in seeds:
                destination = out / "rank3" / f"seed_{seed}.json"
                _set_rank3_queue_metrics(
                    destination, signatures["rank3"], summary["queue_ranking"], holdout["note_id"],
                    y_positive, y_labeled, hours, holdout_strata,
                )
        name = f"rank{k}"
        write_run_summary(out / name, summary, signatures[name])


def _set_rank3_queue_metrics(path, signature, enabled, note_ids, y_positive, y_labeled, hours, strata):
    factors = path.with_name(path.stem + "_factors.npz")
    report = scored_result(path, factors, signature=signature)
    if report is None:
        return
    if enabled:
        if report.get("scores_the_queue") and "holdout" in report and "holdout_by_rating_count" in report:
            return
        scores = load_aligned_scores(path.with_suffix(".parquet"), note_ids)
        updated = {
            **report,
            "scores_the_queue": True,
            "holdout": evaluate_scores(y_positive, y_labeled, scores, hours, note_ids=note_ids.to_numpy()),
            "holdout_by_rating_count": evaluate_by_stratum(
                y_positive, y_labeled, scores, hours, strata, note_ids=note_ids.to_numpy(),
            ),
        }
    else:
        if not report.get("scores_the_queue"):
            return
        updated = {**report, "scores_the_queue": False}
        updated.pop("holdout", None)
        updated.pop("holdout_by_rating_count", None)
    if not replace_report(path, report, updated):
        raise RuntimeError(f"rank-3 report changed during queue evaluation: {path}")


def _score_rank2_spread(path, seed, fit, rater_of, u, n, holdout_notes, holdout, y_positive, y_labeled, hours, **artifact) -> None:
    aligned = align_factors(fit["f_u"], fit["n_train"])
    spread = _spread(u, n, holdout_notes, rater_of, aligned[:, 0])
    # Both the normal fit and a resumed fit publish the same seed payload.
    publish_scored_result(
        path,
        {
            "interpretation": "Population standard deviation of aligned column 1. " + SCORER_STATUS,
            "seed": seed,
            "holdout": evaluate_scores(y_positive, y_labeled, spread, hours, note_ids=holdout["note_id"].to_numpy()),
        },
        holdout["note_id"], spread, **artifact,
    )


def _spread(u, n, holdout_notes, rater_of, aligned_f1) -> np.ndarray:
    note_pos = np.full(int(max(holdout_notes.max(), n.max())) + 1, -1, dtype=np.int64)
    note_pos[holdout_notes] = np.arange(len(holdout_notes))
    keep = note_pos[n] >= 0
    rc = rater_of[u[keep]]
    known = rc >= 0
    frame = pd.DataFrame({"note": note_pos[n[keep]][known], "value": aligned_f1[rc[known]]})
    out = np.zeros(len(holdout_notes), dtype=np.float64)
    if len(frame) == 0:
        return out
    for note, chunk in frame.groupby("note", sort=False):
        if len(chunk) >= 2:
            out[int(note)] = float(chunk["value"].to_numpy().std(ddof=0))
    return out


def _run_qsmf(out, seed, rank1, rater_c, note_c, fit_values, u, n, values, holdout_notes, rater_of, holdout, y_positive, y_labeled, hours, stopped, *, signature, graph, dependency) -> None:
    destination = out / "qsmf" / f"seed_{seed}.json"
    parameters_path = destination.with_name(f"seed_{seed}_params.npz")
    if scored_result(destination, parameters_path, signature=signature, dependency=dependency) is not None:
        print(f"qsmf seed {seed} kept", flush=True)
        return
    started = time.perf_counter()
    # fit_qsmf reads f_u[:, 0]. The indexed rank-1 fit already stores that shape.
    try:
        trained = fit_qsmf(rank1, rater_c, note_c, fit_values, deadline_s=FACTOR_LIMIT_S)
    except TimeoutError:
        wall = time.perf_counter() - started
        record_timing_stop("qsmf", seed, wall, FACTOR_LIMIT_S, "one QS-MF seed did not finish inside the factor reference limit")
        stopped["qsmf"] = True
        return
    wall = time.perf_counter() - started
    note_pos = np.full(int(max(n.max(), holdout_notes.max())) + 1, -1, dtype=np.int64)
    note_pos[holdout_notes] = np.arange(len(holdout_notes))
    keep = note_pos[n] >= 0
    beta = solve_notes(note_pos[n[keep]], rater_of[u[keep]], values[keep], trained, len(holdout_notes))
    payload = {
        "interpretation": (
            "QS-MF optimizes the averaged block-normalized objective in the training procedure of "
            "Goyal, Arora, and Goel, arXiv:2604.11224v1 equation (19). It is not a reproduction of summed equation (9). "
            "The queue score is beta. " + SCORER_STATUS
        ),
        "seed": seed,
        "epochs": trained["epochs"],
        "objective": trained["objective"],
        "wall_seconds": wall,
        **peak_memory(),
        "holdout": evaluate_scores(y_positive, y_labeled, beta, hours, note_ids=holdout["note_id"].to_numpy()),
    }
    parameters = dict(
        mu=np.array([trained["mu"]]),
        alpha=trained["alpha"],
        rho=trained["rho"],
        gamma=trained["gamma"],
        n_edges=np.array([trained["n_edges"]]),
        n_notes=np.array([trained["n_notes"]]),
        rater_graph=np.asarray(rank1["rater_graph"]),
    )
    publish_scored_result(
        destination, payload, holdout["note_id"], beta,
        (parameters_path, lambda path: np.savez_compressed(path, **parameters)),
        signature=signature, graph=graph, dependency=dependency,
    )
    print(f"qsmf seed {seed} recall@1% {payload['holdout']['at_frac']['0.01']['recall']} wall {wall:.1f}s", flush=True)
    if wall > FACTOR_LIMIT_S:
        record_timing_stop("qsmf", seed, wall, FACTOR_LIMIT_S, "later QS-MF seeds are not started")
        stopped["qsmf"] = True


def _run_ordinal(out, seed, rank1, rater_c, note_c, fit_values, held_u, held_n, held_values, rater_of, note_of, stopped, *, signature, graph, dependency) -> None:
    destination = out / "ordinal" / f"seed_{seed}.json"
    if completed_result(destination, signature=signature, dependency=dependency) is not None:
        print(f"ordinal seed {seed} kept", flush=True)
        return
    y = np.where(fit_values == 0.0, 0, np.where(fit_values == 0.5, 1, 2)).astype(np.int64)
    started = time.perf_counter()
    try:
        fitted = fit_ordinal(rank1, rater_c, note_c, y, deadline_s=FACTOR_LIMIT_S)
    except TimeoutError:
        fitted = None
    wall = time.perf_counter() - started
    if fitted is None or wall > FACTOR_LIMIT_S and not fitted["success"]:
        record_timing_stop("ordinal", seed, wall, FACTOR_LIMIT_S, "ordinal did not finish inside the factor reference limit")
        stopped["ordinal"] = True
        if fitted is None:
            return
    rc = rater_of[held_u]
    nc = note_of[held_n]
    y_held = np.where(held_values == 0.0, 0, np.where(held_values == 0.5, 1, 2)).astype(np.int64)
    mean_ll, unseen_r, unseen_n = heldout_mean_loglik(
        fitted["theta"], np.clip(rc, 0, None), np.clip(nc, 0, None), y_held, fitted["n_raters"], fitted["n_notes"], rc >= 0, nc >= 0
    )
    payload = {key: value for key, value in fitted.items() if key != "theta"}
    payload.update(
        {
            "seed": seed,
            "wall_seconds": wall,
            "heldout_mean_loglik": mean_ll,
            "n_unseen_rater_edges": unseen_r,
            "n_unseen_note_edges": unseen_n,
            "ranks_queue": False,
            **peak_memory(),
        }
    )
    write_record(destination, {**payload, "run_signature": signature, "graph_signature": graph, "dependency_signature": dependency})
    print(f"ordinal seed {seed} {payload['termination_class']} wall {wall:.1f}s", flush=True)
    if wall > FACTOR_LIMIT_S:
        record_timing_stop("ordinal", seed, wall, FACTOR_LIMIT_S, "later ordinal seeds are not started")
        stopped["ordinal"] = True
