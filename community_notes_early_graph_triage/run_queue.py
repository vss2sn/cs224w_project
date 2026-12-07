"""December study runner.

Writes under RESULTS_ROOT and reads graphs under DATA_ROOT. It does not write
the milestone tree. Existing seed JSON files are kept, so a rerun continues.
A family whose first finished seed exceeds about ten times the reference
timing does not start later seeds.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from community_notes_early_graph_triage.baselines import mean_helpfulness_scores, newest_first_scores, rating_count_scores
from community_notes_early_graph_triage.config import HOUR_MS, TAG_COLUMNS, data_root, results_root
from community_notes_early_graph_triage.early_features import coded_helpfulness
from community_notes_early_graph_triage.encoder import TypedEncoder
from community_notes_early_graph_triage.factors import align_factors, camp_labels, coverage_values, factor_spread
from community_notes_early_graph_triage.fit import _load, _prepare, choose_batch_size, fit_steps, score_holdout
from community_notes_early_graph_triage.heads import CountMeanHead, ExtraFeatures
from community_notes_early_graph_triage.matched import kept_groups, method_group_stats, pooled, size_weighted
from community_notes_early_graph_triage.metrics import (
    SCORER_STATUS,
    code_provenance,
    evaluate_by_stratum,
    evaluate_scores,
    outcome_targets,
    rating_count_bin,
    write_json,
)
from community_notes_early_graph_triage.ordinal_model import fit_ordinal, heldout_mean_loglik
from community_notes_early_graph_triage.qsmf import fit_qsmf, solve_notes
from community_notes_early_graph_triage.rankk import fit_factors_indexed, grouped_ridge, solve_note_terms
from community_notes_early_graph_triage.relational import RelationalEncoder

NEURAL_LIMIT_S = 13.7 * 10
FACTOR_LIMIT_S = 30.1 * 10
REL_VALUE = {"helpful": 1.0, "somewhat_helpful": 0.5, "not_helpful": 0.0}


def _ms(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").value // 10**6)


def _data(window: str, cutoff: int) -> Path:
    return data_root() / "communitynotes" / "2026-12-05" / window / f"cutoff_{cutoff}"


def _out(window: str, cutoff: int) -> Path:
    return results_root() / window / f"cutoff_{cutoff}"


def _five(values: list[float], **extra) -> dict:
    arr = np.asarray(values, dtype=float)
    payload = {"values": [None if v is None else float(v) for v in values], **extra}
    if len(values) == 5 and all(v is not None for v in values):
        payload.update(
            {
                "status": "done",
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }
        )
    elif len(values) == 0:
        payload["status"] = "not run"
    else:
        payload["status"] = "incomplete"
    return payload


def _recall(report: dict) -> float:
    return float(report["holdout"]["at_frac"]["0.01"]["recall"])


def _peak() -> dict:
    gpu = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    return {"peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), "peak_gpu_bytes": gpu}


def _timing_stop(family: str, seed: int, wall: float, limit: float, projection: str) -> None:
    path = results_root() / "timing.json"
    current = json.loads(path.read_text()) if path.exists() else {"stops": []}
    current["stops"].append(
        {
            "family": family,
            "seed": seed,
            "wall_seconds": wall,
            "limit_seconds": limit,
            "projection": projection,
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    write_json(path, current)
    print(f"timing stop {family} seed {seed} wall {wall:.1f}s limit {limit:.1f}s", flush=True)


def _edges(data) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    us, ns, vs = [], [], []
    for relation, value in REL_VALUE.items():
        edge_index = data["rater", relation, "note"].edge_index.cpu().numpy()
        if edge_index.size == 0:
            continue
        us.append(edge_index[0].astype(np.int64))
        ns.append(edge_index[1].astype(np.int64))
        vs.append(np.full(edge_index.shape[1], value, dtype=np.float64))
    if not us:
        empty = np.array([], dtype=np.int64)
        return empty, empty, np.array([], dtype=np.float64)
    return np.concatenate(us), np.concatenate(ns), np.concatenate(vs)


def _split(n_rows: int, seed: int) -> np.ndarray:
    chosen = np.random.default_rng(seed).random(n_rows) < 0.1
    if n_rows and bool(chosen.all()):
        chosen = chosen.copy()
        chosen[0] = False
    return chosen


def _holdout_frame(pool: pd.DataFrame) -> pd.DataFrame:
    return pool.loc[pool["split"] == "holdout"].reset_index(drop=True)


def _bin_context(window: str, cutoff: int, cache: dict) -> tuple[pd.DataFrame, dict[str, float]] | None:
    data_dir = _data(window, cutoff)
    if data_dir not in cache:
        graph_path = data_dir / "hetero_graph.pt"
        pool_path = data_dir / "pool.parquet"
        if not graph_path.exists() or not pool_path.exists():
            cache[data_dir] = None
        else:
            blob = torch.load(graph_path, weights_only=False)
            counts = blob["graph"]["note"].x[:, 0].detach().cpu().numpy()
            mapping = {str(note_id): float(counts[i]) for i, note_id in enumerate(blob["note_ids"])}
            cache[data_dir] = (_holdout_frame(pd.read_parquet(pool_path).assign(note_id=lambda frame: frame["note_id"].astype(str))), mapping)
    return cache[data_dir]


def _bins_from_scores(holdout: pd.DataFrame, score_path: Path, counts: dict[str, float]) -> dict | None:
    frame = pd.read_parquet(score_path)
    score_of = dict(zip(frame["note_id"].astype(str), frame["score"].astype(float)))
    ids = holdout["note_id"].astype(str).to_numpy()
    if any(note_id not in score_of or note_id not in counts for note_id in ids):
        return None
    scores = np.array([score_of[note_id] for note_id in ids], dtype=np.float64)
    early = np.array([counts[note_id] for note_id in ids], dtype=np.float64)
    y_positive, y_labeled, hours = outcome_targets(holdout)
    return evaluate_by_stratum(y_positive, y_labeled, scores, hours, rating_count_bin(early), note_ids=ids)


def _ensure_bins(path: Path, score_path: Path, key: str, window: str, cutoff: int, cache: dict) -> bool:
    """Add rating-count bins from a saved score file. Leave the stored recall block in place."""
    if not path.exists() or not score_path.exists():
        return False
    report = json.loads(path.read_text())
    if key in report:
        return False
    if key == "holdout_by_rating_count" and "holdout" not in report:
        return False
    context = _bin_context(window, cutoff, cache)
    if context is None:
        return False
    block = _bins_from_scores(context[0], score_path, context[1])
    if block is None:
        print(f"skip bins {path}", flush=True)
        return False
    report[key] = block
    write_json(path, report)
    print(f"bins {path}", flush=True)
    return True


def fill_saved_score_bins(root: Path | None = None) -> int:
    """Fill bins for count, mean, newest, rank 1, rank 2, and scored seed files."""
    root = results_root() if root is None else root
    cache: dict = {}
    updated = 0
    for path in sorted(root.glob("2026-*/cutoff_*/*/*.json")):
        if path.name == "summary.json":
            continue
        window = path.parents[2].name
        cutoff = int(path.parents[1].name.split("_")[1])
        if path.parent.name in ("count", "mean", "newest") and path.name == "metrics.json":
            key = "by_rating_count"
            scores = path.parent / "scores.parquet"
        elif path.name.startswith("seed_") and path.suffix == ".json" and path.parent.name not in ("rank3", "ordinal"):
            key = "holdout_by_rating_count"
            scores = path.with_suffix(".parquet")
        else:
            continue
        if _ensure_bins(path, scores, key, window, cutoff, cache):
            updated += 1
    return updated


def score_baselines(window: str, cutoff: int) -> None:
    data_dir = _data(window, cutoff)
    blob = torch.load(data_dir / "hetero_graph.pt", weights_only=False)
    pool = pd.read_parquet(data_dir / "pool.parquet")
    pool["note_id"] = pool["note_id"].astype(str)
    holdout = _holdout_frame(pool)
    index = {note_id: i for i, note_id in enumerate(blob["note_ids"])}
    rows = np.array([index[note_id] for note_id in holdout["note_id"]], dtype=np.int64)
    features = blob["graph"]["note"].x.numpy()
    count = features[rows, 0].astype(np.float64)
    mean = features[rows, 1].astype(np.float64)
    mean_score = np.where(count > 0, mean, -1.0)
    y_positive, y_labeled, hours = outcome_targets(holdout)
    note_ids = holdout["note_id"].to_numpy()
    out = _out(window, cutoff)
    strata = rating_count_bin(count)
    cache: dict = {}
    for name, scores in (
        ("count", rating_count_scores(count)),
        ("mean", mean_helpfulness_scores(mean_score)),
        ("newest", newest_first_scores(holdout["created_ms"].to_numpy())),
    ):
        destination = out / name
        destination.mkdir(parents=True, exist_ok=True)
        metrics_path = destination / "metrics.json"
        scores_path = destination / "scores.parquet"
        if metrics_path.exists() and scores_path.exists():
            _ensure_bins(metrics_path, scores_path, "by_rating_count", window, cutoff, cache)
            print(f"{window} cutoff {cutoff} {name} kept", flush=True)
            continue
        pd.DataFrame({"note_id": note_ids.astype(str), "score": scores}).to_parquet(scores_path, index=False)
        report = evaluate_scores(y_positive, y_labeled, scores, hours, note_ids=note_ids)
        report["interpretation"] = SCORER_STATUS
        report["by_rating_count"] = evaluate_by_stratum(
            y_positive, y_labeled, scores, hours, strata, note_ids=note_ids
        )
        write_json(metrics_path, report)
        print(f"{window} cutoff {cutoff} {name} recall@1% {report['at_frac']['0.01']['recall']}", flush=True)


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


def _solve_queue(edge_u, edge_n, edge_v, holdout_notes, rater_of, fit) -> tuple[np.ndarray, np.ndarray]:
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
            if destination.exists() and npz_path.exists():
                report = json.loads(destination.read_text())
                rank_rmse[k].append(report["fit_check"]["rmse_held_out"])
                with np.load(npz_path) as blob:
                    fitted[k] = {key: blob[key].copy() for key in blob.files}
                fitted[k]["mu"] = float(np.asarray(fitted[k]["mu"]).reshape(-1)[0])
                if k < 3:
                    _ensure_bins(destination, destination.with_suffix(".parquet"), "holdout_by_rating_count", window, cutoff, bin_cache)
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
            intercept, _factors = _solve_queue(u, n, values, holdout_notes, rater_of, fit)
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
                **_peak(),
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
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_json(destination, payload)
            pd.DataFrame({"note_id": holdout["note_id"].astype(str), "score": intercept}).to_parquet(destination.with_suffix(".parquet"), index=False)
            np.savez_compressed(
                npz_path,
                mu=np.array([fit["mu"]]),
                i_u=fit["i_u"],
                f_u=fit["f_u"],
                i_n=fit["i_n"],
                f_n=fit["f_n"],
                n_train=fit["n_train"],
                rater_graph=rater_graph,
                note_graph=note_graph,
            )
            fitted[k] = fit
            fitted[k]["rater_graph"] = rater_graph
            rank_rmse[k].append(rmse)
            print(f"rank{k} seed {seed} rmse {rmse:.4f} epochs {fit['epochs']} wall {wall:.1f}s", flush=True)
            if wall > FACTOR_LIMIT_S:
                _timing_stop(f"{window}/cutoff_{cutoff}/rank{k}", seed, wall, FACTOR_LIMIT_S, "later seeds of this rank are not started")
                stopped[k] = True
            if k == 2 and not stopped[2]:
                aligned = align_factors(fit["f_u"], fit["n_train"])
                spread = _spread(u, n, holdout_notes, rater_of, aligned[:, 0])
                spread_path = out / "rank2_spread" / f"seed_{seed}.json"
                spread_path.parent.mkdir(parents=True, exist_ok=True)
                write_json(
                    spread_path,
                    {
                        "interpretation": "Population standard deviation of aligned column 1. " + SCORER_STATUS,
                        "seed": seed,
                        "holdout": evaluate_scores(y_positive, y_labeled, spread, hours, note_ids=holdout["note_id"].to_numpy()),
                    },
                )
                pd.DataFrame({"note_id": holdout["note_id"].astype(str), "score": spread}).to_parquet(spread_path.with_suffix(".parquet"), index=False)
        if extras and 1 in fitted and not stopped["qsmf"]:
            _run_qsmf(out, seed, fitted[1], rater_c, note_c, values[fit_idx], u, n, values, holdout_notes, rater_of, holdout, y_positive, y_labeled, hours, stopped)
        if extras and 1 in fitted and not stopped["ordinal"]:
            _run_ordinal(out, seed, fitted[1], rater_c, note_c, values[fit_idx], u[held_idx], n[held_idx], values[held_idx], rater_of, note_of, stopped)
        del fitted
    for k in ranks:
        values_k = rank_rmse[k]
        present = [value for value in values_k if value is not None]
        summary = _five(present, metric="rmse_held_out", n_factors=k)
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
        write_json(out / f"rank{k}" / "summary.json", summary)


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


def _run_qsmf(out, seed, rank1, rater_c, note_c, fit_values, u, n, values, holdout_notes, rater_of, holdout, y_positive, y_labeled, hours, stopped) -> None:
    destination = out / "qsmf" / f"seed_{seed}.json"
    if destination.exists():
        print(f"qsmf seed {seed} kept", flush=True)
        return
    started = time.perf_counter()
    # fit_qsmf reads f_u[:, 0]. The indexed rank-1 fit already stores that shape.
    try:
        trained = fit_qsmf(rank1, rater_c, note_c, fit_values, deadline_s=FACTOR_LIMIT_S)
    except TimeoutError:
        wall = time.perf_counter() - started
        _timing_stop("qsmf", seed, wall, FACTOR_LIMIT_S, "one QS-MF seed did not finish inside the factor reference limit")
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
        **_peak(),
        "holdout": evaluate_scores(y_positive, y_labeled, beta, hours, note_ids=holdout["note_id"].to_numpy()),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, payload)
    pd.DataFrame({"note_id": holdout["note_id"].astype(str), "score": beta}).to_parquet(destination.with_suffix(".parquet"), index=False)
    np.savez_compressed(
        destination.with_name(f"seed_{seed}_params.npz"),
        mu=np.array([trained["mu"]]),
        alpha=trained["alpha"],
        rho=trained["rho"],
        gamma=trained["gamma"],
        n_edges=np.array([trained["n_edges"]]),
        n_notes=np.array([trained["n_notes"]]),
        rater_graph=np.asarray(rank1["rater_graph"]),
    )
    print(f"qsmf seed {seed} recall@1% {payload['holdout']['at_frac']['0.01']['recall']} wall {wall:.1f}s", flush=True)
    if wall > FACTOR_LIMIT_S:
        _timing_stop("qsmf", seed, wall, FACTOR_LIMIT_S, "later QS-MF seeds are not started")
        stopped["qsmf"] = True


def _run_ordinal(out, seed, rank1, rater_c, note_c, fit_values, held_u, held_n, held_values, rater_of, note_of, stopped) -> None:
    destination = out / "ordinal" / f"seed_{seed}.json"
    if destination.exists():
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
        _timing_stop("ordinal", seed, wall, FACTOR_LIMIT_S, "ordinal did not finish inside the factor reference limit")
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
            **_peak(),
        }
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, payload)
    print(f"ordinal seed {seed} {payload['termination_class']} wall {wall:.1f}s", flush=True)
    if wall > FACTOR_LIMIT_S:
        _timing_stop("ordinal", seed, wall, FACTOR_LIMIT_S, "later ordinal seeds are not started")
        stopped["ordinal"] = True


def _r_factory(n_raters: int, hops: int, width: int, n_features: int = 2, shared: bool = False, extra=None):
    """R is always a RelationalEncoder. TypedEncoder is a different head."""

    def make():
        model = RelationalEncoder(
            n_raters, width=width, hops=hops, n_features=n_features, shared_positive_alpha=shared
        )
        if extra is None:
            return model
        return ExtraFeatures(model, extra)

    return make


def _refit_family(data_dir: Path, out_dir: Path, factory, steps: int, fit_before: int, score_from: int, batch, seeds, family: str, limit: float) -> None:
    recalls = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        destination = out_dir / f"seed_{seed}.json"
        if destination.exists():
            recalls.append(_recall(json.loads(destination.read_text())))
            print(f"{family} seed {seed} kept {recalls[-1]}", flush=True)
            continue
        started = time.perf_counter()
        fitted = fit_steps(data_dir, factory, seed, steps, fit_before, batch)
        report = score_holdout(fitted, score_from, destination)
        wall = time.perf_counter() - started
        recalls.append(_recall(report))
        print(f"{family} seed {seed} recall@1% {recalls[-1]} wall {wall:.1f}s", flush=True)
        del fitted
        if wall > limit and seed != list(seeds)[-1]:
            _timing_stop(family, seed, wall, limit, "later seeds of this family are not started")
            break
    write_json(out_dir / "summary.json", _five(recalls, metric="recall_at_0.01", frozen_steps=steps, batch_size=batch))


def run_relational(window: str = "2026-07-01") -> None:
    """August grid for R, then the September refit and the untyped ablation."""
    data_dir = _data(window, 12)
    out = _out(window, 12)
    data, note_ids, pool = _load(data_dir)
    n_raters = int(data["rater"].num_nodes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    degree_mask, fit_degree, loss_degree, rows, labels = _prepare(data, pool, note_ids, _ms("2026-09-01"))
    batch = choose_batch_size(
        lambda: RelationalEncoder(n_raters, width=32, hops=2),
        data, degree_mask, fit_degree, loss_degree, rows, labels, device,
    )
    del data
    cap = 2000 if batch is None else 50
    configs = [(1, 16), (1, 32), (2, 16)]
    selection_path = results_root() / "selection_R.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
    else:
        histories = {}
        best = []
        for hops, width in configs:
            seed_hist = []
            for seed in (0, 1, 2):
                started = time.perf_counter()
                fitted = fit_steps(
                    data_dir,
                    _r_factory(n_raters, hops, width),
                    seed,
                    cap,
                    _ms("2026-08-01"),
                    batch,
                    eval_from_ms=_ms("2026-08-01"),
                    eval_before_ms=_ms("2026-09-01"),
                )
                wall = time.perf_counter() - started
                seed_hist.append(fitted["dev_loss"])
                del fitted
                print(f"R select hops {hops} width {width} seed {seed} wall {wall:.1f}s", flush=True)
                if wall > NEURAL_LIMIT_S:
                    _timing_stop(f"R-select-{hops}-{width}", seed, wall, NEURAL_LIMIT_S, "remaining R selection seeds are not started")
                    break
            if len(seed_hist) < 3:
                continue
            histories[f"{hops}-{width}"] = seed_hist
            steps = [item["step"] for item in seed_hist[0]]
            means = []
            for step in steps:
                vals = []
                for history in seed_hist:
                    match = [item["loss"] for item in history if item["step"] == step]
                    vals.append(match[0])
                means.append((float(np.mean(vals)), step))
            loss, step = min(means)
            best.append((loss, step, hops, width))
        if not best:
            write_json(selection_path, {"status": "not run", "blocker": "timing", "batch_size": batch})
            print("R not run", flush=True)
            return
        loss, step, hops, width = min(best)
        selection = {
            "status": "done",
            "hops": hops,
            "width": width,
            "frozen_steps": step,
            "august_loss": loss,
            "batch_size": batch,
            "cap": cap,
            "candidates": [{"loss": item[0], "steps": item[1], "hops": item[2], "width": item[3]} for item in best],
            "histories": histories,
            "provenance": code_provenance(include_run=True, frozen_steps=step, hops=hops, width=width, batch_size=batch),
        }
        write_json(selection_path, selection)
        print(f"selected R hops {hops} width {width} steps {step}", flush=True)
    if selection.get("status") == "not run":
        for name in ("R", "untyped"):
            write_json(out / name / "summary.json", {"status": "not run", "blocker": selection.get("blocker", "R selection")})
        return
    hops, width, steps = int(selection["hops"]), int(selection["width"]), int(selection["frozen_steps"])
    batch = selection["batch_size"]
    _refit_family(
        data_dir, out / "R", _r_factory(n_raters, hops, width), steps, _ms("2026-09-01"), _ms("2026-09-01"), batch, range(5), "R", NEURAL_LIMIT_S
    )
    _refit_family(
        data_dir,
        out / "untyped",
        _r_factory(n_raters, hops, width, shared=True),
        steps,
        _ms("2026-09-01"),
        _ms("2026-09-01"),
        batch,
        range(5),
        "untyped",
        NEURAL_LIMIT_S,
    )


def run_cutoff_refits(with_factors: bool = True) -> None:
    selection = json.loads((results_root() / "selection.json").read_text())
    steps = int(selection["frozen_steps"])
    batch = selection["batch_size"]
    for cutoff in (6, 24, 48):
        data_dir = _data("2026-07-01", cutoff)
        if not (data_dir / "hetero_graph.pt").exists():
            print(f"missing {data_dir}", flush=True)
            continue
        data, _note_ids, _pool = _load(data_dir)
        n_raters = int(data["rater"].num_nodes)
        del data
        for name, factory in (
            ("G", lambda n=n_raters: TypedEncoder(n)),
            ("H", CountMeanHead),
            ("ageG", lambda n=n_raters, h=cutoff: TypedEncoder(n, age_hours=h)),
        ):
            _refit_family(
                data_dir, _out("2026-07-01", cutoff) / name, factory, steps, _ms("2026-09-01"), _ms("2026-09-01"), batch, range(5), f"cutoff{cutoff}-{name}", NEURAL_LIMIT_S
            )
        score_baselines("2026-07-01", cutoff)
        if with_factors:
            run_factors("2026-07-01", cutoff, "2026-09-01", extras=False)
    data_dir = _data("2026-07-01", 12)
    data, _ids, _pool = _load(data_dir)
    n_raters = int(data["rater"].num_nodes)
    del data
    _refit_family(
        data_dir,
        _out("2026-07-01", 12) / "ageG",
        lambda n=n_raters: TypedEncoder(n, age_hours=12),
        steps,
        _ms("2026-09-01"),
        _ms("2026-09-01"),
        batch,
        range(5),
        "cutoff12-ageG",
        NEURAL_LIMIT_S,
    )


def run_month(window: str, select_fit_before: str, select_eval_from: str, select_eval_before: str, refit_before: str, score_from: str, with_factors: bool = True) -> None:
    data_dir = _data(window, 12)
    data, note_ids, pool = _load(data_dir)
    n_raters = int(data["rater"].num_nodes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selection_path = results_root() / window / "selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        batch = selection["batch_size"]
        steps = int(selection["frozen_steps"])
        del data
    else:
        degree_mask, fit_degree, loss_degree, rows, labels = _prepare(data, pool, note_ids, _ms(refit_before))
        batch = choose_batch_size(lambda: TypedEncoder(n_raters), data, degree_mask, fit_degree, loss_degree, rows, labels, device)
        del data
        cap = 2000 if batch is None else 50
        histories = []
        for seed in (0, 1, 2):
            fitted = fit_steps(
                data_dir, lambda: TypedEncoder(n_raters), seed, cap, _ms(select_fit_before), batch,
                eval_from_ms=_ms(select_eval_from), eval_before_ms=_ms(select_eval_before),
            )
            histories.append(fitted["dev_loss"])
            del fitted
        steps_available = [item["step"] for item in histories[0]]
        means = []
        for step in steps_available:
            vals = [next(item["loss"] for item in history if item["step"] == step) for history in histories]
            means.append((float(np.mean(vals)), step))
        steps = min(means)[1]
        selection = {"frozen_steps": steps, "batch_size": batch, "cap": cap, "august_losses": histories, "n_raters": n_raters}
        write_json(selection_path, selection)
        print(f"{window} selected {steps}", flush=True)
    _refit_family(data_dir, _out(window, 12) / "G", lambda: TypedEncoder(n_raters), steps, _ms(refit_before), _ms(score_from), batch, range(5), f"{window}-G", NEURAL_LIMIT_S)
    _refit_family(data_dir, _out(window, 12) / "H", CountMeanHead, steps, _ms(refit_before), _ms(score_from), batch, range(5), f"{window}-H", NEURAL_LIMIT_S)
    score_baselines(window, 12)
    if with_factors:
        run_factors(window, 12, score_from, extras=False)


def _october_remap_decision(payload: dict | None, map_has_sentinel: bool) -> str:
    """``finish`` a pending swap, ``done`` when the published pair is complete, else ``build``."""
    if payload is not None and payload.get("remap_status") == "pending":
        return "finish"
    if payload is not None and map_has_sentinel:
        return "done"
    return "build"


def _finish_october_remap(oct_dir: Path, marker: Path, report: dict) -> dict:
    """Move the prepared graph and rater map into place, then mark the swap complete.

    The pending marker is written only after both temporary files exist. A
    restart that sees ``pending`` finishes whichever of those files is still
    temporary. Replacing the graph before the map is then recoverable.
    """
    graph_tmp = oct_dir / "hetero_graph.remapping.pt"
    map_tmp = oct_dir / "rater_id_map.remapping.parquet"
    if graph_tmp.exists():
        os.replace(graph_tmp, oct_dir / "hetero_graph.pt")
    if map_tmp.exists():
        os.replace(map_tmp, oct_dir / "rater_id_map.parquet")
    done = dict(report)
    done["remap_status"] = "complete"
    write_json(marker, done)
    return done


def _remap_october() -> dict:
    """Rebuild the October graph on the July–August rater index plus one sentinel."""
    marker = results_root() / "2026-10-01" / "rater_coverage.json"
    oct_dir = _data("2026-10-01", 12)
    map_path = oct_dir / "rater_id_map.parquet"
    payload = json.loads(marker.read_text()) if marker.exists() else None
    map_has_sentinel = False
    if map_path.exists():
        saved = pd.read_parquet(map_path)["rater_id"].astype(str)
        map_has_sentinel = bool((saved == "__sentinel__").any())
    decision = _october_remap_decision(payload, map_has_sentinel)
    if decision == "finish":
        return _finish_october_remap(oct_dir, marker, payload or {})
    if decision == "done":
        return payload
    july_dir = _data("2026-07-01", 12)
    july = torch.load(july_dir / "hetero_graph.pt", weights_only=False)
    october = torch.load(oct_dir / "hetero_graph.pt", weights_only=False)
    july_ids = pd.read_parquet(july_dir / "rater_id_map.parquet")["rater_id"].astype(str).tolist()
    oct_ids = pd.read_parquet(oct_dir / "rater_id_map.parquet")["rater_id"].astype(str).tolist()
    created = july["graph"]["note"].created_ms.cpu().numpy()
    u, n, _v = _edges(july["graph"])
    ja = np.zeros(len(july_ids), dtype=bool)
    ja[np.unique(u[created[n] < _ms("2026-09-01")])] = True
    ja_ids = [rater_id for rater_id, keep in zip(july_ids, ja) if keep]
    ja_index = {rater_id: i for i, rater_id in enumerate(ja_ids)}
    sentinel = len(ja_ids)
    mapping = np.array([ja_index.get(rater_id, sentinel) for rater_id in oct_ids], dtype=np.int64)
    graph = october["graph"]
    n_edges = 0
    n_known = 0
    for relation in REL_VALUE:
        forward = graph["rater", relation, "note"].edge_index
        if forward.numel():
            known = mapping[forward[0].cpu().numpy()] < sentinel
            n_edges += int(forward.shape[1])
            n_known += int(known.sum())
            forward = forward.clone()
            forward[0] = torch.tensor(mapping[forward[0].cpu().numpy()], dtype=torch.long)
            graph["rater", relation, "note"].edge_index = forward
        backward = graph["note", f"rev_{relation}", "rater"].edge_index
        if backward.numel():
            backward = backward.clone()
            backward[1] = torch.tensor(mapping[backward[1].cpu().numpy()], dtype=torch.long)
            graph["note", f"rev_{relation}", "rater"].edge_index = backward
    graph["rater"].num_nodes = sentinel + 1
    rater_ids = ja_ids + ["__sentinel__"]
    torch.save({"graph": graph, "note_ids": october["note_ids"], "rater_ids": rater_ids}, oct_dir / "hetero_graph.remapping.pt")
    pd.DataFrame({"rater_id": rater_ids}).to_parquet(oct_dir / "rater_id_map.remapping.parquet", index=False)
    fraction = n_known / n_edges if n_edges else None
    report = {
        "july_august_rater_fraction": fraction,
        "n_edges": n_edges,
        "n_known_rater_edges": n_known,
        "n_july_august_raters": len(ja_ids),
        "sentinel": sentinel,
        "remap_status": "pending",
    }
    write_json(marker, report)
    print(f"october july-august rater fraction {fraction}", flush=True)
    return _finish_october_remap(oct_dir, marker, report)


def score_october() -> None:
    """Score October from the July–August checkpoints. No new training rounds."""
    from community_notes_early_graph_triage.fit import score_holdout

    coverage = _remap_october()
    score_baselines("2026-10-01", 12)
    july_dir = _data("2026-07-01", 12)
    oct_dir = _data("2026-10-01", 12)
    july_data, july_notes, july_pool = _load(july_dir)
    _degree_mask, fit_degree, loss_degree, _rows, _labels = _prepare(july_data, july_pool, july_notes, _ms("2026-09-01"))
    del july_data
    july_raters = pd.read_parquet(july_dir / "rater_id_map.parquet")["rater_id"].astype(str).tolist()
    oct_raters = pd.read_parquet(oct_dir / "rater_id_map.parquet")["rater_id"].astype(str).tolist()
    july_index = {rater_id: i for i, rater_id in enumerate(july_raters)}
    body = [rater_id for rater_id in oct_raters if rater_id != "__sentinel__"]
    rows = [july_index[rater_id] for rater_id in body]
    fit_oct = torch.cat([fit_degree.cpu()[rows], torch.zeros(1)])
    loss_oct = torch.cat([loss_degree.cpu()[rows], torch.zeros(1)])
    oct_data, oct_notes, oct_pool = _load(oct_dir)
    holdout = _holdout_frame(oct_pool)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = _out("2026-10-01", 12)
    for name, build in (
        ("G", lambda state: _october_encoder(state, rows)),
        ("H", lambda state: _october_head(state)),
    ):
        recalls = []
        for seed in range(5):
            source = _out("2026-07-01", 12) / name / f"seed_{seed}.pt"
            if not source.exists():
                continue
            blob = torch.load(source, weights_only=False)
            model = build(blob["state_dict"]).to(device)
            destination = out / name / f"seed_{seed}.json"
            fitted = {
                "seed": seed,
                "steps": blob["steps"],
                "batch_size": None,
                "wall_seconds": 0.0,
                "peak_rss_kb": _peak()["peak_rss_kb"],
                "peak_gpu_bytes": _peak()["peak_gpu_bytes"],
                "state_dict": model.state_dict(),
                "model": model,
                "data": oct_data,
                "note_ids": oct_notes,
                "pool": oct_pool,
                "fit_degree": fit_oct,
                "loss_degree": loss_oct,
                "device": device,
            }
            report = score_holdout(fitted, _ms("2026-10-01"), destination)
            recalls.append(report["holdout"]["at_frac"]["0.01"]["recall"])
            print(f"october {name} seed {seed} recall@1% {recalls[-1]}", flush=True)
            del model
        if recalls:
            write_json(out / name / "summary.json", _five(recalls, metric="recall_at_0.01", source="july-august refit", **coverage))


def _october_encoder(state, rows: list[int]):
    model = TypedEncoder(len(rows) + 1)
    own = model.state_dict()
    for key, value in state.items():
        if key == "rater.weight":
            own[key] = torch.cat([value[rows], torch.zeros(1, value.shape[1])], dim=0)
        else:
            own[key] = value
    model.load_state_dict(own)
    return model


def _october_head(state):
    model = CountMeanHead()
    model.load_state_dict(state)
    return model


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "baselines"
    if command == "baselines":
        score_baselines("2026-07-01", 12)
    elif command == "factors":
        run_factors("2026-07-01", 12, "2026-09-01", extras=True)
    elif command == "relational":
        run_relational()
    elif command == "cutoffs":
        run_cutoff_refits()
    elif command == "cutoff-neural":
        run_cutoff_refits(with_factors=False)
    elif command == "months":
        run_month("2026-04-01", "2026-05-01", "2026-05-01", "2026-06-01", "2026-06-01", "2026-06-01")
        run_month("2026-01-01", "2026-02-01", "2026-02-01", "2026-03-01", "2026-03-01", "2026-03-01")
    elif command == "months-neural":
        run_month("2026-04-01", "2026-05-01", "2026-05-01", "2026-06-01", "2026-06-01", "2026-06-01", with_factors=False)
        run_month("2026-01-01", "2026-02-01", "2026-02-01", "2026-03-01", "2026-03-01", "2026-03-01", with_factors=False)
    elif command == "october-graph":
        _remap_october()
    elif command == "october":
        from community_notes_early_graph_triage.feature_heads import transfer_october_factors

        transfer_october_factors()
        score_october()
    elif command == "october-factors":
        from community_notes_early_graph_triage.feature_heads import transfer_october_factors

        transfer_october_factors()
    elif command == "heads":
        from community_notes_early_graph_triage.feature_heads import run_heads

        run_heads()
    elif command == "features":
        from community_notes_early_graph_triage.feature_heads import build_primary_features

        build_primary_features()
    elif command == "summarize":
        from community_notes_early_graph_triage.feature_heads import summarize_primary

        summarize_primary()
    elif command == "strata":
        print(f"updated {fill_saved_score_bins()}", flush=True)
    else:
        raise SystemExit(f"unknown command {command}")


if __name__ == "__main__":
    main()
