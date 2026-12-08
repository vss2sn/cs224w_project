"""Frozen-rater features, the two relational heads, and October factor transfer.

The intercept head appends the same-seed rank-1 and rank-2 frozen-rater
intercepts. The coverage head appends note-specific coverage and the
pre-cutoff tag rates. Neither head changes selection. October reuses the
July–August parameters and does not run another training round.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from community_notes_early_graph_triage.config import HOUR_MS, LAMBDA_F, LAMBDA_I, TAG_COLUMNS, data_root, results_root
from community_notes_early_graph_triage.models.factors import align_factors
from community_notes_early_graph_triage.study.fit import fit_steps, score_holdout
from community_notes_early_graph_triage.metrics import SCORER_STATUS, evaluate_scores, outcome_targets, write_json
from community_notes_early_graph_triage.models.qsmf import solve_notes
from community_notes_early_graph_triage.models.rankk import grouped_ridge
from community_notes_early_graph_triage.study.run_queue import (
    NEURAL_LIMIT_S,
    _data,
    _edges,
    _five,
    _holdout_frame,
    _load,
    _ms,
    _out,
    _peak,
    _r_factory,
    _recall,
    _remap_october,
    _solve_queue,
    _timing_stop,
)


def _load_npz(path) -> dict:
    with np.load(path) as blob:
        fit = {key: blob[key].copy() for key in blob.files}
    if "mu" in fit:
        fit["mu"] = float(np.asarray(fit["mu"]).reshape(-1)[0])
    return fit


def _rater_of(n_raters: int, rater_graph: np.ndarray, map_to_factor: np.ndarray | None = None) -> np.ndarray:
    """Compact factor-row for each rater node. Missing fitting rows stay -1.

    ``map_to_factor`` may name a July rater index above ``rater_graph.max()``.
    That rater is absent from the fitting edges, so the lookup stays -1.
    """
    if map_to_factor is None:
        out = np.full(n_raters, -1, dtype=np.int64)
        if len(rater_graph):
            out[rater_graph] = np.arange(len(rater_graph))
        return out
    if len(rater_graph) == 0:
        return np.full(len(map_to_factor), -1, dtype=np.int64)
    known = map_to_factor >= 0
    hi = int(rater_graph.max()) + 1
    if bool(known.any()):
        hi = max(hi, int(map_to_factor[known].max()) + 1)
    compact = np.full(hi, -1, dtype=np.int64)
    compact[rater_graph] = np.arange(len(rater_graph))
    out = np.full(len(map_to_factor), -1, dtype=np.int64)
    out[known] = compact[map_to_factor[known]]
    return out


def _frozen_intercepts(u, n, values, rater_compact, fit, n_notes: int) -> np.ndarray:
    k = int(np.asarray(fit["f_u"]).shape[1])
    present = rater_compact >= 0
    i_u = np.zeros(len(u), dtype=np.float64)
    f_u = np.zeros((len(u), k), dtype=np.float64)
    i_u[present] = fit["i_u"][rater_compact[present]]
    f_u[present] = fit["f_u"][rater_compact[present]]
    design = np.concatenate([np.ones((len(u), 1), dtype=np.float64), f_u], axis=1)
    target = values - float(fit["mu"]) - i_u
    penalty = np.array([LAMBDA_I] + [LAMBDA_F] * k, dtype=np.float64)
    theta = grouped_ridge(n, design, target, n_notes, penalty)
    return theta[:, 0]


def _unique_pairs(note, rater, values):
    order = np.lexsort((rater, note))
    note, rater, values = note[order], rater[order], values[order]
    if len(note) <= 1:
        return note, rater, values
    dup = np.zeros(len(note), dtype=bool)
    dup[1:] = (note[1:] == note[:-1]) & (rater[1:] == rater[:-1])
    keep = ~dup
    return note[keep], rater[keep], values[keep]


def _coverage_columns(aligned, n_train, rater_compact, note_index, values, n_notes: int):
    known = rater_compact >= 0
    note, rater, vals = _unique_pairs(note_index[known], rater_compact[known], values[known])
    active = np.asarray(n_train) >= 5
    usable = active & (aligned[:, 0] != 0) & (aligned[:, 1] != 0)
    quadrant = np.full(len(aligned), -1, dtype=np.int8)
    quadrant[usable] = (aligned[usable, 0] > 0).astype(np.int8) + 2 * (aligned[usable, 1] > 0).astype(np.int8)
    q = quadrant[rater]
    keep = q >= 0
    key = note[keep] * 4 + q[keep]
    counts = np.bincount(key, minlength=n_notes * 4).reshape(n_notes, 4).astype(np.float64)
    sums = np.bincount(key, weights=vals[keep], minlength=n_notes * 4).reshape(n_notes, 4)
    occupied = counts > 0
    rates = np.divide(sums, counts, out=np.zeros_like(sums), where=occupied)
    n_occ = occupied.sum(axis=1)
    defined = (n_occ >= 2).astype(np.float64)
    masked = np.where(occupied, rates, np.inf)
    minima = np.min(masked, axis=1)
    minima[n_occ < 2] = 0.0
    return minima, defined


def tag_rates(window: str = "2026-07-01", cutoff: int = 12) -> np.ndarray:
    """Tag sums divided by early count. A note with count 0 stays at 0."""
    cache = _out(window, cutoff) / "tag_rates.npy"
    if cache.exists():
        return np.load(cache)
    data_dir = _data(window, cutoff)
    blob = torch.load(data_dir / "hetero_graph.pt", weights_only=False)
    note_ids = [str(note_id) for note_id in blob["note_ids"]]
    created = blob["graph"]["note"].created_ms.cpu().numpy().astype(np.int64)
    early = blob["graph"]["note"].x[:, 0].cpu().numpy().astype(np.float64)
    row_of = {note_id: i for i, note_id in enumerate(note_ids)}
    wanted = pa.array(note_ids)
    source = data_root() / "communitynotes" / "2026-12-05" / "ratings_pre_cutoff_48h.parquet"
    columns = ["note_id", "rater_id", "rating_ms", *TAG_COLUMNS]
    parts = []
    parquet = pq.ParquetFile(source)
    for batch_index, batch in enumerate(parquet.iter_batches(batch_size=1_000_000, columns=columns)):
        kept = batch.filter(pc.is_in(batch.column("note_id"), value_set=wanted))
        if kept.num_rows == 0:
            continue
        frame = kept.to_pandas()
        frame["note_idx"] = frame["note_id"].astype(str).map(row_of).astype(np.int64)
        millis = frame["rating_ms"].astype("int64")
        limit = created[frame["note_idx"].to_numpy()] + cutoff * HOUR_MS
        frame = frame.loc[millis.to_numpy() <= limit, ["note_idx", "rater_id", "rating_ms", *TAG_COLUMNS]]
        if len(frame):
            parts.append(frame)
        if batch_index % 10 == 0:
            print(f"tag scan batch {batch_index}", flush=True)
    if not parts:
        rates = np.zeros((len(note_ids), len(TAG_COLUMNS)), dtype=np.float64)
    else:
        frame = pd.concat(parts, ignore_index=True)
        frame["rating_ms"] = frame["rating_ms"].astype("int64")
        frame = frame.sort_values("rating_ms").drop_duplicates(["note_idx", "rater_id"], keep="last")
        frame[list(TAG_COLUMNS)] = frame[list(TAG_COLUMNS)].fillna(0)
        sums = frame.groupby("note_idx")[list(TAG_COLUMNS)].sum()
        rates = np.zeros((len(note_ids), len(TAG_COLUMNS)), dtype=np.float64)
        rates[sums.index.to_numpy()] = sums.to_numpy(dtype=np.float64)
        positive = early > 0
        rates[positive] /= early[positive, None]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, rates)
    print(f"tag rates {rates.shape}", flush=True)
    return rates


def note_features(window: str, cutoff: int, seed: int) -> dict:
    cache = _out(window, cutoff) / "features" / f"seed_{seed}.npz"
    if cache.exists():
        return _load_npz(cache)
    data_dir = _data(window, cutoff)
    data, _note_ids, _pool = _load(data_dir)
    u, n, values = _edges(data)
    n_notes = int(data["note"].num_nodes)
    n_raters = int(data["rater"].num_nodes)
    root = _out(window, cutoff)
    stored = {}
    for rank in (1, 2):
        fit = _load_npz(root / f"rank{rank}" / f"seed_{seed}_factors.npz")
        compact = _rater_of(n_raters, fit["rater_graph"])[u]
        stored[f"rank{rank}"] = _frozen_intercepts(u, n, values, compact, fit, n_notes)
        if rank == 2:
            aligned = align_factors(fit["f_u"], fit["n_train"])
            minima, defined = _coverage_columns(aligned, fit["n_train"], compact, n, values, n_notes)
            stored["coverage_min"] = minima
            stored["coverage_defined"] = defined
        print(f"features {window} seed {seed} rank {rank}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **stored)
    return stored


def build_primary_features() -> None:
    tag_rates()
    for seed in range(5):
        note_features("2026-07-01", 12, seed)


def _fit_head(name: str, factory, steps: int, batch, seed: int, data_dir, out_dir) -> tuple[float, bool]:
    destination = out_dir / f"seed_{seed}.json"
    if destination.exists():
        recall = _recall(json.loads(destination.read_text()))
        print(f"{name} seed {seed} kept {recall}", flush=True)
        return recall, False
    started = time.perf_counter()
    fitted = fit_steps(data_dir, factory, seed, steps, _ms("2026-09-01"), batch)
    report = score_holdout(fitted, _ms("2026-09-01"), destination)
    wall = time.perf_counter() - started
    recall = _recall(report)
    print(f"{name} seed {seed} recall@1% {recall} wall {wall:.1f}s", flush=True)
    del fitted
    if wall > NEURAL_LIMIT_S:
        _timing_stop(name, seed, wall, NEURAL_LIMIT_S, "later seeds of this head are not started")
        return recall, True
    return recall, False


def run_heads() -> None:
    selection_path = results_root() / "selection_R.json"
    selection = json.loads(selection_path.read_text())
    out = _out("2026-07-01", 12)
    if selection.get("status") == "not run":
        for name in ("R_intercept", "R_coverage"):
            write_json(out / name / "summary.json", {"status": "not run", "blocker": selection.get("blocker", "R selection")})
        return
    hops, width, steps = int(selection["hops"]), int(selection["width"]), int(selection["frozen_steps"])
    batch = selection["batch_size"]
    data_dir = _data("2026-07-01", 12)
    data, _ids, _pool = _load(data_dir)
    n_raters = int(data["rater"].num_nodes)
    del data
    tags = tag_rates()
    recalls = {"R_intercept": [], "R_coverage": []}
    stopped = {"R_intercept": False, "R_coverage": False}
    for seed in range(5):
        if stopped["R_intercept"] and stopped["R_coverage"]:
            break
        features = note_features("2026-07-01", 12, seed)
        intercept = np.column_stack([features["rank1"], features["rank2"]])
        coverage = np.column_stack([features["coverage_min"], features["coverage_defined"], tags])
        specs = (
            ("R_intercept", _r_factory(n_raters, hops, width, n_features=4, extra=torch.tensor(intercept, dtype=torch.float32))),
            ("R_coverage", _r_factory(n_raters, hops, width, n_features=2 + coverage.shape[1], extra=torch.tensor(coverage, dtype=torch.float32))),
        )
        for name, factory in specs:
            if stopped[name]:
                continue
            recall, hit = _fit_head(name, factory, steps, batch, seed, data_dir, out / name)
            recalls[name].append(recall)
            stopped[name] = hit
    for name, values in recalls.items():
        payload = _five(values, metric="recall_at_0.01", frozen_steps=steps, hops=hops, width=width, batch_size=batch)
        payload["compared_with"] = "R"
        payload["interpretation"] = (
            "RelationalEncoder at the selected depth and width. "
            "Extra columns are frozen before the fit and do not change selection. " + SCORER_STATUS
        )
        write_json(out / name / "summary.json", payload)


def summarize_primary() -> None:
    root = _out("2026-07-01", 12)
    recalls = []
    for seed in range(5):
        path = root / "qsmf" / f"seed_{seed}.json"
        if not path.exists():
            continue
        recalls.append(_recall(json.loads(path.read_text())))
    write_json(root / "qsmf" / "summary.json", _five(recalls, metric="recall_at_0.01"))
    rows = []
    for seed in range(5):
        path = root / "ordinal" / f"seed_{seed}.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
    valid = [row for row in rows if row.get("valid")]
    payload = {
        "ranks_queue": False,
        "seeds": [
            {
                "seed": row.get("seed"),
                "termination_class": row.get("termination_class"),
                "success": row.get("success"),
                "valid": row.get("valid"),
                "heldout_mean_loglik": row.get("heldout_mean_loglik"),
                "nit": row.get("nit"),
                "nfev": row.get("nfev"),
                "message": row.get("message"),
            }
            for row in rows
        ],
    }
    if not rows or not valid:
        payload["status"] = "not run"
        if rows and not valid:
            payload["reason"] = "every seed failed"
    else:
        values = [float(row["heldout_mean_loglik"]) for row in valid]
        arr = np.asarray(values, dtype=float)
        payload["heldout_mean_loglik"] = {
            "values": values,
            "n_valid": len(valid),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(values) > 1 else None,
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
        failed = [row for row in rows if not row.get("valid")]
        if failed:
            payload["status"] = "incomplete_nonconvergence"
        elif len(valid) == 5:
            payload["status"] = "done"
        else:
            payload["status"] = "incomplete"
    write_json(root / "ordinal" / "summary.json", payload)
    print(f"qsmf seeds {len(recalls)} ordinal {payload['status']}", flush=True)


def _october_factor_map() -> np.ndarray:
    july_ids = pd.read_parquet(_data("2026-07-01", 12) / "rater_id_map.parquet")["rater_id"].astype(str)
    oct_ids = pd.read_parquet(_data("2026-10-01", 12) / "rater_id_map.parquet")["rater_id"].astype(str)
    index = {rater_id: i for i, rater_id in enumerate(july_ids)}
    return np.array([index.get(rater_id, -1) for rater_id in oct_ids], dtype=np.int64)


def transfer_october_factors() -> None:
    """Score October from the finished July–August factor fits. No new rounds."""
    coverage = _remap_october()
    data_dir = _data("2026-10-01", 12)
    data, note_ids, pool = _load(data_dir)
    note_ids = [str(note_id) for note_id in note_ids]
    u, n, values = _edges(data)
    holdout = _holdout_frame(pool)
    index = {note_id: i for i, note_id in enumerate(note_ids)}
    holdout_notes = np.array([index[note_id] for note_id in holdout["note_id"]], dtype=np.int64)
    y_positive, y_labeled, hours = outcome_targets(holdout)
    n_raters = int(data["rater"].num_nodes)
    mapping = _october_factor_map()
    source = _out("2026-07-01", 12)
    out = _out("2026-10-01", 12)
    for name in ("rank1", "rank2", "qsmf"):
        recalls = []
        fractions = []
        for seed in range(5):
            destination = out / name / f"seed_{seed}.json"
            if destination.exists():
                report = json.loads(destination.read_text())
                recalls.append(report["holdout"]["at_frac"]["0.01"]["recall"])
                fractions.append(report.get("fitting_edge_fraction"))
                print(f"october {name} seed {seed} kept", flush=True)
                continue
            if name == "qsmf":
                path = source / "qsmf" / f"seed_{seed}_params.npz"
            else:
                path = source / name / f"seed_{seed}_factors.npz"
            if not path.exists():
                continue
            fit = _load_npz(path)
            rater_of = _rater_of(n_raters, fit["rater_graph"], mapping)
            fraction = float(np.mean(rater_of[u] >= 0)) if len(u) else None
            if name == "qsmf":
                note_pos = np.full(int(max(n.max(), holdout_notes.max())) + 1, -1, dtype=np.int64)
                note_pos[holdout_notes] = np.arange(len(holdout_notes))
                keep = note_pos[n] >= 0
                trained = {
                    "mu": fit["mu"],
                    "alpha": fit["alpha"],
                    "rho": fit["rho"],
                    "gamma": fit["gamma"],
                    "n_edges": int(np.asarray(fit["n_edges"]).reshape(-1)[0]),
                    "n_notes": int(np.asarray(fit["n_notes"]).reshape(-1)[0]),
                }
                scores = solve_notes(note_pos[n[keep]], rater_of[u[keep]], values[keep], trained, len(holdout_notes))
                text = (
                    "October QS-MF reuses the July–August parameters and solves each October note. "
                    "It does not run another five training rounds. The queue score is beta. " + SCORER_STATUS
                )
            else:
                scores, _factors = _solve_queue(u, n, values, holdout_notes, rater_of, fit)
                text = (
                    "October rank-k reuses the July–August rater terms and solves each October note intercept. " + SCORER_STATUS
                )
            payload = {
                "interpretation": text,
                "seed": seed,
                "source": "2026-07-01 cutoff_12",
                "fitting_edge_fraction": fraction,
                "july_august_rater_fraction": coverage.get("july_august_rater_fraction"),
                "holdout": evaluate_scores(y_positive, y_labeled, scores, hours, note_ids=holdout["note_id"].to_numpy()),
                **_peak(),
            }
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_json(destination, payload)
            pd.DataFrame({"note_id": holdout["note_id"].astype(str), "score": scores}).to_parquet(destination.with_suffix(".parquet"), index=False)
            recalls.append(payload["holdout"]["at_frac"]["0.01"]["recall"])
            fractions.append(fraction)
            print(f"october {name} seed {seed} recall@1% {recalls[-1]} fitting fraction {fraction}", flush=True)
        if recalls:
            summary = _five(recalls, metric="recall_at_0.01", source="july-august fit", july_august_rater_fraction=coverage.get("july_august_rater_fraction"))
            summary["fitting_edge_fraction"] = fractions
            write_json(out / name / "summary.json", summary)
