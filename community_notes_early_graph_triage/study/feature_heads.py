"""Frozen-rater features, the two relational heads, and October factor transfer.

The intercept head appends the same-seed rank-1 and rank-2 frozen-rater
intercepts. The coverage head appends note-specific coverage and the
pre-cutoff tag rates. Neither head changes selection. October reuses the
July–August parameters and does not run another training round.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from community_notes_early_graph_triage.config import HOUR_MS, LAMBDA_F, LAMBDA_I, TAG_COLUMNS, results_root
from community_notes_early_graph_triage.data.graph import rating_millis
from community_notes_early_graph_triage.data.graph_files import (
    holdout_frame as _holdout_frame, load_cutoff as _load, load_graph, rating_edges as _edges,
)
from community_notes_early_graph_triage.data.identity import file_digest, identity, read_record, verify_cutoff_sources, write_record
from community_notes_early_graph_triage.models.factors import align_factors
from community_notes_early_graph_triage.study.artifacts import (
    _atomic_write, activate_run, factor_source, invalidate_result, publish_scored_result, scored_result, write_run_summary,
)
from community_notes_early_graph_triage.study.fit import fit_steps, is_cuda_oom, score_holdout
from community_notes_early_graph_triage.metrics import SCORER_STATUS, evaluate_scores, outcome_targets
from community_notes_early_graph_triage.models.qsmf import solve_notes
from community_notes_early_graph_triage.models.rankk import grouped_ridge
from community_notes_early_graph_triage.paths import graph_dir as _data, ms as _ms, result_dir as _out, snapshot_dir
from community_notes_early_graph_triage.study.factor_runs import solve_factor_queue
from community_notes_early_graph_triage.study.neural_runs import relational_factory
from community_notes_early_graph_triage.study.october import remap_october
from community_notes_early_graph_triage.study.runtime import NEURAL_LIMIT_S, summarize_seeds, peak_memory, recall_at_one_percent, record_timing_stop
from community_notes_early_graph_triage.study.signatures import RELATIONAL_CONFIGS, graph_signature, require_selection, run_signature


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
    data_dir = _data(window, cutoff)
    source = snapshot_dir() / "ratings_pre_cutoff_48h.parquet"
    verify_cutoff_sources(data_dir, ratings_sha256=source)
    signature = run_signature(graph_signature(data_dir), "tag-rates", cutoff=cutoff, ratings=file_digest(source))
    cached = _cached_array(cache, signature, np.load)
    if cached is not None:
        return cached
    blob = load_graph(data_dir)
    note_ids = [str(note_id) for note_id in blob["note_ids"]]
    created = blob["graph"]["note"].created_ms.cpu().numpy().astype(np.int64)
    early = blob["graph"]["note"].x[:, 0].cpu().numpy().astype(np.float64)
    row_of = {note_id: i for i, note_id in enumerate(note_ids)}
    wanted = pa.array(note_ids)
    columns = ["note_id", "rater_id", "rating_ms", *TAG_COLUMNS]
    parts = []
    parquet = pq.ParquetFile(source)
    for batch_index, batch in enumerate(parquet.iter_batches(batch_size=1_000_000, columns=columns)):
        kept = batch.filter(pc.is_in(batch.column("note_id"), value_set=wanted))
        if kept.num_rows == 0:
            continue
        frame = kept.to_pandas()
        frame["note_idx"] = frame["note_id"].astype(str).map(row_of).astype(np.int64)
        frame["rating_ms"] = rating_millis(frame["rating_ms"])
        start = created[frame["note_idx"].to_numpy()]
        limit = start + cutoff * HOUR_MS
        frame = frame.loc[
            (frame["rating_ms"] > start) & (frame["rating_ms"] <= limit),
            ["note_idx", "rater_id", "rating_ms", *TAG_COLUMNS],
        ]
        if len(frame):
            parts.append(frame)
        if batch_index % 10 == 0:
            print(f"tag scan batch {batch_index}", flush=True)
    if not parts:
        rates = np.zeros((len(note_ids), len(TAG_COLUMNS)), dtype=np.float64)
    else:
        frame = pd.concat(parts, ignore_index=True)
        frame = frame.sort_values("rating_ms").drop_duplicates(["note_idx", "rater_id"], keep="last")
        frame[list(TAG_COLUMNS)] = frame[list(TAG_COLUMNS)].fillna(0)
        sums = frame.groupby("note_idx")[list(TAG_COLUMNS)].sum()
        rates = np.zeros((len(note_ids), len(TAG_COLUMNS)), dtype=np.float64)
        rates[sums.index.to_numpy()] = sums.to_numpy(dtype=np.float64)
        positive = early > 0
        rates[positive] /= early[positive, None]
    _publish_array(cache, signature, lambda path: np.save(path, rates))
    print(f"tag rates {rates.shape}", flush=True)
    return rates


def note_features(window: str, cutoff: int, seed: int, ranks: tuple[int, ...] = (1, 2)) -> dict:
    suffix = "" if ranks == (1, 2) else "_rank2"
    cache = _out(window, cutoff) / "features" / f"seed_{seed}{suffix}.npz"
    data_dir = _data(window, cutoff)
    root = _out(window, cutoff)
    paths = {rank: _factor_path(root, rank, seed) for rank in ranks}
    signature = run_signature(graph_signature(data_dir), "frozen-features", factors={
        str(rank): file_digest(path) for rank, path in paths.items()
    })
    cached = _cached_array(cache, signature, _load_npz)
    if cached is not None:
        return cached
    data, _note_ids, _pool = _load(data_dir)
    u, n, values = _edges(data)
    n_notes = int(data["note"].num_nodes)
    n_raters = int(data["rater"].num_nodes)
    stored = {}
    for rank, path in paths.items():
        fit = _load_npz(path)
        compact = _rater_of(n_raters, fit["rater_graph"])[u]
        stored[f"rank{rank}"] = _frozen_intercepts(u, n, values, compact, fit, n_notes)
        if rank == 2:
            aligned = align_factors(fit["f_u"], fit["n_train"])
            minima, defined = _coverage_columns(aligned, fit["n_train"], compact, n, values, n_notes)
            stored["coverage_min"] = minima
            stored["coverage_defined"] = defined
        print(f"features {window} seed {seed} rank {rank}", flush=True)
    _publish_array(cache, signature, lambda path: np.savez_compressed(path, **stored))
    return stored


def _cached_array(path, signature, load):
    record = read_record(path.with_suffix(".json"))
    if record != {"run_signature": signature}:
        return None
    try:
        return load(path)
    except (OSError, ValueError):
        return None


def _publish_array(path, signature, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_suffix(".json")
    receipt.unlink(missing_ok=True)
    _atomic_write(path, write)
    write_record(receipt, {"run_signature": signature})


def build_primary_features() -> None:
    tag_rates()
    graph = graph_signature(_data("2026-07-01", 12))
    for seed in range(5):
        ranks = _available_ranks(_out("2026-07-01", 12), seed, graph)
        if 2 in ranks:
            note_features("2026-07-01", 12, seed, ranks=ranks)


def _factor_path(out, rank: int, seed: int):
    return out / f"rank{rank}" / f"seed_{seed}_factors.npz"


def _available_ranks(out, seed: int, graph: str) -> tuple[int, ...]:
    ranks = []
    for rank in (1, 2):
        path = _factor_path(out, rank, seed)
        report = scored_result(path.with_name(f"seed_{seed}.json"), path)
        if report is not None and report.get("graph_signature") == graph:
            ranks.append(rank)
    return tuple(ranks)


def _fit_head(name: str, factory, steps: int, batch, seed: int, data_dir, out_dir, *, signature, graph, dependency) -> tuple[float, bool]:
    destination = out_dir / f"seed_{seed}.json"
    existing = scored_result(destination, destination.with_suffix(".pt"), signature=signature, dependency=dependency)
    if existing is not None:
        recall = recall_at_one_percent(existing)
        print(f"{name} seed {seed} kept {recall}", flush=True)
        return recall, False
    started = time.perf_counter()
    fitted = fit_steps(data_dir, factory, seed, steps, _ms("2026-09-01"), batch)
    fitted.update(run_signature=signature, graph_signature=graph, dependency_signature=dependency)
    report = score_holdout(fitted, _ms("2026-09-01"), destination)
    wall = time.perf_counter() - started
    recall = recall_at_one_percent(report)
    print(f"{name} seed {seed} recall@1% {recall} wall {wall:.1f}s", flush=True)
    del fitted
    if wall > NEURAL_LIMIT_S:
        record_timing_stop(name, seed, wall, NEURAL_LIMIT_S, "later seeds of this head are not started")
        return recall, True
    return recall, False


def run_heads() -> None:
    selection_path = results_root() / "selection_R.json"
    data_dir = _data("2026-07-01", 12)
    graph = graph_signature(data_dir)
    selection = require_selection(
        selection_path, run_signature(graph, "relational-selection", configs=RELATIONAL_CONFIGS),
        "run_queue relational",
    )
    out = _out("2026-07-01", 12)
    if selection.get("status") == "not run":
        for name in ("R_intercept", "R_coverage"):
            payload = {"status": "not run", "blocker": selection.get("blocker", "R selection")}
            activate_run(out / name, run_signature(graph, name, status="not run"), summary=payload)
        return
    hops, width, steps = int(selection["hops"]), int(selection["width"]), int(selection["frozen_steps"])
    batch = selection["batch_size"]
    data, _ids, _pool = _load(data_dir)
    n_raters = int(data["rater"].num_nodes)
    del data
    tags = None
    recalls = {"R_intercept": [None] * 5, "R_coverage": [None] * 5}
    stopped = {"R_intercept": False, "R_coverage": False}
    memory_blocked = set()
    signatures = {name: run_signature(graph, name, steps=steps, batch=batch, hops=hops, width=width) for name in recalls}
    for name, signature in signatures.items():
        activate_run(out / name, signature)
    for seed in range(5):
        if stopped["R_intercept"] and stopped["R_coverage"]:
            break
        ranks = _available_ranks(out, seed, graph)
        if 2 not in ranks:
            continue
        features = note_features("2026-07-01", 12, seed, ranks=ranks)
        columns = {}
        if 1 in ranks and not stopped["R_intercept"]:
            columns["R_intercept"] = np.column_stack([features["rank1"], features["rank2"]])
        if not stopped["R_coverage"]:
            if tags is None:
                tags = tag_rates()
            columns["R_coverage"] = np.column_stack([features["coverage_min"], features["coverage_defined"], tags])
        for name, extra in columns.items():
            factory = relational_factory(
                n_raters, hops, width, n_features=2 + extra.shape[1], extra=torch.tensor(extra, dtype=torch.float32),
            )
            dependencies = {"rank2": file_digest(_factor_path(out, 2, seed))}
            if name == "R_intercept":
                dependencies["rank1"] = file_digest(_factor_path(out, 1, seed))
            else:
                dependencies["tags_archive"] = file_digest(snapshot_dir() / "ratings_pre_cutoff_48h.parquet")
            try:
                recall, hit = _fit_head(
                    name, factory, steps, batch, seed, data_dir, out / name,
                    signature=signatures[name], graph=graph, dependency=identity(dependencies),
                )
            except RuntimeError as exc:
                if not is_cuda_oom(exc):
                    raise
            else:
                recalls[name][seed] = recall
                stopped[name] = hit
                continue
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            memory_blocked.add(name)
            stopped[name] = True
            signature = run_signature(signatures[name], "blocked", reason="inherited CUDA regime")
            activate_run(out / name, signature, summary={
                "status": "not run", "blocker": "CUDA out of memory in inherited R regime", "batch_size": batch,
            })
    for name, values in recalls.items():
        if name in memory_blocked:
            continue
        payload = summarize_seeds(
            values if any(value is not None for value in values) else [],
            metric="recall_at_0.01", frozen_steps=steps, hops=hops, width=width, batch_size=batch,
        )
        payload["compared_with"] = "R"
        payload["interpretation"] = (
            "RelationalEncoder at the selected depth and width. "
            "Extra columns are frozen before the fit and do not change selection. " + SCORER_STATUS
        )
        write_run_summary(out / name, payload, signatures[name])


def summarize_primary(*, allow_unsigned: bool = False) -> None:
    from community_notes_early_graph_triage.report.assemble import publish_assembly, read_assembly_input

    root = _out("2026-07-01", 12)
    data_dir = _data("2026-07-01", 12)
    graph = graph_signature(data_dir)
    recalls = []
    rows = []
    for seed in range(5):
        source = factor_source(root, "rank1", seed, graph)
        qsmf = factor_source(root, "qsmf", seed, graph)
        report = read_assembly_input(
            qsmf.report, qsmf.report.with_suffix(".parquet"), qsmf.companion, graph=graph,
            source=source, allow_unsigned=allow_unsigned, reader=lambda result: result,
        )
        if report is not None:
            recalls.append(recall_at_one_percent(report))
        path = root / "ordinal" / f"seed_{seed}.json"
        report = read_assembly_input(
            path, graph=graph, source=source, allow_unsigned=allow_unsigned, reader=lambda result: result,
        )
        if report is not None:
            rows.append(report)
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
    graphs = {data_dir: graph}
    summary = summarize_seeds(recalls, metric="recall_at_0.01")
    publish_assembly(root / "qsmf" / "summary.json", summary, graphs, allow_unsigned)
    publish_assembly(root / "ordinal" / "summary.json", payload, graphs, allow_unsigned)
    print(f"qsmf seeds {len(recalls)} ordinal {payload['status']}", flush=True)


def _october_factor_map() -> np.ndarray:
    july_ids = pd.read_parquet(_data("2026-07-01", 12) / "rater_id_map.parquet")["rater_id"].astype(str)
    oct_ids = pd.read_parquet(_data("2026-10-01", 12) / "rater_id_map.parquet")["rater_id"].astype(str)
    index = {rater_id: i for i, rater_id in enumerate(july_ids)}
    return np.array([index.get(rater_id, -1) for rater_id in oct_ids], dtype=np.int64)


def transfer_october_factors() -> None:
    """Score October from the finished July–August factor fits. No new rounds."""
    coverage = remap_october()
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
    graph = graph_signature(data_dir)
    july_graph = graph_signature(_data("2026-07-01", 12))
    for name in ("rank1", "rank2", "qsmf"):
        signature = run_signature(graph, f"october-{name}", july_graph=july_graph)
        activate_run(out / name, signature)
        recalls = []
        fractions = []
        for seed in range(5):
            destination = out / name / f"seed_{seed}.json"
            fit_source = factor_source(source, name, seed, july_graph)
            dependency = fit_source.digest()
            if dependency is None:
                invalidate_result(destination, signature)
                continue
            report = scored_result(destination, signature=signature, dependency=dependency)
            if report is not None:
                recalls.append(report["holdout"]["at_frac"]["0.01"]["recall"])
                fractions.append(report.get("fitting_edge_fraction"))
                print(f"october {name} seed {seed} kept", flush=True)
                continue
            loaded = fit_source.read(lambda path: (file_digest(path), _load_npz(path)))
            if loaded is None:
                invalidate_result(destination, signature)
                continue
            dependency, fit = loaded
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
                scores, _factors = solve_factor_queue(u, n, values, holdout_notes, rater_of, fit)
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
                **peak_memory(),
            }
            publish_scored_result(
                destination, payload, holdout["note_id"], scores, signature=signature, graph=graph, dependency=dependency,
            )
            recalls.append(payload["holdout"]["at_frac"]["0.01"]["recall"])
            fractions.append(fraction)
            print(f"october {name} seed {seed} recall@1% {recalls[-1]} fitting fraction {fraction}", flush=True)
        summary = summarize_seeds(recalls, metric="recall_at_0.01", source="july-august fit", july_august_rater_fraction=coverage.get("july_august_rater_fraction"))
        summary["fitting_edge_fraction"] = fractions
        write_run_summary(out / name, summary, signature)
