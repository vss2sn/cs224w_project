"""Camp partitions and the 5 by 5 score grid.

Rank-2 seed j assigns every scored note to mixed, one_camp, or unassigned.
Cell (i, j) is Recall@1% of snapshot Helpful inside one camp, using method
seed i and partition j. The three ranges stay separate: across partitions at
a fixed method seed, across method seeds at a fixed partition, and the
diagonal. A deterministic method has one row. That row's range is partition
sensitivity.
"""

from __future__ import annotations

from itertools import chain

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.data.graph_files import holdout_frame, load_cutoff, rating_edges
from community_notes_early_graph_triage.data.identity import file_digest
from community_notes_early_graph_triage.models.factors import align_factors, camp_labels, coverage_values
from community_notes_early_graph_triage.metrics import SCORER_STATUS, outcome_targets, tie_capture
from community_notes_early_graph_triage.paths import graph_dir, ms, result_dir
from community_notes_early_graph_triage.report.assemble import (
    BASELINE_METHODS, SCORE_SEEDS, _completed_scores, publish_assembly, read_assembly_input,
)
from community_notes_early_graph_triage.study.signatures import graph_signature


def _per_note(note_index: np.ndarray, raters: np.ndarray, values: np.ndarray, n_notes: int):
    r_out = [np.empty(0, dtype=np.int64) for _ in range(n_notes)]
    v_out = [np.empty(0, dtype=np.float64) for _ in range(n_notes)]
    if len(note_index) == 0:
        return r_out, v_out
    order = np.argsort(note_index, kind="mergesort")
    notes = note_index[order]
    raters = raters[order]
    values = values[order]
    change = np.flatnonzero(np.diff(notes)) + 1
    bounds = np.concatenate([[0], change, [len(notes)]])
    for i, note in enumerate(notes[bounds[:-1]]):
        chunk_r = raters[int(bounds[i]) : int(bounds[i + 1])]
        chunk_v = values[int(bounds[i]) : int(bounds[i + 1])]
        uniq, idx = np.unique(chunk_r, return_index=True)
        r_out[int(note)] = uniq
        v_out[int(note)] = chunk_v[idx]
    return r_out, v_out


def _load_fit(path):
    with np.load(path) as blob:
        fit = {key: blob[key].copy() for key in blob.files}
    fit["mu"] = float(np.asarray(fit["mu"]).reshape(-1)[0])
    return fit


def _compact_on_edges(u: np.ndarray, n_raters: int, fit: dict, map_to_factor: np.ndarray | None) -> np.ndarray:
    fitted_raters = fit["rater_graph"]
    size = n_raters if map_to_factor is None else int(fitted_raters.max(initial=-1)) + 1
    compact = np.full(size, -1, dtype=np.int64)
    compact[fitted_raters] = np.arange(len(fitted_raters))
    if map_to_factor is None:
        return compact[u]
    factor_r = map_to_factor[u]
    out = np.full(len(u), -1, dtype=np.int64)
    # A rater present in the source graph need not be present in this seed's fit.
    known = (factor_r >= 0) & (factor_r < size)
    out[known] = compact[factor_r[known]]
    return out


def _assign(u, n, values, fit, n_raters, n_graph_notes: int, wanted: np.ndarray, map_to_factor):
    if len(fit["rater_graph"]) < 2:
        # A rank-2 SVD has fewer than two axes and no note can have two fitted raters.
        return np.full(len(wanted), "unassigned"), np.zeros(len(wanted)), np.zeros(len(wanted))
    rc = _compact_on_edges(u, n_raters, fit, map_to_factor)
    pos = np.full(n_graph_notes, -1, dtype=np.int64)
    pos[wanted] = np.arange(len(wanted))
    keep = (pos[n] >= 0) & (rc >= 0) if len(n) else np.array([], dtype=bool)
    raters, helpful = _per_note(pos[n[keep]], rc[keep], values[keep], len(wanted))
    aligned = align_factors(fit["f_u"], fit["n_train"])
    labels = np.array(camp_labels(aligned[:, 0], fit["n_train"], raters), dtype=str)
    minima, defined = coverage_values(aligned, fit["n_train"], raters, helpful)
    return labels, minima, defined


def _population(labels: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for name in ("mixed", "one_camp", "unassigned"):
        mask = labels == name
        out[name] = {"n": int(mask.sum()), "n_positive": int(y[mask].sum())}
    return out


def _slice_recall(scores: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float | None:
    if not np.any(mask) or int(y[mask].sum()) == 0:
        return None
    chosen_y = y[mask]
    k = max(1, int(round(0.01 * len(chosen_y))))
    expected = tie_capture(scores[mask], chosen_y, k)["positives_expected"]
    return float(expected / int(chosen_y.sum()))


def _expected(scores: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    chosen_y = y[mask]
    n = int(len(chosen_y))
    positives = int(chosen_y.sum()) if n else 0
    block = {}
    for frac in (0.01, 0.05, 0.10):
        k = max(1, int(round(frac * n))) if n else 0
        expected = 0.0 if n == 0 else tie_capture(scores[mask], chosen_y, k)["positives_expected"]
        block[f"{frac:.2f}"] = {
            "k": k,
            "n": n,
            "positives": positives,
            "expected": expected,
            "recall": (expected / positives) if positives else None,
        }
    return block


def _range_row(values: list) -> dict:
    if any(value is None for value in values):
        return {"values": values, "status": "incomplete"}
    arr = np.asarray(values, dtype=float)
    payload = {"values": [float(value) for value in values], "status": "done", "min": float(arr.min()), "max": float(arr.max())}
    if len(values) > 1:
        payload["mean"] = float(arr.mean())
        payload["std"] = float(arr.std(ddof=1))
    return payload


def _grid(cells: list[list], diagonal_pairs: list[tuple[int, int]] | None = None) -> dict:
    """Three ranges, kept separate. ``cells[i][j]`` is method seed i on partition j."""
    n_rows = len(cells)
    n_cols = len(cells[0]) if cells else 0
    across_partitions = [_range_row(row) for row in cells]
    across_seeds = []
    if n_rows > 1:
        for j in range(n_cols):
            across_seeds.append(_range_row([row[j] for row in cells]))
    if diagonal_pairs is None:
        diagonal_pairs = [(i, i) for i in range(n_rows)] if n_rows == n_cols else []
    diagonal = _range_row([cells[i][j] for i, j in diagonal_pairs]) if diagonal_pairs else None
    return {
        "cells": cells,
        "range_across_partitions_at_fixed_seed": across_partitions,
        "range_across_seeds_at_fixed_partition": across_seeds if n_rows > 1 else None,
        "diagonal": diagonal,
    }


def _partition_fits(root, graph, allow_unsigned):
    for seed in SCORE_SEEDS:
        report = root / f"seed_{seed}.json"
        path = root / f"seed_{seed}_factors.npz"
        # A published fit can partition notes even if its score parquet is missing.
        fit = read_assembly_input(
            report, path, graph=graph, allow_unsigned=allow_unsigned,
            reader=lambda _: (_load_fit(path), file_digest(path)),
        )
        if fit is not None:
            yield seed, fit


def camps(
    window: str = "2026-07-01", cutoff: int = 12, dev_start: str | None = "2026-08-01",
    dev_end: str | None = "2026-09-01", factor_window: str | None = None, *, allow_unsigned: bool = False,
) -> None:
    factor_window = factor_window or window
    data_dir = graph_dir(window, cutoff)
    graph = graph_signature(data_dir)
    root = result_dir(window, cutoff)
    factor_root = result_dir(factor_window, cutoff) / "rank2"
    factor_data = graph_dir(factor_window, cutoff)
    factor_graph = graph if factor_data == data_dir else graph_signature(factor_data)
    graphs = {data_dir: graph, factor_data: factor_graph}
    fits = _partition_fits(factor_root, factor_graph, allow_unsigned)
    first_fit = next(fits, None)
    methods = ["newest", "count", "mean", "rank1", "rank2", "rank2_spread", "qsmf", "G", "H", "C", "R"]
    population = {"holdout": {}, "dev": {}}
    coverage = {}
    report = {
        "interpretation": (
            "A camp is mixed, one_camp, or unassigned from aligned column 1 of rank-2 seed j. "
            "Cell (i, j) is Recall@1% of snapshot Helpful inside that camp. " + SCORER_STATUS
        ),
        "factor_window": factor_window,
        "population": population,
        "coverage": coverage,
        "methods": {},
    }
    if first_fit is None:
        report["status"] = "not run"
        report["blocker"] = "no completed rank-2 factors"
        report["methods"] = {name: {"status": "not run", "n_present": 0} for name in methods}
        publish_assembly(root / "camps" / "summary.json", report, graphs, allow_unsigned)
        print(f"camps {window} skipped; {report['blocker']}", flush=True)
        return
    data, note_ids, pool = load_cutoff(data_dir)
    note_ids = [str(note_id) for note_id in note_ids]
    index = {note_id: i for i, note_id in enumerate(note_ids)}
    holdout = holdout_frame(pool)
    y, _labeled, _hours = outcome_targets(holdout)
    holdout_graph = np.array([index[note_id] for note_id in holdout["note_id"]], dtype=np.int64)
    u, n, values = rating_edges(data)
    n_raters = int(data["rater"].num_nodes)
    n_graph_notes = int(data["note"].num_nodes)
    map_to_factor = None
    if factor_window != window:
        july_ids = pd.read_parquet(graph_dir(factor_window, cutoff) / "rater_id_map.parquet")["rater_id"].astype(str)
        oct_ids = pd.read_parquet(data_dir / "rater_id_map.parquet")["rater_id"].astype(str)
        july_index = {rater_id: i for i, rater_id in enumerate(july_ids)}
        map_to_factor = np.array([july_index.get(rater_id, -1) for rater_id in oct_ids], dtype=np.int64)
    partitions = []
    dev = None
    dev_y = None
    dev_graph = None
    if dev_start and dev_end:
        dev = pool.loc[(pool["created_ms"] >= ms(dev_start)) & (pool["created_ms"] < ms(dev_end))].reset_index(drop=True)
        dev_y = (dev["outcome"].to_numpy() == "positive").astype(np.int8)
        dev_graph = np.array([index[note_id] for note_id in dev["note_id"]], dtype=np.int64)
    partition_inputs = {}
    for seed, (fit, digest) in chain((first_fit,), fits):
        partition_inputs[seed] = digest
        labels, minima, defined = _assign(u, n, values, fit, n_raters, n_graph_notes, holdout_graph, map_to_factor)
        partitions.append(labels)
        population["holdout"][f"seed_{seed}"] = _population(labels, y)
        defined_mask = defined > 0
        coverage[f"seed_{seed}"] = {
            "fraction_defined": float(defined.mean()) if len(defined) else None,
            "mean_coverage_min_where_defined": float(minima[defined_mask].mean()) if defined_mask.any() else None,
        }
        if dev is not None and len(dev):
            dev_labels, _minima, _defined = _assign(u, n, values, fit, n_raters, n_graph_notes, dev_graph, map_to_factor)
            population["dev"][f"seed_{seed}"] = _population(dev_labels, dev_y)
        print(f"camps {window} partition {seed}", flush=True)
        del fit
    camp_names = ("mixed", "one_camp", "unassigned")
    partition_index = {seed: j for j, seed in enumerate(partition_inputs)}
    for name in methods:
        present = _completed_scores(root, name, window, cutoff, holdout["note_id"], graph=graph, allow_unsigned=allow_unsigned)
        n_expected = 1 if name in BASELINE_METHODS else len(SCORE_SEEDS)
        if not present:
            report["methods"][name] = {"status": "not run", "n_present": 0}
            continue
        diagonal_pairs = [(i, partition_index[seed]) for i, seed in enumerate(present) if seed in partition_index]
        score_rows = list(present.values())
        by_camp = {}
        for camp in camp_names:
            cells = []
            for scores in score_rows:
                cells.append([_slice_recall(scores, y, labels == camp) for labels in partitions])
            by_camp[camp] = _grid(cells, diagonal_pairs)
        if name not in BASELINE_METHODS:
            expected_key = "expected_helpful_diagonal"
            expected = [
                {camp: _expected(score_rows[i], y, partitions[j] == camp) for camp in camp_names}
                for i, j in diagonal_pairs
            ]
        else:
            expected_key = "expected_helpful_by_partition"
            expected = {camp: [_expected(score_rows[0], y, labels == camp) for labels in partitions] for camp in camp_names}
        complete = len(present) == n_expected and len(partitions) == len(SCORE_SEEDS)
        method = {
            "status": "done" if complete else "incomplete",
            "n_rows": len(score_rows),
            "n_partitions": len(partitions),
            "by_camp": by_camp,
            expected_key: expected,
        }
        if not complete:
            method.update(
                n_present=len(present),
                method_seeds=list(present),  # None denotes a deterministic score.
                partition_seeds=list(partition_inputs),
                diagonal_seeds=[seed for seed in present if seed in partition_index],
            )
        report["methods"][name] = method
        print(f"camps {window} {name}", flush=True)
    for seed, digest in partition_inputs.items():
        path = factor_root / f"seed_{seed}_factors.npz"
        current = read_assembly_input(
            factor_root / f"seed_{seed}.json", path, graph=factor_graph, allow_unsigned=allow_unsigned,
            reader=lambda _: file_digest(path),
        )
        if current != digest:
            raise RuntimeError(f"camp partition changed during assembly: {path}")
    publish_assembly(root / "camps" / "summary.json", report, graphs, allow_unsigned)
