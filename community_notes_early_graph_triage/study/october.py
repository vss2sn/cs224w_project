"""Recover the October rater remap and score transferred checkpoints."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from community_notes_early_graph_triage.config import results_root
from community_notes_early_graph_triage.data.build_windows import (
    OCTOBER, OCTOBER_GRAPH_STAGE, OCTOBER_JOURNAL, OCTOBER_MAP_STAGE, OCTOBER_SENTINEL,
    october_remap_lock, read_rater_map, read_remap_report,
)
from community_notes_early_graph_triage.data.graph_files import (
    RELATION_VALUES, load_cutoff as _load, load_graph, rating_edges as _edges,
)
from community_notes_early_graph_triage.data.identity import CUTOFF_RECORD, cutoff_files, file_digest, read_record, write_record
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.models.heads import CountMeanHead
from community_notes_early_graph_triage.paths import graph_dir as _data, ms as _ms, result_dir as _out
from community_notes_early_graph_triage.study.artifacts import (
    FitSource, activate_run, invalidate_result, scored_result, write_run_summary,
)
from community_notes_early_graph_triage.study.baseline_runs import score_baselines
from community_notes_early_graph_triage.study.fit import _prepare, score_holdout
from community_notes_early_graph_triage.study.runtime import peak_memory, summarize_seeds
from community_notes_early_graph_triage.study.signatures import graph_signature, run_signature


def _atomic_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".october-report-") as directory:
        staged = Path(directory) / path.name
        with staged.open("w") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, path)


def _read_graph_file(path: Path) -> dict | None:
    # Recovery intentionally bypasses the normal reader's pending-pair guard.
    try:
        return torch.load(path, weights_only=False)
    except (OSError, EOFError, RuntimeError, pickle.UnpicklingError):
        return None


def _graph_rater_ids(blob: dict) -> list[str]:
    ids = blob["rater_ids"]
    if len(ids) != blob["graph"]["rater"].num_nodes:
        raise ValueError("October graph rater IDs do not match its node count")
    if OCTOBER_SENTINEL in ids and (ids[-1] != OCTOBER_SENTINEL or ids.count(OCTOBER_SENTINEL) != 1):
        raise ValueError("October graph has an invalid sentinel index")
    return ids


def _remap_graph(october: dict) -> dict:
    july_dir = _data("2026-07-01", 12)
    july = load_graph(july_dir)
    july_ids = july["rater_ids"]
    # The graph's embedded IDs describe its indices even if the published
    # parquet is from the other side of a legacy swap.
    oct_ids = _graph_rater_ids(october)
    created = july["graph"]["note"].created_ms.cpu().numpy()
    u, n, _v = _edges(july["graph"])
    ja = np.zeros(len(july_ids), dtype=bool)
    ja[np.unique(u[created[n] < _ms("2026-09-01")])] = True
    ja_ids = [rater_id for rater_id, keep in zip(july_ids, ja) if keep]
    ja_index = {rater_id: i for i, rater_id in enumerate(ja_ids)}
    sentinel = len(ja_ids)
    mapping = np.array([ja_index.get(rater_id, sentinel) for rater_id in oct_ids], dtype=np.int64)
    graph = october["graph"]
    for relation in RELATION_VALUES:
        forward = graph["rater", relation, "note"].edge_index
        if forward.numel():
            forward = forward.clone()
            forward[0] = torch.tensor(mapping[forward[0].cpu().numpy()], dtype=torch.long)
            graph["rater", relation, "note"].edge_index = forward
        backward = graph["note", f"rev_{relation}", "rater"].edge_index
        if backward.numel():
            backward = backward.clone()
            backward[1] = torch.tensor(mapping[backward[1].cpu().numpy()], dtype=torch.long)
            graph["note", f"rev_{relation}", "rater"].edge_index = backward
    graph["rater"].num_nodes = sentinel + 1
    return {**october, "rater_ids": ja_ids + [OCTOBER_SENTINEL]}


def _coverage(blob: dict, sentinel: int) -> dict:
    graph = blob["graph"]
    n_edges = n_known = 0
    for relation in RELATION_VALUES:
        forward = graph["rater", relation, "note"].edge_index[0].cpu().numpy()
        backward = graph["note", f"rev_{relation}", "rater"].edge_index[1].cpu().numpy()
        for indices in (forward, backward):
            if indices.size and (indices.min() < 0 or indices.max() > sentinel):
                raise ValueError("October remapped graph has out-of-range rater indices")
        n_edges += len(forward)
        n_known += int((forward < sentinel).sum())
    return {
        "july_august_rater_fraction": n_known / n_edges if n_edges else None,
        "n_edges": n_edges,
        "n_known_rater_edges": n_known,
        "n_july_august_raters": sentinel,
        "sentinel": sentinel,
        "remap_status": "complete",
    }


def _recover_remap(directory: Path) -> dict:
    graph_path = directory / "hetero_graph.pt"
    map_path = directory / "rater_id_map.parquet"
    graph_stage = directory / OCTOBER_GRAPH_STAGE
    map_stage = directory / OCTOBER_MAP_STAGE
    journal = directory / OCTOBER_JOURNAL
    receipt = directory / CUTOFF_RECORD
    record = read_record(receipt)
    journal_record = read_remap_report(journal)
    pending = journal_record if journal_record and journal_record.get("remap_status") == "pending" else None
    remap_files = (pending or {}).get("remap_files", {})
    if receipt.exists():
        expected = (record or {}).get("files")
        actual = cutoff_files(directory, require=False)
        mutable = {graph_path.name, map_path.name}
        if (
            not isinstance(expected, dict)
            or expected.keys() != (actual.keys() | mutable)
            or any(actual.get(name) != expected[name] for name in expected.keys() - mutable)
            or (pending is None and actual != expected)
            or (remap_files and any(
                actual.get(name) not in (expected[name], remap_files.get(name)) for name in mutable
            ))
        ):
            raise RuntimeError(f"October cutoff artifacts do not match their receipt; rerun build_windows ({directory})")
    july_graph = _data("2026-07-01", 12) / "hetero_graph.pt"
    july_hash = file_digest(july_graph) if july_graph.is_file() else None
    remapped_from = (pending or {}).get("july_graph_sha256") or (record or {}).get("october_july_graph_sha256")
    if remapped_from is not None and remapped_from != july_hash and (pending is None or july_hash is not None):
        raise RuntimeError("July graph changed after the October remap; rebuild the October cutoff with build_windows")

    active = _read_graph_file(graph_path)
    active_ids = _graph_rater_ids(active) if active is not None else []
    replace_graph = OCTOBER_SENTINEL not in active_ids
    write_graph_stage = False
    if replace_graph:
        staged = None
        if record is None or (pending is not None and (
            not remap_files or (graph_stage.is_file() and file_digest(graph_stage) == remap_files.get(graph_path.name))
        )):
            staged = _read_graph_file(graph_stage)
        # A legacy writer could crash during staging. Only a usable remapped
        # graph for this window is eligible for publication.
        if staged is not None:
            try:
                staged_ids = _graph_rater_ids(staged)
                if OCTOBER_SENTINEL not in staged_ids or (active is not None and staged["note_ids"] != active["note_ids"]):
                    staged = None
                else:
                    _coverage(staged, len(staged_ids) - 1)
            except (AttributeError, KeyError, TypeError, ValueError):
                staged = None
        if staged is not None:
            blob = staged
        elif active is not None:
            blob = _remap_graph(active)
            write_graph_stage = True
        else:
            raise RuntimeError(f"No usable October graph found for remap recovery ({directory})")
    else:
        blob = active

    rater_ids = _graph_rater_ids(blob)
    report = _coverage(blob, len(rater_ids) - 1)
    replace_map = read_rater_map(map_path) != rater_ids
    if replace_graph or replace_map or graph_stage.exists() or map_stage.exists() or journal_record != report:
        with TemporaryDirectory(dir=directory, prefix=".october-remap-") as tmp:
            staged_dir = Path(tmp)
            if write_graph_stage:
                path = staged_dir / graph_stage.name
                torch.save(blob, path)
                os.replace(path, graph_stage)
            if replace_map and read_rater_map(map_stage) != rater_ids:
                path = staged_dir / map_stage.name
                pd.DataFrame({"rater_id": rater_ids}).to_parquet(path, index=False)
                os.replace(path, map_stage)
        new_hashes = {
            graph_path.name: file_digest(graph_stage if replace_graph else graph_path),
            map_path.name: file_digest(map_stage if replace_map else map_path),
        }
        remapped_from = remapped_from or july_hash
        _atomic_report(journal, {
            **report, "remap_status": "pending", "remap_files": new_hashes, "july_graph_sha256": remapped_from,
        })
        if replace_graph:
            os.replace(graph_stage, graph_path)
        if replace_map:
            os.replace(map_stage, map_path)
        graph_stage.unlink(missing_ok=True)
        map_stage.unlink(missing_ok=True)
        if record is not None:
            write_record(receipt, {
                **record, "files": {**record["files"], **new_hashes},
                "october_july_graph_sha256": remapped_from,
            })
        _atomic_report(journal, report)
    if write_graph_stage:
        print(f"october july-august rater fraction {report['july_august_rater_fraction']}", flush=True)
    return report


def remap_october() -> dict:
    """Recover the shared graph/map pair and publish coverage to this results root."""
    directory = _data(OCTOBER, 12)
    marker = results_root() / OCTOBER / "rater_coverage.json"
    with october_remap_lock(directory):
        report = _recover_remap(directory)
        existing = read_remap_report(marker)
        # Historical completed reports predate the optional status field.
        if existing == {key: value for key, value in report.items() if key != "remap_status"}:
            return existing
        if existing != report:
            _atomic_report(marker, report)
        return report


def score_october() -> None:
    """Score October from the July–August checkpoints. No new training rounds."""
    coverage = remap_october()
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = _out("2026-10-01", 12)
    graph, july_graph = graph_signature(oct_dir), graph_signature(july_dir)
    for name, build in (
        ("G", lambda state: _october_encoder(state, rows)),
        ("H", lambda state: _october_head(state)),
    ):
        signature = run_signature(graph, f"october-{name}", july_graph=july_graph)
        activate_run(out / name, signature)
        recalls = []
        for seed in range(5):
            source = _out("2026-07-01", 12) / name / f"seed_{seed}.pt"
            destination = out / name / f"seed_{seed}.json"
            fit_source = FitSource(source.with_suffix(".json"), source, july_graph)
            dependency = fit_source.digest()
            if dependency is None:
                invalidate_result(destination, signature)
                continue
            report = scored_result(destination, destination.with_suffix(".pt"), signature=signature, dependency=dependency)
            if report is not None:
                recalls.append(report["holdout"]["at_frac"]["0.01"]["recall"])
                continue
            loaded = fit_source.read(lambda path: (file_digest(path), torch.load(path, weights_only=True, map_location="cpu")))
            if loaded is None:
                invalidate_result(destination, signature)
                continue
            dependency, blob = loaded
            model = build(blob["state_dict"]).to(device)
            fitted = {
                "seed": seed,
                "steps": blob["steps"],
                "batch_size": None,
                "wall_seconds": 0.0,
                "peak_rss_kb": peak_memory()["peak_rss_kb"],
                "peak_gpu_bytes": peak_memory()["peak_gpu_bytes"],
                "state_dict": model.state_dict(),
                "model": model,
                "data": oct_data,
                "note_ids": oct_notes,
                "pool": oct_pool,
                "fit_degree": fit_oct,
                "loss_degree": loss_oct,
                "device": device,
                "data_dir": oct_dir,
                "graph_signature": graph,
                "dependency_signature": dependency,
                "run_signature": signature,
            }
            if "step_unit" in blob:
                fitted["step_unit"] = blob["step_unit"]
            report = score_holdout(fitted, _ms("2026-10-01"), destination)
            recalls.append(report["holdout"]["at_frac"]["0.01"]["recall"])
            print(f"october {name} seed {seed} recall@1% {recalls[-1]}", flush=True)
            del model
        summary = summarize_seeds(recalls, metric="recall_at_0.01", source="july-august refit", **coverage)
        write_run_summary(out / name, summary, signature)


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
