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
    RELATION_VALUES, holdout_frame, load_cutoff as _load, load_graph, load_pool, rating_edges as _edges,
)
from community_notes_early_graph_triage.data.identity import CUTOFF_RECORD, cutoff_files, file_digest, read_record, write_record
from community_notes_early_graph_triage.data.score_files import load_aligned_scores
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.models.heads import CountMeanHead
from community_notes_early_graph_triage.paths import graph_dir as _data, ms as _ms, result_dir as _out
from community_notes_early_graph_triage.study.archive_map import (
    SEEDS, assert_checkpoint_depth, cutoff_dir, load_run_manifest, load_validated_method_scores,
    method_allows_unsigned, output_root, sources_fingerprint, study_writer,
    update_run_manifest,
)
from community_notes_early_graph_triage.study.artifacts import (
    FitSource, _completed_result, activate_run, artifact_lock, invalidate_result,
    read_result, scored_result, write_run_summary,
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


def _october_encoder(
    state,
    rows: list[int],
    *,
    mlp_depth: int = 1,
    feature_indices: tuple[int, ...] | None = None,
    n_features: int = 2,
):
    assert_checkpoint_depth(state, mlp_depth)
    if feature_indices is not None:
        model = TypedEncoder(
            len(rows) + 1, mlp_depth=mlp_depth, feature_indices=feature_indices,
        )
    else:
        model = TypedEncoder(len(rows) + 1, n_features=n_features, mlp_depth=mlp_depth)
    own = dict(state)
    raters = own["rater.weight"]
    own["rater.weight"] = torch.cat([raters[rows], raters.new_zeros(1, raters.shape[1])], dim=0)
    model.load_state_dict(own)
    return model


def _october_head(state, *, mlp_depth: int = 1):
    assert_checkpoint_depth(state, mlp_depth)
    model = CountMeanHead(mlp_depth=mlp_depth)
    model.load_state_dict(state)
    return model


def _selected_october_methods(manifest: dict, *, include_h: bool | None = None) -> list[tuple[str, int, str]]:
    """Return (name, depth, kind) for methods selected for October transfer."""
    depths = dict(manifest.get("verified_depths") or {})
    selected = list(manifest.get("october_selected_methods") or ())
    if not selected:
        selected = ["G_mlp1", "G_mlp2"]
        want_h = include_h if include_h is not None else True
        if want_h:
            selected.append("H_mlp2")
    transfers = []
    for name in selected:
        if name not in depths:
            raise SystemExit(f"manifest verified_depths is missing explicit depth for {name}")
        kind = "head" if name.startswith("H") else "encoder"
        transfers.append((name, int(depths[name]), kind))
    return transfers


def _depth_source(directory: Path, name: str, seed: int, graph: str, depth: int):
    checkpoint = directory / f"seed_{seed}.pt"

    def read_source(report):
        if not report.get("artifact_sha256") and not method_allows_unsigned(name, directory):
            return None
        blob = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if report.get("seed") != seed or blob.get("seed") != seed or report.get("steps") != blob.get("steps"):
            raise ValueError(f"inconsistent source metadata in {checkpoint}")
        assert_checkpoint_depth(blob["state_dict"], depth)
        return file_digest(checkpoint), blob

    return read_result(checkpoint.with_suffix(".json"), checkpoint, graph=graph, reader=read_source)


def validate_october_outputs(
    transfers: list[tuple[str, int, str]],
    method_map: dict[str, str],
    *,
    out: Path,
    july_graph: str,
    graph: str,
    note_ids: pd.Series | None = None,
) -> dict:
    """Check each complete output generation against its July checkpoints."""
    methods = {}
    for name, depth, _kind in transfers:
        source_dir = Path(method_map[name])
        directory = out / name
        active_path = directory / "active_run.json"
        active = read_record(active_path) or {}
        signature = active.get("run_signature")
        seeds = []
        for seed in SEEDS:
            issues = []
            recall = None
            destination = directory / f"seed_{seed}.json"
            try:
                source = _depth_source(source_dir, name, seed, july_graph, depth)
                if source is None:
                    raise ValueError("source checkpoint rejected")
                dependency, checkpoint = source
                if not signature:
                    raise ValueError("October generation is missing")
                with artifact_lock(directory, shared=True):
                    report = _completed_result(
                        destination, destination.with_suffix(".parquet"), destination.with_suffix(".pt"),
                        graph=graph, dependency=dependency, signature=signature,
                    )
                    if report is None or not report.get("artifact_sha256"):
                        raise ValueError("October output missing or invalid")
                    if (report.get("mlp_depth") != depth or report.get("seed") != seed
                            or report.get("steps") != checkpoint["steps"]):
                        raise ValueError("October output metadata disagrees with the source")
                    if note_ids is not None:
                        load_aligned_scores(destination.with_suffix(".parquet"), note_ids, exact=True)
                    recall = float(report["holdout"]["at_frac"]["0.01"]["recall"])
                    if not 0 <= recall <= 1:
                        raise ValueError("invalid October recall")
            except (OSError, ValueError, TypeError, RuntimeError, KeyError, pickle.UnpicklingError) as exc:
                issues.append(str(exc))
            seeds.append({"seed": seed, "ok": not issues, "issues": issues, "recall": recall})
        n_ok = sum(row["ok"] for row in seeds)
        methods[name] = {
            "n_ok": n_ok, "n_expected": len(SEEDS), "seeds": seeds,
            "status": "done" if n_ok == len(SEEDS) else "incomplete", "run_signature": signature,
        }
    return {"complete": all(row["status"] == "done" for row in methods.values()), "methods": methods}


def _published_october_coverage(directory: Path) -> dict:
    blob = load_graph(directory)
    ids = _graph_rater_ids(blob)
    if not ids or ids[-1] != OCTOBER_SENTINEL:
        raise RuntimeError("October graph needs remapping. Prepare it with october-graph in a separate data directory.")
    return _coverage(blob, len(ids) - 1)


def _finish_october_reports(out, validation, transfers, coverage, note_ids, graph):
    missing = []
    for name in ("count", "mean", "newest"):
        try:
            load_validated_method_scores(name, out / name, note_ids, graph=graph, allow_unsigned=False)
            recall = read_record(out / name / "metrics.json")["at_frac"]["0.01"]["recall"]
            if not 0 <= float(recall) <= 1:
                raise ValueError("invalid baseline recall")
        except (ValueError, TypeError, KeyError):
            missing.append(name)
    if missing:
        score_baselines(OCTOBER, 12, out=out, methods=tuple(missing))
        for name in missing:
            load_validated_method_scores(name, out / name, note_ids, graph=graph, allow_unsigned=False)
    for name, depth, _kind in transfers:
        method = validation["methods"][name]
        summary = summarize_seeds(
            [row["recall"] for row in method["seeds"]], metric="recall_at_0.01",
            source="july-august refit", mlp_depth=depth, **coverage,
        )
        if read_record(out / name / "summary.json") != summary:
            write_run_summary(out / name, summary, method["run_signature"])


@study_writer
def score_october_from_manifest(*, include_h: bool | None = None) -> None:
    """Use verified July–August checkpoints and a read-only remapped October graph."""
    manifest = load_run_manifest()
    if manifest is None:
        raise SystemExit("missing run_manifest.json; run verify-mlp first")
    update_run_manifest(
        {"october_depth_transfer": False}, invalidate=("october_validation", "october_methods"),
    )
    if manifest.get("verify_status") != "ok":
        raise SystemExit("verify_status is not ok; refuse October transfer")
    method_map = dict(manifest.get("method_map") or {})
    transfers = _selected_october_methods(manifest, include_h=include_h)
    selected_names = tuple(name for name, _, _ in transfers)
    try:
        for name in selected_names:
            directory = Path(method_map[name])
            for seed in SEEDS:
                for suffix in (".json", ".pt"):
                    part = directory / f"seed_{seed}{suffix}"
                    if not part.is_file():
                        raise FileNotFoundError(part)
    except (KeyError, FileNotFoundError) as exc:
        update_run_manifest({
            "october_methods": list(selected_names),
            "october_validation": {"complete": False, "blocker": str(exc)},
        })
        raise SystemExit(f"selected October source incomplete: {exc}") from exc

    july_dir = _data("2026-07-01", 12)
    oct_dir = _data(OCTOBER, 12)
    out = cutoff_dir(output_root(), OCTOBER, 12)
    graph, july_graph = graph_signature(oct_dir), graph_signature(july_dir)
    sources = sources_fingerprint(method_map, selected_names, kind="checkpoints")
    coverage = _published_october_coverage(oct_dir)
    note_ids = holdout_frame(load_pool(oct_dir))["note_id"]
    prior = validate_october_outputs(
        transfers, method_map, out=out, july_graph=july_graph, graph=graph, note_ids=note_ids,
    )

    def finish(validation):
        if validation["complete"]:
            _finish_october_reports(out, validation, transfers, coverage, note_ids, graph)
            if (graph_signature(oct_dir) != graph or graph_signature(july_dir) != july_graph
                    or sources_fingerprint(method_map, selected_names, kind="checkpoints") != sources):
                raise SystemExit("October inputs changed during transfer; rerun the command")
        update_run_manifest({
            "method_map": {f"october_{name}": str(out / name) for name in selected_names},
            "october_methods": list(selected_names),
            "october_depth_transfer": validation["complete"],
            "october_validation": validation,
        })
        if not validation["complete"]:
            raise SystemExit("October outputs failed validation; see the manifest for per-seed failures")

    if prior["complete"]:
        finish(prior)
        print(f"october reuse ok for {', '.join(selected_names)} ({len(SEEDS) * len(transfers)} seeds)", flush=True)
        return

    july_data, july_notes, july_pool = _load(july_dir)
    _degree_mask, fit_degree, loss_degree, _rows, _labels = _prepare(
        july_data, july_pool, july_notes, _ms("2026-09-01"),
    )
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

    for name, depth, kind in transfers:
        if prior["methods"].get(name, {}).get("status") == "done":
            continue
        source_dir = Path(method_map[name])
        signature = run_signature(graph, f"october-{name}", july_graph=july_graph, mlp_depth=depth)
        activate_run(out / name, signature)
        for seed in SEEDS:
            destination = out / name / f"seed_{seed}.json"
            loaded = _depth_source(source_dir, name, seed, july_graph, depth)
            if loaded is None:
                invalidate_result(destination, signature)
                continue
            dependency, blob = loaded
            if scored_result(
                destination, destination.with_suffix(".pt"), signature=signature, dependency=dependency, graph=graph,
            ) is not None:
                continue
            state = blob["state_dict"]
            if kind == "head":
                model = _october_head(state, mlp_depth=depth).to(device)
            else:
                model = _october_encoder(state, rows, mlp_depth=depth).to(device)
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
                "mlp_depth": depth,
            }
            if "step_unit" in blob:
                fitted["step_unit"] = blob["step_unit"]
            report = score_holdout(fitted, _ms("2026-10-01"), destination)
            print(f"october {name} seed {seed} recall@1% {report['holdout']['at_frac']['0.01']['recall']}", flush=True)
            del model
    finish(validate_october_outputs(
        transfers, method_map, out=out, july_graph=july_graph, graph=graph, note_ids=note_ids,
    ))
