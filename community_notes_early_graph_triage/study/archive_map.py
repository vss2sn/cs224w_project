"""Absolute archive/output path map for results_next consumers."""

from __future__ import annotations

import hashlib
import json
import os
from functools import wraps
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from community_notes_early_graph_triage.config import CODE_ROOT
from community_notes_early_graph_triage.data.identity import file_digest, read_record, write_record
from community_notes_early_graph_triage.data.score_files import load_aligned_scores
from community_notes_early_graph_triage.study.artifacts import (
    FACTOR_COMPANIONS, _completed_result, _readable, artifact_lock,
)

_RESULTS_PARENT = CODE_ROOT.parent / "final" if CODE_ROOT.parent.name == "project" else CODE_ROOT
ARCHIVE_ROOT = _RESULTS_PARENT / "results"
OUTPUT_ROOT = _RESULTS_PARENT / "results_next"
WINDOW = "2026-07-01"
CUTOFF = 12
SEEDS = tuple(range(5))

# Logical method name -> (root_kind, relative family directory name under cutoff_12)
ARCHIVED_METHODS = {
    "G_mlp1": ("archive", "G_mlp1"),
    "G_mlp2": ("archive", "G_mlp2"),
    "count": ("archive", "count"),
    "mean": ("archive", "mean"),
    "newest": ("archive", "newest"),
    "rank1": ("archive", "rank1"),
    "rank2": ("archive", "rank2"),
    "G": ("archive", "G"),
    "H": ("archive", "H"),
    "C": ("archive", "C"),
    "R": ("archive", "R"),
}

NEW_METHODS = {
    "H_mlp2": ("output", "H_mlp2"),
    "C_mlp2": ("output", "C_mlp2"),
    "G_mean_mlp2": ("output", "G_mean_mlp2"),
}

VERIFIED_DEPTH = {"G_mlp1": 1, "G_mlp2": 2, "H_mlp2": 2, "C_mlp2": 2, "G_mean_mlp2": 2}

# Manifest keys that depend on September score tables.
SEPTEMBER_DEPENDENT_KEYS = (
    "matched_summary",
    "subgroup_summary",
    "seed_overlap",
    "rater_coverage_summary",
    "dropped_summary",
    "september_checks_ok",
)
# Manifest keys that depend on July checkpoint sources used for October transfer.
OCTOBER_DEPENDENT_KEYS = (
    "october_depth_transfer",
    "october_methods",
    "october_validation",
)
ABLATION_DEPENDENT_KEYS = ("depth2_ablation_selection",)
# Full clear on verify failure / graph change.
DEPENDENT_MANIFEST_KEYS = (
    *SEPTEMBER_DEPENDENT_KEYS,
    *ABLATION_DEPENDENT_KEYS,
    *OCTOBER_DEPENDENT_KEYS,
)

# Archived baselines / factors that may lack graph signatures on historical metrics.
UNSIGNED_BASELINES = frozenset({
    "count", "mean", "newest", "rank1", "rank2", "qsmf", "rank2_spread",
})
# Legacy neural families that omit mlp_depth / artifact digests on seed reports.
LEGACY_NEURAL = frozenset({"G_mlp1", "G_mlp2", "G", "H", "C", "R"})
BASELINE_METHODS = frozenset({"count", "mean", "newest"})
_UNSET = object()


def method_allows_unsigned(name: str, directory: Path) -> bool:
    """Only known historical archive artifacts may omit digests / graph fields."""
    directory = Path(directory).resolve()
    return (
        name in UNSIGNED_BASELINES | LEGACY_NEURAL
        and directory.name == name
        and directory.is_relative_to(archive_root())
    )


def archive_root() -> Path:
    return Path(os.environ.get("ARCHIVE_RESULTS_ROOT", ARCHIVE_ROOT)).resolve()


def output_root() -> Path:
    return Path(os.environ.get("RESULTS_ROOT", OUTPUT_ROOT)).resolve()


def study_writer(run):
    """Serialize cooperating study writers across a complete operation."""
    @wraps(run)
    def locked(*args, **kwargs):
        root = output_root()
        archive = archive_root()
        if root.is_relative_to(archive) or archive.is_relative_to(root):
            raise SystemExit(f"study output and archive must use separate directories: {root}, {archive}")
        lock = root / ".study-writer"
        lock.mkdir(parents=True, exist_ok=True)
        with artifact_lock(lock):
            return run(*args, **kwargs)

    return locked


def cutoff_dir(root: Path, window: str = WINDOW, cutoff: int = CUTOFF) -> Path:
    return root / window / f"cutoff_{cutoff}"


def method_source_dir(name: str, *, window: str = WINDOW, cutoff: int = CUTOFF) -> Path:
    catalog = {**ARCHIVED_METHODS, **NEW_METHODS}
    if name not in catalog:
        raise KeyError(f"unknown method {name}")
    kind, family = catalog[name]
    root = archive_root() if kind == "archive" else output_root()
    return cutoff_dir(root, window, cutoff) / family


def default_method_map(
    *,
    methods: tuple[str, ...] | None = None,
    window: str = WINDOW,
    cutoff: int = CUTOFF,
) -> dict[str, str]:
    names = methods or tuple({**ARCHIVED_METHODS, **NEW_METHODS})
    return {name: str(method_source_dir(name, window=window, cutoff=cutoff)) for name in names}


def seed_report_path(directory: Path, seed: int) -> Path:
    return directory / f"seed_{seed}.json"


def seed_score_path(directory: Path, seed: int) -> Path:
    return directory / f"seed_{seed}.parquet"


def seed_checkpoint_path(directory: Path, seed: int) -> Path:
    return directory / f"seed_{seed}.pt"


def baseline_paths(directory: Path) -> tuple[Path, Path]:
    return directory / "metrics.json", directory / "scores.parquet"


def require_five_seeds(directory: Path, *, require_checkpoint: bool = False) -> list[Path]:
    """Return seed report paths when all five seeds are present and readable."""
    reports = []
    missing = []
    for seed in SEEDS:
        report = seed_report_path(directory, seed)
        score = seed_score_path(directory, seed)
        companions = [score]
        if require_checkpoint:
            companions.append(seed_checkpoint_path(directory, seed))
        if not report.is_file() or not all(_readable(path) for path in companions):
            missing.append(seed)
            continue
        if read_record(report) is None:
            missing.append(seed)
            continue
        reports.append(report)
    if missing:
        raise FileNotFoundError(
            f"{directory} is missing complete seeds {missing}; need seed_0..seed_4"
        )
    return reports


def require_mapped_seeds(
    method_map: dict[str, str],
    methods: tuple[str, ...],
    *,
    require_checkpoint: bool = False,
) -> dict[str, list[Path]]:
    found = {}
    for name in methods:
        if name not in method_map:
            raise KeyError(f"method {name} is absent from the path map")
        directory = Path(method_map[name])
        if name in ("count", "mean", "newest"):
            metrics, scores = baseline_paths(directory)
            if not metrics.is_file() or not _readable(scores) or read_record(metrics) is None:
                raise FileNotFoundError(f"{directory} is missing baseline metrics/scores")
            found[name] = [metrics]
        else:
            found[name] = require_five_seeds(directory, require_checkpoint=require_checkpoint)
    return found


def mlp_depth_from_state_dict(state: dict) -> int:
    """Infer scoring-head hidden depth from Linear layer indices in ``mlp.*``."""
    weights = []
    for key in state:
        parts = key.split(".")
        if len(parts) == 3 and parts[0] == "mlp" and parts[1].isdigit() and parts[2] == "weight":
            weights.append(int(parts[1]))
    if not weights:
        raise ValueError("checkpoint has no mlp.* weights")
    # build_score_mlp: Linear, ReLU, (Linear, ReLU)*(depth-1), Linear
    # last Linear index = 2 * depth
    last = max(weights)
    if last < 2 or sorted(weights) != list(range(0, last + 1, 2)):
        raise ValueError("checkpoint scoring head has missing or unexpected linear layers")
    previous_width = None
    for layer in range(0, last + 1, 2):
        weight = state[f"mlp.{layer}.weight"]
        bias = state.get(f"mlp.{layer}.bias")
        if (not isinstance(weight, torch.Tensor) or weight.ndim != 2 or not weight.numel()
                or not isinstance(bias, torch.Tensor) or bias.shape != (weight.shape[0],)
                or (previous_width is not None and weight.shape[1] != previous_width)):
            raise ValueError(f"invalid scoring head tensors at mlp.{layer}")
        previous_width = weight.shape[0]
    if previous_width != 1:
        raise ValueError("checkpoint scoring head must produce one logit")
    depth = last // 2
    return depth


def assert_checkpoint_depth(state: dict, expected_depth: int) -> int:
    inferred = mlp_depth_from_state_dict(state)
    if inferred != int(expected_depth):
        raise ValueError(
            f"checkpoint mlp depth {inferred} does not match verified depth {expected_depth}"
        )
    return inferred


def write_run_manifest(path: Path, payload: dict) -> None:
    """Atomically replace the manifest JSON. Callers merge before writing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_record(path, payload)


def load_run_manifest(path: Path | None = None) -> dict | None:
    return read_record(path or (output_root() / "run_manifest.json"))


def update_run_manifest(
    updates: dict,
    *,
    path: Path | None = None,
    invalidate: tuple[str, ...] | None = None,
    clear_dependents_if: bool = False,
    remove: tuple[str, ...] | None = None,
) -> dict:
    """Merge ``updates`` into the existing manifest; optionally drop dependent keys.

    The low-level writer still replaces the file atomically. Merge and dependency
    invalidation live here, where the caller knows which entries remain valid.
    """
    destination = path or (output_root() / "run_manifest.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with artifact_lock(destination.parent):
        current = read_record(destination) or {}
        merged = {**current, **updates}
        for key in ("method_map", "verified_depths"):
            if key in updates:
                merged[key] = {**(current.get(key) or {}), **updates[key]}
        drop = list(invalidate or ())
        if clear_dependents_if:
            drop.extend(DEPENDENT_MANIFEST_KEYS)
        drop.extend(remove or ())
        for key in drop:
            merged.pop(key, None)
        write_record(destination, merged)
        return merged


def dump_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _field_provided(payload: dict | None, key: str) -> bool:
    return isinstance(payload, dict) and key in payload


def _digest_for(path: Path) -> str:
    return file_digest(path) if path.is_file() else "missing"


def _stable_tree_digest(parts: dict[str, str]) -> str:
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def _validate_seed_bundle(
    directory: Path,
    seed: int,
    *,
    graph: str,
    expected_depth: int | None = None,
    expected_steps: int | None = None,
    expected_batch_size: object = _UNSET,
    expected_step_unit: object = _UNSET,
    selection: dict | None = None,
    legacy: bool = False,
    require_digest: bool = False,
) -> dict:
    """Validate one seed report + scores (+ checkpoint) under the artifact lock rules."""
    report_path = seed_report_path(directory, seed)
    score_path = seed_score_path(directory, seed)
    checkpoint_path = seed_checkpoint_path(directory, seed)
    missing = []
    issues = []
    need_checkpoint = checkpoint_path.is_file() or expected_depth is not None
    companions = [score_path]
    if need_checkpoint:
        companions.append(checkpoint_path)
    report = _completed_result(report_path, *companions, graph=graph)
    if report is None:
        raise ValueError(f"{report_path} failed artifact validation (active run, digest, or graph)")
    if report.get("seed") != seed:
        issues.append(f"seed field {report.get('seed')}")
    if expected_steps is not None and _field_provided(report, "steps") and report["steps"] != expected_steps:
        issues.append(f"steps {report.get('steps')} != {expected_steps}")
    if report.get("graph_signature") not in (None, graph):
        issues.append("graph_signature mismatch")
    if report.get("graph_signature") is None:
        if legacy:
            missing.append("graph_signature")
        else:
            issues.append("missing graph_signature")
    if report.get("artifact_sha256") is None:
        if legacy and not require_digest:
            missing.append("artifact_sha256")
        else:
            issues.append("missing artifact_sha256")
    else:
        for part in companions:
            if not part.is_file():
                continue
            stored = report["artifact_sha256"].get(part.name)
            actual = file_digest(part)
            if stored != actual:
                issues.append(f"digest mismatch for {part.name}")

    checkpoint_depth = None
    blob = None
    if need_checkpoint and not checkpoint_path.is_file():
        issues.append("missing checkpoint")
    elif checkpoint_path.is_file():
        blob = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
        if not isinstance(blob, dict):
            issues.append("checkpoint missing usable state_dict")
            blob = {}
        state = blob.get("state_dict")
        if not isinstance(state, dict) or not state:
            issues.append("checkpoint missing usable state_dict")
        else:
            try:
                checkpoint_depth = mlp_depth_from_state_dict(state)
            except ValueError as exc:
                issues.append(str(exc))
            if expected_depth is not None and checkpoint_depth is not None:
                try:
                    assert_checkpoint_depth(state, expected_depth)
                except ValueError as exc:
                    issues.append(str(exc))
            if report.get("mlp_depth") is not None and checkpoint_depth is not None:
                if int(report["mlp_depth"]) != checkpoint_depth:
                    issues.append("report mlp_depth contradicts checkpoint shape")

        if _field_provided(report, "seed") and _field_provided(blob, "seed") and report["seed"] != blob["seed"]:
            issues.append(
                f"seed contradiction: report={report['seed']!r} vs checkpoint={blob['seed']!r}"
            )
        if _field_provided(report, "steps") and _field_provided(blob, "steps") and report["steps"] != blob["steps"]:
            issues.append(
                f"steps contradiction: report={report['steps']!r} vs checkpoint={blob['steps']!r}"
            )
        if expected_steps is not None and _field_provided(blob, "steps") and blob["steps"] != expected_steps:
            issues.append(f"checkpoint steps {blob['steps']} != {expected_steps}")

        if _field_provided(report, "batch_size") and _field_provided(blob, "batch_size"):
            if report["batch_size"] != blob["batch_size"]:
                issues.append(
                    f"batch_size contradiction: report={report['batch_size']!r} "
                    f"vs checkpoint={blob['batch_size']!r}"
                )
        if expected_batch_size is not _UNSET:
            if _field_provided(report, "batch_size") and report["batch_size"] != expected_batch_size:
                issues.append(f"report batch_size {report['batch_size']!r} != {expected_batch_size!r}")
            if _field_provided(blob, "batch_size") and blob["batch_size"] != expected_batch_size:
                issues.append(f"checkpoint batch_size {blob['batch_size']!r} != {expected_batch_size!r}")

        if _field_provided(report, "step_unit") and _field_provided(blob, "step_unit"):
            if report["step_unit"] != blob["step_unit"]:
                issues.append(
                    f"step_unit contradiction: report={report['step_unit']!r} "
                    f"vs checkpoint={blob['step_unit']!r}"
                )
        if expected_step_unit is not _UNSET:
            if _field_provided(report, "step_unit") and report["step_unit"] != expected_step_unit:
                issues.append(f"report step_unit {report['step_unit']!r} != {expected_step_unit!r}")
            if _field_provided(blob, "step_unit") and blob["step_unit"] != expected_step_unit:
                issues.append(f"checkpoint step_unit {blob['step_unit']!r} != {expected_step_unit!r}")
        if (
            _field_provided(report, "batch_size")
            and report["batch_size"] is None
            and _field_provided(blob, "step_unit")
            and blob["step_unit"] not in (None, "optimizer_step")
        ):
            issues.append(
                f"step_unit contradiction: full-graph report implies optimizer_step "
                f"vs checkpoint={blob['step_unit']!r}"
            )

        if _field_provided(report, "mlp_depth") and _field_provided(blob, "mlp_depth"):
            if report["mlp_depth"] != blob["mlp_depth"]:
                issues.append(
                    f"mlp_depth contradiction: report={report['mlp_depth']!r} "
                    f"vs checkpoint={blob['mlp_depth']!r}"
                )
        if expected_depth is not None and _field_provided(blob, "mlp_depth"):
            if int(blob["mlp_depth"]) != int(expected_depth):
                issues.append(f"checkpoint mlp_depth {blob['mlp_depth']} != {expected_depth}")

        if report.get("mlp_depth") is None:
            if legacy:
                missing.append("mlp_depth")
            elif expected_depth is not None:
                issues.append("missing mlp_depth on non-legacy report")
        if not _field_provided(report, "step_unit") and not _field_provided(blob, "step_unit"):
            if legacy:
                missing.append("step_unit")
        if selection:
            if _field_provided(selection, "frozen_steps"):
                if _field_provided(report, "steps") and report["steps"] != selection["frozen_steps"]:
                    issues.append(
                        f"steps contradiction: report={report['steps']!r} "
                        f"vs selection={selection['frozen_steps']!r}"
                    )
                if _field_provided(blob, "steps") and blob["steps"] != selection["frozen_steps"]:
                    issues.append(
                        f"steps contradiction: checkpoint={blob['steps']!r} "
                        f"vs selection={selection['frozen_steps']!r}"
                    )
            for field in ("batch_size", "step_unit"):
                if not _field_provided(selection, field):
                    continue
                if _field_provided(report, field) and report[field] != selection[field]:
                    issues.append(
                        f"{field} contradiction: report={report[field]!r} "
                        f"vs selection={selection[field]!r}"
                    )
                if _field_provided(blob, field) and blob[field] != selection[field]:
                    issues.append(
                        f"{field} contradiction: checkpoint={blob[field]!r} "
                        f"vs selection={selection[field]!r}"
                    )

    return {
        "seed": seed,
        "report": report,
        "missing_fields": missing,
        "issues": issues,
        "checkpoint_depth": checkpoint_depth,
        "ok": not issues,
        "batch_size": report.get("batch_size"),
        "step_unit": report.get("step_unit"),
        "steps": report.get("steps"),
        "run_signature": report.get("run_signature"),
        "observed_digests": {
            part.name: _digest_for(part)
            for part in (report_path, score_path, checkpoint_path)
            if part.is_file()
        },
    }

def validate_seed_bundle(directory: Path, seed: int, **options) -> dict:
    """Read the report, digests, and checkpoint from one generation."""
    if not directory.is_dir():
        raise ValueError(f"{directory} failed artifact validation (missing method directory)")
    with artifact_lock(directory, shared=True):
        return _validate_seed_bundle(directory, seed, **options)


def load_validated_method_scores(
    name: str,
    directory: Path,
    note_ids: pd.Series,
    *,
    graph: str,
    require_checkpoint: bool = False,
    allow_unsigned: bool = True,
) -> dict[int | None, np.ndarray]:
    """Read all required score vectors under one shared method lock."""
    directory = Path(directory)
    allow_unsigned = allow_unsigned and method_allows_unsigned(name, directory)
    # The archived depth study has graph identities even though it predates digests.
    allow_missing_graph = allow_unsigned and name not in VERIFIED_DEPTH
    if not directory.is_dir():
        raise ValueError(f"{directory} has no results for {name}")
    out = {}
    with artifact_lock(directory, shared=True):
        for seed in (None,) if name in BASELINE_METHODS else SEEDS:
            if seed is None:
                report_path, score_path = baseline_paths(directory)
                companions = ()
            else:
                report_path = seed_report_path(directory, seed)
                score_path = seed_score_path(directory, seed)
                if require_checkpoint or name in VERIFIED_DEPTH:
                    companions = (seed_checkpoint_path(directory, seed),)
                elif name in FACTOR_COMPANIONS:
                    companions = (directory / f"seed_{seed}{FACTOR_COMPANIONS[name]}",)
                else:
                    companions = ()
            report = _completed_result(
                report_path, score_path, *companions, graph=graph, allow_unsigned=allow_missing_graph,
            )
            if report is None:
                raise ValueError(f"{report_path} failed artifact validation for {name} (stale graph, active-run, or digest)")
            if seed is not None and report.get("seed") != seed:
                raise ValueError(f"{report_path} has the wrong seed")
            if not allow_unsigned and not report.get("artifact_sha256"):
                raise ValueError(f"{report_path} is missing artifact digests; unsigned new bundles are refused")
            out[seed] = load_aligned_scores(score_path, note_ids, exact=True)
    return out


def _method_fingerprint(directory: Path, filenames: list[str]) -> str:
    if not directory.is_dir():
        return _stable_tree_digest(dict.fromkeys(filenames, "missing"))
    with artifact_lock(directory, shared=True):
        return _stable_tree_digest({name: _digest_for(directory / name) for name in filenames})


def method_score_fingerprint(directory: Path, name: str) -> str:
    filenames = ["active_run.json"]
    if name in BASELINE_METHODS:
        filenames.extend(("metrics.json", "scores.parquet"))
    else:
        for seed in SEEDS:
            filenames.extend((f"seed_{seed}.json", f"seed_{seed}.parquet"))
            if name in VERIFIED_DEPTH or name in LEGACY_NEURAL:
                filenames.append(f"seed_{seed}.pt")
            if name in FACTOR_COMPANIONS:
                filenames.append(f"seed_{seed}{FACTOR_COMPANIONS[name]}")
    return _method_fingerprint(Path(directory), filenames)


def method_checkpoint_fingerprint(directory: Path) -> str:
    filenames = ["active_run.json"]
    for seed in SEEDS:
        filenames.extend((f"seed_{seed}.json", f"seed_{seed}.pt"))
    return _method_fingerprint(Path(directory), filenames)


def prepare_report(method_map, methods, data_dir, graph, *, report_keys: tuple[str, ...]):
    """Capture source identities before reading inputs for a derived report."""
    fingerprint = sources_fingerprint(method_map, methods)
    manifest = load_run_manifest() or {}
    recorded = manifest.get("september_source_fingerprint") or {}
    if any(name in recorded and fingerprint[name] != recorded[name] for name in methods):
        update_run_manifest({}, invalidate=report_keys)
        raise SystemExit("study inputs changed since verification; rerun verify-mlp")

    def check():
        from community_notes_early_graph_triage.study.signatures import graph_signature

        # Clear the publication pointer before allowing this generation to write.
        update_run_manifest({}, invalidate=report_keys)
        if (load_run_manifest() or {}).get("verify_status") == "failed":
            raise SystemExit("verification failed during report assembly; rerun verification")
        if graph_signature(data_dir) != graph or sources_fingerprint(method_map, methods) != fingerprint:
            raise SystemExit("study inputs changed during report assembly; rerun the report")

    return check


def sources_fingerprint(
    method_map: dict[str, str],
    methods: tuple[str, ...],
    *,
    kind: str = "scores",
) -> dict[str, str]:
    """Stable digests of artifacts each report family actually reads."""
    out = {}
    for name in methods:
        directory = Path(method_map[name])
        if kind == "checkpoints":
            out[name] = method_checkpoint_fingerprint(directory)
        else:
            out[name] = method_score_fingerprint(directory, name)
    return out


def dependent_keys_for_fingerprint_change(
    previous: dict | None,
    *,
    september_fingerprint: dict[str, str],
    october_fingerprint: dict[str, str],
    graph: str,
    verify_ok: bool,
) -> tuple[str, ...]:
    """Return manifest keys to drop given fingerprint / verify status changes."""
    if not verify_ok:
        return DEPENDENT_MANIFEST_KEYS
    if previous is None:
        return ()
    if previous.get("graph_signature") not in (None, graph):
        return DEPENDENT_MANIFEST_KEYS
    drop: list[str] = []
    old_sept = previous.get("september_source_fingerprint") or previous.get("source_fingerprint") or {}
    old_oct = previous.get("october_source_fingerprint") or {}
    if dict(old_sept) != dict(september_fingerprint):
        drop.extend(SEPTEMBER_DEPENDENT_KEYS)
    if dict(old_oct) != dict(october_fingerprint):
        drop.extend(OCTOBER_DEPENDENT_KEYS)
    return tuple(dict.fromkeys(drop))
