"""Verify archived G_mlp1 / G_mlp2 September scores before new fits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.data.graph_files import holdout_frame, load_pool
from community_notes_early_graph_triage.data.identity import read_record
from community_notes_early_graph_triage.data.labels import POSITIVE
from community_notes_early_graph_triage.data.score_files import load_aligned_scores
from community_notes_early_graph_triage.metrics import (
    SUBGROUP_BUDGETS,
    evaluate_scores,
    outcome_targets,
    write_json,
)
from community_notes_early_graph_triage.paths import graph_dir
from community_notes_early_graph_triage.study.archive_map import (
    archive_root,
    output_root,
    study_writer,
    SEEDS,
    VERIFIED_DEPTH,
    default_method_map,
    dependent_keys_for_fingerprint_change,
    load_run_manifest,
    method_source_dir,
    require_five_seeds,
    sources_fingerprint,
    update_run_manifest,
    validate_seed_bundle,
)
from community_notes_early_graph_triage.study.signatures import graph_signature

REFERENCE = {
    1: {
        "august_loss": 0.215,
        "frozen_steps": 780,
        "recall": {0.01: 0.0521, 0.05: 0.2515, 0.10: 0.4332},
    },
    2: {
        "august_loss": 0.183,
        "frozen_steps": 480,
        "recall": {0.01: 0.0698, 0.05: 0.2743, 0.10: 0.4414},
    },
}
TOLERANCE = 5e-4
VERIFY_METHODS = (
    "G_mlp1", "G_mlp2", "count", "mean", "newest", "rank1", "rank2",
    "H_mlp2", "C_mlp2", "G_mean_mlp2",
)
OCTOBER_SOURCE_METHODS = ("G_mlp1", "G_mlp2", "H_mlp2")


def _selection_entry(depth: int) -> dict:
    selection = read_record(archive_root() / "selection_G_mlp.json") or {}
    entry = (selection.get("depths") or {}).get(str(depth)) or {}
    return {
        "frozen_steps": entry.get("frozen_steps"),
        "august_loss": entry.get("august_loss"),
        "selection_status": selection.get("status"),
        **{key: entry[key] for key in ("batch_size", "step_unit") if key in entry},
    }


def _verify_family(depth: int, holdout: pd.DataFrame, graph: str) -> dict:
    name = f"G_mlp{depth}"
    directory = method_source_dir(name)
    require_five_seeds(directory, require_checkpoint=True)
    y_positive, y_labeled, hours = outcome_targets(holdout)
    note_ids = holdout["note_id"]
    expected_steps = REFERENCE[depth]["frozen_steps"]
    selection = _selection_entry(depth)
    unsigned = []
    seeds = []
    recalls = {frac: [] for frac in SUBGROUP_BUDGETS}
    for seed in SEEDS:
        validated = validate_seed_bundle(
            directory,
            seed,
            graph=graph,
            expected_depth=depth,
            expected_steps=expected_steps,
            expected_batch_size=None,
            expected_step_unit="optimizer_step",
            selection=selection,
            legacy=True,
        )
        report = validated["report"]
        unsigned.extend(f"{name}/seed_{seed}.json:{field}" for field in validated["missing_fields"])
        issues = list(validated["issues"])
        score_path = directory / f"seed_{seed}.parquet"
        scores = load_aligned_scores(score_path, note_ids, exact=True)
        if len(scores) != len(note_ids):
            issues.append("note-id coverage mismatch")
        if not np.isfinite(scores).all():
            issues.append("nonfinite scores")
        recomputed = evaluate_scores(
            y_positive, y_labeled, scores, hours, fractions=SUBGROUP_BUDGETS, note_ids=note_ids.to_numpy(),
        )
        for frac in SUBGROUP_BUDGETS:
            key = f"{frac:.2f}"
            saved = report["holdout"]["at_frac"][key]["recall"]
            fresh = recomputed["at_frac"][key]["recall"]
            recalls[frac].append(fresh)
            if abs(saved - fresh) > 1e-9:
                issues.append(f"recompute mismatch at {key}")
        seeds.append({
            "seed": seed,
            "steps": validated["steps"],
            "batch_size": validated["batch_size"],
            "step_unit": validated["step_unit"],
            "report_mlp_depth": report.get("mlp_depth"),
            "checkpoint_mlp_depth": validated["checkpoint_depth"],
            "verified_mlp_depth": depth,
            "graph_signature": report.get("graph_signature"),
            "run_signature": validated["run_signature"],
            "n_scores": int(len(scores)),
            "holdout_n": int(len(note_ids)),
            "finite_scores": bool(np.isfinite(scores).all()),
            "recomputed": {
                key: recomputed["at_frac"][key]["recall"] for key in ("0.01", "0.05", "0.10")
            },
            "saved": {
                key: report["holdout"]["at_frac"][key]["recall"] for key in ("0.01", "0.05", "0.10")
            },
            "missing_fields": validated["missing_fields"],
            "issues": issues,
            "ok": not issues,
        })
    means = {frac: float(np.mean(recalls[frac])) for frac in SUBGROUP_BUDGETS}
    ref = REFERENCE[depth]
    comparisons = {
        "august_loss": {
            "observed": selection["august_loss"],
            "reference": ref["august_loss"],
            "ok": selection["august_loss"] is not None
            and abs(float(selection["august_loss"]) - ref["august_loss"]) < TOLERANCE,
        },
        "frozen_steps": {
            "observed": selection["frozen_steps"],
            "reference": ref["frozen_steps"],
            "ok": selection["frozen_steps"] == ref["frozen_steps"],
        },
    }
    for frac, expected in ref["recall"].items():
        comparisons[f"mean_recall@{frac:.0%}"] = {
            "observed": means[frac],
            "reference": expected,
            "ok": abs(means[frac] - expected) < TOLERANCE,
        }
    ok = all(seed["ok"] for seed in seeds) and all(item["ok"] for item in comparisons.values())
    return {
        "family": name,
        "directory": str(directory),
        "verified_mlp_depth": depth,
        "n_pool": int(len(note_ids)),
        "n_positive": int(y_positive.sum()),
        "graph_signature": graph,
        "selection": selection,
        "mean_recall": {f"{frac:.2f}": means[frac] for frac in SUBGROUP_BUDGETS},
        "comparisons": comparisons,
        "unsigned_or_legacy_fields": unsigned,
        "seeds": seeds,
        "ok": ok,
    }


def _failure_reason(families: dict) -> str:
    for family in families.values():
        if family.get("ok"):
            continue
        for seed in family.get("seeds") or ():
            if seed.get("ok"):
                continue
            issues = ", ".join(seed.get("issues") or ["unknown"])
            return f"{family['family']}/seed_{seed['seed']}: {issues}"
        for name, comparison in (family.get("comparisons") or {}).items():
            if not comparison.get("ok"):
                return (
                    f"{family['family']} {name}: observed={comparison.get('observed')!r} "
                    f"reference={comparison.get('reference')!r}"
                )
        return f"{family['family']}: verification failed"
    return "verification failed"


def _record_failure(
    *,
    window: str,
    cutoff: int,
    graph: str | None,
    method_map: dict,
    error: str,
    families: dict | None = None,
    september_fingerprint: dict | None = None,
    october_fingerprint: dict | None = None,
) -> dict:
    payload = {
        "status": "failed",
        "archive_root": str(archive_root()),
        "output_root": str(output_root()),
        "window": window,
        "cutoff": cutoff,
        "graph_signature": graph,
        "verified_depths": {
            "G_mlp1": 1,
            "G_mlp2": 2,
            **{name: VERIFIED_DEPTH[name] for name in ("H_mlp2", "C_mlp2", "G_mean_mlp2")},
        },
        "method_map": method_map,
        "families": families or {},
        "error": error,
        "september_source_fingerprint": september_fingerprint or {},
        "october_source_fingerprint": october_fingerprint or {},
        "source_fingerprint": september_fingerprint or {},
    }
    output_root().mkdir(parents=True, exist_ok=True)
    write_json(output_root() / "verify_G_mlp.json", payload)
    previous = load_run_manifest()
    updates = {
        "archive_root": str(archive_root()),
        "output_root": str(output_root()),
        "window": window,
        "cutoff": cutoff,
        "graph_signature": graph,
        "verified_depths": payload["verified_depths"],
        "method_map": {
            **dict((previous or {}).get("method_map") or {}),
            **method_map,
        },
        "verify_status": "failed",
        "verify_path": str(output_root() / "verify_G_mlp.json"),
        "verify_error": error,
        "september_source_fingerprint": september_fingerprint or {},
        "october_source_fingerprint": october_fingerprint or {},
        "source_fingerprint": september_fingerprint or {},
    }
    update_run_manifest(updates, clear_dependents_if=True)
    return payload


@study_writer
def verify_g_mlp(*, window: str = "2026-07-01", cutoff: int = 12) -> dict:
    method_map = default_method_map(methods=VERIFY_METHODS, window=window, cutoff=cutoff)
    graph = None
    september_fingerprint: dict[str, str] = {}
    october_fingerprint: dict[str, str] = {}
    families: dict = {}
    try:
        data_dir = graph_dir(window, cutoff)
        graph = graph_signature(data_dir)
        holdout = holdout_frame(load_pool(data_dir))
        september_fingerprint = sources_fingerprint(method_map, VERIFY_METHODS, kind="scores")
        families = {str(depth): _verify_family(depth, holdout, graph) for depth in (1, 2)}
        october_methods = tuple(name for name in OCTOBER_SOURCE_METHODS if name in method_map)
        october_fingerprint = sources_fingerprint(method_map, october_methods, kind="checkpoints")
        if (graph_signature(data_dir) != graph
                or sources_fingerprint(method_map, VERIFY_METHODS, kind="scores") != september_fingerprint):
            raise ValueError("study sources changed during verification")
        status = "ok" if all(family["ok"] for family in families.values()) else "failed"
        if status != "ok":
            reason = _failure_reason(families)
            _record_failure(
                window=window,
                cutoff=cutoff,
                graph=graph,
                method_map=method_map,
                error=reason,
                families=families,
                september_fingerprint=september_fingerprint,
                october_fingerprint=october_fingerprint,
            )
            return {"status": "failed", "error": reason, "families": families}
        payload = {
            "status": status,
            "archive_root": str(archive_root()),
            "output_root": str(output_root()),
            "window": window,
            "cutoff": cutoff,
            "graph_signature": graph,
            "n_pool": int(len(holdout)),
            "n_positive": int((holdout["outcome"] == POSITIVE).sum()),
            "verified_depths": {
                "G_mlp1": 1,
                "G_mlp2": 2,
                **{name: VERIFIED_DEPTH[name] for name in ("H_mlp2", "C_mlp2", "G_mean_mlp2")},
            },
            "method_map": method_map,
            "families": families,
            "september_source_fingerprint": september_fingerprint,
            "october_source_fingerprint": october_fingerprint,
            "source_fingerprint": september_fingerprint,
        }
        output_root().mkdir(parents=True, exist_ok=True)
        write_json(output_root() / "verify_G_mlp.json", payload)

        previous = load_run_manifest()
        invalidate = dependent_keys_for_fingerprint_change(
            previous,
            september_fingerprint=september_fingerprint,
            october_fingerprint=october_fingerprint,
            graph=graph,
            verify_ok=True,
        )
        updates = {
            "archive_root": str(archive_root()),
            "output_root": str(output_root()),
            "window": window,
            "cutoff": cutoff,
            "graph_signature": graph,
            "verified_depths": payload["verified_depths"],
            "method_map": {
                **dict((previous or {}).get("method_map") or {}),
                **method_map,
            },
            "verify_status": status,
            "verify_path": str(output_root() / "verify_G_mlp.json"),
            "september_source_fingerprint": september_fingerprint,
            "october_source_fingerprint": october_fingerprint,
            "source_fingerprint": september_fingerprint,
        }
        update_run_manifest(updates, invalidate=invalidate, remove=("verify_error",))
        return payload
    except (Exception, SystemExit) as exc:
        path = getattr(exc, "filename", None) or "input check"
        reason = f"{path}: {exc}"
        _record_failure(
            window=window,
            cutoff=cutoff,
            graph=graph,
            method_map=method_map,
            error=reason,
            families=families,
            september_fingerprint=september_fingerprint,
            october_fingerprint=october_fingerprint,
        )
        raise SystemExit(f"verify-mlp failed: {reason}") from exc

def main() -> None:
    report = verify_g_mlp()
    if report["status"] != "ok":
        raise SystemExit(f"verify-mlp failed: {report['error']}")
    print(f"verify status {report['status']}", flush=True)
    for depth, family in report["families"].items():
        means = family["mean_recall"]
        print(
            f"G_mlp{depth} mean recall@1% {means['0.01']:.4%} "
            f"@5% {means['0.05']:.4%} @10% {means['0.10']:.4%} ok={family['ok']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
