"""Depth-2 ablations: H, C, and graph+mean under results_next."""

from __future__ import annotations

import torch

from community_notes_early_graph_triage.config import ENCODER_WIDTH
from community_notes_early_graph_triage.data.graph_files import load_cutoff
from community_notes_early_graph_triage.data.identity import cutoff_source
from community_notes_early_graph_triage.metrics import code_provenance
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.models.heads import CountMeanHead
from community_notes_early_graph_triage.paths import graph_dir, ms
from community_notes_early_graph_triage.study.archive_map import (
    ABLATION_DEPENDENT_KEYS, OCTOBER_DEPENDENT_KEYS, cutoff_dir, load_run_manifest,
    output_root, study_writer, update_run_manifest,
)
from community_notes_early_graph_triage.study.artifacts import activate_run
from community_notes_early_graph_triage.study.fit import (
    INITIAL_NOTE_BATCH,
    MEMORY_BLOCKER,
    NoFittingBatch,
    _prepare,
    best_step,
    choose_batch_size,
    fit_steps,
    retry_family,
    score_holdout,
)
from community_notes_early_graph_triage.study.graph_training import loss_tensors
from community_notes_early_graph_triage.study.mlp_depth import mlp_selection_cap
from community_notes_early_graph_triage.study.runtime import step_unit, summarize_seeds
from community_notes_early_graph_triage.data.identity import read_record
from community_notes_early_graph_triage.study.signatures import (
    graph_signature,
    model_signature,
    publish_selection,
    run_signature,
)


def _load_ablation_selection(path, signature: str, families: tuple[str, ...]) -> dict | None:
    selection = read_record(path)
    if selection is None or selection.get("run_signature") != signature:
        return None
    if selection.get("status") == "not run":
        return selection
    by_family = selection.get("families")
    if not isinstance(by_family, dict):
        return None
    if selection.get("status") == "done":
        for name in families:
            entry = by_family.get(name)
            if not isinstance(entry, dict) or not isinstance(entry.get("frozen_steps"), int):
                return None
    return selection

AUG = ms("2026-08-01")
SEP = ms("2026-09-01")
DEPTH = 2


def _factories(n_raters: int) -> dict:
    return {
        "H_mlp2": lambda: CountMeanHead(mlp_depth=DEPTH, width=ENCODER_WIDTH),
        "C_mlp2": lambda: TypedEncoder(n_raters, n_features=0, mlp_depth=DEPTH),
        # Keep edges and degree normalization; drop only the explicit count column.
        "G_mean_mlp2": lambda: TypedEncoder(
            n_raters, mlp_depth=DEPTH, feature_indices=(1,),
        ),
    }


@study_writer
def run_depth2_ablations(window: str = "2026-07-01", cutoff: int = 12) -> None:
    root = output_root()
    data_dir = graph_dir(window, cutoff)
    if not (data_dir / "hetero_graph.pt").exists():
        raise SystemExit(f"missing {data_dir / 'hetero_graph.pt'}")
    out_root = cutoff_dir(root, window, cutoff)
    selection_path = root / "selection_depth2_ablations.json"
    data, note_ids, pool = load_cutoff(data_dir)
    n_raters = int(data["rater"].num_nodes)
    graph = graph_signature(data_dir)
    factories = _factories(n_raters)
    selection_key = run_signature(
        graph, "depth2-ablation-selection", depths=(DEPTH,), families=tuple(factories),
    )
    previous = _load_ablation_selection(selection_path, selection_key, tuple(factories))
    if previous is not None and previous.get("status") == "not run":
        previous = None
    largest_batch = min(INITIAL_NOTE_BATCH, len(loss_tensors(pool, note_ids, created_before_ms=SEP)[0]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def invalidate_ablation_reports():
        manifest = load_run_manifest() or {}
        keys = ABLATION_DEPENDENT_KEYS + (
            "subgroup_summary", "matched_summary", "dropped_summary", "rater_coverage_summary",
        )
        if "H_mlp2" in manifest.get("october_methods", ()):
            keys += OCTOBER_DEPENDENT_KEYS
        update_run_manifest({}, invalidate=keys)

    def blocked():
        invalidate_ablation_reports()
        payload = {"status": "not run", "blocker": MEMORY_BLOCKER, "batch_size": 1}
        publish_selection(selection_path, payload, selection_key)
        for name in factories:
            signature = run_signature(graph, name, status="not run", blocker=MEMORY_BLOCKER)
            activate_run(out_root / name, signature, summary=payload)

    def choose():
        return previous["batch_size"] if previous is not None else choose_batch_size(
            factories["G_mean_mlp2"], data, *_prepare(data, pool, note_ids, SEP), device,
        )

    def select(batch, attempt):
        saved = attempt.selection(selection_path, previous)
        by_family = {}
        if saved is not None and isinstance(saved.get("families"), dict):
            by_family = {
                key: value
                for key, value in saved["families"].items()
                if isinstance(value, dict) and isinstance(value.get("frozen_steps"), int)
            }
        if saved is not None and saved.get("status") == "done" and all(name in by_family for name in factories):
            print(f"using frozen depth-2 ablations from {selection_path}", flush=True)
            return saved

        cap = mlp_selection_cap(batch)
        print(f"depth2-ablations regime batch {batch} cap {cap} raters {n_raters}", flush=True)
        for name, factory in factories.items():
            if name in by_family:
                print(f"{name} kept frozen_steps {by_family[name]['frozen_steps']}", flush=True)
                continue
            histories = []
            for seed in (0, 1, 2):
                fitted = fit_steps(
                    data_dir, factory, seed, cap, AUG, batch,
                    eval_from_ms=AUG, eval_before_ms=SEP,
                )
                histories.append(fitted["dev_loss"])
                del fitted
                print(f"{name} select seed {seed} done", flush=True)
            loss, chosen = best_step(histories)
            by_family[name] = {
                "frozen_steps": chosen,
                "august_loss": loss,
                "august_losses": histories,
                "mlp_depth": DEPTH,
            }
            selection = {
                "status": "partial",
                "regime": "full_graph" if batch is None else "neighborhood_batch",
                "batch_size": batch,
                "step_unit": step_unit(batch),
                "cap": cap,
                "families": by_family,
                "n_raters": n_raters,
            }
            attempt.write_json(selection_path, {**selection, "run_signature": selection_key})
            print(f"{name} selected {chosen} steps august {loss:.6f}", flush=True)

        selection = {
            "status": "done",
            "regime": "full_graph" if batch is None else "neighborhood_batch",
            "batch_size": batch,
            "step_unit": step_unit(batch),
            "cap": cap,
            "families": by_family,
            "n_raters": n_raters,
            "provenance": code_provenance(
                include_run=True,
                frozen_steps=next(iter(by_family.values()))["frozen_steps"],
                batch_size=batch,
                inputs=cutoff_source(data_dir),
            ),
        }
        attempt.write_json(selection_path, {**selection, "run_signature": selection_key})
        return selection

    def run(batch, attempt):
        nonlocal data
        data = None
        selection = select(batch, attempt)
        for name, factory in factories.items():
            chosen = int(selection["families"][name]["frozen_steps"])
            signature = run_signature(
                graph, name, steps=chosen, batch=batch, fit_before=SEP, score_from=SEP,
                mlp_depth=DEPTH, model=model_signature(factory),
            )
            attempt.activate(out_root / name, signature)
            recalls = []
            for seed in range(5):
                destination = out_root / name / f"seed_{seed}.json"
                existing = attempt.scored_seed(destination, signature)
                if existing is not None:
                    recalls.append(existing["holdout"]["at_frac"]["0.01"]["recall"])
                    print(f"{name} seed {seed} recall@1% {recalls[-1]} kept", flush=True)
                    continue
                fitted = fit_steps(data_dir, factory, seed, chosen, SEP, batch)
                fitted.update(run_signature=signature, graph_signature=graph, mlp_depth=DEPTH)
                report = score_holdout(fitted, SEP, attempt.stage(destination))
                recalls.append(report["holdout"]["at_frac"]["0.01"]["recall"])
                print(f"{name} seed {seed} recall@1% {recalls[-1]}", flush=True)
                del fitted
            attempt.write_json(
                out_root / name / "summary.json",
                summarize_seeds(
                    recalls,
                    metric="recall_at_0.01",
                    frozen_steps=chosen,
                    batch_size=batch,
                    mlp_depth=DEPTH,
                    august_loss=selection["families"][name]["august_loss"],
                ),
            )
        if any(path.name.startswith("seed_") for path in attempt.paths):
            attempt.before_publish.append(invalidate_ablation_reports)

        def register_ablation():
            update_run_manifest({
                "method_map": {name: str(out_root / name) for name in factories},
                "depth2_ablation_selection": str(selection_path),
                "verified_depths": dict.fromkeys(factories, DEPTH),
            })

        attempt.after_publish.append(register_ablation)

    try:
        retry_family(root, choose, largest_batch, run, resume_key=selection_key)
    except NoFittingBatch:
        blocked()


def main() -> None:
    run_depth2_ablations()


if __name__ == "__main__":
    main()
