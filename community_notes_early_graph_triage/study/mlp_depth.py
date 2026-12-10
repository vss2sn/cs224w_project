"""August step selection and September refit for TypedEncoder MLP depth."""

from __future__ import annotations

import torch

from community_notes_early_graph_triage.config import results_root
from community_notes_early_graph_triage.data.graph_files import load_cutoff
from community_notes_early_graph_triage.data.identity import cutoff_source
from community_notes_early_graph_triage.metrics import code_provenance
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.paths import graph_dir, ms, result_dir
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
from community_notes_early_graph_triage.study.runtime import step_unit, summarize_seeds
from community_notes_early_graph_triage.study.signatures import (
    MLP_DEPTHS,
    MLP_SELECTION_CAP,
    graph_signature,
    load_mlp_depth_selection,
    model_signature,
    publish_selection,
    run_signature,
)


AUG = ms("2026-08-01")
SEP = ms("2026-09-01")


def mlp_selection_cap(batch: int | None) -> int:
    """Full-graph uses 7600 steps; batched epochs keep the primary 50:2000 ratio."""
    return MLP_SELECTION_CAP if batch is None else max(1, (50 * MLP_SELECTION_CAP) // 2000)


def family_name(depth: int) -> str:
    return f"G_mlp{int(depth)}"


def typed_mlp_factory(n_raters: int, depth: int):
    return lambda: TypedEncoder(n_raters, mlp_depth=depth)


def run_typed_mlp_depth(window: str = "2026-07-01", cutoff: int = 12) -> None:
    """Select August steps per MLP depth, then refit and score September for each."""
    data_dir = graph_dir(window, cutoff)
    if not (data_dir / "hetero_graph.pt").exists():
        raise SystemExit(f"missing {data_dir / 'hetero_graph.pt'}")
    out_root = result_dir(window, cutoff)
    selection_path = results_root() / "selection_G_mlp.json"
    data, note_ids, pool = load_cutoff(data_dir)
    n_raters = int(data["rater"].num_nodes)
    graph = graph_signature(data_dir)
    depths = MLP_DEPTHS
    selection_key = run_signature(
        graph, "typed-mlp-selection", depths=depths, cap=MLP_SELECTION_CAP,
    )
    previous = load_mlp_depth_selection(selection_path, selection_key, depths)
    if previous is not None and previous.get("status") == "not run":
        previous = None
    largest_batch = min(INITIAL_NOTE_BATCH, len(loss_tensors(pool, note_ids, created_before_ms=SEP)[0]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def blocked():
        payload = {"status": "not run", "blocker": MEMORY_BLOCKER, "batch_size": 1}
        publish_selection(selection_path, payload, selection_key)
        for depth in depths:
            name = family_name(depth)
            signature = run_signature(graph, name, status="not run", blocker=MEMORY_BLOCKER)
            activate_run(out_root / name, signature, summary=payload)

    def choose():
        return previous["batch_size"] if previous is not None else choose_batch_size(
            typed_mlp_factory(n_raters, max(depths)),
            data,
            *_prepare(data, pool, note_ids, SEP),
            device,
        )

    def select(batch, attempt):
        saved = attempt.selection(selection_path, previous)
        by_depth = {}
        if saved is not None and isinstance(saved.get("depths"), dict):
            by_depth = {
                key: value
                for key, value in saved["depths"].items()
                if isinstance(value, dict) and isinstance(value.get("frozen_steps"), int)
            }
        if (
            saved is not None
            and saved.get("status") == "done"
            and all(str(depth) in by_depth for depth in depths)
        ):
            print(f"using frozen MLP depths from {selection_path}", flush=True)
            return saved

        cap = mlp_selection_cap(batch)
        print(f"mlp-depth regime batch {batch} cap {cap} raters {n_raters}", flush=True)
        for depth in depths:
            key = str(depth)
            if key in by_depth:
                print(f"mlp depth {depth} kept frozen_steps {by_depth[key]['frozen_steps']}", flush=True)
                continue
            histories = []
            for seed in (0, 1, 2):
                fitted = fit_steps(
                    data_dir,
                    typed_mlp_factory(n_raters, depth),
                    seed,
                    cap,
                    AUG,
                    batch,
                    eval_from_ms=AUG,
                    eval_before_ms=SEP,
                )
                histories.append(fitted["dev_loss"])
                del fitted
                print(f"mlp depth {depth} select seed {seed} done", flush=True)
            loss, chosen = best_step(histories)
            by_depth[key] = {
                "frozen_steps": chosen,
                "august_loss": loss,
                "august_losses": histories,
            }
            selection = {
                "status": "partial",
                "method": "G",
                "regime": "full_graph" if batch is None else "neighborhood_batch",
                "batch_size": batch,
                "step_unit": step_unit(batch),
                "cap": cap,
                "depths": by_depth,
                "n_raters": n_raters,
            }
            attempt.write_json(selection_path, {**selection, "run_signature": selection_key})
            print(f"mlp depth {depth} selected {chosen} steps august {loss:.6f}", flush=True)

        selection = {
            "status": "done",
            "method": "G",
            "regime": "full_graph" if batch is None else "neighborhood_batch",
            "batch_size": batch,
            "step_unit": step_unit(batch),
            "cap": cap,
            "depths": by_depth,
            "n_raters": n_raters,
            "provenance": code_provenance(
                include_run=True,
                frozen_steps=by_depth[str(depths[0])]["frozen_steps"],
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

        for depth in depths:
            name = family_name(depth)
            chosen = int(selection["depths"][str(depth)]["frozen_steps"])
            factory = typed_mlp_factory(n_raters, depth)
            signature = run_signature(
                graph,
                name,
                steps=chosen,
                batch=batch,
                fit_before=SEP,
                score_from=SEP,
                mlp_depth=depth,
                model=model_signature(factory),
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
                fitted.update(run_signature=signature, graph_signature=graph, mlp_depth=depth)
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
                    mlp_depth=depth,
                    august_loss=selection["depths"][str(depth)]["august_loss"],
                ),
            )

    try:
        retry_family(results_root(), choose, largest_batch, run, resume_key=selection_key)
    except NoFittingBatch:
        blocked()
