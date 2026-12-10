"""Deep-MLP learning-rate sensitivity for depths that underperformed at 1e-3.

This is not a full depth×LR grid. It only retunes Adam for TypedEncoder MLP
depths 5 and 10 at 3e-4 and 1e-4, using the same August selection / September
refit protocol as the MLP-depth study.
"""

from __future__ import annotations

import torch

from community_notes_early_graph_triage.config import results_root
from community_notes_early_graph_triage.data.graph_files import load_cutoff
from community_notes_early_graph_triage.data.identity import cutoff_source, read_record
from community_notes_early_graph_triage.metrics import code_provenance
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
from community_notes_early_graph_triage.study.mlp_depth import mlp_selection_cap, typed_mlp_factory
from community_notes_early_graph_triage.study.runtime import step_unit, summarize_seeds
from community_notes_early_graph_triage.study.signatures import (
    MLP_LR_SENSITIVITY,
    MLP_SELECTION_CAP,
    graph_signature,
    model_signature,
    publish_selection,
    run_signature,
)


AUG = ms("2026-08-01")
SEP = ms("2026-09-01")


def lr_tag(lr: float) -> str:
    """Stable folder/key fragment for a learning rate (e.g. 3e-4 -> lr3e4)."""
    text = f"{float(lr):.0e}".replace("e-0", "e-").replace("e+0", "e+")
    return "lr" + text.replace("-", "").replace("+", "").replace(".", "p")


def config_key(depth: int, lr: float) -> str:
    return f"{int(depth)}@{lr_tag(lr)}"


def family_name(depth: int, lr: float) -> str:
    return f"G_mlp{int(depth)}_{lr_tag(lr)}"


def load_lr_sensitivity_selection(path, signature: str, configs: tuple[tuple[int, float], ...]):
    selection = read_record(path)
    if selection is None or selection.get("run_signature") != signature:
        return None
    if selection.get("status") == "not run":
        return selection
    by_config = selection.get("configs")
    if not isinstance(by_config, dict):
        return None
    if selection.get("status") == "done":
        for depth, lr in configs:
            entry = by_config.get(config_key(depth, lr))
            if not isinstance(entry, dict) or not isinstance(entry.get("frozen_steps"), int):
                return None
    return selection


def run_mlp_lr_sensitivity(window: str = "2026-07-01", cutoff: int = 12) -> None:
    """Retune Adam for deep TypedEncoder MLPs and score September."""
    data_dir = graph_dir(window, cutoff)
    if not (data_dir / "hetero_graph.pt").exists():
        raise SystemExit(f"missing {data_dir / 'hetero_graph.pt'}")
    out_root = result_dir(window, cutoff)
    selection_path = results_root() / "selection_G_mlp_lr.json"
    data, note_ids, pool = load_cutoff(data_dir)
    n_raters = int(data["rater"].num_nodes)
    graph = graph_signature(data_dir)
    configs = MLP_LR_SENSITIVITY
    selection_key = run_signature(
        graph,
        "typed-mlp-lr-sensitivity",
        configs=[(int(depth), float(lr)) for depth, lr in configs],
        cap=MLP_SELECTION_CAP,
    )
    previous = load_lr_sensitivity_selection(selection_path, selection_key, configs)
    if previous is not None and previous.get("status") == "not run":
        previous = None
    largest_batch = min(INITIAL_NOTE_BATCH, len(loss_tensors(pool, note_ids, created_before_ms=SEP)[0]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def blocked():
        payload = {"status": "not run", "blocker": MEMORY_BLOCKER, "batch_size": 1}
        publish_selection(selection_path, payload, selection_key)
        for depth, lr in configs:
            name = family_name(depth, lr)
            signature = run_signature(graph, name, status="not run", blocker=MEMORY_BLOCKER)
            activate_run(out_root / name, signature, summary=payload)

    def choose():
        return previous["batch_size"] if previous is not None else choose_batch_size(
            typed_mlp_factory(n_raters, max(depth for depth, _lr in configs)),
            data,
            *_prepare(data, pool, note_ids, SEP),
            device,
        )

    def select(batch, attempt):
        saved = attempt.selection(selection_path, previous)
        by_config = {}
        if saved is not None and isinstance(saved.get("configs"), dict):
            by_config = {
                key: value
                for key, value in saved["configs"].items()
                if isinstance(value, dict) and isinstance(value.get("frozen_steps"), int)
            }
        if (
            saved is not None
            and saved.get("status") == "done"
            and all(config_key(depth, lr) in by_config for depth, lr in configs)
        ):
            print(f"using frozen MLP LR sensitivity from {selection_path}", flush=True)
            return saved

        cap = mlp_selection_cap(batch)
        print(f"mlp-lr-sensitivity regime batch {batch} cap {cap} raters {n_raters}", flush=True)
        for depth, lr in configs:
            key = config_key(depth, lr)
            if key in by_config:
                print(f"{key} kept frozen_steps {by_config[key]['frozen_steps']}", flush=True)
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
                    lr=lr,
                )
                histories.append(fitted["dev_loss"])
                del fitted
                print(f"{family_name(depth, lr)} select seed {seed} done", flush=True)
            loss, chosen = best_step(histories)
            by_config[key] = {
                "mlp_depth": int(depth),
                "lr": float(lr),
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
                "configs": by_config,
                "n_raters": n_raters,
            }
            attempt.write_json(selection_path, {**selection, "run_signature": selection_key})
            print(
                f"{family_name(depth, lr)} selected {chosen} steps august {loss:.6f}",
                flush=True,
            )

        provenance = code_provenance(inputs=cutoff_source(data_dir))
        del provenance["adam_lr"]  # Each configuration records its own rate.
        selection = {
            "status": "done",
            "method": "G",
            "regime": "full_graph" if batch is None else "neighborhood_batch",
            "batch_size": batch,
            "step_unit": step_unit(batch),
            "cap": cap,
            "configs": by_config,
            "n_raters": n_raters,
            "provenance": provenance,
        }
        attempt.write_json(selection_path, {**selection, "run_signature": selection_key})
        return selection

    def run(batch, attempt):
        nonlocal data
        data = None
        selection = select(batch, attempt)

        for depth, lr in configs:
            name = family_name(depth, lr)
            key = config_key(depth, lr)
            chosen = int(selection["configs"][key]["frozen_steps"])
            factory = typed_mlp_factory(n_raters, depth)
            signature = run_signature(
                graph,
                name,
                steps=chosen,
                batch=batch,
                fit_before=SEP,
                score_from=SEP,
                mlp_depth=depth,
                lr=float(lr),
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
                fitted = fit_steps(data_dir, factory, seed, chosen, SEP, batch, lr=lr)
                fitted.update(run_signature=signature, graph_signature=graph, mlp_depth=depth, lr=float(lr))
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
                    lr=float(lr),
                    august_loss=selection["configs"][key]["august_loss"],
                ),
            )

    try:
        retry_family(results_root(), choose, largest_batch, run, resume_key=selection_key)
    except NoFittingBatch:
        blocked()
