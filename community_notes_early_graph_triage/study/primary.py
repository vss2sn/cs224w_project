"""Select G on August, refit G, H, and C on July–August, score September."""

from __future__ import annotations

import numpy as np
import torch

from community_notes_early_graph_triage.config import results_root
from community_notes_early_graph_triage.data.graph_files import load_cutoff
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.study.artifacts import activate_run, scored_result
from community_notes_early_graph_triage.study.fit import (
    INITIAL_NOTE_BATCH, MEMORY_BLOCKER, NoFittingBatch, _prepare, best_step, choose_batch_size,
    fit_steps, retry_family, score_holdout, selection_cap,
)
from community_notes_early_graph_triage.study.graph_training import loss_tensors
from community_notes_early_graph_triage.paths import graph_dir, result_dir
from community_notes_early_graph_triage.paths import ms as _ms
from community_notes_early_graph_triage.models.heads import CountMeanHead
from community_notes_early_graph_triage.study.runtime import step_unit
from community_notes_early_graph_triage.study.signatures import graph_signature, load_selection, publish_selection, run_signature


AUG = _ms("2026-08-01")
SEP = _ms("2026-09-01")


def _factories(n_raters: int) -> dict:
    return {
        "G": lambda: TypedEncoder(n_raters),
        "H": CountMeanHead,
        "C": lambda: TypedEncoder(n_raters, n_features=0),
    }


def main() -> None:
    data_dir = graph_dir("2026-07-01", 12)
    if not (data_dir / "hetero_graph.pt").exists():
        raise SystemExit(f"missing {data_dir / 'hetero_graph.pt'}")
    out_root = result_dir("2026-07-01", 12)
    selection_path = results_root() / "selection.json"
    data, note_ids, pool = load_cutoff(data_dir)
    n_raters = int(data["rater"].num_nodes)
    graph = graph_signature(data_dir)
    selection_key = run_signature(graph, "primary-selection")
    factories = _factories(n_raters)
    previous = load_selection(selection_path, selection_key)
    largest_batch = min(INITIAL_NOTE_BATCH, len(loss_tensors(pool, note_ids, created_before_ms=SEP)[0]))

    def blocked():
        payload = {"status": "not run", "blocker": MEMORY_BLOCKER, "batch_size": 1}
        publish_selection(selection_path, payload, selection_key)
        for name in factories:
            signature = run_signature(graph, name, status="not run", blocker=MEMORY_BLOCKER)
            activate_run(out_root / name, signature, summary=payload)

    if previous is not None and previous.get("status") == "not run":
        previous = None
    try:
        batch = previous["batch_size"] if previous is not None else choose_batch_size(
            factories["G"], data, *_prepare(data, pool, note_ids, SEP),
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
    except NoFittingBatch:
        blocked()
        return
    del data

    def select(batch, attempt):
        if previous is not None and not attempt.restarting:
            chosen = int(previous["frozen_steps"])
            print(f"using frozen {chosen} steps from {selection_path}", flush=True)
            return chosen
        cap = selection_cap(batch)
        print(f"regime batch {batch} cap {cap} raters {n_raters}", flush=True)
        histories = []
        for seed in (0, 1, 2):
            fitted = fit_steps(
                data_dir,
                factories["G"],
                seed,
                cap,
                AUG,
                batch,
                eval_from_ms=AUG,
                eval_before_ms=SEP,
            )
            histories.append(fitted["dev_loss"])
            del fitted
        _loss, chosen = best_step(histories)
        selection = {
            "method": "G",
            "regime": "full_graph" if batch is None else "neighborhood_batch",
            "batch_size": batch,
            "step_unit": step_unit(batch),
            "cap": cap,
            "frozen_steps": chosen,
            "august_losses": histories,
            "n_raters": n_raters,
            "n_loss_notes_july": None,
        }
        attempt.write_json(selection_path, {**selection, "run_signature": selection_key})
        print(f"selected {chosen} steps", flush=True)
        return chosen

    def run(batch, attempt):
        chosen = select(batch, attempt)
        signatures = {
            name: run_signature(graph, name, steps=chosen, batch=batch, fit_before=SEP, score_from=SEP)
            for name in factories
        }
        for name, signature in signatures.items():
            attempt.activate(out_root / name, signature)
        for name, factory in factories.items():
            signature = signatures[name]
            recalls = []
            for seed in range(5):
                destination = out_root / name / f"seed_{seed}.json"
                existing = None if attempt.restarting or previous is None else scored_result(
                    destination, destination.with_suffix(".pt"), signature=signature,
                )
                if existing is not None:
                    recalls.append(existing["holdout"]["at_frac"]["0.01"]["recall"])
                    print(f"{name} seed {seed} recall@1% {recalls[-1]} kept", flush=True)
                    continue
                fitted = fit_steps(data_dir, factory, seed, chosen, SEP, batch)
                fitted.update(run_signature=signature, graph_signature=graph)
                report = score_holdout(fitted, SEP, attempt.stage(destination))
                recalls.append(report["holdout"]["at_frac"]["0.01"]["recall"])
                print(f"{name} seed {seed} recall@1% {recalls[-1]}", flush=True)
                del fitted
            values = np.array(recalls, dtype=float)
            attempt.write_json(out_root / name / "summary.json", {
                "metric": "recall_at_0.01",
                "values": recalls,
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "min": float(values.min()),
                "max": float(values.max()),
                "frozen_steps": chosen,
                "batch_size": batch,
                "step_unit": step_unit(batch),
            })

    try:
        retry_family(results_root(), batch, largest_batch, run)
    except NoFittingBatch:
        blocked()


if __name__ == "__main__":
    main()
