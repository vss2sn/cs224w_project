"""Select G on August, refit G, H, and C on July–August, score September."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from community_notes_early_graph_triage.config import data_root, results_root
from community_notes_early_graph_triage.encoder import TypedEncoder
from community_notes_early_graph_triage.fit import _load, _prepare, choose_batch_size, fit_steps, score_holdout
from community_notes_early_graph_triage.heads import CountMeanHead
from community_notes_early_graph_triage.metrics import write_json


def _ms(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").value // 10**6)


AUG = _ms("2026-08-01")
SEP = _ms("2026-09-01")


def _factories(n_raters: int) -> dict:
    return {
        "G": lambda: TypedEncoder(n_raters),
        "H": CountMeanHead,
        "C": lambda: TypedEncoder(n_raters, n_features=0),
    }


def _best_step(histories: list[list[dict]]) -> int:
    steps = [item["step"] for item in histories[0]]
    means = []
    for step in steps:
        values = []
        for history in histories:
            match = [item["loss"] for item in history if item["step"] == step]
            if len(match) != 1:
                raise SystemExit(f"seed histories disagree at step {step}")
            values.append(match[0])
        means.append((float(np.mean(values)), step))
    return min(means)[1]


def main() -> None:
    data_dir = data_root() / "communitynotes" / "2026-12-05" / "2026-07-01" / "cutoff_12"
    if not (data_dir / "hetero_graph.pt").exists():
        raise SystemExit(f"missing {data_dir / 'hetero_graph.pt'}")
    out_root = results_root() / "2026-07-01" / "cutoff_12"
    selection_path = results_root() / "selection.json"
    data, note_ids, pool = _load(data_dir)
    n_raters = int(data["rater"].num_nodes)
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        chosen = int(selection["frozen_steps"])
        batch = selection["batch_size"]
        print(f"using frozen {chosen} steps from {selection_path}", flush=True)
        del data
    else:
        degree_mask, fit_degree, loss_degree, rows, labels = _prepare(data, pool, note_ids, SEP)
        batch = choose_batch_size(
            _factories(n_raters)["G"],
            data,
            degree_mask,
            fit_degree,
            loss_degree,
            rows,
            labels,
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        cap = 2000 if batch is None else 50
        print(f"regime batch {batch} cap {cap} raters {n_raters} loss_notes {int(rows.shape[0])}", flush=True)
        del data
        histories = []
        for seed in (0, 1, 2):
            fitted = fit_steps(
                data_dir,
                _factories(n_raters)["G"],
                seed,
                cap,
                AUG,
                batch,
                eval_from_ms=AUG,
                eval_before_ms=SEP,
            )
            histories.append(fitted["dev_loss"])
            del fitted
        chosen = _best_step(histories)
        selection = {
            "method": "G",
            "regime": "full_graph" if batch is None else "neighborhood_batch",
            "batch_size": batch,
            "cap": cap,
            "frozen_steps": chosen,
            "august_losses": histories,
            "n_raters": n_raters,
            "n_loss_notes_july": None,
        }
        write_json(selection_path, selection)
        print(f"selected {chosen} steps", flush=True)
    for name, factory in _factories(n_raters).items():
        recalls = []
        for seed in range(5):
            destination = out_root / name / f"seed_{seed}.json"
            if destination.exists():
                recalls.append(json.loads(destination.read_text())["holdout"]["at_frac"]["0.01"]["recall"])
                print(f"{name} seed {seed} recall@1% {recalls[-1]} kept", flush=True)
                continue
            fitted = fit_steps(data_dir, factory, seed, chosen, SEP, batch)
            report = score_holdout(fitted, SEP, destination)
            recalls.append(report["holdout"]["at_frac"]["0.01"]["recall"])
            print(f"{name} seed {seed} recall@1% {recalls[-1]}", flush=True)
            del fitted
        values = np.array(recalls, dtype=float)
        write_json(
            out_root / name / "summary.json",
            {
                "metric": "recall_at_0.01",
                "values": recalls,
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
                "min": float(values.min()),
                "max": float(values.max()),
                "frozen_steps": chosen,
                "batch_size": batch,
            },
        )


if __name__ == "__main__":
    main()
