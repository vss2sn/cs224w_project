"""December selection and refit. ``primary`` and ``run_queue`` call this.

The 4,000,000-edge mini-batch switch is not used. A disposable model takes one
forward, loss, backward, and optimizer step on the fit graph. If that step
fits, later runs use the full graph and count optimizer steps. If it does not,
one neighborhood-batch size is chosen before any real seed. A batch trial still
binds the full training view, so hop 2 reads the same rater layer 2 as the fit.
"""

from __future__ import annotations

import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from community_notes_early_graph_triage.config import ADAM_LR
from community_notes_early_graph_triage.data.graph import filter_edges_to_notes, forward_degrees
from community_notes_early_graph_triage.metrics import (
    SCORER_STATUS,
    align_scores,
    code_provenance,
    evaluate_by_stratum,
    evaluate_scores,
    outcome_targets,
    rating_count_bin,
    write_json,
)
from community_notes_early_graph_triage.models.relational import bind_training_graph
from community_notes_early_graph_triage.study.train import _mean_bce, _view_for_notes, loss_tensors, set_seed


def best_step(histories: list[list[dict]]) -> tuple[float, int]:
    """Mean loss across seeds, then the step with the lowest mean.

    An equal mean keeps the earlier step. A step that is missing from a seed,
    or recorded twice, raises ``SystemExit``.
    """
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
    return min(means)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _peak() -> dict:
    gpu = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    return {"peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), "peak_gpu_bytes": gpu}


def _load(data_dir: Path):
    blob = torch.load(data_dir / "hetero_graph.pt", weights_only=False)
    pool = pd.read_parquet(data_dir / "pool.parquet")
    pool["note_id"] = pool["note_id"].astype(str)
    return blob["graph"], blob["note_ids"], pool


def _prepare(data, pool, note_ids, fit_before_ms: int):
    degree_mask = data["note"].created_ms < fit_before_ms
    degree_view = filter_edges_to_notes(data, degree_mask)
    fit_degree, _ = forward_degrees(degree_view)
    del degree_view
    rows, labels = loss_tensors(pool, note_ids, created_before_ms=fit_before_ms)
    loss_note_mask = torch.zeros(data["note"].num_nodes, dtype=torch.bool)
    loss_note_mask[rows] = True
    loss_degree, _ = forward_degrees(filter_edges_to_notes(data, loss_note_mask))
    return degree_mask, fit_degree, loss_degree, rows, labels


def choose_batch_size(model_factory, data, degree_mask, fit_degree, loss_degree, rows, labels, device) -> int | None:
    """None means the full graph fits. Otherwise a fixed count of loss notes.

    The loss batch is a subset of loss notes. Hop 2 still binds the full
    training view, matching ``fit_steps``.
    """
    full_view = _view_for_notes(data, degree_mask, fit_degree, loss_degree)

    def once(batch: int | None) -> bool:
        model = model_factory().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
        try:
            bind_training_graph(model, full_view)
            if batch is None:
                view = full_view.to(device)
                chosen = rows.to(device)
            else:
                chosen_rows = rows[:batch]
                mask = torch.zeros(data["note"].num_nodes, dtype=torch.bool)
                mask[chosen_rows] = True
                view = _view_for_notes(data, mask, fit_degree, loss_degree).to(device)
                chosen = chosen_rows.to(device)
            label_of = torch.zeros(data["note"].num_nodes, device=device)
            label_of[chosen] = labels[: int(chosen.shape[0])].to(device)
            optimizer.zero_grad()
            probabilities = model(view)
            loss = torch.nn.functional.binary_cross_entropy(
                probabilities[chosen].clamp(1e-6, 1 - 1e-6), label_of[chosen]
            )
            loss.backward()
            optimizer.step()
            return True
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return False
        finally:
            del model, optimizer
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if once(None):
        return None
    size = min(8192, int(rows.shape[0]))
    while size >= 1 and not once(size):
        size //= 2
    if size < 1:
        raise RuntimeError("one loss note does not fit")
    return size


def fit_steps(
    data_dir: Path,
    model_factory,
    seed: int,
    steps: int,
    fit_before_ms: int,
    batch_size: int | None,
    eval_from_ms: int | None = None,
    eval_before_ms: int | None = None,
    eval_every: int = 20,
) -> dict:
    """Fit `steps` optimizer steps, or `steps` epochs when `batch_size` is set."""
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    set_seed(seed)
    data, note_ids, pool = _load(data_dir)
    device = _device()
    degree_mask, fit_degree, loss_degree, rows, labels = _prepare(data, pool, note_ids, fit_before_ms)
    model = model_factory().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
    label_of = torch.full((data["note"].num_nodes,), -1.0, device=device)
    label_of[rows.to(device)] = labels.to(device)
    rows_device = rows.to(device)
    eval_rows = eval_labels = None
    if eval_from_ms is not None:
        eval_rows, eval_labels = loss_tensors(
            pool, note_ids, created_from_ms=eval_from_ms, created_before_ms=eval_before_ms
        )
        eval_rows = eval_rows.to(device)
        eval_label_of = torch.full((data["note"].num_nodes,), -1.0, device=device)
        eval_label_of[eval_rows] = eval_labels.to(device)
    else:
        eval_label_of = None
    # The batch path keeps each chosen note's own edges. That is the one-hop
    # neighborhood. Hop 2 reads rater layer 2 from this full training view, so
    # a note mini-batch does not have to expand to the raters' other notes.
    train_view = _view_for_notes(data, degree_mask, fit_degree, loss_degree)
    full_view = None
    if batch_size is None:
        full_view = train_view.to(device)
        bind_training_graph(model, full_view)
    else:
        bind_training_graph(model, train_view)
    generator = torch.Generator()
    generator.manual_seed(seed)
    dev_loss = []
    model.train()
    last_loss = None
    if batch_size is None:
        for step in range(steps):
            optimizer.zero_grad()
            probabilities = model(full_view)
            loss = torch.nn.functional.binary_cross_entropy(
                probabilities[rows_device].clamp(1e-6, 1 - 1e-6), label_of[rows_device]
            )
            loss.backward()
            optimizer.step()
            last_loss = float(loss.detach().cpu())
            if eval_rows is not None and (step + 1) % eval_every == 0:
                value = _mean_bce(model, data, eval_rows, eval_label_of, fit_degree, loss_degree, device)
                dev_loss.append({"step": step + 1, "loss": value})
                print(f"seed {seed} step {step + 1} train {last_loss:.4f} august {value:.4f}", flush=True)
    else:
        order = rows.numpy()
        for epoch in range(steps):
            perm = torch.randperm(len(order), generator=generator).numpy()
            shuffled = order[perm]
            for start in range(0, len(shuffled), batch_size):
                chosen_np = shuffled[start : start + batch_size]
                chosen = torch.tensor(chosen_np, dtype=torch.long, device=device)
                mask = torch.zeros(data["note"].num_nodes, dtype=torch.bool)
                mask[chosen_np] = True
                view = _view_for_notes(data, mask, fit_degree, loss_degree).to(device)
                optimizer.zero_grad()
                probabilities = model(view)
                loss = torch.nn.functional.binary_cross_entropy(
                    probabilities[chosen].clamp(1e-6, 1 - 1e-6), label_of[chosen]
                )
                loss.backward()
                optimizer.step()
                last_loss = float(loss.detach().cpu())
            if eval_rows is not None:
                value = _mean_bce(model, data, eval_rows, eval_label_of, fit_degree, loss_degree, device)
                dev_loss.append({"step": epoch + 1, "loss": value})
                print(f"seed {seed} epoch {epoch + 1} august {value:.4f}", flush=True)
    return {
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "final_loss": last_loss,
        "dev_loss": dev_loss,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "wall_seconds": time.perf_counter() - started,
        **_peak(),
        "model": model,
        "data": data,
        "note_ids": note_ids,
        "pool": pool,
        "fit_degree": fit_degree,
        "loss_degree": loss_degree,
        "device": device,
        "train_before_ms": int(fit_before_ms),
    }


def score_holdout(fitted: dict, holdout_ms: int, out_json: Path) -> dict:
    data = fitted["data"]
    device = fitted["device"]
    model = fitted["model"]
    model.eval()
    train_before = int(fitted.get("train_before_ms", holdout_ms))
    train_mask = data["note"].created_ms < train_before
    if int(train_mask.sum()) > 0:
        train_view = _view_for_notes(data, train_mask, fitted["fit_degree"], fitted["loss_degree"])
        bind_training_graph(model, train_view)
    holdout_mask = data["note"].created_ms >= holdout_ms
    view = _view_for_notes(data, holdout_mask, fitted["fit_degree"], fitted["loss_degree"]).to(device)
    with torch.no_grad():
        probabilities = model(view).detach().cpu().numpy()
    pool = fitted["pool"]
    holdout = pool.loc[pool["split"] == "holdout"].reset_index(drop=True)
    holdout_ids = holdout["note_id"].astype(str).to_numpy()
    scores = align_scores(np.array(fitted["note_ids"]), probabilities, holdout_ids)
    y_positive, y_labeled, hours = outcome_targets(holdout)
    graph_index = {str(note_id): i for i, note_id in enumerate(fitted["note_ids"])}
    early_count = data["note"].x.detach().cpu().numpy()[:, 0]
    strata = rating_count_bin(np.array([early_count[graph_index[note_id]] for note_id in holdout_ids]))
    inner = model
    while hasattr(inner, "inner"):
        inner = inner.inner
    run = {"frozen_steps": fitted["steps"], "batch_size": fitted["batch_size"]}
    if hasattr(inner, "hops"):
        run["hops"] = int(inner.hops)
    embedding = getattr(inner, "rater", None)
    if embedding is not None:
        run["width"] = int(embedding.embedding_dim)
    report = {
        "interpretation": SCORER_STATUS,
        "seed": fitted["seed"],
        "steps": fitted["steps"],
        "batch_size": fitted["batch_size"],
        "wall_seconds": fitted["wall_seconds"],
        "peak_rss_kb": fitted["peak_rss_kb"],
        "peak_gpu_bytes": fitted["peak_gpu_bytes"],
        "holdout": evaluate_scores(y_positive, y_labeled, scores, hours, note_ids=holdout_ids),
        "holdout_by_rating_count": evaluate_by_stratum(
            y_positive, y_labeled, scores, hours, strata, note_ids=holdout_ids
        ),
        "provenance": {**code_provenance(include_run=True, **run), "seed": int(fitted["seed"])},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_json, report)
    pd.DataFrame({"note_id": holdout["note_id"].astype(str), "score": scores}).to_parquet(
        out_json.with_suffix(".parquet"), index=False
    )
    torch.save(
        {"state_dict": fitted["state_dict"], "seed": fitted["seed"], "steps": fitted["steps"]},
        out_json.with_suffix(".pt"),
    )
    return report
