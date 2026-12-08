"""Graph and loss helpers shared by the legacy and December training loops."""

from __future__ import annotations

import random
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import HeteroData

from community_notes_early_graph_triage.config import RELATIONS
from community_notes_early_graph_triage.data.graph import filter_edges_to_notes, forward_degrees
from community_notes_early_graph_triage.data.labels import NEGATIVE, POSITIVE
from community_notes_early_graph_triage.models.heads import ExtraFeatures
from community_notes_early_graph_triage.models.relational import bind_training_graph, frozen_training_raters


def set_seed(seed: int) -> None:
    """Restart the global Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loss_tensors(
    pool: pd.DataFrame,
    note_ids: list[str],
    created_from_ms: int | None = None,
    created_before_ms: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CPU graph rows and binary labels in labeled train-pool order.

    Dropped, returned, and unresolved notes are not class 0. Holdout notes
    are not in this mask; the edge cut is what keeps their edges out. The
    optional creation bounds select a half-open interval within the train split.
    """
    wanted = pool.loc[(pool["split"] == "train") & (pool["outcome"].isin([POSITIVE, NEGATIVE]))]
    if created_from_ms is not None:
        wanted = wanted.loc[wanted["created_ms"] >= created_from_ms]
    if created_before_ms is not None:
        wanted = wanted.loc[wanted["created_ms"] < created_before_ms]
    index = {note_id: i for i, note_id in enumerate(note_ids)}
    rows = []
    labels = []
    for note_id, outcome in zip(wanted["note_id"].astype(str), wanted["outcome"]):
        rows.append(index[note_id])
        labels.append(1.0 if outcome == POSITIVE else 0.0)
    if not rows:
        raise SystemExit("loss mask is empty")
    return torch.tensor(rows, dtype=torch.long), torch.tensor(labels, dtype=torch.float32)


def view_for_notes(
    data: HeteroData,
    note_mask: torch.Tensor,
    fit_degree: torch.Tensor,
    loss_degree: torch.Tensor,
) -> HeteroData:
    """Keep the masked notes' edges and recompute only the stored note degree.

    Node indices stay the same; the supplied rater degrees remain fixed.
    """
    view = filter_edges_to_notes(data, note_mask)
    _, note_degree = forward_degrees(view)
    view["rater"].fit_degree = fit_degree
    view["rater"].loss_degree = loss_degree
    view["note"].degree = note_degree
    return view


def compact_note_view(data, rows, fit_degree, loss_degree, *, reverse_rows=None):
    """Keep local note rows in the requested order; rater indices stay global.

    All the selected notes' forward edges count toward their original note
    degree. Reverse propagation is omitted for queries, or limited to the
    supplied rater mask for a two-hop training source.
    """
    view = HeteroData()
    view["note"].x = data["note"].x[rows]
    view["note"].num_nodes = rows.numel()
    view["rater"].num_nodes = data["rater"].num_nodes
    view["rater"].fit_degree = fit_degree
    view["rater"].loss_degree = loss_degree
    note_degree = torch.zeros(rows.numel(), dtype=torch.float32)
    selected = torch.zeros(data["note"].num_nodes, dtype=torch.bool)
    selected[rows] = True
    # Keep each relation's original edge order, even after shuffling loss rows.
    sorted_rows, order = rows.sort()
    if reverse_rows is not None:
        # -1 is for dropped reverse edges, never an index into a tensor on GPU.
        reverse_pos = torch.full((data["rater"].num_nodes,), -1, dtype=torch.long)
        reverse_pos[reverse_rows] = torch.arange(len(reverse_rows))
        view["rater"].reverse_rows = reverse_rows
    for relation in RELATIONS:
        key = ("rater", relation, "note")
        src, dst = data[key].edge_index
        keep = selected[dst]
        local = order[torch.searchsorted(sorted_rows, dst[keep])]
        view[key].edge_index = torch.stack((src[keep], local))
        note_degree += torch.bincount(local, minlength=rows.numel())
        if reverse_rows is not None:
            key = ("note", f"rev_{relation}", "rater")
            src, dst = data[key].edge_index
            dst_pos = reverse_pos[dst]
            keep = selected[src] & (dst_pos >= 0)
            local = order[torch.searchsorted(sorted_rows, src[keep])]
            view[key].edge_index = torch.stack((local, dst_pos[keep]))
    view["note"].degree = note_degree
    return view


def hop2_training_view(data, query, train_mask, fit_degree, loss_degree):
    """Select all training neighbors of the queried, contributing raters."""
    raters = torch.zeros(data["rater"].num_nodes, dtype=torch.bool)
    for relation in RELATIONS:
        raters[query["rater", relation, "note"].edge_index[0]] = True
    raters &= (fit_degree > 0) & (loss_degree > 0)
    reverse_rows = raters.nonzero(as_tuple=True)[0]
    query["rater"].reverse_rows = reverse_rows
    neighbors = torch.zeros_like(train_mask)
    for relation in RELATIONS:
        note, rater = data["note", f"rev_{relation}", "rater"].edge_index
        neighbors[note[raters[rater]]] = True
        store = query["rater", relation, "note"]
        rater, note = store.edge_index
        keep = raters[rater]
        store.r2_edge_index = torch.stack((torch.searchsorted(reverse_rows, rater[keep]), note[keep]))
    return compact_note_view(
        data, (neighbors & train_mask).nonzero(as_tuple=True)[0], fit_degree, loss_degree, reverse_rows=reverse_rows,
    )


def forward_compact(model, view, rows):
    """Apply the same frozen extra columns to the requested global note rows."""
    if not isinstance(model, ExtraFeatures):
        return model(view)
    base = view["note"].x
    view["note"].x = torch.cat((base, model.extra[rows.to(model.extra.device)].to(base.device)), dim=1)
    try:
        return forward_compact(model.inner, view, rows)
    finally:
        view["note"].x = base


def inference_batches(
    model, data, rows, fit_degree, loss_degree, device, *, note_batch, training_view, training_mask=None,
):
    """Score only the requested rows, sharing one frozen rater state per pass."""
    was_training = model.training
    model.eval()
    try:
        state = frozen_training_raters(model, training_view) if training_mask is None else nullcontext()
        with torch.no_grad(), state:
            for chosen in rows.split(note_batch):
                if chosen.numel():
                    view = compact_note_view(data, chosen, fit_degree, loss_degree)
                    if training_mask is not None:
                        bind_training_graph(model, hop2_training_view(data, view, training_mask, fit_degree, loss_degree))
                    yield forward_compact(model, view.to(device), chosen)
                    del view
    finally:
        if training_mask is not None:
            bind_training_graph(model, training_view)
        model.train(was_training)


def mean_bce(
    model: nn.Module,
    data: HeteroData,
    rows: torch.Tensor,
    label_of: torch.Tensor,
    fit_degree: torch.Tensor,
    loss_degree: torch.Tensor,
    device: torch.device,
    *,
    note_batch: int,
) -> float:
    """Evaluate mean BCE in row order, weighting each batch by its note count.

    The source graph stays on CPU, while ``rows`` and graph-indexed ``label_of``
    are on ``device``. No batch sampling or optimizer steps occur here.
    """
    was_training = model.training
    model.eval()
    total = 0.0
    seen = 0
    try:
        with torch.no_grad():
            for start in range(0, int(rows.shape[0]), note_batch):
                chosen = rows[start : start + note_batch]
                mask = torch.zeros(data["note"].num_nodes, dtype=torch.bool)
                mask[chosen.detach().cpu()] = True
                view = view_for_notes(data, mask, fit_degree, loss_degree).to(device)
                probabilities = model(view)
                loss = torch.nn.functional.binary_cross_entropy(
                    probabilities[chosen].clamp(1e-6, 1 - 1e-6), label_of[chosen]
                )
                total += float(loss.detach().cpu()) * int(chosen.shape[0])
                seen += int(chosen.shape[0])
    finally:
        model.train(was_training)
    if seen == 0:
        raise SystemExit("validation loss is empty")
    return total / seen
