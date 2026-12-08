"""Two-hop relational encoder.

A note has no free id. Rater layer 0 is a learned vector for each training
rater. An absent rater and the October sentinel are a fixed zero row. One
scalar per relation is shared by both directions, so a training edge that is
walked twice contributes that scalar squared. Rater layer 2 is computed from
the bound training graph. While the module is training, that path keeps its
gradient. At evaluation it is detached, and a held-out note reads those rows
without writing back. Held-out notes are not part of the training graph.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn

from community_notes_early_graph_triage.config import RELATIONS
from community_notes_early_graph_triage.models.conv import RelationConv


def _on_device(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype=dtype)
    if tensor.device != device:
        tensor = tensor.to(device)
    return tensor


def _inner_model(model):
    target = model
    while hasattr(target, "inner"):
        target = target.inner
    return target


def uses_training_raters(model) -> bool:
    target = _inner_model(model)
    return isinstance(target, RelationalEncoder) and target.hops == 2


def bind_training_graph(model, graph) -> None:
    """Point a relational encoder (possibly wrapped) at its training graph."""
    hook = getattr(_inner_model(model), "bind_training_graph", None)
    if hook is not None and hook is not bind_training_graph:
        hook(graph)


@contextmanager
def frozen_training_raters(model, graph):
    """Compute detached training rater state once for an evaluation pass."""
    target = _inner_model(model)
    if not uses_training_raters(target):
        yield
        return
    if target.training:
        raise RuntimeError("freezing training raters requires eval mode")
    previous = target._scoring_raters
    with torch.no_grad():
        target._scoring_raters = target.frozen_raters(graph, detach=True)
    try:
        yield
    finally:
        target._scoring_raters = previous


class RelationalEncoder(nn.Module):
    def __init__(
        self,
        n_raters: int,
        width: int = 16,
        hops: int = 1,
        n_features: int = 2,
        positive_alpha: bool = False,
        shared_positive_alpha: bool = False,
    ):
        super().__init__()
        if hops not in (1, 2):
            raise ValueError("hops must be 1 or 2")
        self.hops = hops
        self.positive_alpha = positive_alpha
        self.shared_positive_alpha = shared_positive_alpha
        self.rater = nn.Embedding(n_raters, width)
        self.conv = RelationConv()
        n_alpha = 1 if shared_positive_alpha else len(RELATIONS)
        self.alpha_raw = nn.Parameter(torch.empty(n_alpha))
        self.beta = nn.Parameter(torch.empty(hops))
        self.mlp = nn.Sequential(
            nn.Linear(width + n_features, width),
            nn.ReLU(),
            nn.Linear(width, 1),
        )
        self.initialize()
        self._training_graph = None
        self._scoring_raters = None

    def bind_training_graph(self, data) -> None:
        """Rater layer 2 reads this graph, not whatever note view is scored later."""
        self._training_graph = data

    def alpha(self) -> torch.Tensor:
        if self.shared_positive_alpha or self.positive_alpha:
            raw = torch.nn.functional.softplus(self.alpha_raw)
        else:
            raw = self.alpha_raw
        if self.shared_positive_alpha:
            return raw.repeat(len(RELATIONS))
        return raw

    def initialize(self) -> None:
        self.rater.reset_parameters()
        nn.init.normal_(self.rater.weight, std=0.1)
        with torch.no_grad():
            if self.shared_positive_alpha or self.positive_alpha:
                # softplus(x) = 1 at the start of training. Untyped uses one shared scalar.
                target = torch.ones(self.alpha_raw.shape)
                self.alpha_raw.copy_(torch.log(torch.expm1(target)))
            else:
                self.alpha_raw.copy_(torch.tensor([1.0, 0.5, -0.5]))
            self.beta.fill_(1.0)
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                module.reset_parameters()

    def frozen_raters(self, data, detach: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Rater layer 0 and, for two hops, rater layer 2.

        ``detach`` defaults to false while training, so the loss can update
        embeddings and relation weights through ``R0 → N1 → R2``. Evaluation
        detaches that state. Pass the training graph here; a scoring view is
        not a substitute.
        """
        r0 = self.rater.weight
        if detach is None:
            detach = not self.training
        if self.hops == 1:
            return r0, r0
        device = r0.device
        fit_degree = _on_device(data["rater"].fit_degree, device, torch.float32)
        loss_degree = _on_device(data["rater"].loss_degree, device, torch.float32)
        note_degree = _on_device(data["note"].degree, device, torch.float32)
        n_notes = int(data["note"].num_nodes)
        n1 = torch.zeros(n_notes, r0.shape[1], device=device, dtype=r0.dtype)
        for index, relation in enumerate(RELATIONS):
            edge_index = data["rater", relation, "note"].edge_index.to(device)
            n1 = n1 + self.conv(r0, edge_index, self.alpha()[index], fit_degree, loss_degree, note_degree, n_notes, True)
        reverse_rows = data["rater"].get("reverse_rows")
        if reverse_rows is not None:
            reverse_rows = reverse_rows.to(device)
            fit_degree, loss_degree = fit_degree[reverse_rows], loss_degree[reverse_rows]
        n_reverse = r0.shape[0] if reverse_rows is None else len(reverse_rows)
        r2 = r0.new_zeros(n_reverse, r0.shape[1])
        for index, relation in enumerate(RELATIONS):
            edge_index = data["note", f"rev_{relation}", "rater"].edge_index.to(device)
            r2 = r2 + self.conv(n1, edge_index, self.alpha()[index], fit_degree, loss_degree, note_degree, n_reverse, False)
        if detach:
            r2 = r2.detach()
        return r0, r2

    def note_layers(self, data, r0: torch.Tensor, r2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Note layer 1, and note layer 3 (zeros when hops is 1)."""
        fit_degree = data["rater"].fit_degree
        loss_degree = data["rater"].loss_degree
        note_degree = data["note"].degree
        n_notes = data["note"].num_nodes
        n1 = torch.zeros(n_notes, r0.shape[1], device=r0.device, dtype=r0.dtype)
        n3 = torch.zeros_like(n1)
        reverse_rows = data["rater"].get("reverse_rows")
        if reverse_rows is not None:
            fit_reverse, loss_reverse = fit_degree[reverse_rows], loss_degree[reverse_rows]
        else:
            fit_reverse, loss_reverse = fit_degree, loss_degree
        for index, relation in enumerate(RELATIONS):
            store = data["rater", relation, "note"]
            n1 = n1 + self.conv(r0, store.edge_index, self.alpha()[index], fit_degree, loss_degree, note_degree, n_notes, True)
            if self.hops == 2:
                edge_index = store.edge_index if reverse_rows is None else store.r2_edge_index
                n3 = n3 + self.conv(r2, edge_index, self.alpha()[index], fit_reverse, loss_reverse, note_degree, n_notes, True)
        return n1, n3

    def forward(self, data) -> torch.Tensor:
        if self.hops == 1:
            r0 = r2 = self.rater.weight
        elif not self.training and self._scoring_raters is not None:
            r0, r2 = self._scoring_raters
        else:
            source = self._training_graph
            if source is None:
                if not self.training:
                    raise RuntimeError("two-hop evaluation requires an explicit training graph or frozen training raters")
                # Legacy direct training forwards use the input as their fit graph.
                source = data
            r0, r2 = self.frozen_raters(source)
        n1, n3 = self.note_layers(data, r0, r2)
        mixed = self.beta[0] * n1 if self.hops == 1 else self.beta[0] * n1 + self.beta[1] * n3
        features = data["note"].x
        if self.mlp[0].in_features == mixed.shape[1]:
            hidden = mixed
        else:
            hidden = torch.cat([mixed, features], dim=-1)
        logit = self.mlp(hidden).squeeze(-1)
        return torch.sigmoid(logit)
