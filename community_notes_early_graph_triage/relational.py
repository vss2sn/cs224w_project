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

import torch
from torch import nn

from community_notes_early_graph_triage.config import RELATIONS


def _on_device(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype=dtype)
    if tensor.device != device:
        tensor = tensor.to(device)
    return tensor


def bind_training_graph(model, graph) -> None:
    """Point a relational encoder at the graph that may update rater layer 2.

    Wrappers such as ``ExtraFeatures`` store the encoder on ``inner``. Models
    without this hook, including the one-hop typed encoder, are unchanged.
    """
    target = model
    while hasattr(target, "inner"):
        target = target.inner
    hook = getattr(target, "bind_training_graph", None)
    if hook is not None and hook is not bind_training_graph:
        hook(graph)


def _messages(edge_index, source, scale, fit_degree, loss_degree, note_degree, n_dest, dest_is_note: bool):
    if edge_index.numel() == 0:
        return torch.zeros(n_dest, source.shape[1], device=source.device, dtype=source.dtype)
    src = edge_index[0]
    dst = edge_index[1]
    if dest_is_note:
        d_u = fit_degree[src]
        d_n = note_degree[dst]
        trained = loss_degree[src]
        keep = (d_u > 0) & (d_n > 0) & (trained > 0)
        coef = scale / torch.sqrt(d_u[keep] * d_n[keep])
        payload = coef.unsqueeze(-1) * source[src[keep]]
        out = torch.zeros(n_dest, source.shape[1], device=source.device, dtype=source.dtype)
        if bool(keep.any()):
            out.index_add_(0, dst[keep], payload)
        return out
    d_n = note_degree[src]
    d_u = fit_degree[dst]
    trained = loss_degree[dst]
    keep = (d_u > 0) & (d_n > 0) & (trained > 0)
    coef = scale / torch.sqrt(d_u[keep] * d_n[keep])
    payload = coef.unsqueeze(-1) * source[src[keep]]
    out = torch.zeros(n_dest, source.shape[1], device=source.device, dtype=source.dtype)
    if bool(keep.any()):
        out.index_add_(0, dst[keep], payload)
    return out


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
            n1 = n1 + _messages(edge_index, r0, self.alpha()[index], fit_degree, loss_degree, note_degree, n_notes, True)
        r2 = torch.zeros_like(r0)
        for index, relation in enumerate(RELATIONS):
            edge_index = data["note", f"rev_{relation}", "rater"].edge_index.to(device)
            r2 = r2 + _messages(edge_index, n1, self.alpha()[index], fit_degree, loss_degree, note_degree, r0.shape[0], False)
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
        for index, relation in enumerate(RELATIONS):
            edge_index = data["rater", relation, "note"].edge_index
            n1 = n1 + _messages(edge_index, r0, self.alpha()[index], fit_degree, loss_degree, note_degree, n_notes, True)
            if self.hops == 2:
                n3 = n3 + _messages(edge_index, r2, self.alpha()[index], fit_degree, loss_degree, note_degree, n_notes, True)
        return n1, n3

    def forward(self, data) -> torch.Tensor:
        source = data if self._training_graph is None else self._training_graph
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
