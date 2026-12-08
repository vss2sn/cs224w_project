"""One typed hop as a PyG message-passing layer.

The message is the source vector scaled by a relation weight and by
``1/sqrt(fit degree * note degree)``. Edges that would divide by zero, or
that start from a rater with no loss-note rating, are dropped before the
square root. The aggregate is a sum, the same reduction as ``index_add_``.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import MessagePassing


def _trained_edges(edge_index, fit_degree, loss_degree, note_degree, dest_is_note):
    src, dst = edge_index
    rater, note = (src, dst) if dest_is_note else (dst, src)
    d_u = fit_degree[rater]
    d_n = note_degree[note]
    keep = (d_u > 0) & (d_n > 0) & (loss_degree[rater] > 0)
    return keep, d_u, d_n


class RelationConv(MessagePassing):
    def __init__(self) -> None:
        super().__init__(aggr="add")

    def forward(
        self,
        x_src: torch.Tensor,
        edge_index: torch.Tensor,
        scale: torch.Tensor,
        fit_degree: torch.Tensor,
        loss_degree: torch.Tensor,
        note_degree: torch.Tensor,
        n_dest: int,
        dest_is_note: bool,
    ) -> torch.Tensor:
        width = x_src.shape[1]
        if edge_index.numel() == 0:
            return torch.zeros(n_dest, width, device=x_src.device, dtype=x_src.dtype)
        keep, d_u, d_n = _trained_edges(edge_index, fit_degree, loss_degree, note_degree, dest_is_note)
        if not bool(keep.any()):
            return torch.zeros(n_dest, width, device=x_src.device, dtype=x_src.dtype)
        coef = scale / torch.sqrt(d_u[keep] * d_n[keep])
        return self.propagate(
            edge_index[:, keep],
            x=x_src,
            coef=coef,
            size=(x_src.size(0), n_dest),
        )

    def message(self, x_j: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
        return coef.unsqueeze(-1) * x_j


class OrderedNoteConv(MessagePassing):
    """Accumulate each typed hop into the previous relation's note buffer.

    Summing a relation into a fresh buffer first changes floating-point order.
    Looking up the selected rows through Embedding also preserves its backward
    reduction, which is not the same as indexing the parameter directly.
    """

    def __init__(self) -> None:
        super().__init__(aggr=None)

    def forward(
        self,
        rater: nn.Embedding,
        edge_index: torch.Tensor,
        scale: torch.Tensor,
        fit_degree: torch.Tensor,
        loss_degree: torch.Tensor,
        note_degree: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return out
        keep, d_u, d_n = _trained_edges(edge_index, fit_degree, loss_degree, note_degree, True)
        if not bool(keep.any()):
            return out
        coef = scale / torch.sqrt(d_u[keep] * d_n[keep])
        selected = edge_index[:, keep]
        return self.propagate(
            selected, vectors=rater(selected[0]), coef=coef, out=out,
            size=(rater.num_embeddings, out.size(0)),
        )

    def message(self, vectors: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
        return coef.unsqueeze(-1) * vectors

    def aggregate(self, inputs: torch.Tensor, index: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        return out.index_add_(0, index, inputs)
