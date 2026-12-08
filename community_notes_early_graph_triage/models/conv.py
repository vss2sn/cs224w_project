"""One typed hop as a PyG message-passing layer.

The message is the source vector scaled by a relation weight and by
``1/sqrt(fit degree * note degree)``. Edges that would divide by zero, or
that start from a rater with no loss-note rating, are dropped before the
square root. The aggregate is a sum, the same reduction as ``index_add_``.
"""

from __future__ import annotations

import torch
from torch_geometric.nn import MessagePassing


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
        src = edge_index[0]
        dst = edge_index[1]
        if dest_is_note:
            d_u = fit_degree[src]
            d_n = note_degree[dst]
            trained = loss_degree[src]
        else:
            d_n = note_degree[src]
            d_u = fit_degree[dst]
            trained = loss_degree[dst]
        keep = (d_u > 0) & (d_n > 0) & (trained > 0)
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
