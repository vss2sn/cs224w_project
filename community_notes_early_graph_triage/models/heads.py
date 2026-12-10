"""Heads that share the typed-encoder training loop."""

from __future__ import annotations

import torch
from torch import nn

from community_notes_early_graph_triage.config import ENCODER_WIDTH
from community_notes_early_graph_triage.models.encoder import build_score_mlp


class ExtraFeatures(nn.Module):
    """Append frozen columns to note features, then call the inner encoder."""

    def __init__(self, inner: nn.Module, extra: torch.Tensor):
        super().__init__()
        self.inner = inner
        self.register_buffer("extra", extra.float())

    def initialize(self) -> None:
        self.inner.initialize()

    def forward(self, data) -> torch.Tensor:
        base = data["note"].x
        extra = self.extra.to(base.device)
        data["note"].x = torch.cat([base, extra], dim=1)
        try:
            return self.inner(data)
        finally:
            data["note"].x = base


class CountMeanHead(nn.Module):
    """MLP on early count and early mean; optional deeper head for ablations."""

    def __init__(self, mlp_depth: int = 1, width: int = ENCODER_WIDTH) -> None:
        super().__init__()
        self.mlp_depth = int(mlp_depth)
        self.mlp = build_score_mlp(2, width, self.mlp_depth)
        self.initialize()

    def initialize(self) -> None:
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                module.reset_parameters()

    def forward(self, data) -> torch.Tensor:
        return torch.sigmoid(self.mlp(data["note"].x).squeeze(-1))
