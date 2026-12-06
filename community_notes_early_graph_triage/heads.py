"""Heads that share the typed-encoder training loop."""

from __future__ import annotations

import torch
from torch import nn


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
    """Linear(2, 16), ReLU, Linear(16, 1) on early count and early mean."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
        self.initialize()

    def initialize(self) -> None:
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                module.reset_parameters()

    def forward(self, data) -> torch.Tensor:
        return torch.sigmoid(self.mlp(data["note"].x).squeeze(-1))
