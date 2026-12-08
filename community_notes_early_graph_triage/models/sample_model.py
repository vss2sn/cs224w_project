"""A one-hop linear model that proves train.py can call a module.

There is no rater-id lookup. A learned scalar per edge type is added once per
incoming edge and divided by the note's degree. A degree of 0 skips that
division. This is not the typed encoder.
"""

from __future__ import annotations

import torch
from torch import nn

from community_notes_early_graph_triage.config import RELATIONS


class SampleModel(nn.Module):
    def __init__(self, n_features: int = 2):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)
        self.edge_weight = nn.Parameter(torch.empty(len(RELATIONS)))
        self.initialize()

    def initialize(self) -> None:
        """Replay the seeded init. ``run_training`` calls this after ``set_seed``."""
        self.linear.reset_parameters()
        with torch.no_grad():
            self.edge_weight.zero_()

    def forward(self, data) -> torch.Tensor:
        """One probability per note, in the graph's note order."""
        features = data["note"].x
        logit = self.linear(features).squeeze(-1)
        extra = torch.zeros(features.shape[0], device=features.device, dtype=features.dtype)
        degree = torch.zeros(features.shape[0], device=features.device, dtype=features.dtype)
        for index, relation in enumerate(RELATIONS):
            edge_index = data["rater", relation, "note"].edge_index
            if edge_index.numel() == 0:
                continue
            note_idx = edge_index[1]
            extra.index_add_(0, note_idx, self.edge_weight[index].expand(note_idx.shape[0]))
            degree.index_add_(0, note_idx, torch.ones(note_idx.shape[0], device=features.device, dtype=features.dtype))
        # Degree 0 would make the edge term NaN. Those notes are scored from x alone.
        extra = torch.where(degree > 0, extra / degree.clamp(min=1), torch.zeros_like(extra))
        return torch.sigmoid(logit + extra)


def main() -> None:
    from community_notes_early_graph_triage.config import refuse_legacy_write

    refuse_legacy_write()


if __name__ == "__main__":
    main()
