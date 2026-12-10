"""Typed bipartite encoder: one hop, one vector per training rater id.

A note has no free id vector. Its vector is the normalized sum of raters who
have already rated it. A rater is left out of that sum unless they rated a
note the loss uses. A random initial vector is not a trained rater. Dividing
by sqrt(0) is NaN, so a rater whose fit degree is 0 is omitted before the
division. The unknown-rater row is not a trained parameter.
"""

from __future__ import annotations

import torch
from torch import nn

from community_notes_early_graph_triage.config import ENCODER_HOPS, ENCODER_WIDTH, RELATIONS
from community_notes_early_graph_triage.models.conv import OrderedNoteConv


def build_score_mlp(in_features: int, width: int, depth: int) -> nn.Sequential:
    """Width-preserving ReLU stack with ``depth`` hidden layers, then a logit."""
    if depth < 1:
        raise ValueError("mlp_depth must be at least 1")
    layers: list[nn.Module] = [nn.Linear(in_features, width), nn.ReLU()]
    for _ in range(depth - 1):
        layers.extend([nn.Linear(width, width), nn.ReLU()])
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


class TypedEncoder(nn.Module):
    def __init__(
        self,
        n_raters: int,
        width: int = ENCODER_WIDTH,
        n_features: int = 2,
        age_hours: float | None = None,
        mlp_depth: int = 1,
        feature_indices: tuple[int, ...] | None = None,
    ):
        super().__init__()
        if width != ENCODER_WIDTH or ENCODER_HOPS != 1:
            raise ValueError("encoder width and hop count are fixed in community_notes_early_graph_triage.config and are not a search")
        self.age_hours = None if age_hours is None else float(age_hours)
        self.mlp_depth = int(mlp_depth)
        if feature_indices is None:
            if n_features < 0:
                raise ValueError("n_features must be non-negative")
            self.feature_indices = tuple(range(int(n_features)))
        else:
            self.feature_indices = tuple(int(index) for index in feature_indices)
            n_features = len(self.feature_indices)
        if self.age_hours is not None:
            n_features += 1
        self.n_features = int(n_features)
        self.rater = nn.Embedding(n_raters, width)
        self.conv = OrderedNoteConv()
        self.alpha = nn.Parameter(torch.empty(len(RELATIONS)))
        # One scale on the aggregated rater vectors. The layer-0 term in the
        # proposal is a free note id, and this model has none, so that term is
        # absent. A coefficient on it would multiply zero and would not train.
        self.beta = nn.Parameter(torch.empty(1))
        self.mlp = build_score_mlp(width + n_features, width, self.mlp_depth)
        self.initialize()

    def initialize(self) -> None:
        """Replay the seeded init. ``run_training`` calls this after ``set_seed``."""
        self.rater.reset_parameters()
        nn.init.normal_(self.rater.weight, std=0.1)
        with torch.no_grad():
            self.alpha.copy_(torch.tensor([1.0, 0.5, -0.5], device=self.alpha.device, dtype=self.alpha.dtype))
            self.beta.fill_(1)
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                module.reset_parameters()

    def forward(self, data) -> torch.Tensor:
        """One probability per note. Rater degree is `fit_degree`, not recomputed here.

        ``loss_degree`` is the rater's count of ratings on loss notes. A rater
        with none is left out, even if ``fit_degree`` is positive.
        """
        base = data["note"].x
        if self.feature_indices:
            features = base[:, list(self.feature_indices)]
        else:
            features = base[:, :0]
        if self.age_hours is not None:
            age = torch.full((base.shape[0], 1), self.age_hours, device=base.device, dtype=base.dtype)
            features = torch.cat([features, age], dim=1)
        fit_degree = data["rater"].fit_degree
        loss_degree = data["rater"].loss_degree
        note_degree = data["note"].degree
        width = self.rater.embedding_dim
        n_notes = base.shape[0]
        aggregated = torch.zeros(n_notes, width, device=base.device, dtype=base.dtype)
        for index, relation in enumerate(RELATIONS):
            aggregated = self.conv(
                self.rater,
                data["rater", relation, "note"].edge_index,
                self.alpha[index],
                fit_degree,
                loss_degree,
                note_degree,
                aggregated,
            )
        embedding = self.beta * aggregated
        if self.mlp[0].in_features == embedding.shape[1]:
            hidden = embedding
        else:
            hidden = torch.cat([embedding, features], dim=-1)
        logit = self.mlp(hidden).squeeze(-1)
        return torch.sigmoid(logit)


def main() -> None:
    from community_notes_early_graph_triage.config import refuse_legacy_write

    refuse_legacy_write()


if __name__ == "__main__":
    main()
