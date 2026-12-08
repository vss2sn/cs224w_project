"""Synthetic study. Does not download a snapshot and does not read Drive."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from community_notes_early_graph_triage.config import HELPFUL, NOT_HELPFUL, results_root
from community_notes_early_graph_triage.data.graph import build_graph
from community_notes_early_graph_triage.models.sample_model import SampleModel
from community_notes_early_graph_triage.study.train import run_training


def main() -> None:
    out = results_root() / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    window = pd.DataFrame(
        {
            "note_id": ["fit", "holdout"],
            "created_ms": [0, 1_800_000_000_000],
            "cutoff_ms": [100, 1_800_000_000_100],
        }
    )
    ratings = pd.DataFrame(
        {
            "note_id": ["fit", "holdout"],
            "rater_id": ["u", "u"],
            "rating_ms": [10, 1_800_000_000_050],
            "helpfulness": [HELPFUL, NOT_HELPFUL],
        }
    )
    data, maps, _report = build_graph(ratings, window)
    torch.save(
        {"graph": data, "note_ids": maps["note_ids"], "rater_ids": maps["rater_ids"]},
        out / "hetero_graph.pt",
    )
    pd.DataFrame(
        {
            "note_id": ["fit", "holdout"],
            "created_ms": [0, 1_800_000_000_000],
            "split": ["train", "holdout"],
            "outcome": ["positive", "positive"],
            "hours_to_resolution": [1.0, 2.0],
        }
    ).to_parquet(out / "pool_12h.parquet", index=False)
    report = run_training(
        None,
        steps=2,
        report_path=out / "summary.json",
        pipeline_check=True,
        data_dir=out,
        seed=0,
        model_factory=SampleModel,
    )
    if report["provenance"]["seed"] != 0:
        raise SystemExit("smoke provenance lost the seed")
    print(f"wrote {out / 'summary.json'}")


if __name__ == "__main__":
    main()
