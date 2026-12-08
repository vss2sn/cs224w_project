import pandas as pd
import pytest
import torch

from community_notes_early_graph_triage.config import DEV_START, HELPFUL, HOLDOUT_START, RELATIONS
from community_notes_early_graph_triage.data.graph import build_graph
from community_notes_early_graph_triage.models.relational import RelationalEncoder
from community_notes_early_graph_triage.paths import ms
from community_notes_early_graph_triage.study import train


@pytest.mark.parametrize("use_batches", [False, True])
@pytest.mark.parametrize("use_dev_split", [False, True])
def test_legacy_hop2_never_reads_batch_dev_or_holdout_as_its_rater_source(tmp_path, monkeypatch, use_batches, use_dev_split):
    note_ids = ["early1", "early2", "dev", "holdout"]
    dates = [1, 2, ms(DEV_START), ms(HOLDOUT_START)]
    window = pd.DataFrame({"note_id": note_ids, "created_ms": dates, "cutoff_ms": [t + 10 for t in dates]})
    ratings = pd.DataFrame({
        "note_id": note_ids,
        "rater_id": ["u"] * len(dates),
        "rating_ms": [t + 1 for t in dates],
        "helpfulness": [HELPFUL] * len(dates),
    })
    graph, maps, _ = build_graph(ratings, window)
    torch.save({"graph": graph, "note_ids": maps["note_ids"]}, tmp_path / "hetero_graph.pt")
    pd.DataFrame({
        "note_id": note_ids,
        "created_ms": dates,
        "split": ["train", "train", "train", "holdout"],
        "outcome": ["positive", "negative", "positive", "positive"],
        "hours_to_resolution": [20.0] * len(dates),
    }).to_parquet(tmp_path / "pool_12h.parquet", index=False)
    monkeypatch.setattr(train, "EDGE_BATCH_LIMIT", -1 if use_batches else 1000)
    monkeypatch.setattr(train, "NOTE_BATCH", 1)

    def notes(data):
        return {
            maps["note_ids"][i]
            for relation in RELATIONS
            for i in data["rater", relation, "note"].edge_index[1].tolist()
        }

    expected = {"early1", "early2"} if use_dev_split else {"early1", "early2", "dev"}
    scored = []

    class CheckedEncoder(RelationalEncoder):
        def forward(self, data):
            assert self._training_graph is not None
            assert notes(self._training_graph) == expected
            scored.append(notes(data))
            return super().forward(data)

    train.run_training(
        None, steps=2, report_path=tmp_path / "summary.json", pipeline_check=True, data_dir=tmp_path,
        use_dev_split=use_dev_split, model_factory=lambda: CheckedEncoder(1, width=4, hops=2),
    )
    assert scored[-1] == {"holdout"}
    if use_batches:
        assert len(scored[0]) == 1
    if use_dev_split:
        assert {"dev"} in scored
