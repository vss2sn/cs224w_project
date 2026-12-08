import json

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.report import assemble


def test_matched_report_with_no_eligible_group_is_explicit(tmp_path, monkeypatch):
    pool = pd.DataFrame({"note_id": ["one", "two"], "split": ["holdout", "holdout"]})
    monkeypatch.setattr(assemble.pd, "read_parquet", lambda _: pool.copy())
    monkeypatch.setattr(assemble, "_graph_keys", lambda *_: (np.array(["2:1", "2:1"]), np.array([1, 0])))
    monkeypatch.setattr(assemble, "_out", lambda *args: tmp_path)
    assemble.matched()
    result = json.loads((tmp_path / "matched" / "summary.json").read_text())
    assert result["n_groups"] == 0
    assert result["status"] == "not run"
    assert result["blocker"] == "no eligible matched groups"
    assert result["random_tie"]["pooled_recall"] is None
    assert result["methods"]["count"]["status"] == "not run"
