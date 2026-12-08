import numpy as np
import pandas as pd
import pytest

from community_notes_early_graph_triage.report.assemble import _aligned
from community_notes_early_graph_triage.report.camps import load_aligned_scores as _camp_scores


def _write_scores(tmp_path, note_ids, scores):
    path = tmp_path / "scores.parquet"
    pd.DataFrame({"note_id": note_ids, "score": scores}).to_parquet(path, index=False)
    return path


@pytest.mark.parametrize("load_scores", [_aligned, _camp_scores])
def test_aligned_rejects_missing_holdout_id(tmp_path, load_scores):
    path = _write_scores(tmp_path, ["1", "3"], [0.25, 0.75])

    with pytest.raises(ValueError, match=r"missing.*2") as exc:
        load_scores(path, pd.Series([1, 2]))

    assert str(path) in str(exc.value)


@pytest.mark.parametrize("score", [np.nan, np.inf, -np.inf])
def test_aligned_rejects_nonfinite_holdout_score(tmp_path, score):
    path = _write_scores(tmp_path, ["valid", "nonfinite-id"], [0.25, score])

    with pytest.raises(ValueError, match=r"nonfinite.*nonfinite-id") as exc:
        _aligned(path, pd.Series(["nonfinite-id", "valid"]))

    assert str(path) in str(exc.value)


def test_aligned_rejects_duplicate_score_ids(tmp_path):
    path = _write_scores(tmp_path, ["duplicate-id", "duplicate-id"], [0.25, 0.75])

    with pytest.raises(ValueError, match=r"duplicate.*duplicate-id") as exc:
        _aligned(path, pd.Series(["duplicate-id"]))

    assert str(path) in str(exc.value)


def test_aligned_preserves_holdout_order_and_float64_scores(tmp_path):
    path = _write_scores(tmp_path, ["3", "2", "1", "4"], np.array([4, 2, 4, 9], dtype=np.float32))
    holdout = pd.Series([2, 1, 3, 2], index=[6, 8, 2, 6])

    aligned = _aligned(path, holdout)

    np.testing.assert_array_equal(aligned, [2, 4, 4, 2])
    assert aligned.dtype == np.float64
