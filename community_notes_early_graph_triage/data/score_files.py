"""Contract for reading saved queue scores in holdout order."""

from pathlib import Path

import numpy as np
import pandas as pd


def load_aligned_scores(path: Path, note_ids: pd.Series, *, exact: bool = False) -> np.ndarray:
    """Load one finite float64 score per holdout row, in holdout order."""
    frame = pd.read_parquet(path)
    if not {"note_id", "score"}.issubset(frame.columns):
        raise ValueError(f"{path}: score file must contain note_id and score columns")
    scores = frame.set_index(frame["note_id"].astype(str))["score"]
    duplicates = scores.index.duplicated()
    if duplicates.any():
        examples = scores.index[duplicates].unique()[:5].tolist()
        raise ValueError(f"{path}: duplicate score rows for note IDs {examples}")

    ids = note_ids.astype(str)
    positions = scores.index.get_indexer(ids)
    missing = positions == -1
    if missing.any():
        examples = ids[missing].unique()[:5].tolist()
        raise ValueError(f"{path}: missing scores for holdout note IDs {examples}")

    if exact and (len(scores) != len(ids) or ids.duplicated().any()):
        raise ValueError(f"{path}: score IDs differ from the holdout cohort")

    try:
        aligned = scores.iloc[positions].to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: holdout scores must be numeric") from error
    nonfinite = ~np.isfinite(aligned)
    if nonfinite.any():
        examples = ids[nonfinite].unique()[:5].tolist()
        raise ValueError(f"{path}: nonfinite scores for holdout note IDs {examples}")
    return aligned
