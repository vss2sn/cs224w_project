"""Early rating count and mean on the 12-hour queue.

A note with no pre-cutoff ratings scores -1 on the mean ranking so it sorts
after every real mean. That -1 is a ranking policy. The graph stores 0 for the
same note, which is a feature the head can read, not a score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from community_notes_early_graph_triage.config import HELPFULNESS_CODE


def coded_helpfulness(helpfulness: pd.Series) -> pd.Series:
    """Map HELPFUL / SOMEWHAT_HELPFUL / NOT_HELPFUL to 1 / 0.5 / 0."""
    return helpfulness.map(HELPFULNESS_CODE).astype(float)


def aggregate_counts(ratings: pd.DataFrame) -> pd.DataFrame:
    """Per-note count and mean. The mean is the average of the coded ratings."""
    values = coded_helpfulness(ratings["helpfulness"])
    grouped = ratings.assign(value=values).groupby("note_id", sort=False)["value"]
    return grouped.agg(early_count="size", early_mean="mean").reset_index()


def score_frame(pool: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Align count and mean to pool order. Missing notes get count 0 and mean score -1."""
    merged = pool[["note_id"]].merge(counts, on="note_id", how="left")
    count = merged["early_count"].fillna(0).to_numpy(dtype=np.float64)
    mean = merged["early_mean"].to_numpy(dtype=np.float64)
    # A missing mean is scored -1 so it sorts after every observed mean in [0, 1].
    mean_score = np.where(count > 0, mean, -1.0)
    return pd.DataFrame({"early_count": count, "early_mean": mean, "mean_score": mean_score})


def main() -> None:
    from community_notes_early_graph_triage.config import refuse_legacy_write

    refuse_legacy_write()


if __name__ == "__main__":
    main()
