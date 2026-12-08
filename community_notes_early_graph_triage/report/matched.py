"""Rankings inside exact (early_count, helpful_twice_sum) groups."""

from __future__ import annotations

import numpy as np
import pandas as pd


def helpful_twice_sum(helpfulness: pd.Series) -> pd.Series:
    coded = helpfulness.map({"HELPFUL": 2, "SOMEWHAT_HELPFUL": 1, "NOT_HELPFUL": 0})
    return coded


def group_key(counts: np.ndarray, twice: np.ndarray) -> np.ndarray:
    return np.array([f"{int(c)}:{int(t)}" for c, t in zip(counts, twice)])


def kept_groups(keys: np.ndarray, y_positive: np.ndarray) -> list[str]:
    kept = []
    for key in sorted(set(keys.tolist())):
        mask = keys == key
        count = int(key.split(":")[0])
        if count < 1 or int(mask.sum()) < 20:
            continue
        positives = int(y_positive[mask].sum())
        if positives < 1 or positives == int(mask.sum()):
            continue
        kept.append(key)
    return kept


def method_group_stats(y_positive: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Within-group recall and precision at 10% of the group, with tied-boundary expectation."""
    from community_notes_early_graph_triage.metrics import tie_capture

    y_positive = np.asarray(y_positive).astype(np.int8)
    n = int(len(y_positive))
    positives = int(y_positive.sum())
    k = max(1, int(round(0.10 * n)))
    expected = float(tie_capture(np.asarray(scores, dtype=np.float64), y_positive, k)["positives_expected"])
    return {
        "n": n,
        "positives": positives,
        "k": k,
        "recall": expected / positives,
        "precision": expected / k,
        "expected_positives": expected,
    }


def tie_statistics(y_positive: np.ndarray) -> dict[str, float]:
    """Expected recall and precision of a uniform draw of the top 10% inside one group."""
    n = int(len(y_positive))
    positives = int(y_positive.sum())
    k = max(1, int(round(0.10 * n)))
    expected = k * positives / n
    return {
        "n": n,
        "positives": positives,
        "k": k,
        "recall": expected / positives,
        "precision": expected / k,
        "expected_positives": expected,
    }


def size_weighted(groups: list[dict], field: str) -> float:
    weight = sum(item["n"] for item in groups)
    return float(sum(item["n"] * item[field] for item in groups) / weight)


def pooled(groups: list[dict], numerator: str, denominator: str) -> float:
    return float(sum(item[numerator] for item in groups) / sum(item[denominator] for item in groups))
