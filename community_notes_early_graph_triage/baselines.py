"""Deterministic queue scores.

Newest-first ranks a later creation time first. Count ranks a larger
pre-cutoff rating count first. Mean ranks the coded early mean first, and a
note with no ratings scores -1 so it sorts last.
"""

from __future__ import annotations

import numpy as np


def newest_first_scores(created_ms: np.ndarray) -> np.ndarray:
    return np.asarray(created_ms, dtype=np.float64)


def random_scores(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random(int(n))


def rating_count_scores(counts: np.ndarray) -> np.ndarray:
    return np.asarray(counts, dtype=np.float64)


def mean_helpfulness_scores(means: np.ndarray) -> np.ndarray:
    return np.asarray(means, dtype=np.float64)
